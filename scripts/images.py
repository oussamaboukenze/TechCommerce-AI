import pandas as pd
import numpy as np
import threading, http.client, hashlib, io, time, csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps

root=Path('datasets/images')
host='m.media-amazon.com'
prefix='https://'+host
local=threading.local()
def fetch(url):
    assert url.startswith(prefix+'/images/I/')
    for attempt in range(2):
        try:
            if not hasattr(local,'conn'):
                local.conn=http.client.HTTPSConnection(host,timeout=10)
            local.conn.request('GET',url[len(prefix):])
            r=local.conn.getresponse()
            data=r.read(5000001)
            if r.status!=200:
                return None,str(r.status)
            if len(data)>5000000:
                raise ValueError('taille')
            with Image.open(io.BytesIO(data)) as im:
                if max(im.size)>5000 or min(im.size)<32:
                    return None,'dimensions'
                im.load()
                return np.asarray(ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),(128,128),Image.Resampling.LANCZOS,color='white')),'ok'
        except Exception as e:
            if hasattr(local,'conn'):
                local.conn.close()
                del local.conn
            if attempt:
                return None,str(e)
            time.sleep(.3)

p=pd.read_parquet('datasets/cleaned/products.parquet',columns=['parent_asin','url','category']).dropna()
p=p[p.category.map(p.category.value_counts())>=100].sample(frac=1,random_state=42).drop_duplicates('url')
log=root/'journal.csv'
if not log.exists():
    log.write_text('parent_asin,url,category,status,sha256,batch,offset\n',encoding='utf8')
old=pd.read_csv(log)
seen=set(old.sha256.dropna())
p=p[~p.url.isin(old.url)]
batch=int(old.batch.max())+1 if len(old) else 0
with ThreadPoolExecutor(12) as pool,log.open('a',newline='',encoding='utf8') as f:
    writer=csv.writer(f)
    while len(seen)<20000 and len(p):
        part=p.iloc[:min(256,20000-len(seen))]
        p=p.iloc[len(part):]
        rows=[]
        arr=[]
        for row,(a,status) in zip(part.itertuples(index=False,name=None),pool.map(fetch,part.url)):
            h=''
            if a is not None:
                h=hashlib.sha256(a.tobytes()).hexdigest()
                if h in seen:
                    status='duplicate'
                else:
                    seen.add(h)
                    arr.append(a)
            rows.append([*row,status,h,batch,len(arr)-1 if status=='ok' else -1])
        if arr:
            np.save(root/f'{batch}.npy',np.array(arr,dtype=np.float32)/255)
        writer.writerows(rows)
        f.flush()
        print(batch,len(seen),pd.Series([r[3] for r in rows]).value_counts().head().to_dict(),flush=True)
        batch+=1
        if not arr or any(r[3] in ('429','503') for r in rows):
            break
df=pd.read_csv(log)
df[df.status=='ok'].to_parquet(root/'mapping.parquet')
