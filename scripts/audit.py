import json, html, hashlib, re, unicodedata
from collections import Counter
from pathlib import Path
import pandas as pd
import numpy as np
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

R=Path('reports')
C=Path('datasets/cleaned')
source='electronics_merged_200k.csv'
def clean(s):
    s=html.unescape(html.unescape(str(s)))
    s=re.sub(r'</?(?:br|p|div|span|a|b|i|ul|li|strong|em|img|font|hr)\b[^>]*>', ' ',s,flags=re.I)
    return ' '.join(unicodedata.normalize('NFC',s.replace('\u200b','').replace('\ufeff','')).split())

def chunks():
    return pd.read_csv(source,chunksize=5000,dtype=str,keep_default_na=False)

def digest(r):
    return hashlib.sha256(repr(r).encode()).hexdigest()

def audit():
    missing=Counter()
    parts=[]
    for d in chunks():
        for k in d:
            missing[k]+=int(d[k].str.strip().isin(['','[]','{}','None']).sum())
        x=d[['rating','asin','parent_asin','user_id','timestamp','helpful_vote','verified_purchase','main_category','average_rating','rating_number','price','store','text']].copy()
        x['full']=[digest(r) for r in d.itertuples(index=False,name=None)]
        x['key6']=[digest(r) for r in d[['user_id','asin','timestamp','rating','text','title']].itertuples(index=False,name=None)]
        x['meta']=[digest(r) for r in d.iloc[:,10:].itertuples(index=False,name=None)]
        x['image']=d.images_y.str.contains('https://',regex=False)
        x['length']=d.text.str.strip().str.len()
        parts.append(x)
        print(len(parts)*5000,flush=True)
    a=pd.concat(parts)
    a.index+=1
    dup=a.duplicated('key6',False)
    a.loc[dup,['key6','full','asin','parent_asin','timestamp','rating','helpful_vote','verified_purchase']].to_csv(R/'doublons.csv',index_label='row_id')
    num='rating timestamp helpful_vote average_rating rating_number price length'.split()
    n=a[num].apply(pd.to_numeric,errors='coerce')
    t=pd.to_datetime(n.timestamp,unit='ms',utc=True,errors='coerce')
    DetectorFactory.seed=42
    langs=Counter()
    for s in a.loc[a.length>=40,'text'].sample(2000,random_state=42):
        try: langs[detect(clean(s))]+=1
        except LangDetectException: langs['?']+=1
    p=a.drop_duplicates('parent_asin')
    roots=Counter()
    images=0
    ids=set()
    with open('electronics_metadata_matched.jsonl',encoding='utf8') as f:
        for line in f:
            m=json.loads(line)
            assert m['parent_asin'] not in ids
            ids.add(m['parent_asin'])
            roots[(m['categories'] or ['?'])[0]]+=1
            images+=any(i.get('large') or i.get('hi_res') for i in m['images'])
    result=dict(dimensions=[len(a),len(d.columns)],types={k:('nombre' if k in num else 'bool' if k=='verified_purchase' else 'texte ou structure sérialisée') for k in d},
        absences={k:[v,round(100*v/len(a),4)] for k,v in missing.items()},
        doublons_24=int(a.full.duplicated().sum()),doublons_6=int(a.key6.duplicated().sum()),
        collisions_client_asin_ms=int(a.duplicated(['user_id','asin','timestamp']).sum()),
        notes_invalides=int((~n.rating.isin(range(1,6))).sum()),temps_invalides=int((~t.dt.year.between(1996,2023)).sum()),
        dates=[str(t.min()),str(t.max())],prix_invalides=int(((a.price!='')&(~np.isfinite(n.price)|(n.price<0))).sum()),
        prix_zero=int((n.price==0).sum()),identifiants_invalides={k:int((~a[k].str.fullmatch('[A-Z0-9]{10}')).sum()) for k in ['asin','parent_asin']},
        produits=len(p),clients=a.user_id.nunique(),produits_sans_meta=len(set(p.parent_asin)-ids),
        conflits_meta=int((a.groupby('parent_asin').meta.nunique()>1).sum()),racines_produits=roots,
        produits_url=images,avis_url=int(a.image.sum()),langues_2000_avis_40_caracteres_min=langs,
        statistiques=n.describe(percentiles=[.25,.5,.75,.95,.99]).to_dict(),
        frequences={k:a[k].value_counts().head(20).to_dict() for k in ['main_category','store','verified_purchase','rating']})
    j=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    (R/'data_quality_summary.json').write_text(j,encoding='utf8')
    (R/'data_quality_report.html').write_text('<meta charset=utf-8><title>Audit Amazon</title><style>body{font:17px system-ui;margin:4% auto;max-width:960px;color:#14324a}td,th{padding:6px}pre{background:#f1f6fa;padding:20px;overflow:auto}</style><h1>Amazon Electronics · Audit avant nettoyage</h1><p>Absences en nombre et en %, structures vides incluses. Statistiques pondérées par avis. Aucun identifiant natif d’avis. Voir doublons.csv et la méthodologie pour les décisions.</p>'+pd.DataFrame(result['absences'],index=['Nombre','%']).T.to_html()+'<h2>Contrôles et distributions</h2><pre>'+html.escape(j)+'</pre>',encoding='utf8')

if __name__=='__main__':
    audit()

