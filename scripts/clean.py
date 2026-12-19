from audit import *
import pyarrow as pa
import pyarrow.parquet as pq

pairs=pd.read_csv(R/'doublons.csv')
assert pairs.groupby('full').size().eq(2).all()
ids=set(pairs.row_id)
with open('electronics_reviews_stratified_200k.jsonl',encoding='utf8') as f:
    assert sorted(Counter(l for i,l in enumerate(f,1) if i in ids).values())==[2]*15
drop=set(pairs.loc[pairs.full.duplicated(),'row_id'])
out=C/'master.parquet'
writer=None
for d in chunks():
    d['row_id']=d.index+1
    for i in d.index[d.row_id.isin(ids)]:
        assert digest(tuple(d.loc[i].iloc[:24]))==pairs.set_index('row_id').at[i+1,'full']
    d=d.loc[~d.row_id.isin(drop)].copy()
    for k in ['title','text','store','main_category','subtitle']:
        d[k]=d[k].map(clean)
    d['price_raw']=d.price
    price=pd.to_numeric(d.price,errors='coerce').astype(float)
    d['price']=price.where(np.isfinite(price)&(price>=0))
    d['price_missing']=d.price.isna()
    for k in ['timestamp','rating_number','helpful_vote','rating','average_rating']:
        d[k]=pd.to_numeric(d[k])
    d['date']=pd.to_datetime(d.timestamp,unit='ms',utc=True)
    assert d.rating.isin(range(1,6)).all() and d.average_rating.between(1,5).all()
    assert d.date.dt.year.between(1996,2023).all() and (d[['rating_number','helpful_vote']]>=0).all().all()
    assert d.verified_purchase.isin(['True','False']).all()
    d['verified_purchase']=d.verified_purchase.eq('True')
    for k in ['asin','parent_asin']:
        assert d[k].str.fullmatch('[A-Z0-9]{10}').all()
    d['rating']=d.rating.astype('int8')
    d['words']=d.text.str.split().str.len()
    for k in d.select_dtypes(include=['str','object']):
        d[k]=d[k].replace('',np.nan).astype('string')
    table=pa.Table.from_pandas(d,preserve_index=False)
    if writer is None:
        writer=pq.ParquetWriter(out.with_suffix('.tmp'),table.schema,compression='zstd')
    writer.write_table(table)
    print(d.row_id.max(),flush=True)
writer.close()
assert pq.ParquetFile(out.with_suffix('.tmp')).metadata.num_rows==199985
out.with_suffix('.tmp').replace(out)
products=[]
with open('electronics_metadata_matched.jsonl',encoding='utf8') as f:
    for line in f:
        m=json.loads(line)
        cats=m['categories'] or []
        urls=[i.get('large') or i.get('hi_res') for i in sorted(m['images'],key=lambda i:i.get('variant')!='MAIN')]
        url=next((u for u in urls if u and u.startswith('https://m.media-amazon.com/images/I/')),None)
        products.append((m['parent_asin'],clean(m['title'] or ''),clean(' '.join(m['description'] or [])),clean(cats[1]) if len(cats)>1 else None,url))
p=pd.DataFrame(products,columns=['parent_asin','product_title','description_text','category','url'])
assert p.parent_asin.is_unique and len(p)==97522
p.to_parquet(C/'products.parquet')
