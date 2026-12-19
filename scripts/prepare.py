from audit import *
M=Path('datasets/data_mining')
D=Path('datasets/deep_learning')
a=pd.read_parquet(C/'master.parquet',columns='row_id user_id parent_asin rating price price_missing price_raw verified_purchase words date text title main_category'.split())
p=pd.read_parquet(C/'products.parquet')
assert set(a.parent_asin)==set(p.parent_asin)
a['category']=a.parent_asin.map(p.set_index('parent_asin').category)
a['year']=a.date.dt.year
a['chars']=a.text.fillna('').str.len()
a['title_chars']=a.title.fillna('').str.len()
a.drop(columns=['text','title']).to_parquet(M/'observations.parquet')
print(a.loc[a.price_missing,'price_raw'].value_counts().head(),a.words.eq(0).sum())
for k in ['category','year','user_id','parent_asin','rating']:
    g=a.groupby(k,dropna=False).agg(avis=('row_id','size'),note=('rating','mean'),prix_median=('price','median'),prix_connus=('price','count'),mots=('words','mean'),verifies=('verified_purchase','mean'))
    g.sort_values('avis',ascending=False).to_parquet(M/(k+'.parquet'))
    if k in ['category','year','rating']:
        g.to_csv(R/(k+'.csv'))
a.loc[a.words.gt(0),['row_id','text','rating']].to_parquet(D/'reviews.parquet')
def norm(s):
    return s.str.casefold().str.replace(r'[\W_]+',' ',regex=True).str.strip()
t=norm(p.product_title)
b=norm(p.description_text)
ok=(t.str.split().str.len()>=3)&(b.str.split().str.len().between(20,500))&(b.str.len()>=100)&(b!=t)&(b.str.split().map(lambda w:len(set(w)))>=12)&~b.str.contains(r'^(?:product description )?(?:not available|no description)\b')
q=p.loc[ok,['parent_asin','product_title','description_text']].copy()
q=q.loc[~t[ok].duplicated() & ~b[ok].duplicated()]
q.to_parquet(D/'pairs.parquet')
print(len(q),p.url.nunique(),p.category.value_counts().head(),a.rating.value_counts())
