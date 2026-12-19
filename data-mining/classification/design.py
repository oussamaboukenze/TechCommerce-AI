from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

R=Path('reports/classification')
a=pd.read_parquet('datasets/data_mining/observations.parquet')
old=pd.read_parquet('datasets/splits/reviews.parquet').set_index('row_id')
a['old']=a.row_id.map(old.split)
assert a.row_id.is_unique and a.old.notna().all()
# Répartir les composantes connexes entières selon les déficits par classe.
parent={}
def root(x):
    while x in parent:
        x=parent[x]
    return x
for _,g in a[a.user_id.duplicated(False)].groupby('user_id'):
    r=root(g.parent_asin.iloc[0])
    for x in g.parent_asin:
        if root(x)!=r:
            parent[root(x)]=r
a['group']=pd.factorize(a.parent_asin.map(root))[0]
assert a.groupby('group').old.nunique().max()==1
def assign(d,ratios):
    codes,keys=pd.factorize(d.group)
    c=np.zeros((len(keys),5),int)
    np.add.at(c,(codes,d.rating.to_numpy()-1),1)
    target=np.outer(ratios,c.sum(0))
    left=target.copy()
    out=np.empty(len(keys),int)
    for i in np.lexsort((np.random.default_rng(42).random(len(keys)),-c.sum(1))):
        j=(((2*left-c[i])/target)*c[i]).sum(1).argmax()
        left[j]-=c[i]
        out[i]=j
    return out[codes]
a['fold']=-1
tr=a.old=='train'
portion=(39997-(a.old=='test').sum())/tr.sum()
dev=a.old=='validation'
dev.loc[tr]=assign(a[tr],[portion,1-portion])==1
a.loc[dev,'fold']=assign(a[dev],[.2]*5)
# Correction d'arrondi sur des groupes unitaires de même note.
delta=int((a.fold==-1).sum()-39997)
if delta:
    eligible=tr & ~a.group.duplicated(False) & (a.fold.eq(-1) if delta>0 else a.fold.ge(0))
    a.loc[a[eligible].index[:abs(delta)],'fold']=0 if delta>0 else -1
for key in ['user_id','parent_asin','group']:
    assert a.groupby(key).fold.nunique().max()==1
assert (a.fold==-1).sum()==39997
print(pd.crosstab(a.fold,a.rating),pd.crosstab(a.old,a.fold),flush=True)
pd.crosstab(a.fold,a.rating).to_csv(R/'strates.csv')
a[['row_id','old','group','fold']].to_parquet(R/'partition.parquet')
x=a[['row_id','fold','group','rating','words','chars','title_chars','price','year','category','verified_purchase','price_missing']].copy()
x['category']=x.category.fillna('<absent>')
# Dictionnaire fixé a priori, sans nombres ni mentions explicites d'étoiles.
lex=['great excellent amazing perfect fantastic best awesome outstanding wonderful','love loved happy pleased satisfied recommend highly','good nice fine works well decent','but however although except unfortunately wish','ok okay average alright fair mediocre adequate','not never no nothing cannot didn doesn don stopped','poor bad terrible horrible worst awful useless junk garbage waste','broke broken failed defective died returned return disappointed disappointing refund','easy simple comfortable fast solid quality durable','cheap difficult slow weak short expensive hard problems issue','better less more could should expected only','after months weeks days last lasted']
words={w:i for i,w in enumerate(' '.join(lex).split())}
v=CountVectorizer(vocabulary=words,binary=True)
mapping=np.zeros((len(words),len(lex)),np.int32)
for j,block in enumerate(lex):
    for w in block.split():
        mapping[words[w],j]=1
texts=pd.read_parquet('datasets/cleaned/master.parquet',columns=['row_id','title','text']).set_index('row_id').loc[a.row_id]
for field in ['title','text']:
    values=v.transform(texts[field].fillna(''))@mapping
    for j,b in enumerate(lex):
        x[field+'_'+b.split()[0]]=values[:,j].astype('int8')
x.to_parquet(R/'features.parquet',index=False)
