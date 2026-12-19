from audit import *
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
import joblib

M=Path('datasets/data_mining')
D=Path('datasets/deep_learning')
S=Path('datasets/splits')
names=['train','validation','test']
a=pd.read_parquet(M/'observations.parquet')
# Composantes connexes client-produit.
roots={}
def root(x):
    while x in roots:
        x=roots[x]
    return x
for _,g in a[a.user_id.duplicated(False)].groupby('user_id'):
    r=root(g.parent_asin.iloc[0])
    for x in g.parent_asin:
        if root(x)!=r:
            roots[root(x)]=r
groups,keys=pd.factorize(a.parent_asin.map(root))
counts=np.zeros((len(keys),5),dtype=int)
np.add.at(counts,(groups,a.rating.to_numpy()-1),1)
rng=np.random.default_rng(42)
order=np.lexsort((rng.random(len(keys)),-counts.sum(1)))
target=np.outer([.70,.15,.15],counts.sum(0))
remaining=target.copy()
assignment=np.empty(len(keys),dtype=int)
for i in order:
    v=counts[i]
    # Réduction de l'écart quadratique standardisé aux quotas par note.
    j=(((2*remaining-v)/target)*v).sum(1).argmax()
    remaining[j]-=v
    assignment[i]=j
a['split']=np.array(names)[assignment[groups]]
print(pd.crosstab(a.split,a.rating),flush=True)
a[['row_id','user_id','parent_asin','split']].to_parquet(S/'reviews.parquet')
tr=a.split=='train'
num=['words','chars','title_chars','price','year']
cat=['category','verified_purchase','price_missing']
a['category']=a.category.fillna('<absent>')
pipe=ColumnTransformer([('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),
    ('onehot',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=100,sparse_output=False),cat)],sparse_threshold=0)
pipe.fit(a[tr])
joblib.dump(pipe,M/'transform.joblib')
weights=compute_class_weight('balanced',classes=np.arange(1,6),y=a.rating[tr])
(R/'features.json').write_text(json.dumps(dict(columns=pipe.get_feature_names_out().tolist(),weights=weights.tolist()),indent=2),encoding='utf8')
for s,g in a.groupby('split'):
    np.savez(M/f'{s}.npz',X=pipe.transform(g).astype('float32'),y=g.rating.to_numpy()-1,row_id=g.row_id.to_numpy())
prod=a.set_index('parent_asin').split
prod=prod[~prod.index.duplicated()]
pairs=pd.read_parquet(D/'pairs.parquet')
pairs['split']=pairs.parent_asin.map(prod)
pairs.to_parquet(S/'seq2seq.parquet')
print(pairs.split.value_counts())
t=pd.read_parquet(D/'reviews.parquet')
t['split']=t.row_id.map(a.set_index('row_id').split)
token=re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")
def tokens(x):
    return token.findall(x.casefold())
t['normalized']=t.text.map(lambda x:' '.join(tokens(x)))
t=t[t.normalized!=''].copy()
# Garder les répétitions dans leur premier ensemble uniquement.
where=t.split.map(dict(zip(names,range(3))))
t=t[where==where.groupby(t.normalized).transform('min')]
train=t.loc[t.split=='train','normalized']
freq=Counter()
for x in train:
    freq.update(x.split())
vocab={'<PAD>':0,'<UNK>':1}
vocab.update({k:i+2 for i,(k,n) in enumerate(freq.most_common(29998)) if n>=2})
limit=min(256,int(np.ceil(train.str.split().str.len().quantile(.95))))
(D/'vocab.json').write_text(json.dumps(vocab,ensure_ascii=False),encoding='utf8')
t[['row_id','rating','split']].to_parquet(S/'text.parquet')
for s,g in t.groupby('split'):
    X=np.zeros((len(g),limit),dtype=np.int32)
    for i,x in enumerate(g.normalized):
        ids=[vocab.get(w,1) for w in x.split()[:limit]]
        X[i,:len(ids)]=ids
    np.savez(D/f'{s}.npz',X=X,y=g.rating.to_numpy()-1,row_id=g.row_id.to_numpy())
    print(s,X.shape,len(vocab),flush=True)
assert t.groupby('normalized').split.nunique().max()==1
