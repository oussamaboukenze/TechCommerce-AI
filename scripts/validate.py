from audit import *
from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split
from PIL import Image
import sys
M=Path('datasets/data_mining')
D=Path('datasets/deep_learning')
S=Path('datasets/splits')
I=Path('datasets/images')
assert __debug__
def read(folder,name):
    return pd.read_parquet(folder/(name+'.parquet'))
def sizes(d):
    return d.split.value_counts().to_dict()

a=read(S,'reviews')
assert a.row_id.is_unique and len(a)==199985
for k in ['parent_asin','user_id']:
    assert a.groupby(k).split.nunique().max()==1
y=pd.read_parquet(C/'master.parquet',columns=['row_id','rating','price','price_missing']).set_index('row_id')
assert y.index.is_unique and y.price.isna().equals(y.price_missing) and y.price.dropna().ge(0).all()
t=read(S,'text')
p=read(S,'seq2seq')
summary=dict(classification=sizes(a),texte=sizes(t),seq2seq=sizes(p))
assert p.parent_asin.is_unique and p.description_text.is_unique and p.product_title.is_unique
assert t.row_id.is_unique
for table,key in [(t,'row_id'),(p,'parent_asin')]:
    assert (table.split==table[key].map(a.drop_duplicates(key).set_index(key).split)).all()
for s in ['train','validation','test']:
    for folder,table in [(M,a),(D,t)]:
        with np.load(folder/f'{s}.npz') as z:
            x=z['X']
            assert np.isfinite(x).all() and len(x)==len(z['y'])
            assert np.array_equal(z['row_id'],table.loc[table.split==s,'row_id'])
            assert np.array_equal(z['y'],y.loc[z['row_id'],'rating']-1)
            if folder==D:
                assert x.min()>=0 and x.max()<30000 and (x[:,0]>0).all()
            else:
                summary['variables']=x.shape[1]
    with np.load(D/f'seq_{s}.npz') as z:
        assert np.array_equal(z['product'],p.loc[p.split==s,'parent_asin'])
        for k in ['product_title','description_text']:
            x=z[k]
            assert x.min()>=0 and x.max()<40000 and (x[:,0]==2).all() and ((x==3).sum(1)==1).all()
o=read(M,'orders')
v=read(M,'items')
b=load_npz(M/'baskets.npz')
assert b.shape==(len(o),len(v)) and o.order_id.is_unique and v.product_id.is_unique
assert (b.getnnz(axis=1)==o['size']).all()
assert o[o.split!='undated'].event_time.is_monotonic_increasing
summary['paniers']=sizes(o)
print(summary,flush=True)
if '--sans-images' in sys.argv:
    sys.exit()
d=read(I,'mapping').reset_index(drop=True)
assert len(d)>0
for k in ['parent_asin','url','sha256']:
    assert d[k].is_unique
train,rest=train_test_split(d.index,test_size=.30,stratify=d.category,random_state=42)
val,test=train_test_split(rest,test_size=.5,stratify=d.loc[rest,'category'],random_state=42)
d['split']='train'
d.loc[val,'split']='validation'
d.loc[test,'split']='test'
labels=sorted(d.loc[train,'category'].unique())
d['y']=d.category.map(dict(zip(labels,range(len(labels)))))
assert d.y.notna().all()
for batch,g in d.groupby('batch'):
    x=np.load(I/f'{batch}.npy',mmap_mode='r')
    assert x.shape==(len(g),128,128,3) and x.dtype==np.float32
    assert x.min()>=0 and x.max()<=1
    for r in g.itertuples():
        assert hashlib.sha256(np.rint(x[r.offset]*255).astype('uint8').tobytes()).hexdigest()==r.sha256
d.to_parquet(S/'cnn.parquet',index=False)
pd.crosstab(d.category,d.split).to_csv(R/'cnn.csv')
summary.update(images=sizes(d),classes_cnn=len(labels))
(R/'validation.json').write_text(json.dumps(summary,indent=2))
print(summary)
