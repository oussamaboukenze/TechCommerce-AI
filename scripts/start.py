"""Exemples de démarrage sur les données préparées."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score,accuracy_score

m=Path('datasets/data_mining')
d=Path('datasets/deep_learning')
mode=sys.argv[1]
if mode=='tree':
    tr=np.load(m/'train.npz')
    val=np.load(m/'validation.npz')
    for w in [None,'balanced']:
        model=DecisionTreeClassifier(max_depth=8,min_samples_leaf=50,random_state=42,class_weight=w)
        model.fit(tr['X'],tr['y'])
        pred=model.predict(val['X'])
        print(w,'validation accuracy',accuracy_score(val['y'],pred),'F1 macro',f1_score(val['y'],pred,average='macro'))
elif mode=='baskets':
    orders=pd.read_parquet(m/'orders.parquet')
    X=load_npz(m/'baskets.npz')[orders.split.eq('train').to_numpy()]
    products=pd.read_parquet(m/'items.parquet')
    support=np.asarray(X.mean(axis=0)).ravel()
    print(X.shape,products.assign(support=support).nlargest(5,'support'))
elif mode=='cnn':
    df=pd.read_parquet('datasets/splits/cnn.parquet')
    g=df[df.split=='train'].head(32)
    X=np.stack([np.load(f'datasets/images/{r.batch}.npy',mmap_mode='r')[r.offset] for r in g.itertuples()])
    print(X.shape,g.y.to_numpy())
elif mode=='text':
    z=np.load(d/'train.npz')
    print(z['X'].shape,z['y'][:10])
elif mode=='seq':
    z=np.load(d/'seq_train.npz')
    target=z['description_text']
    print(z['product_title'].shape,target[:,:-1].shape,target[:,1:].shape)
else:
    raise ValueError(mode)
