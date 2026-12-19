import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, save_npz
from pathlib import Path
import json

m=Path('datasets/data_mining')
d=pd.read_csv('datasets/rees46/archive.zip',dtype=str,usecols=['event_time','order_id','product_id','user_id'])
stats={'lignes':len(d),'sans_client':int(d.user_id.isna().sum()),'annees':d.event_time.str[:4].value_counts().to_dict()}
for k in ['order_id','product_id']:
    assert d[k].str.fullmatch('[1-9][0-9]{18}').fillna(False).all()
g=d.groupby('order_id')
assert g.user_id.nunique().max()<=1 and g.event_time.nunique().max()==1
orders=d[['order_id','event_time']].drop_duplicates().sort_values(['event_time','order_id']).reset_index(drop=True)
orders['split']=np.select([orders.event_time.str.startswith('1970'),orders.index<.7*len(orders),orders.index<.85*len(orders)],['undated','train','validation'],'test')
# Recalcul des seuils sur les seules dates exploitables, sans couper une seconde.
times=orders.loc[orders.split!='undated','event_time']
orders.loc[times.index,'split']=np.select([times<times.iloc[int(.7*len(times))],times<times.iloc[int(.85*len(times))]],['train','validation'],'test')
items=d[['order_id','product_id']].drop_duplicates()
idx=pd.Index(orders.order_id).get_indexer(items.order_id)
codes,products=pd.factorize(items.product_id,sort=True)
matrix=csr_matrix((np.ones(len(items),dtype=bool),(idx,codes)),shape=(len(orders),len(products)))
orders['size']=matrix.getnnz(axis=1)
assert orders['size'].min()>=1 and matrix.nnz==len(items)
save_npz(m/'baskets.npz',matrix)
orders.to_parquet(m/'orders.parquet',index=False)
pd.DataFrame({'product_id':products}).to_parquet(m/'items.parquet',index=False)
items.to_parquet(m/'order_products.parquet',index=False)
stats.update(commandes=len(orders),produits=len(products),liens=len(items),multi=int((orders['size']>1).sum()),splits=orders.split.value_counts().to_dict())
Path('reports/rees46.json').write_text(json.dumps(stats,indent=2))
print(stats)
