import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
from learn import *
from sklearn.model_selection import GridSearchCV,PredefinedSplit
import json,sys
from joblib import parallel_config

def grids():
    base=dict(max_depth=8,min_samples_leaf=50)
    tree=[('tree',True,m,base) for m in ['none','weight','over','under']]
    for crit,depth,split,leaf,features,alpha,method in [
        ('entropy',12,60,20,None,1e-5,'weight'),('gini',16,100,40,.7,0,'weight'),
        ('entropy',14,20,8,None,0,'none'),('gini',10,200,80,None,2e-5,'weight'),
        ('entropy',12,100,30,None,0,'over'),('gini',20,10,5,'sqrt',1e-5,'under')]:
        tree.append(('tree',True,method,dict(criterion=crit,max_depth=depth,min_samples_split=split,
            min_samples_leaf=leaf,max_features=features,ccp_alpha=alpha)))
    forest=[('forest',True,m,dict(n_estimators=n,max_depth=d,min_samples_split=s,min_samples_leaf=l,max_features=f,n_jobs=1))
        for n,d,s,l,f,m in [(36,14,30,12,'sqrt','none'),(36,14,30,12,'sqrt','weight'),
        (50,18,16,5,.3,'weight'),(40,20,8,3,'sqrt','under'),(32,16,40,15,'sqrt','over')]]
    mlp=[('mlp',True,m,dict(hidden_layer_sizes=h,activation=a,learning_rate_init=r,batch_size=b,alpha=l))
        for h,a,r,b,l,m in [((32,),'relu',.004,512,.001,'none'),((32,),'relu',.004,512,.001,'weight'),
        ((48,16),'relu',.002,1024,.01,'weight'),((32,16),'tanh',.003,512,.0001,'weight')]]
    return {'Dummy':[('dummy',False,'none',{})],'Initial':[('tree',False,'none',base)],
        'Arbre':tree,'Foret':forest,'MLP':mlp}

def data():
    df=pd.read_parquet(R/'features.parquet',filters=[('fold','>=',0)])
    assert len(df)==159988
    return df.drop(columns=['rating']),df.rating.to_numpy()

if __name__=='__main__':
    x,y=data()
    cv=PredefinedSplit(x.fold)
    for name,grid in grids().items():
        if len(sys.argv)>1 and name not in sys.argv[1:]:
            continue
        print(name,flush=True)
        with parallel_config(backend='loky',inner_max_num_threads=1):
            search=GridSearchCV(Experiment(),{'spec':grid},cv=cv,scoring=scoring,refit=False,
                n_jobs=3,pre_dispatch=3,error_score='raise',return_train_score=True,verbose=1)
            search.fit(x,y)
        r=pd.DataFrame(search.cv_results_)
        r['spec']=[json.dumps(g) for g in grid]
        r['method']=[g[2] for g in grid]
        r.to_csv(R/f'cv_{name}.csv',index=False)
        print(r[['method','mean_train_f1_macro','mean_test_f1_macro','mean_fit_time']],flush=True)
