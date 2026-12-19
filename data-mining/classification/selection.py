from search import *
from joblib import Parallel,delayed
from sklearn.model_selection import GroupShuffleSplit

metrics=['accuracy','balanced_accuracy','precision_macro','recall_macro','f1_macro','f1_weighted']
def select(name):
    df=pd.read_csv(R/f'cv_{name}.csv')
    assert len(df)==len(grids()[name]) and np.isfinite(df.mean_test_f1_macro).all()
    i=df.mean_test_f1_macro.idxmax()
    row=df.loc[i]
    return row,grids()[name][i]
def unpack(cm):
    a,b=np.indices((5,5))
    return np.repeat(a.ravel()+1,cm.ravel()),np.repeat(b.ravel()+1,cm.ravel())
def details(y,p):
    return {'matrix':confusion_matrix(y,p,labels=labels).tolist(),
            'report':classification_report(y,p,labels=labels,zero_division=0,output_dict=True)}
def point(name,spec,x,y,tr,va,fraction,k):
    sub,_=next(GroupShuffleSplit(n_splits=1,train_size=fraction,random_state=42).split(tr,groups=x.group.iloc[tr]))
    idx=tr[sub]
    est=Experiment(spec).fit(x.iloc[idx],y[idx])
    return dict(model=name,fold=k,fraction=fraction,n=len(idx),
        train=f1_score(y[idx],est.predict(x.iloc[idx]),average='macro'),
        valid=f1_score(y[va],est.predict(x.iloc[va]),average='macro'))

if __name__=='__main__':
    x,y=data()
    summary=[]
    specs={}
    reports={}
    for name in ([] if '--trees' in sys.argv else grids()):
        row,spec=select(name)
        specs[name]=spec
        summary.append(dict(model=name,method=spec[2],**{m:row['mean_test_'+m] for m in metrics},
            sd=row.std_test_f1_macro,train=row.mean_train_f1_macro,fit_s=row.mean_fit_time,pred_s=row.mean_test_pred_s))
        cm=np.array([round(row[f'mean_test_cm{i}']*5) for i in range(25)]).reshape(5,5)
        assert cm.sum()==len(x)
        reports[name]=details(*unpack(cm))
    if summary:
        pd.DataFrame(summary).to_csv(R/'validation.csv',index=False)
        (R/'cv_reports.json').write_text(json.dumps(reports,indent=2))
        (R/'selection.json').write_text(json.dumps(specs,indent=2))
    print(pd.DataFrame(summary).to_string(),flush=True)
    targets=['Initial','Arbre','Foret'] if '--trees' in sys.argv else ['MLP'] if '--finish' in sys.argv else ['Initial','Arbre','Foret','MLP']
    for name in targets:
        row,spec=select(name)
        with parallel_config(backend='loky',inner_max_num_threads=1):
            curve=Parallel(n_jobs=3)(delayed(point)(name,spec,x,y,tr,va,f,k)
                for k,(tr,va) in enumerate(PredefinedSplit(x.fold).split()) for f in [.2,.5])
        for k in range(5):
            curve.append(dict(model=name,fold=k,fraction=1,n=int((x.fold!=k).sum()),
                train=row[f'split{k}_train_f1_macro'],valid=row[f'split{k}_test_f1_macro']))
        pd.DataFrame(curve).to_csv(R/f'curve_{name}.csv',index=False)
        print(name,flush=True)

