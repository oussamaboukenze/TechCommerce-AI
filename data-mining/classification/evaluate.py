from selection import *
import joblib
# La sélection doit être figée avant tout accès au test.
locked=json.loads((R/'selection.json').read_text())
x,y=data()
rows=[]
reports={}
predictions={}
for name,config in locked.items():
    _,spec=select(name)
    assert json.loads(json.dumps(spec))==config
    start=perf_counter()
    est=Experiment(spec).fit(x,y)
    fit=perf_counter()-start
    joblib.dump(est,M/f'{name}.joblib',compress=3)
    if hasattr(est.model_,'feature_importances_'):
        pd.Series(est.model_.feature_importances_,index=est.pipe_.get_feature_names_out()).sort_values(
            ascending=False).to_csv(R/f'importance_{name}.csv',header=['importance'],index_label='feature')
    if name=='MLP':
        (R/'epochs.json').write_text(json.dumps(dict(selected=est.epochs_,history=est.history_)))
    rows.append(dict(model=name,method=spec[2],fit_s=fit))
    print(name,fit,flush=True)
test=pd.read_parquet(R/'features.parquet',filters=[('fold','==',-1)])
assert len(test)==39997 and set(test.group).isdisjoint(x.group)
truth=test.pop('rating').to_numpy()
for row in rows:
    name=row['model']
    est=joblib.load(M/f'{name}.joblib')
    start=perf_counter()
    pred=est.predict(test)
    row['pred_s']=perf_counter()-start
    row.update(measures(truth,pred))
    reports[name]=details(truth,pred)
    predictions[name]=pred
pd.DataFrame(dict(row_id=test.row_id,rating=truth,**predictions)).to_parquet(R/'predictions.parquet')
(R/'test_reports.json').write_text(json.dumps(reports,indent=2))
pd.DataFrame(rows).to_csv(R/'test.csv',index=False)
print(pd.DataFrame(rows).to_string())
