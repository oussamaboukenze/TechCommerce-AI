"""Estimateur clonable. Exécuter depuis la racine, avec ce dossier dans sys.path."""
import numpy as np
import pandas as pd
from pathlib import Path
from time import perf_counter
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from sklearn.utils.class_weight import compute_sample_weight
R=Path('reports/classification')
M=Path('models/classification')
labels=np.arange(1,6)
def prep(X,rich):
    numeric=['words','chars','title_chars','price','year']
    if rich:
        numeric+=list(X.columns[X.columns.get_loc('price_missing')+1:])
    return ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric),
        ('cat',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=100,sparse_output=False),
         ['category','verified_purchase','price_missing'])],sparse_threshold=0)

def sample(y,method):
    rng=np.random.default_rng(42)
    ids=[np.flatnonzero(y==i) for i in labels]
    if method=='over':
        n=max(map(len,ids))
        return rng.permutation(np.concatenate([np.r_[i,rng.choice(i,n-len(i))] for i in ids]))
    if method=='under':
        n=min(map(len,ids))
        return rng.permutation(np.concatenate([rng.choice(i,n,replace=False) for i in ids]))
    return np.arange(len(y))

class Experiment(ClassifierMixin,BaseEstimator):
    def __init__(self,spec=None):
        self.spec=spec
    def fit(self,X,y):
        y=np.asarray(y)
        self.classes_=labels
        family,rich,method,params=self.spec
        self.epochs_=0
        if family=='mlp':
            # Validation interne indépendante par groupe. Réapprentissage sur tout le fold ensuite.
            mask=(X.group.to_numpy()%10)==0
            pipe=prep(X,rich)
            z=pipe.fit_transform(X[~mask]).astype('float32')
            val=pipe.transform(X[mask]).astype('float32')
            net=MLPClassifier(random_state=42,**params)
            weights=compute_sample_weight('balanced',y[~mask]) if method=='weight' else None
            best=-1
            self.history_=[]
            for epoch in range(1,19):
                net.partial_fit(z,y[~mask],classes=labels,sample_weight=weights)
                score=f1_score(y[mask],net.predict(val),average='macro')
                self.history_.append(score)
                if score>best+.0005:
                    best=score
                    self.epochs_=epoch
                if epoch-self.epochs_>=3:
                    break
        self.pipe_=prep(X,rich)
        z=self.pipe_.fit_transform(X).astype('float32')
        ids=sample(y,method)
        self.counts_=np.bincount(y[ids],minlength=6)[1:]
        weight='balanced' if method=='weight' else None
        if family=='mlp':
            self.model_=MLPClassifier(random_state=42,**params)
            w=compute_sample_weight('balanced',y) if weight else None
            for _ in range(self.epochs_):
                self.model_.partial_fit(z,y,classes=labels,sample_weight=w)
        else:
            if family=='dummy':
                self.model_=DummyClassifier(strategy='most_frequent')
            else:
                cls=DecisionTreeClassifier if family=='tree' else RandomForestClassifier
                self.model_=cls(random_state=42,class_weight=weight,**params)
            self.model_.fit(z[ids],y[ids])
        return self
    def predict(self,X):
        return self.model_.predict(self.pipe_.transform(X).astype('float32'))

def measures(y,p):
    r=classification_report(y,p,labels=labels,output_dict=True,zero_division=0)
    m=r['macro avg']
    return dict(accuracy=r['accuracy'],balanced_accuracy=m['recall'],precision_macro=m['precision'],
                recall_macro=m['recall'],f1_macro=m['f1-score'],f1_weighted=r['weighted avg']['f1-score'])
def scoring(est,X,y):
    start=perf_counter()
    pred=est.predict(X)
    duration=perf_counter()-start
    metrics=measures(y,pred)
    metrics.update(pred_s=duration,epochs=est.epochs_)
    for i,n in enumerate(est.counts_):
        metrics[f'n{i+1}']=int(n)
    for i,n in enumerate(confusion_matrix(y,pred,labels=labels).ravel()):
        metrics[f'cm{i}']=int(n)
    return metrics
