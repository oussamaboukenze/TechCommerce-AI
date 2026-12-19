"""Génère deux notebooks autonomes de lecture, avec vérification des cellules Python."""
from pathlib import Path
import json,io,contextlib
init="""from pathlib import Path
import pandas as pd
import json
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'reports/classification/validation.csv').exists())
r = root / 'reports/classification'
def tableau(name):
    return pd.read_csv(r / (name+'.csv'))
"""
audit=[
'# 1 · Audit et protocole EMSI\nLire les données de développement et contrôler le cloisonnement avant de consulter les scores. Les fichiers sont déjà produits par design.py et search.py.',
init+"""a = pd.read_parquet(r / 'partition.parquet')
print(pd.crosstab(a.old, a.fold))
print(tableau('distribution').round(3).to_string(index=False))""",
'## Contrôle des groupes\nLe fold −1 est le test. Les folds 0 à 4 jouent chacun une fois le rôle de validation. Les mêmes indices sont utilisés pour chaque modèle.',
"""ids = pd.read_parquet(root/'datasets/data_mining/observations.parquet', columns=['row_id','user_id','parent_asin'])
z = a.merge(ids, on='row_id', validate='one_to_one')
assert len(z) == 199985
for key in ['group','user_id','parent_asin']:
    assert z.groupby(key).fold.nunique().max() == 1
print(tableau('strates').to_string(index=False))""",
'## Comparaison à capacité constante\nLes quatre premières lignes utilisent les mêmes 24 indicateurs de langue. Le tableau montre les effectifs moyens après rééchantillonnage du seul sous-ensemble d’apprentissage. Les poids agissent sur le coût des erreurs sans modifier ces effectifs.',
"""g = tableau('cv_Arbre').iloc[:4]
cols = ['method'] + [f'mean_test_n{i}' for i in range(1,6)] + ['mean_test_f1_macro','mean_fit_time']
print(g[cols].round(4).to_string(index=False))""",
'## Sélection sur la validation croisée\nDans les CSV bruts de GridSearchCV, mean_test désigne la validation du fold. Le jeu externe de 20 % intervient dans le deuxième notebook uniquement.',
"""for name in ['Dummy','Initial','Arbre','Foret','MLP']:
    df = tableau('cv_'+name)
    print(name)
    print(df[['method','mean_train_f1_macro','mean_test_f1_macro','std_test_f1_macro']].round(4).to_string(index=False))
print((r/'selection.json').read_text())"""]
results=[
'# 2 · Évaluation finale\nLes configurations sont figées dans selection.json. Le test sert à estimer les performances de ces cinq modèles. Pour une nouvelle optimisation, revenir aux cinq folds de développement.',
init+"""for key in ['validation','test']:
    print(key)
    print(tableau(key).round(4).to_string(index=False))""",
'## Diagnostic par note\nLes lignes de la matrice représentent les notes observées. Les colonnes représentent les prédictions. Examiner particulièrement les confusions entre 2 et 3, puis entre 4 et 5.',
"""reports = json.loads((r/'test_reports.json').read_text())
for name, info in reports.items():
    print(name)
    print(pd.DataFrame(info['matrix'],index=range(1,6),columns=range(1,6)))
    print(pd.DataFrame({k: v for k,v in info['report'].items() if k.isdigit()}).T.round(3))""",
'## Contrôle indépendant du F1 macro\nOn reconstruit le score à partir des effectifs de la matrice et on le rapproche du résultat publié.',
"""import numpy as np
for row in tableau('test').itertuples():
    cm = np.array(reports[row.model]['matrix'])
    f1 = 2*np.diag(cm)/(cm.sum(0)+cm.sum(1))
    assert np.isclose(f1.mean(), row.f1_macro)
    print(row.model, round(f1.mean(),4))""",
'## Courbes et temps\nUn écart croissant entre apprentissage et validation suggère un surajustement. Les temps incluent le prétraitement.',
"""for model in ['Initial','Arbre','Foret','MLP']:
    print(model)
    print(tableau('curve_'+model).groupby('fraction')[['train','valid']].mean().round(4))"""]
def build(name,parts):
    cells=[]
    env={}
    for i,source in enumerate(parts):
        c=dict(id=f'cell-{i}',metadata={},source=source)
        if i%2:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                exec(source,env)
            c.update(cell_type='code',execution_count=(i+1)//2,outputs=[dict(output_type='stream',name='stdout',text=out.getvalue())])
        else:
            c.update(cell_type='markdown')
        cells.append(c)
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),cells=cells)
    Path('notebooks',name+'.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf8')
build('01_audit_classification',audit)
build('02_evaluation_classification',results)
