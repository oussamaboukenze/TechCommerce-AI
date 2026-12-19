from audit import *
m=Path('datasets/data_mining')
a=pd.read_parquet(m/'observations.parquet')
p=a.drop_duplicates('parent_asin')
assert a.groupby('parent_asin').price.nunique().max()<=1
stats=p.groupby('category',dropna=False).price.agg(['size','count','median','min','max']).sort_values('size',ascending=False)
stats.to_csv(R/'prix_produits.csv')
q=json.loads((R/'data_quality_summary.json').read_text(encoding='utf8'))
q['types']['price']='texte mixte, conversion numérique partielle'
q['verification']={'paires_identiques_jsonl':15,'avis_conserves':len(a),'prix_manquants_apres':int(a.price_missing.sum()),'prix_bruts_invalides':a.loc[a.price_missing,'price_raw'].value_counts().to_dict(),'sans_sous_categorie':int(p.category.isna().sum()),'prix_par_produit':p.price.describe().to_dict()}
j=json.dumps(q,ensure_ascii=False,indent=2)
(R/'data_quality_summary.json').write_text(j,encoding='utf8')
page=(R/'data_quality_report.html').read_text(encoding='utf8').split('<h2>Contrôles')[0]
page+='<h2>Contrôles après vérification</h2><p>Les 15 paires coïncident sur les 24 champs et dans le JSONL. On garde la première ligne de chaque paire. Les 11 prix non numériques restent accessibles dans price_raw. Les 238 avis sans texte restent dans le master.</p>'
for title,file in [('Notes','rating'),('Évolution par année UTC','year'),('Prix par produit, 15 premières catégories','prix_produits'),('Images utilisables par classe','cnn')]:
    t=pd.read_csv(R/(file+'.csv'))
    page+='<h2>'+title+'</h2>'+t.head(15 if file=='prix_produits' else 100).round(3).to_html(index=False,na_rep='Absent')
page+='<h2>Contrôles et distributions</h2><pre>'+html.escape(j)+'</pre>'
(R/'data_quality_report.html').write_text(page,encoding='utf8')
print(q['verification'])
