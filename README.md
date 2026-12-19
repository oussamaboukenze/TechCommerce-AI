# TechCommerce-AI | Données préparées

Les fichiers sont déjà produits. Partir de cette racine dans PowerShell. Sur cette machine, Python 3.15.3 est accessible par python3.15 et les compléments locaux sont dans .deps. Aucun framework neuronal n'est nécessaire pour charger les tableaux.

## Démarrer

```powershell
$env:PYTHONPATH = "$PWD\.deps"
python3.15 scripts/validate.py
python3.15 scripts/start.py tree
python3.15 scripts/start.py baskets
python3.15 scripts/start.py text
python3.15 scripts/start.py seq
python3.15 scripts/start.py cnn
```

La première commande Python contrôle les sorties et régénère le partage CNN. Le mode tree entraîne deux arbres et mesure leur performance sur validation. Les autres modes montrent comment charger les entrées et les cibles ou calculer le support. Aucun modèle neuronal n'est entraîné. Pour un nouvel environnement Windows, installer les versions de requirements.txt dans un environnement virtuel Python 3.15 et remplacer python3.15 par son exécutable.

## Origine et parcours

[Amazon Reviews 2023, McAuley Lab](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), rubrique Electronics. Les scripts historiques lisent les fichiers JSONL en flux, ligne par ligne. Les statistiques locales couvrent 43 886 944 avis et 1 610 012 produits. Deux notes nulles ont été exclues du calcul des quotas. Chaque note valide dispose d'un réservoir de taille proportionnelle, avec arrondi par les plus grands restes. Après remplissage, le iᵉ avis de la strate a une probabilité quota/i de remplacer une entrée. La graine 42 fixe les tirages et le mélange final. Les tableaux comparaison_stratifiee_* contrôlent notes et années.

Les 200 000 avis concernent 97 522 produits parents. Le parcours du catalogue a trouvé les 97 522 fiches. Le LEFT JOIN many-to-one sur parent_asin conserve chaque avis, avec une seule fiche correspondante. Le CSV de 976 234 671 octets est la source immuable. Le titre du CSV appartient à l'avis. Le titre produit est récupéré dans electronics_metadata_matched.jsonl. REES46 provient exclusivement de datasets/rees46/archive.zip, membre kz.csv.

## Fichiers à charger

Tous les chemins suivants sont relatifs à datasets/. Les tableaux NPZ se lisent avec numpy.load, sauf baskets.npz qui se lit avec scipy.sparse.load_npz. Les Parquet se lisent avec pandas.read_parquet.

| Usage | Fichiers | Entraînement / validation / test |
|---|---|---|
| Exploration | cleaned/master.parquet, cleaned/products.parquet | 199 985 avis et 97 522 fiches |
| Arbre, forêt, MLP | data_mining/{train,validation,test}.npz | 139 989 / 29 998 / 29 998 |
| RNN, LSTM, GRU | deep_learning/{train,validation,test}.npz et vocab.json | 139 813 / 27 716 / 27 665 |
| Génération | deep_learning/seq_{train,validation,test}.npz et seq_vocab.json | 27 876 / 5 977 / 5 931 |
| CNN | splits/cnn.parquet, images/*.npy | 14 000 / 3 000 / 3 000 |
| Apriori, FP-Growth | data_mining/baskets.npz, orders.parquet, items.parquet | 998 377 / 213 938 / 213 938 et 9 013 hors chronologie |

- row_id désigne la position dans le CSV à partir de 1, hors en-tête. Les 15 copies identiques ont été retirées. Les prix non numériques sont conservés dans price_raw et signalés par price_missing. Les textes sont normalisés en NFC, débarrassés des balises usuelles et des espaces superflus. Les structures imbriquées du master restent sérialisées.
- Les NPZ de classification contiennent X, y et row_id. La note vaut y + 1. Les 31 variables tabulaires utilisent une médiane, une standardisation et un encodage indicateur ajustés sur train. Voir data_mining/transform.joblib et reports/features.json. Pour le texte, X contient 176 indices, 0 pour le remplissage et 1 pour les mots inconnus. Masquer le remplissage.
- Pour Seq2Seq, utiliser product_title en entrée et description_text décalé d'un jeton entre entrée et cible du décodeur. BOS vaut 2 et EOS vaut 3. product identifie la fiche. Les paires lisibles sont dans splits/seq2seq.parquet.
- Pour le CNN, batch indique le fichier N.npy et offset la position à partir de zéro. Lire par lot avec mmap_mode='r'. Les pixels RGB sont en float32 entre 0 et 1, format NHWC. y est l'indice de category. Le journal de téléchargement et mapping.parquet sont dans images/.
- La ligne i de la matrice booléenne correspond à orders.iloc[i], la colonne j à items.iloc[j]. Utiliser split pour filtrer les commandes. Garder la représentation creuse. order_products.parquet contient les couples uniques.
- Les partitions sont dans splits/. Les avis sont stratifiés par note avec clients et produits disjoints. Le texte élimine les recouvrements entre partitions. Les paires suivent le produit. Le CNN est indépendant et stratifié par catégorie. Les commandes sont chronologiques.
- data_mining/observations.parquet et les agrégats category, rating, year, user_id et parent_asin servent aux analyses descriptives. Ne pas ajouter ces agrégats aux entrées des modèles. deep_learning/reviews.parquet et pairs.parquet précèdent le découpage.

## Reproduire depuis les sources locales

Cette séquence régénère les sorties dérivées. Le téléchargement reprend le journal existant et ne contacte plus Amazon lorsque le quota est atteint. Sur une nouvelle machine, prévoir environ 5 Go de sorties et une connexion pour les images. Lancer sans l'option Python -O afin de conserver les assertions.

```powershell
$env:PYTHONPATH = "$PWD\.deps"
foreach ($etape in 'audit','clean','prepare','images','orders','splits','seq','validate','report') {
    python3.15 "scripts/$etape.py"
    if ($LASTEXITCODE -ne 0) { throw "Échec de $etape" }
}
```

Dans l'ordre, ces scripts réalisent l'audit par blocs de 5 000 avis, le nettoyage, les tables analytiques et paires, les images, les commandes, le partage et l'encodage, les séquences de génération, les contrôles puis le rapport enrichi. Les contrôles ciblent cette version précise des données. Les fichiers Parquet et les lots d'images permettent de reprendre par étape.

## Historique conservé

[Inventaire avant préparation](reports/inventaire.csv). Les scripts à la racine sont archivés. Leur syntaxe est `python3.15 nom_du_script.py`. Ne pas les relancer dans ce dossier, ils peuvent télécharger les sources et remplacer les originaux. Les anciens scripts de streaming Hugging Face utilisent aussi datasets 5.2.0.

| Scripts historiques | Fonction |
|---|---|
| download_amazon.py, analyse_reviews.py, download_meta.py | Premiers échantillons de 100 000 avis et 1 000 produits et inspection |
| analyse_globale.py, analyse_meta.py | Statistiques complètes et comparaison initiale |
| echantillonnage_reviews.py | Réservoirs par note et contrôles |
| extract_metadata.py, check_metadata.py | Extraction et vérification des fiches |
| merge_datasets.py | Jointure contrôlée |

Consulter [la méthodologie](reports/methodologie_preparation_donnees.md), [l'audit HTML](reports/data_quality_report.html), [les mesures JSON](reports/data_quality_summary.json), [les commandes REES46](reports/rees46.json) et [les contrôles finaux](reports/validation.json).
