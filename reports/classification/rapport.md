# TechCommerce-AI · Classification des cinq notes Amazon

**Décision fondée sur les cinq folds** — Random Forest obtient 0.4574 de F1 macro moyen. Une fois le choix figé, son score sur les 39 997 avis du test est de 0.4545, contre 0.2223 pour l'arbre initial. L'écart absolu est de +0.2322.

## Audit de départ

Les fichiers historiques restent intacts. Aucun notebook antérieur ou document officiel du cours n'a été trouvé dans le projet. La conformité porte sur les consignes fournies dans la demande. Le précédent scripts/start.py entraînait un arbre de profondeur 8, avec au moins 50 exemples par feuille. Son F1 macro de 0,231 et son accuracy de 64,24 % provenaient d'une seule validation à 15 % sur le partage 70/15/15. Ces valeurs sont exclues de la comparaison directe.

Les cinq notes sont les classes réelles. Les 199 985 avis comportent 24 419 notes 1 (12,21 %), 10 287 notes 2 (5,14 %), 13 139 notes 3 (6,57 %), 25 324 notes 4 (12,66 %) et 126 816 notes 5 (63,41 %). Une seule note est plus de douze fois plus fréquente que la classe 2. La stratégie majoritaire obtient déjà environ 63 % de bonnes réponses, mais ne reconnaît aucun avis des quatre autres classes.

![Notes](figures/distribution.png)

## Protocole et risques de fuite

- La cible est la note d'un avis déjà rédigé. La tâche n'est pas une prédiction avant achat. Les prix courants du catalogue ne sont pas nécessairement contemporains de l'avis. Ce protocole ne mesure pas une extrapolation temporelle.
- Les anciennes matrices NPZ ont été écartées car leur transformation est déjà ajustée sur une partition différente. On repart des observations nettoyées. Les attributs de base sont mots, caractères, longueur du titre, prix, année, catégorie, achat vérifié et indicateur de prix manquant. L'imputation par médiane, la standardisation et l'encodage one-hot (seuil de rareté de 100) sont réajustés dans chaque apprentissage. Les comptes manquants de texte valent zéro. La catégorie absente a son propre libellé.
- Aucun identifiant, moyenne de notes, volume d'avis, vote utile ou agrégat calculé après publication ne sert à prédire. Les identifiants sont utilisés pour le découpage. Chaque composante reliée par client ou produit reste indivisible. Assertions sur chaque client et produit. Les 15 copies exactes avaient été retirées. Des formules génériques identiques ou proches peuvent subsister entre clients distincts.
- Les 29 998 anciens avis de test restent dans le test. Pour atteindre exactement 20 %, 9 999 anciens exemples d'apprentissage ont été ajoutés en respectant les groupes et quotas par note. Aucun ancien exemple de validation n'a été affecté au test. Les 159 988 autres observations forment cinq folds stratifiés à un avis près par note. Voir partition.parquet et strates.csv. La graine vaut 42.
- Les 9 999 exemples complémentaires avaient participé à l'ancien ajustement. Le test est indépendant de toute la nouvelle recherche, mais son historique ne permet pas de le qualifier d'entièrement inédit. Contrôle de sensibilité après sélection sur les 29 998 anciens avis réservés, F1 macro de 0.4530 pour Random Forest. Voir sensibilite.csv. Aucun réajustement après lecture du test.
- Les modèles enrichis ajoutent 12 groupes de mots anglais prédéfinis, comptés séparément dans le titre et le texte. Ils couvrent appréciation, déception, négation, panne, nuances et durée. Le score est le nombre de termes distincts du groupe présents. Le dictionnaire fixe de design.py ne contient ni chiffres ni mot « stars ». Il ne modélise ni la portée des négations ni l'ironie et sert peu pour les autres langues. L'anglais dominait l'audit précédent. Les résultats dépendent donc du choix de représentation autant que de l'algorithme.

## Expérience contrôlée sur l'équilibrage

Même arbre enrichi, profondeur 8 et feuille minimale de 50. L'arbre initial sans le vocabulaire obtient 0.2262. Le passage à la première ligne du tableau isole l'effet des mots. Les autres lignes isolent l'effet du rééquilibrage.

| Méthode | F1 macro CV | Accuracy CV | Fit moyen (s) |
|---|---|---|---|
| Aucun | 0.3175 | 0.6985 | 4.58 |
| Pondération | 0.3901 | 0.5477 | 4.80 |
| Suréchantillonnage | 0.3922 | 0.5507 | 16.35 |
| Sous-échantillonnage | 0.3894 | 0.5527 | 1.99 |

- **Sans correction** — conserve les fréquences naturelles. Simple et rapide, cette méthode favorise la majorité.
- **Pondération** — chaque classe reçoit un poids N/(5 × effectif) calculé sur l'apprentissage local. Les arbres utilisent class_weight, le MLP des poids par observation. Aucune ligne supplémentaire. Les faux positifs des classes rares peuvent augmenter.
- **Suréchantillonnage** — tirage uniforme avec remise dans chaque classe déficitaire jusqu'à l'effectif majoritaire. Il conserve les cas existants mais accroît le temps et le risque de mémorisation.
- **Sous-échantillonnage** — sélection sans remise jusqu'à la taille de la classe minoritaire. Il accélère les essais au prix de la perte d'exemples majoritaires.
- **SMOTE et SMOTENC** — non exécutés. SMOTE interpolerait des indicateurs binaires. Même en traitant les catégories séparément, SMOTENC interpolerait des comptes entiers liés entre eux et pourrait créer des combinaisons incohérentes de prix, de longueurs et de mots. Les deux tirages aléatoires préservent la cohérence des observations. Ils interviennent exclusivement après apprentissage du prétraitement sur le sous-ensemble d'entraînement.

![Rééquilibrage](figures/equilibrage.png)

## Recherche et validation croisée

GridSearchCV compare des listes limitées de configurations conjointes, 10 pour l'arbre enrichi, 5 pour la forêt et 4 pour le MLP. Les deux références sont évaluées sur les mêmes folds. Dans cv_*.csv, « test » est le nom scikit-learn de la validation interne. Les résultats complets incluent les candidats non retenus. Le maximum du F1 macro moyen détermine chaque configuration. Les scores de sélection peuvent donc être optimistes. Il ne s'agit pas d'une validation croisée imbriquée.

| Modèle | Équilibrage | Accuracy | F1 macro | Rappel macro | Précision macro | F1 pondéré | Fit (s) | Prédiction (s) | Écart type F1 | F1 entraînement |
|---|---|---|---|---|---|---|---|---|---|---|
| DummyClassifier | Aucun | 0.6341 | 0.1552 | 0.2000 | 0.1268 | 0.4922 | 0.6914 | 0.0613 | 0.0000 | 0.1552 |
| Arbre initial | Aucun | 0.6419 | 0.2262 | 0.2362 | 0.5302 | 0.5237 | 1.7974 | 0.0678 | 0.0040 | 0.2290 |
| Arbre optimisé | Pondération | 0.5647 | 0.4144 | 0.4541 | 0.4064 | 0.6048 | 4.6511 | 0.1555 | 0.0027 | 0.4589 |
| Random Forest | Suréchantillonnage | 0.6238 | 0.4574 | 0.4896 | 0.4413 | 0.6501 | 73.1577 | 0.6511 | 0.0011 | 0.5960 |
| MLP | Pondération | 0.6156 | 0.4406 | 0.4671 | 0.4307 | 0.6445 | 7.0599 | 0.1387 | 0.0075 | 0.4474 |

![Validation](figures/validation.png)

- **DummyClassifier** apprend la modalité dominante. Il vérifie le gain par rapport à une règle triviale.
- **Arbres** apprennent une suite de seuils interprétables. La recherche fait varier critère, profondeur, séparation, feuille, fraction de variables, pondération et élagage. Un arbre profond peut mémoriser les exceptions.
- **Random Forest** agrège des arbres construits sur des tirages aléatoires. Le nombre d'arbres, leur profondeur, les tailles minimales, les variables candidates et l'équilibrage varient. La variance peut diminuer au prix d'un calcul plus long.
- **MLP** combine les entrées standardisées par couches non linéaires avec Adam. Les essais couvrent une ou deux couches, ReLU ou tanh, pas, lot et pénalité L2. Dans chaque apprentissage, les groupes dont le code modulo dix vaut zéro sont réservés à l'arrêt interne. Un prétraitement provisoire est ajusté hors de cette réserve. Patience de 3 époques, progrès minimal de 0,0005 de F1 macro, plafond de 18. L'estimateur est ensuite recréé et entraîné sur tout le sous-ensemble disponible pour le nombre retenu d'époques. L'ajustement final retient 4 époques. Le réseau reste sensible à la graine et à la durée.

La forêt suréchantillonnée obtient 0,45741 contre 0,45726 pour la meilleure forêt pondérée. Un écart de 0,00015 ne permet pas de conclure à une supériorité générale. Les configurations diffèrent aussi en profondeur et en taille. La première demande en moyenne 73,16 secondes par ajustement contre 39,46. Le MLP pondéré passe de 0,3813 à 0,4406 à architecture constante. Les configurations non retenues restent dans les cinq tableaux cv_*.csv.

### Configurations retenues

- **DummyClassifier** — Aucun. 
- **Arbre initial** — Aucun. max_depth = 8, min_samples_leaf = 50
- **Arbre optimisé** — Pondération. criterion = gini, max_depth = 16, min_samples_split = 100, min_samples_leaf = 40, max_features = 0.7, ccp_alpha = 0
- **Random Forest** — Suréchantillonnage. n_estimators = 32, max_depth = 16, min_samples_split = 40, min_samples_leaf = 15, max_features = sqrt, n_jobs = 1
- **MLP** — Pondération. hidden_layer_sizes = [32], activation = relu, learning_rate_init = 0.004, batch_size = 512, alpha = 0.001

### Diagnostic d'apprentissage

- **Arbre initial** — F1 de validation à 20 %, 50 % et 100 % des groupes disponibles dans chaque fold, respectivement 0.223, 0.227, 0.226. Écart apprentissage moins validation à pleine taille de 0.003.
- **Arbre optimisé** — F1 de validation à 20 %, 50 % et 100 % des groupes disponibles dans chaque fold, respectivement 0.382, 0.403, 0.414. Écart apprentissage moins validation à pleine taille de 0.044.
- **Random Forest** — F1 de validation à 20 %, 50 % et 100 % des groupes disponibles dans chaque fold, respectivement 0.446, 0.453, 0.457. Écart apprentissage moins validation à pleine taille de 0.139.
- **MLP** — F1 de validation à 20 %, 50 % et 100 % des groupes disponibles dans chaque fold, respectivement 0.427, 0.437, 0.441. Écart apprentissage moins validation à pleine taille de 0.007.

Un faible score des deux côtés comme pour l'arbre initial suggère une représentation insuffisante. Un écart positif important signale un risque de surajustement. Les points à 20 % et 50 % utilisent des sous-ensembles de groupes, avec les mêmes validations et paramètres retenus. Les importances par baisse d'impureté favorisent parfois les variables continues et se répartissent entre attributs corrélés. Elles ne prouvent pas une causalité.

![Apprentissage](figures/apprentissage.png)
![Arbre](figures/importance_Arbre.png)
![Forêt](figures/importance_Foret.png)

## Test final après gel des configurations

| Modèle | Équilibrage | Accuracy | F1 macro | Rappel macro | Précision macro | F1 pondéré | Fit (s) | Prédiction (s) |
|---|---|---|---|---|---|---|---|---|
| DummyClassifier | Aucun | 0.6341 | 0.1552 | 0.2000 | 0.1268 | 0.4921 | 0.6739 | 0.0578 |
| Arbre initial | Aucun | 0.6416 | 0.2223 | 0.2343 | 0.5256 | 0.5215 | 2.3999 | 0.0632 |
| Arbre optimisé | Pondération | 0.5745 | 0.4177 | 0.4519 | 0.4088 | 0.6111 | 5.5925 | 0.1740 |
| Random Forest | Suréchantillonnage | 0.6188 | 0.4545 | 0.4873 | 0.4385 | 0.6461 | 86.6227 | 0.8441 |
| MLP | Pondération | 0.6140 | 0.4405 | 0.4678 | 0.4293 | 0.6428 | 9.8660 | 0.1696 |

L'accuracy équilibrée est égale au rappel macro en classification multiclasse à étiquette unique. Les deux colonnes figurent dans les CSV. Le F1 pondéré accorde plus d'influence aux classes fréquentes. Les temps incluent le prétraitement et, pour le MLP, la recherche de l'époque. Ils excluent la lecture et la sauvegarde. Les fits CV peuvent partager le processeur.

| Rappel par note | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| DummyClassifier | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| Arbre initial | 0.068 | 0.050 | 0.065 | 0.001 | 0.988 |
| Arbre optimisé | 0.593 | 0.297 | 0.363 | 0.345 | 0.661 |
| Random Forest | 0.690 | 0.282 | 0.374 | 0.386 | 0.704 |
| MLP | 0.651 | 0.232 | 0.369 | 0.376 | 0.711 |

L’arbre initial reconnaît 98,8 % des notes 5, mais à peine 0,1 % des notes 4. La forêt ramène ces rappels à 70,4 % et 38,6 %. Sur la note 2, le rappel monte de 5,0 % à 28,2 %. Ce progrès a pour coût 2,29 points de bonnes réponses globales en moins. La forêt montre le plus grand écart entre apprentissage et validation (0,139), ce qui suggère un surajustement partiel. Son F1 de test reste néanmoins proche de celui de validation. Les groupes de mots de négation dans le corps et le titre, ainsi que la longueur du titre, sont ses trois premières variables par importance.

Les matrices cumulées hors fold et celles du test figurent dans cv_reports.json et test_reports.json avec la précision, le rappel, le F1 et le support par classe. Les moyennes des cinq F1 peuvent différer légèrement du F1 calculé sur les matrices cumulées.

![Test](figures/test.png)
![Confusions](figures/matrices_test.png)
![Entraînement](figures/fit_s.png)
![Prédiction](figures/pred_s.png)

## Reproduction sous PowerShell

Depuis la racine, avec Python 3.15 et les versions de requirements.txt. Les fichiers existants du projet initial sont préservés. L'exécution suivante remplace les résultats de cette expérience. Pour une nouvelle étude, séparer la sélection et l'évaluation et conserver le test hors des décisions.

~~~powershell
$env:PYTHONPATH = "$PWD\.deps"
foreach ($s in 'design','search','selection','evaluate','figures','publication','notebooks') {
    python3.15 "data-mining/classification/$s.py"
    if ($LASTEXITCODE -ne 0) { throw "Échec de $s" }
}
~~~

Les modèles de models/classification contiennent le prétraitement. Importer learn depuis data-mining/classification avant chargement joblib. Utiliser les variables de features.parquet hors rating. La construction des indicateurs de texte est dans design.py. Les notebooks relisent les résultats et contrôlent les calculs sans réentraîner les modèles.
