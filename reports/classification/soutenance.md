# Soutenance · Comment expliquer mon expérience

**Pourquoi 64 % était insuffisant ?** En disant toujours cinq étoiles, on a déjà environ 63 % de bonnes réponses. On manque alors tous les avis des classes 1 à 4. Le F1 macro donne le même poids à chaque note et combine précision et rappel.

**Qu'ai-je changé ?** J'ai conservé les avis nettoyés, ajouté des groupes de mots et comparé trois corrections du déséquilibre à un entraînement ordinaire. À arbre constant, les mots font passer le F1 macro de 0,226 à 0,318 en validation. Le suréchantillonnage atteint 0,392 et la pondération 0,390. Leur faible écart ne suffit pas à prouver une supériorité générale.

**Comment ai-je évité les fuites ?** Je sépare clients et produits. Sur 80 % des données, chaque fold de validation reste à l'écart du prétraitement et du rééquilibrage. Je choisis les paramètres sur cinq folds et je réserve 20 % au bilan. Sur ces 20 %, 9 999 avis avaient servi à entraîner l'ancien arbre. Je présente aussi un contrôle sur les 29 998 avis historiquement réservés.

**Quel résultat annoncer ?** J'ai choisi Random Forest sur validation avec 0.457 de F1 macro. Sur le test, son F1 macro vaut 0.454, contre 0.222 pour l'arbre de départ. Son taux global de bonnes réponses est de 61.9%. Il retrouve 28.2% des avis deux étoiles et 37.4% des avis trois étoiles.

**Limite principale** Je classe un avis déjà écrit. Le vocabulaire anglais et les nuances entre notes voisines limitent la généralisation. Une bonne performance sur cinq étoiles ne garantit pas une bonne détection des avis mitigés.
