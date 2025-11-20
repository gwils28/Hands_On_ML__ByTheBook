# Chapitre 5 - Arbres de décision

Le chapitre 5 présente les arbres de décision, des modèles « boîte blanche » qui classent ou prédisent une valeur en posant une suite de questions binaires « caractéristique <= seuil ? ». On entraîne et dessine un premier arbre sur les iris, on suit son raisonnement et l'on calcule l'impureté de Gini de chaque nœud, puis on ouvre l'algorithme CART : coût d'une coupure tracé en fonction du seuil, balayage trié, croissance récursive et gloutonne, complexité, Gini ou entropie. On voit ensuite comment régulariser un arbre (pré-élagage par hyperparamètres, élagage du khi-deux, élagage coût-complexité) et comment le même algorithme fait de la régression. Le chapitre se termine sur les deux faiblesses des arbres, sensibilité à l'orientation des axes et variance élevée, qui motivent les forêts aléatoires du chapitre 6.

Un arbre CART complet est réimplémenté en NumPy (impuretés de Gini, entropie et MSE, balayage des seuils, meilleure coupure, construction récursive avec `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `min_impurity_decrease`, prédiction, probabilités, régression, élagage du khi-deux) dans [`homl/ch05_arbres.py`](../../homl/ch05_arbres.py), avec un dessin d'arbre et de coupures aux couleurs de la charte. Les notebooks vérifient qu'il produit exactement les mêmes arbres que Scikit-Learn ; les tests sont dans [`tests/test_ch05.py`](../../tests/test_ch05.py).

## Notebooks de cours

| Notebook | Sections du livre | Contenu |
|---|---|---|
| [`ch05_cours_1_entrainer_et_predire.ipynb`](ch05_cours_1_entrainer_et_predire.ipynb) | *Training and Visualizing a Decision Tree* ; *Making Predictions* ; *Model Interpretation: White Box Versus Black Box* ; *Estimating Class Probabilities* | premier arbre sur les pétales d'iris, export Graphviz et dessin de l'arbre ; vocabulaire (racine, nœud de coupure, feuille, profondeur) ; chemin de décision d'une fleur, attribut `tree_`, invariance à la mise à l'échelle ; impureté de Gini (deux classes, triangle des compositions à trois classes) ; frontières en rectangles pour `max_depth` 2 et 3 ; règles « si ... alors » extraites de l'arbre ; probabilités constantes par feuille, excès de confiance d'un arbre profond |
| [`ch05_cours_2_algorithme_cart.ipynb`](ch05_cours_2_algorithme_cart.ipynb) | *The CART Training Algorithm* ; *Computational Complexity* ; *Gini Impurity or Entropy?* | coût J en fonction du seuil à la racine des iris ; balayage trié O(m log m) contre recherche naïve O(m²) ; croissance récursive pas à pas sur les lunes, arbre identique à Scikit-Learn ; algorithme glouton mis en défaut sur un XOR (contre l'arbre optimal exhaustif), explosion du nombre d'arbres, P, NP, NP-complet ; profondeur, temps de prédiction et d'entraînement mesurés, effet de `max_features` ; Gini contre entropie (courbes, coupures plus équilibrées de l'entropie, accord des prédictions) |
| [`ch05_cours_3_regularisation_et_regression.ipynb`](ch05_cours_3_regularisation_et_regression.ipynb) | *Regularization Hyperparameters* ; *Regression* | modèle non paramétrique (feuilles qui croissent avec m) ; tableau des hyperparamètres de régularisation, frontières sur les lunes pour `max_depth` et `min_samples_leaf` ; courbes de validation de `max_depth`, `min_samples_leaf`, `max_leaf_nodes` ; élagage par test du khi-deux (fait main) et élagage coût-complexité (`ccp_alpha`) ; arbre de régression sur un jeu quadratique, MSE pondérée en fonction du seuil, paliers de profondeur 2 et 3 ; régularisation d'un arbre de régression |
| [`ch05_cours_4_limites_et_variance.ipynb`](ch05_cours_4_limites_et_variance.ipynb) | *Sensitivity to Axis Orientation* ; *Decision Trees Have a High Variance* | frontière oblique et escalier de coupures, exactitude selon l'angle de rotation ; standardisation + PCA sur les iris (frontières obliques dans l'espace d'origine), piège de la PCA 2D qui tourne toujours de 45° ; arbres différents selon `random_state` (égalités de coupures) ; arbres sur des tirages bootstrap, carte du désaccord entre 200 arbres, désaccord selon la profondeur ; vote majoritaire de nombreux arbres, vers les forêts aléatoires |

## Notebooks d'exercices

| Notebook | Exercices |
|---|---|
| [`ch05_exercices_01-04.ipynb`](ch05_exercices_01-04.ipynb) | 1 à 4 |
| [`ch05_exercices_05-08.ipynb`](ch05_exercices_05-08.ipynb) | 5 à 8 |

- **Ex. 1** - Profondeur d'un arbre libre sur un million d'instances : log2(m) environ 20, vérifié jusqu'à 10^6 lunes (profondeur moyenne et maximale, distribution des profondeurs de feuilles).
- **Ex. 2** - L'impureté d'un enfant peut dépasser celle du parent ; seule la moyenne pondérée baisse à coup sûr (contre-exemple à cinq points, tous les nœuds de sept arbres).
- **Ex. 3** - Diminuer `max_depth` contre le surapprentissage : courbe entraînement/test en réduisant la profondeur, frontières avant/après.
- **Ex. 4** - La mise à l'échelle ne change rien à un arbre (ni aucune transformation croissante) ; contre le sous-apprentissage, relâcher la régularisation.
- **Ex. 5** - Dix fois plus d'instances : environ 11,7 fois plus long (O(n m log m)), vérifié par chronométrage.
- **Ex. 6** - Deux fois plus de caractéristiques : environ deux fois plus long, et effet de `max_features`.
- **Ex. 7** - Arbre réglé sur 10 000 lunes bruitées par `GridSearchCV` (`max_leaf_nodes`, `max_depth`, `min_samples_split`) : environ 87 % sur le test ; carte des scores de validation croisée.
- **Ex. 8** - Forêt faite main : 1 000 arbres sur 100 instances (`ShuffleSplit`), vote majoritaire (`scipy.stats.mode`), gain sur l'arbre réglé, confiance du vote et frontières.

## Compléments

| Notebook | Contenu |
|---|---|
| [`ch05_complements_2025.ipynb`](ch05_complements_2025.ipynb) | outils récents cités par le livre : `load_iris(as_frame=True)` et `feature_names_in_` ; gestion native des valeurs manquantes par les arbres (`missing_go_to_left`, routage des `NaN`, absence informative comparée à l'imputation, régression) |

## Notions

Arbre de décision, racine, nœud de coupure, feuille, profondeur, Graphviz, chemin de décision, impureté de Gini, entropie de Shannon, arbre binaire, ID3, frontières parallèles aux axes, modèle boîte blanche / boîte noire, apprentissage interprétable, probabilités de classe par feuille, algorithme CART, fonction de coût d'une coupure, seuils candidats, balayage trié, construction récursive, conditions d'arrêt, algorithme glouton, NP-complétude, notation O, complexité de prédiction et d'entraînement, modèle paramétrique / non paramétrique, régularisation (`max_depth`, `max_leaf_nodes`, `max_features`, `min_samples_split`, `min_samples_leaf`, `min_weight_fraction_leaf`, `min_impurity_decrease`, `ccp_alpha`), courbe de validation, élagage, test du khi-deux, p-valeur, élagage coût-complexité, arbre de régression, MSE pondérée, sensibilité à la rotation, PCA, variance élevée, `random_state`, bootstrap, vote majoritaire, forêt aléatoire, valeurs manquantes natives.
