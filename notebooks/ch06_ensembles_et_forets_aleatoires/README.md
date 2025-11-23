# Chapitre 6 - Apprentissage d'ensemble et forêts aléatoires

Le chapitre 6 montre comment combiner plusieurs prédicteurs pour obtenir un modèle meilleur que chacun d'eux. Il part de la sagesse des foules et de la loi des grands nombres (et de leur condition décisive : l'indépendance des erreurs), passe aux classifieurs à vote dur et doux, puis au bagging et au pasting (avec l'évaluation hors sac, les random patches et random subspaces), aux forêts aléatoires et aux extra-trees, et à l'importance des variables. Viennent ensuite le boosting, AdaBoost déroulé pas à pas puis le gradient boosting sur les résidus (taux d'apprentissage, arrêt précoce, version stochastique, version par histogrammes), et enfin l'empilement (stacking). Les notebooks réimplémentent le vote, le bagging avec OOB, l'importance MDI, AdaBoost (SAMME) et le gradient boosting, et vérifient chaque fois l'accord avec Scikit-Learn.

Les fonctions réutilisables (probabilité exacte du vote majoritaire, votants corrélés, vote dur et doux, tirages bootstrap, `SimpleBagging` avec évaluation hors sac et random patches, importance MDI à la main, corrélation entre arbres, `AdaBoostSAMME` avec l'historique des poids des instances, `GradientBoostingScratch` pour les pertes quadratique et absolue, discrétisation aux quantiles façon HGB, jeu de mélange d'un empilement, chargement du Titanic) sont dans [`homl/ch06_ensembles.py`](../../homl/ch06_ensembles.py), testées par [`tests/test_ch06.py`](../../tests/test_ch06.py).

## Notebooks de cours

| Notebook | Sections du livre | Contenu |
|---|---|---|
| [`ch06_cours_1_vote.ipynb`](ch06_cours_1_vote.ipynb) | introduction ; *Voting Classifiers* | sagesse des foules simulée (bruit individuel contre erreur commune) ; loi des grands nombres : pièces à 51 %, probabilité binomiale exacte que la majorité ait raison ; votants corrélés et plafond de l'exactitude du vote ; `VotingClassifier` sur les lunes, vote dur à la main, frontières, recouvrement des erreurs ; vote doux, instances où les deux votes divergent, calibration, comparaison en validation croisée |
| [`ch06_cours_2_bagging.ipynb`](ch06_cours_2_bagging.ipynb) | *Bagging and Pasting* ; *Bagging and Pasting in Scikit-Learn* ; *Out-of-Bag Evaluation* ; *Random Patches and Random Subspaces* | tirages avec et sans remise ; décomposition biais-variance d'un arbre et d'un bagging (et d'une régression linéaire), formule de la variance d'une moyenne corrélée vérifiée ; `BaggingClassifier` et `SimpleBagging`, frontières, nombre d'arbres ; bagging contre pasting (corrélation entre arbres) ; fraction hors sac 1 - 1/e, OOB contre validation croisée et test ; random patches et subspaces sur `digits` |
| [`ch06_cours_3_forets.ipynb`](ch06_cours_3_forets.ipynb) | *Random Forests* ; *Extra-Trees* ; *Feature Importance* | forêt = bagging + tirage de caractéristiques par nœud (équivalence avec `BaggingClassifier`) ; variable de la racine, corrélation entre arbres et exactitude selon `max_features` ; extra-trees : seuils aléatoires, frontières, vitesse, profondeur ; importance MDI (iris, calcul à la main, dispersion par arbre), carte d'importance des pixels de MNIST, sélection de pixels ; biais de la MDI face au bruit continu et aux copies de variables, importance par permutation (Titanic) |
| [`ch06_cours_4_adaboost.ipynb`](ch06_cours_4_adaboost.ipynb) | *Boosting* ; *AdaBoost* | bagging en parallèle contre boosting en série ; six souches successives avec le poids de chaque instance, frontière de l'ensemble au fil des itérations ; équations (erreur pondérée, poids du prédicteur, mise à jour), exemple chiffré, évolution des poids, égalité avec `AdaBoostClassifier` ; taux d'apprentissage (SVM RBF comme prédicteur de base), nombre de prédicteurs et surapprentissage ; SAMME multiclasse sur `digits` |
| [`ch06_cours_5_gradient_boosting.ipynb`](ch06_cours_5_gradient_boosting.ipynb) | *Gradient Boosting* ; *Histogram-Based Gradient Boosting* | trois arbres sur les résidus, à la main puis avec `GradientBoostingRegressor` ; résidus = opposé du gradient, perte absolue robuste aux valeurs aberrantes ; *shrinkage* et courbes de validation selon le taux d'apprentissage ; arrêt précoce (`n_iter_no_change`) refait à la main ; boosting stochastique (`subsample`) ; discrétisation aux quantiles, HGB contre GBRT sur California housing (erreur, vitesse selon la taille), effet de `max_bins` |
| [`ch06_cours_6_stacking.ipynb`](ch06_cours_6_stacking.ipynb) | *Stacking* ; conclusion du chapitre | mélangeur ; jeu de mélange par `cross_val_predict` et piège des prédictions sur l'entraînement ; `StackingClassifier` contre vote doux ; empilement à trois couches (`StackingRegressor` imbriqués) sur California housing ; tableau « quelle méthode quand » et comparaison de toutes les méthodes du chapitre sur `digits` |

## Notebooks d'exercices

| Notebook | Exercices |
|---|---|
| [`ch06_exercices_01-07.ipynb`](ch06_exercices_01-07.ipynb) | 1 à 7 |
| [`ch06_exercices_08-09.ipynb`](ch06_exercices_08-09.ipynb) | 8 et 9 |

- **Ex. 1** - Combiner cinq modèles à 95 % : oui s'ils sont divers ; vote de cinq modèles différents contre vote de cinq forêts quasi identiques (corrélation des erreurs).
- **Ex. 2** - Vote dur ou doux : 30 tirages des lunes, et cas d'un membre aux probabilités mal calibrées.
- **Ex. 3** - Parallélisme : chronogrammes bagging / boosting / stacking, accélération mesurée d'une forêt selon `n_jobs`.
- **Ex. 4** - Évaluation hors sac : précision de l'estimation et modèle entraîné sur toutes les données, contre un jeu de validation de 20 %.
- **Ex. 5** - Extra-trees : temps d'entraînement et de prédiction, exactitude selon le bruit.
- **Ex. 6** - AdaBoost qui sous-apprend : grilles profondeur x nombre de prédicteurs, taux d'apprentissage.
- **Ex. 7** - Gradient boosting qui surapprend : diminuer le taux d'apprentissage, arrêt précoce.
- **Ex. 8** - Classifieur à vote sur MNIST (20 000 / 10 000 / 10 000 images au lieu de 50 000 / 10 000 / 10 000) : forêt, extra-trees, SVM RBF après ACP, SVM linéaire, MLP, KNN ; corrélation des erreurs, retrait des membres faibles ; vote doux final à 97,6 % sur le test, au-dessus du meilleur membre (97,3 %).
- **Ex. 9** - Empilement à la main (mélangeur forêt entraîné sur les prédictions du jeu de validation, classes puis probabilités) puis `StackingClassifier` (98,2 % sur le test, avec des membres entraînés sur plus de données).

## Compléments

| Notebook | Contenu |
|---|---|
| [`ch06_complements_2025.ipynb`](ch06_complements_2025.ipynb) | nouveautés de Scikit-Learn postérieures aux autres notebooks : catégories natives des HGB (tri des modalités par gradient moyen, pipeline du livre avec `OrdinalEncoder` et `categorical_features`, comparaison au one-hot, `"from_dtype"`) ; valeurs manquantes gérées nativement par les arbres, forêts aléatoires, extra-trees et HGB ; `early_stopping="auto"`, courbes `train_score_` / `validation_score_`, `max_features` des HGB ; disparition de SAMME.R (et de l'argument `algorithm`) ; écosystème XGBoost, LightGBM, CatBoost, Yggdrasil Decision Forests |

## Notions

sagesse des foules, ensemble, méthode d'ensemble, apprenant faible et fort, loi des grands nombres, loi binomiale, corrélation des erreurs, vote dur, vote doux, calibration, `VotingClassifier`, bootstrap, bagging, pasting, agrégation (mode, moyenne), biais et variance d'un ensemble, `BaggingClassifier`, `n_jobs`, évaluation hors sac (OOB, `oob_score_`, `oob_decision_function_`), random patches, random subspaces, forêt aléatoire, `max_features`, extra-trees, importance des variables (MDI), importance par permutation, sélection de variables, boosting, AdaBoost, poids des instances, souche de décision, SAMME, taux d'apprentissage, gradient boosting, résidus et pseudo-résidus, GBRT, perte absolue, *shrinkage*, arrêt précoce, gradient boosting stochastique, gradient boosting par histogrammes (HGB), `max_bins`, valeurs manquantes, XGBoost, LightGBM, CatBoost, stacking, mélangeur (*blender*), jeu de mélange, `cross_val_predict`, `StackingClassifier`, `StackingRegressor`, empilement multicouche.
