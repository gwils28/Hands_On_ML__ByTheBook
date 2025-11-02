# Chapitre 2 - Un projet de machine learning de bout en bout

Le chapitre 2 déroule un projet complet de régression sur le jeu *California housing* (recensement
californien de 1990) : prédire le prix médian des logements d'un district. On y suit toutes les
étapes d'un vrai projet, du cadrage du besoin à la surveillance du modèle en production, en passant
par l'exploration, la préparation des données dans des pipelines Scikit-Learn, la validation croisée
et le réglage des hyperparamètres.

Les fonctions et classes réutilisables (chargement des données, métriques et normes, découpages
aléatoire / par hachage / stratifié, `StandardScalerClone`, `ClusterSimilarity`, prétraitement complet
`make_preprocessing`, intervalle de confiance bootstrap, carte des districts, schéma de validation
croisée) sont dans [`homl/ch02_projet.py`](../../homl/ch02_projet.py), testées par
[`tests/test_ch02.py`](../../tests/test_ch02.py).

## Notebooks de cours

| Notebook | Sections du livre | Contenu |
|---|---|---|
| [`ch02_cours_1_cadrage_et_metriques.ipynb`](ch02_cours_1_cadrage_et_metriques.ipynb) | *Working with Real Data*, *Look at the Big Picture* | Les 8 étapes d'un projet ; cadrage (système aval, solution actuelle, type de tâche) ; pipelines de données et pannes silencieuses ; notations ($m$, $\mathbf{x}^{(i)}$, $\mathbf{X}$, $h$) ; RMSE à la main ; MAE et normes $\ell_k$ (boules unité, sensibilité aux valeurs aberrantes, moyenne contre médiane) ; vérification des hypothèses (régression ou classification). |
| [`ch02_cours_2_donnees_et_jeu_de_test.ipynb`](ch02_cours_2_donnees_et_jeu_de_test.ipynb) | *Get the Data* | Téléchargement automatisé ; `info()`, `value_counts()`, `describe()` ; histogrammes, plafonds et asymétries ; biais d'espionnage des données ; découpage aléatoire et sa dérive ($1-0{,}8^n$) ; découpage stable par hachage CRC32 ; échantillonnage stratifié (sondage binomial, catégories de revenu) ; biais démontré sur 500 découpages. |
| [`ch02_cours_3_exploration.ipynb`](ch02_cours_3_exploration.ipynb) | *Explore and Visualize the Data to Gain Insights* | Cartes des districts (transparence, prix, population, proximité de l'océan) ; corrélation de Pearson à la main et matrice de corrélation ; ce que $r$ ne voit pas (non-linéarités, pente) ; matrice de nuages de points ; artefacts de la cible ; combinaisons d'attributs et colinéarité. |
| [`ch02_cours_4_nettoyage_et_categories.ipynb`](ch02_cours_4_nettoyage_et_categories.ipynb) | *Clean the Data*, *Scikit-Learn Design*, *Handling Text and Categorical Attributes* | Trois options face aux valeurs manquantes ; `SimpleImputer` ; estimateurs, transformateurs, prédicteurs ; `fit` sur l'entraînement seulement ; `OrdinalEncoder` et ses limites ; one-hot et matrices creuses ; `get_dummies` contre `OneHotEncoder`, catégories inconnues, noms d'attributs. |
| [`ch02_cours_5_echelles_et_transformations.ipynb`](ch02_cours_5_echelles_et_transformations.ipynb) | *Feature Scaling and Transformation* | Pourquoi mettre à l'échelle (k-ppv) ; min-max et standardisation face à une valeur aberrante ; racine et logarithme, loi de puissance ; discrétisation (percentiles, tranches one-hot) ; similarité RBF gaussienne et rôle de $\gamma$ ; transformation de la cible, `TransformedTargetRegressor`. |
| [`ch02_cours_6_transformateurs_et_pipelines.ipynb`](ch02_cours_6_transformateurs_et_pipelines.ipynb) | *Custom Transformers*, *Transformation Pipelines* | `FunctionTransformer` (log, RBF, similarité à San Francisco, rapports) ; classe de transformateur (`StandardScalerClone`) ; `ClusterSimilarity` (k-moyennes + RBF) ; `Pipeline` (schéma `fit` / `predict`) ; `ColumnTransformer` ; prétraitement complet à 24 colonnes. |
| [`ch02_cours_7_entrainement_et_validation.ipynb`](ch02_cours_7_entrainement_et_validation.ipynb) | *Select and Train a Model* | Régression linéaire (RMSE, $R^2$) ; arbre de décision et erreur nulle trompeuse ; validation croisée à k plis (schéma, boucle à la main, `cross_val_score`) ; comparaison linéaire / arbre / forêt ; courbe de validation (sous- et surapprentissage). |
| [`ch02_cours_8_reglage_des_hyperparametres.ipynb`](ch02_cours_8_reglage_des_hyperparametres.ipynb) | *Fine-Tune Your Model* (jusqu'à *Analyzing the Best Models*) | `GridSearchCV` et noms en `__` ; carte des scores de la grille ; recherche aléatoire (pourquoi elle explore mieux) ; ensembles (forêt + k-ppv) ; importance des attributs ; analyse des erreurs (plafond, carte) ; équité par sous-groupes. |
| [`ch02_cours_9_evaluation_et_production.ipynb`](ch02_cours_9_evaluation_et_production.ipynb) | *Evaluate Your System on the Test Set*, *Launch, Monitor, and Maintain Your System*, *Try It Out!* | Évaluation unique sur le test ; intervalle de confiance (bootstrap à la main, loi de Student) ; présentation (erreur relative contre experts) ; `joblib` et code importable ; service de prédiction REST simulé ; dérive des données et surveillance des entrées (simulation) ; boucle de maintenance. |

## Notebooks d'exercices

| Notebook | Exercices |
|---|---|
| [`ch02_exercices_01-04.ipynb`](ch02_exercices_01-04.ipynb) | 1 à 4 |
| [`ch02_exercices_05-07.ipynb`](ch02_exercices_05-07.ipynb) | 5 à 7 |

- **Ex. 1** - SVR linéaire et RBF par recherche par grille sur 5 000 districts : rôle de `C` (à l'échelle de la cible) et de `gamma`, comparaison à la forêt, variante à cible standardisée.
- **Ex. 2** - `RandomizedSearchCV` avec lois log-uniforme et exponentielle ; pourquoi tirer en échelle log ; carte des combinaisons explorées.
- **Ex. 3** - `SelectFromModel` dans le pipeline : erreur de validation en fonction du seuil et du nombre d'attributs gardés.
- **Ex. 4** - Transformateur `FeatureFromRegressor` (k-ppv sur latitude / longitude prédisant le revenu) : carte du revenu lissé, apport au modèle, fuite d'information à l'entraînement (`weights="distance"`).
- **Ex. 5** - Recherche aléatoire sur les options de préparation (branches gardées / supprimées, logarithme, groupes géographiques).
- **Ex. 6** - `StandardScalerClone` complet : `inverse_transform`, `feature_names_in_`, `get_feature_names_out`, tests et `check_estimator`.
- **Ex. 7** - Projet complet sur la location de vélos (*Bike Sharing*) : test chronologique, encodage cyclique, référence naïve, `TimeSeriesSplit`, réglage, intervalle de confiance par blocs.

## Compléments

| Notebook | Contenu |
|---|---|
| [`ch02_complements_2025.ipynb`](ch02_complements_2025.ipynb) | Outils récents cités par le chapitre : portails de données et `extractall(filter="data")` (archive piégée), sortie Pandas des transformateurs (`set_output`), `KNNImputer` et `IterativeImputer`, `HalvingRandomSearchCV`, `scipy.stats.bootstrap` (BCa), déploiement sur Vertex AI et MLOps. |

## Notions du chapitre

Cadrage d'un projet ; pipeline de données ; régression multiple / univariée ; apprentissage par lots ;
RMSE, MAE, normes $\ell_1$, $\ell_2$, $\ell_k$, $\ell_\infty$ ; biais d'espionnage des données ;
découpage stable par hachage ; échantillonnage stratifié ; corrélation de Pearson ; combinaisons
d'attributs ; colinéarité ; imputation ; estimateur / transformateur / prédicteur ; encodage ordinal et
one-hot ; matrices creuses ; normalisation min-max ; standardisation ; transformations racine et
logarithme ; discrétisation ; similarité RBF gaussienne ; transformation de la cible ;
transformateurs personnalisés ; `Pipeline` ; `ColumnTransformer` ; sous- et surapprentissage ;
validation croisée à k plis ; recherche par grille et aléatoire ; méthodes d'ensemble ; importance des
attributs ; analyse des erreurs et équité ; intervalle de confiance bootstrap ; sauvegarde avec
`joblib` ; API REST ; dérive des données ; surveillance et maintenance.
