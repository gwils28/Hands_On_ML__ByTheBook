# Chapitre 3 - Classification

Le chapitre 3 passe de la régression à la classification, sur le jeu MNIST (70 000 chiffres manuscrits). Il construit d'abord un détecteur binaire (« est-ce un 5 ? ») pour apprendre à évaluer un classifieur : pièges de l'exactitude sur des classes déséquilibrées, matrice de confusion, précision, rappel, F1, compromis précision/rappel réglé par le seuil de décision, courbes PR et ROC. Il étend ensuite aux cas multiclasse (stratégies un-contre-tous et un-contre-un), à l'analyse des erreurs, puis aux classifications multilabel et multioutput. Les notebooks réimplémentent les métriques, les courbes et les stratégies multiclasses, et vérifient chaque fois l'égalité avec Scikit-Learn.

Les fonctions réutilisables (chargement de MNIST avec cache, matrice de confusion et normalisations, précision, rappel, F-bêta, courbes PR et ROC, AUC par les trapèzes et par les rangs, précision moyenne, validation croisée stratifiée, `OneVsRest` et `OneVsOne`, décalage d'images, helpers de figures) sont dans [`homl/ch03_classification.py`](../../homl/ch03_classification.py), testées par [`tests/test_ch03.py`](../../tests/test_ch03.py).

## Notebooks de cours

| Notebook | Sections du livre | Contenu |
|---|---|---|
| [`ch03_cours_1_mnist_et_mesures.ipynb`](ch03_cours_1_mnist_et_mesures.ipynb) | *MNIST* ; *Training a Binary Classifier* ; *Performance Measures* : *Measuring Accuracy Using Cross-Validation*, *Confusion Matrices*, *Precision and Recall* | chargement de MNIST, une image comme tableau de nombres, équilibre des classes et images moyennes ; détecteur de 5 linéaire (schéma, carte des poids, contributions des pixels) ; exactitude par validation croisée face au `DummyClassifier`, exactitude = 1 - p d'un classifieur constant, validation croisée écrite à la main, intérêt de la stratification sur données triées ; matrice de confusion et images de chaque case ; précision et rappel (barres TP/FP/FN), ruse du « top-k » ; F1 contre moyenne arithmétique (lignes de niveau), F-bêta |
| [`ch03_cours_2_compromis_et_courbes.ipynb`](ch03_cours_2_compromis_et_courbes.ipynb) | *The Precision/Recall Trade-Off* ; *The ROC Curve* | score et seuil (`decision_function`), seuil qui glisse sur des chiffres réels et sur les distributions de scores ; précision et rappel contre le seuil, pourquoi la précision n'est pas monotone, seuil pour 90 % de précision ; courbe PR, niveaux de F1, précision moyenne ; ROC, AUC par trapèzes et par les rangs (probabilité qu'un 5 batte un non-5) ; PR ou ROC selon la rareté des positifs (expérience contrôlée) ; forêt aléatoire, `predict_proba`, diagramme de fiabilité et `CalibratedClassifierCV` |
| [`ch03_cours_3_multiclasse_et_erreurs.ipynb`](ch03_cours_3_multiclasse_et_erreurs.ipynb) | *Multiclass Classification* ; *Error Analysis* | OvR et OvO (schémas, nombre de classifieurs, coût d'entraînement) ; SVC et ses 45 duels, OvO et OvR réimplémentés ; OvO contre OvR (temps, exactitude) ; SGD multiclasse et ses 10 scores ; effet de la standardisation ; matrice de confusion brute et normalisée, asymétrie des confusions ; erreurs seules normalisées par ligne et par colonne ; caractéristique « nombre de boucles » ; 3 et 5 confondus, différence des poids, sensibilité au décalage |
| [`ch03_cours_4_multilabel_multioutput.ipynb`](ch03_cours_4_multilabel_multioutput.ipynb) | *Multilabel Classification* ; *Multioutput Classification* | étiquettes « grand » et « impair », KNN multilabel ; F1 macro, pondéré et micro (à la main), exactitude stricte, perte de Hamming, effet d'une étiquette rare ; `ClassifierChain` (schéma, rôle de l'échelle des caractéristiques, ordre de la chaîne) ; débruitage multioutput avec un KNN ; classifieur, régresseur et filtre médian comparés |

## Notebook d'exercices

| Notebook | Exercices |
|---|---|
| [`ch03_exercices_01-04.ipynb`](ch03_exercices_01-04.ipynb) | 1 à 4 |

- **Ex. 1** - KNN réglé par recherche en grille (sur 10 000 images, réentraînement sur 60 000) : plus de 97 % sur le test ; erreurs restantes et leurs plus proches voisins.
- **Ex. 2** - Décalage d'images (SciPy et NumPy), augmentation par quatre copies décalées : environ 97,6 % ; robustesse aux images de test décalées.
- **Ex. 3** - Titanic : exploration, pipeline de préparation, régression logistique, forêt et SVC par validation croisée à 10 plis, nouvelles caractéristiques (proches à bord, tranche d'âge, titre).
- **Ex. 4** - Filtre anti-spam sur le corpus public SpamAssassin : structure des courriels, HTML vers texte, transformateurs maison (compteurs de mots, matrice creuse), comparaison de classifieurs par courbes PR, effet des options de prétraitement, test final et hams difficiles.

## Compléments

| Notebook | Contenu |
|---|---|
| [`ch03_complements_2025.ipynb`](ch03_complements_2025.ipynb) | outils récents cités par le livre : `FixedThresholdClassifier`, `TunedThresholdClassifierCV` (exactitude équilibrée, F1, seuil guidé par les coûts), `ConfusionMatrixDisplay`, `PrecisionRecallDisplay`, `RocCurveDisplay`, `fetch_openml(as_frame=...)`, `np.random.default_rng` |

## Notions

MNIST, `fetch_openml`, classification binaire, `SGDClassifier`, score de décision, validation croisée stratifiée, `cross_val_predict`, `DummyClassifier`, exactitude et classes déséquilibrées, matrice de confusion (TP, FP, FN, TN, erreurs de type I et II), précision, rappel (sensibilité, TPR), F1, F-bêta, seuil de décision, compromis précision/rappel, courbe PR, précision moyenne, ROC, FPR, spécificité, AUC, statistique de Mann-Whitney, probabilités estimées et calibration, classification multiclasse, OvR, OvO, standardisation, analyse des erreurs, normalisation par ligne et par colonne, augmentation de données, classification multilabel, moyennes macro / pondérée / micro, chaîne de classifieurs, classification multioutput, débruitage, sac de mots, racinisation.
