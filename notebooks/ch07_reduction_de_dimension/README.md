# Chapitre 7 - Réduction de dimension

Le chapitre 7 explique pourquoi les données de grande dimension posent problème (la malédiction de la dimension : points au bord, distances qui grandissent et se concentrent, voisinages vides, nombre d'exemples exponentiel) et présente les deux grandes familles de solutions : la projection sur un sous-espace et l'apprentissage de variétés. Il détaille l'ACP (variance préservée, composantes principales, SVD, ratio de variance expliquée, choix de la dimension, compression et reconstruction, variantes randomisée et incrémentale), la projection aléatoire et le lemme de Johnson-Lindenstrauss, puis LLE, et compare MDS, Isomap, t-SNE, LDA et UMAP. Les notebooks réimplémentent l'ACP par SVD, l'ACP randomisée, les matrices de projection gaussienne et creuse, LLE, le MDS classique et Isomap, et vérifient chaque fois l'accord avec Scikit-Learn.

Les fonctions réutilisables (simulations de la malédiction de la dimension, jeux jouets, `PCASVD`, `pca_eigh`, `randomized_pca`, angles principaux, borne de Johnson-Lindenstrauss, matrices de projection, mesure de distorsion, `SimpleLLE`, MDS classique, distances géodésiques et Isomap simplifié, alignement de Procuste, fiabilité) sont dans [`homl/ch07_dimension.py`](../../homl/ch07_dimension.py), testées par [`tests/test_ch07.py`](../../tests/test_ch07.py).

## Notebooks de cours

| Notebook | Sections du livre | Contenu |
|---|---|---|
| [`ch07_cours_1_malediction_et_approches.ipynb`](ch07_cours_1_malediction_et_approches.ipynb) | introduction ; *The Curse of Dimensionality* ; *Main Approaches for Dimensionality Reduction* : *Projection*, *Manifold Learning* | pixels inutiles et redondants de MNIST ; probabilité d'être au bord de l'hypercube (formule et simulation), volume du cube intérieur et de la boule inscrite ; distance moyenne en $\sqrt{n/6}$ et concentration des distances, contraste du plus proche voisin ; KNN noyé par des dimensions inutiles, nombre d'exemples exponentiel ; projection d'un nuage 3D sur son plan ; rouleau suisse écrasé ou déroulé, hypothèse de variété (images aléatoires contre chiffres) ; frontières de décision plus simples ou plus compliquées une fois déroulé |
| [`ch07_cours_2_pca_principes.ipynb`](ch07_cours_2_pca_principes.ipynb) | *PCA* : *Preserving the Variance*, *Principal Components*, *Projecting Down to d Dimensions*, *Using Scikit-Learn*, *Explained Variance Ratio* | variance projetée et distance à l'axe (Pythagore) ; composantes principales comme vecteurs propres de la covariance ; instabilité du signe et des axes de variances proches (bootstrap) ; SVD, piège du centrage ; projection $XW_d$ à la main et avec `PCA`, `PCASVD` ; ratio de variance expliquée et courbes cumulées de trois jeux types |
| [`ch07_cours_3_pca_en_pratique.ipynb`](ch07_cours_3_pca_en_pratique.ipynb) | *Choosing the Right Number of Dimensions* ; *PCA for Compression* ; *Randomized PCA* ; *Incremental PCA* | 154 dimensions pour 95 % de variance sur MNIST, coude ; recherche aléatoire ACP + forêt, $d$ optimal selon le modèle ; compression, `inverse_transform`, erreur de reconstruction = variance écartée ; composantes vues comme images, reconstruction progressive ; ACP randomisée écrite à la main, temps selon $n$, angles principaux ; `IncrementalPCA` par lots et sur `np.memmap` |
| [`ch07_cours_4_projection_aleatoire.ipynb`](ch07_cours_4_projection_aleatoire.ipynb) | *Random Projection* | conservation de la longueur en moyenne et concentration en $\sqrt{2/d}$ ; distances MNIST avant et après projection ; borne de Johnson-Lindenstrauss (formule, `johnson_lindenstrauss_min_dim`) ; vérification sur 2 millions de paires et déformation en fonction de $d$ ; `GaussianRandomProjection` ; projection creuse (densité, mémoire, temps, qualité, entrées creuses) ; reconstruction par pseudo-inverse contre ACP ; KNN après projection ou ACP |
| [`ch07_cours_5_lle_et_autres.ipynb`](ch07_cours_5_lle_et_autres.ipynb) | *LLE* ; *Other Dimensionality Reduction Techniques* | poids de reconstruction locaux (matrice de Gram) ; plongement par vecteurs propres, `SimpleLLE` identique à Scikit-Learn ; effet de $k$ et du bruit, fiabilité, coût selon $m$ ; MDS classique à la main et MDS métrique ; distances géodésiques et Isomap à la main ; t-SNE (perplexité, tailles et écarts de groupes trompeurs) ; LDA contre ACP ; UMAP et comparaison des six méthodes sur le rouleau suisse |

## Notebooks d'exercices

| Notebook | Exercices |
|---|---|
| [`ch07_exercices_01-05.ipynb`](ch07_exercices_01-05.ipynb) | 1 à 5 |
| [`ch07_exercices_06-10.ipynb`](ch07_exercices_06-10.ipynb) | 6 à 10 |

- **Ex. 1** - Motivations et inconvénients : temps et exactitude d'une forêt selon la dimension, visualisation, composante difficile à interpréter.
- **Ex. 2** - Malédiction de la dimension : taille d'un voisinage contenant 1 % des données, plus proche voisin contre distance moyenne.
- **Ex. 3** - Réversibilité : points confondus par la projection, reconstruction exacte seulement à $d = n$, pas d'inverse pour t-SNE.
- **Ex. 4** - ACP sur données non linéaires : rouleau suisse plongé en dimension 10, réduction sans perte à 3, écrasement à 2, LLE.
- **Ex. 5** - Dimensions pour 95 % de variance : de 1 à près de 950 selon le jeu (quatre jeux de dimension 1 000).
- **Ex. 6** - ACP classique, randomisée, incrémentale ou projection aléatoire : temps et variance préservée selon $n$, aide-mémoire.
- **Ex. 7** - Évaluer une réduction : erreur de reconstruction, performance d'un KNN en aval, fiabilité (ACP, Isomap, LLE).
- **Ex. 8** - Enchaîner deux réductions : ACP puis t-SNE contre t-SNE seul sur 5 000 images.
- **Ex. 9** - MNIST complet : forêt aléatoire et `SGDClassifier`, avec et sans ACP à 95 %, temps et exactitude.
- **Ex. 10** - Carte t-SNE des 5 000 premières images (chiffres, miniatures), comparaison avec ACP, LLE, MDS, Isomap et UMAP.

## Compléments

| Notebook | Contenu |
|---|---|
| [`ch07_complements_2025.ipynb`](ch07_complements_2025.ipynb) | nouveautés récentes de Scikit-Learn : solveur `covariance_eigh` et nouvelle règle `"auto"` de `PCA` (vitesse, précision), ACP sur matrices creuses sans densifier, nouveaux défauts de `TSNE` (`init="pca"`, `learning_rate="auto"`), `ClassicalMDS` et `MDS(init="classical_mds")` |

## Notions

malédiction de la dimension, concentration des distances, données clairsemées, projection, sous-espace, variété, apprentissage de variétés, hypothèse de variété, rouleau suisse, ACP, variance préservée, composantes principales, matrice de covariance, vecteurs et valeurs propres, SVD, centrage, ratio de variance expliquée, coude, choix de la dimension par validation croisée, compression, reconstruction, erreur de reconstruction, ACP randomisée, itérations de puissance, ACP incrémentale, `memmap`, angles principaux, projection aléatoire, lemme de Johnson-Lindenstrauss, projection gaussienne, projection creuse, pseudo-inverse, LLE, matrice de Gram, MDS classique et métrique, stress, Isomap, distance géodésique, t-SNE, perplexité, LDA, UMAP, fiabilité (*trustworthiness*), alignement de Procuste.
