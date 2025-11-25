# Chapitre 8 - Techniques d'apprentissage non supervisé

Le chapitre 8 exploite des données **sans étiquettes**. Il présente d'abord le clustering et ses usages, puis l'algorithme k-means en détail (étapes de Lloyd, inertie, optima locaux, initialisation k-means++, accélération d'Elkan, mini-lots), le choix du nombre de clusters (coude, score et diagrammes de silhouette) et les limites de k-means. Il applique ensuite le clustering à la segmentation d'image, au prétraitement et à l'apprentissage semi-supervisé (propagation des étiquettes, apprentissage actif), présente DBSCAN et un panorama d'autres algorithmes (agglomératif, BIRCH, mean-shift, propagation d'affinité, spectral), puis les mélanges gaussiens (EM, types de covariance, détection d'anomalies, vraisemblance, BIC/AIC, mélange bayésien) et les autres détecteurs d'anomalies et de nouveauté. Les notebooks réimplémentent k-means (avec k-means++ et mini-lots), la silhouette, EM pour les mélanges gaussiens et DBSCAN, et vérifient chaque fois l'égalité avec Scikit-Learn.

Les fonctions réutilisables (jeux jouets du chapitre, k-means de Lloyd avec historique, k-means++, k-means par mini-lots, coefficients de silhouette, log-densité gaussienne, étapes E et M, EM complet, nombre de paramètres et BIC/AIC, DBSCAN, appariement des clusters aux classes, helpers de figures : centroïdes, cellules de Voronoï, ellipses de covariance, diagrammes de silhouette) sont dans [`homl/ch08_non_supervise.py`](../../homl/ch08_non_supervise.py), testées par [`tests/test_ch08.py`](../../tests/test_ch08.py).

## Notebooks de cours

| Notebook | Sections du livre | Contenu |
|---|---|---|
| [`ch08_cours_1_kmeans.ipynb`](ch08_cours_1_kmeans.ipynb) | introduction ; *Clustering Algorithms: k-means and DBSCAN* ; *k-Means Clustering* : *The k-means algorithm*, *Centroid initialization methods*, *Accelerated k-means and mini-batch k-means* | clustering, densité et anomalies sur un même nuage ; classification contre clustering (iris) et usages du clustering ; k-means, cellules de Voronoï, clustering dur et souple (`transform`) ; l'algorithme pas à pas en panneaux (à la main), décroissance de l'inertie ; optima locaux, distribution des inerties sur 200 départs, `n_init` ; k-means++ (probabilités en D(x)², taux de succès sur 16 blobs, variante gloutonne) ; inégalité triangulaire d'Elkan ; k-means par mini-lots à la main et sur MNIST (temps et inertie) |
| [`ch08_cours_2_choix_de_k_et_limites.ipynb`](ch08_cours_2_choix_de_k_et_limites.ipynb) | *Finding the optimal number of clusters* ; *Limits of k-Means* | k trop petit ou trop grand, inertie décroissante ; méthode du coude et gains relatifs ; coefficient de silhouette (exemple chiffré, a et b visualisés, version NumPy) ; score de silhouette contre k ; diagrammes de silhouette ; clusters ellipsoïdaux (k-means contre mélange gaussien) ; effet de la mise à l'échelle |
| [`ch08_cours_3_segmentation_et_semi_supervise.ipynb`](ch08_cours_3_segmentation_et_semi_supervise.ipynb) | *Using Clustering for Image Segmentation* ; *Using Clustering for Semi-Supervised Learning* ; encadré *Active Learning* | une image comme nuage de couleurs ; segmentation par couleurs de 10 à 2 couleurs, tailles des clusters ; k-means comme prétraitement (recherche en grille de k) ; 50 images représentatives ; propagation complète et partielle, justesse par tranche de distance ; `LabelPropagation` et `LabelSpreading` ; échantillonnage par incertitude |
| [`ch08_cours_4_dbscan_et_autres.ipynb`](ch08_cours_4_dbscan_et_autres.ipynb) | *DBSCAN* ; *Other Clustering Algorithms* | cœurs, bordures et anomalies (DBSCAN à la main) ; lunes et rôle de ε, courbe des distances au k-ième voisin ; KNN sur les cœurs et distance maximale ; densités différentes, coût quadratique ; agglomératif, dendrogramme, liens et matrice de connectivité ; mean-shift à la main, BIRCH ; propagation d'affinité et préférence ; clustering spectral ; comparaison de six algorithmes sur trois jeux |
| [`ch08_cours_5_melanges_gaussiens.ipynb`](ch08_cours_5_melanges_gaussiens.ipynb) | *Gaussian Mixtures* ; *Using Gaussian Mixtures for Anomaly Detection* ; *Selecting the Number of Clusters* (encadré *Likelihood Function*) ; *Bayesian Gaussian Mixture Models* | processus génératif ; EM pas à pas (à la main, responsabilités, log-vraisemblance) ; `predict`, `predict_proba`, `sample`, `score_samples`, intégrale de la densité ; types de covariance et nombre de paramètres ; seuil de densité, compromis précision/rappel ; probabilité contre vraisemblance, MLE et MAP ; BIC et AIC (à la main), choix de k et du type de covariance ; mélange bayésien et lunes |
| [`ch08_cours_6_detection_anomalies.ipynb`](ch08_cours_6_detection_anomalies.ipynb) | *Other Algorithms for Anomaly and Novelty Detection* | anomalies contre nouveauté ; Fast-MCD et distance de Mahalanobis robuste ; forêt d'isolation (coupes aléatoires à la main, profondeurs) ; LOF et densités locales ; SVM à une classe (γ, ν) ; erreur de reconstruction de la PCA ; comparaison des méthodes (AUC, précision moyenne) |

## Notebooks d'exercices

| Notebook | Exercices |
|---|---|
| [`ch08_exercices_01-05.ipynb`](ch08_exercices_01-05.ipynb) | 1 à 5 |
| [`ch08_exercices_06-09.ipynb`](ch08_exercices_06-09.ipynb) | 6 à 9 |
| [`ch08_exercices_10-13.ipynb`](ch08_exercices_10-13.ipynb) | 10 à 13 |

- **Ex. 1** - Définition du clustering ; quatre algorithmes sur un même nuage.
- **Ex. 2** - Applications : recherche d'images similaires, caractéristiques d'affinité, anomalies.
- **Ex. 3** - Coude et silhouette sur 6 blobs en dimension 5.
- **Ex. 4** - Propagation des étiquettes avec 6 étiquettes sur les lunes (k-means et `LabelSpreading`).
- **Ex. 5** - Algorithmes qui passent à l'échelle et algorithmes à densité : temps contre nombre d'instances.
- **Ex. 6** - Apprentissage actif : boucle, incertitude et désaccord d'un comité sur digits.
- **Ex. 7** - Anomalies contre nouveauté : SVM à une classe entraîné sur un jeu propre ou contaminé.
- **Ex. 8** - Les quatre usages d'un mélange gaussien sur des temps de trajet.
- **Ex. 9** - BIC et mélange bayésien pour trouver 4 composantes.
- **Ex. 10** - Visages Olivetti : découpage stratifié, PCA, k-means et silhouette, pureté des clusters.
- **Ex. 11** - Forêt aléatoire sur PCA, sur distances aux centroïdes, et sur les deux.
- **Ex. 12** - Mélange gaussien : visages générés, densité des images tournées, retournées, assombries.
- **Ex. 13** - Erreur de reconstruction de la PCA et ses angles morts (l'assombrissement).

## Compléments

| Notebook | Contenu |
|---|---|
| [`ch08_complements_2025.ipynb`](ch08_complements_2025.ipynb) | outils récents cités par le livre : `HDBSCAN` (Scikit-Learn 1.3), `SelfTrainingClassifier`, nouveaux défauts de `KMeans` (`n_init="auto"`, `algorithm="lloyd"`, `kmeans_plusplus`), segmentation par couleurs face aux réseaux convolutifs et transformeurs de vision |

## Notions

apprentissage non supervisé, clustering, détection d'anomalies, détection de nouveauté, estimation de densité, centroïde, k-means (algorithme de Lloyd-Forgy), diagramme de Voronoï, clustering dur et souple, affinité, inertie, optimum local, `n_init`, k-means++, inégalité triangulaire (Elkan), k-means par mini-lots, méthode du coude, coefficient et score de silhouette, diagramme de silhouette, mise à l'échelle, segmentation par couleurs, sémantique et d'instances, quantification des couleurs, prétraitement par clustering, apprentissage semi-supervisé, instances représentatives, propagation des étiquettes, `LabelSpreading`, apprentissage actif, échantillonnage par incertitude, DBSCAN (ε-voisinage, cœur, bordure), clustering agglomératif, dendrogramme, lien (simple, complet, moyen, Ward), matrice de connectivité, BIRCH, mean-shift, bande passante, propagation d'affinité, exemplaire, clustering spectral, mélange gaussien, variable latente, algorithme EM, responsabilités, types de covariance, densité de probabilité, vraisemblance, log-vraisemblance, MLE, MAP, BIC, AIC, mélange gaussien bayésien, Fast-MCD, distance de Mahalanobis, forêt d'isolation, facteur local d'anomalie (LOF), SVM à une classe, erreur de reconstruction.
