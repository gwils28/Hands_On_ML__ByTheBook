# Chapitre 1 - Le paysage du Machine Learning

Le chapitre 1 du livre installe le vocabulaire du domaine : ce qu'est l'apprentissage automatique
et pourquoi l'utiliser, les grandes catégories de systèmes (selon la supervision, l'apprentissage
par lots ou en ligne, la généralisation à base d'instances ou de modèle), le flux de travail d'un
projet, les principaux défis (données et modèles) et la façon d'évaluer un modèle. Le livre y écrit
très peu de code ; ici, chaque notion est rendue visible par une expérience et une figure.

Les fonctions réutilisables (générateur de courriels jouets avec dérive, filtre à règles, régression
linéaire par équation normale et par descente de gradient, $k$-ppv, estimation en ligne, Q-learning
sur grille, règles d'association, « regrouper puis étiqueter », sondage biaisé, énumération du
théorème « pas de repas gratuit », chargement des données `lifesat`) sont dans
[`homl/ch01_paysage.py`](../../homl/ch01_paysage.py), testées par
[`tests/test_ch01.py`](../../tests/test_ch01.py).

## Notebooks de cours

| Notebook | Sections du livre | Contenu |
|---|---|---|
| [`ch01_cours_1_quest_ce_que_le_ml.ipynb`](ch01_cours_1_quest_ce_que_le_ml.ipynb) | *What Is Machine Learning?*, *Why Use Machine Learning?*, *Examples of Applications* | Définitions de Samuel et Mitchell ($T$, $E$, $P$) ; apprendre n'est pas stocker ; filtre à règles contre filtre appris ; adaptation aux ruses des spammeurs ; « one » contre « two » sur signaux synthétiques ; inspection des poids (fouille de données) ; panorama des applications. |
| [`ch01_cours_2_supervision.ipynb`](ch01_cours_2_supervision.ipynb) | *Types of Machine Learning Systems*, *Training Supervision* | Trois critères de classement ; supervisé (classification, régression, probabilité logistique) ; non supervisé (k-moyennes, dendrogramme, t-SNE, ACP « usure », forêt d'isolement, anomalies contre nouveautés, règles d'association) ; semi-supervisé (propagation d'étiquettes, regrouper puis étiqueter) ; auto-supervisé (reconstruction d'images masquées, mots masqués et transfert avec peu d'étiquettes) ; renforcement (Q-learning sur grille) ; un même jeu vu par quatre types d'apprentissage. |
| [`ch01_cours_3_lots_et_en_ligne.ipynb`](ch01_cours_3_lots_et_en_ligne.ipynb) | *Batch Versus Online Learning* | Dérive des données simulée sur un flux de courriels ; modèle figé, réentraînement hebdomadaire, apprentissage en ligne (`partial_fit`) ; taux d'apprentissage : réactivité, bruit, demi-vie de la mémoire, oubli catastrophique ; apprentissage hors mémoire par morceaux d'un CSV ; données empoisonnées, surveillance et retour arrière. |
| [`ch01_cours_4_instances_et_modeles.ipynb`](ch01_cours_4_instances_et_modeles.ipynb) | *Instance-Based Versus Model-Based Learning* | Similarité et $k$-ppv ; limites (latence, mémoire, grande dimension) ; données `lifesat.csv` : sélection de modèle, famille de droites, paysage de la MSE, équation normale et descente de gradient à la main contre Scikit-Learn ($\theta_0 \approx 3{,}75$, $\theta_1 \approx 6{,}78\times10^{-5}$) ; Porto Rico : 6,02 (linéaire) contre 5,73 (3-ppv) ; flux de travail ; carte des catégories. |
| [`ch01_cours_5_defis_donnees.ipynb`](ch01_cours_5_defis_donnees.ipynb) | *Main Challenges of Machine Learning* (données) | Expérience à la Banko et Brill (4 algorithmes, jusqu'à 100 000 exemples) ; `lifesat_full.csv` et données non représentatives ; bruit contre biais d'échantillonnage (sondage *Literary Digest* simulé) ; fautes de saisie, point levier, régression de Huber ; valeurs manquantes aléatoires ou non ; indicateurs de l'OCDE, colonnes de bruit et sélection de caractéristiques. |
| [`ch01_cours_6_sur_et_sous_apprentissage.ipynb`](ch01_cours_6_sur_et_sous_apprentissage.ipynb) | *Overfitting*, *Underfitting*, *Deployment Issues*, *Stepping Back* | Polynôme de degré 10 sur les 36 pays ; la « règle du w » et les corrélations fortuites ; erreur d'entraînement et de généralisation selon la complexité et la quantité de données ; régularisation ridge et hyperparamètre $\alpha$ ; sous-apprentissage et log du PIB ; taille et latence des modèles déployés ; synthèse des défis. |
| [`ch01_cours_7_test_et_validation.ipynb`](ch01_cours_7_test_et_validation.ipynb) | *Testing and Validating*, *Data Mismatch*, *No Free Lunch Theorem* | Jeu de test et précision $\sqrt{p(1-p)/n}$ ; optimisme du réglage sur le test ; validation par mise de côté, meilleur $k$ selon la taille des données ; validation croisée ; jeu *train-dev* sur images « web » et « application » ; pas de repas gratuit : classement inversé et énumération des 256 fonctions booléennes. |

## Notebooks d'exercices

| Notebook | Exercices |
|---|---|
| [`ch01_exercices_01-05.ipynb`](ch01_exercices_01-05.ipynb) | 1 à 5 |
| [`ch01_exercices_06-10.ipynb`](ch01_exercices_06-10.ipynb) | 6 à 10 |
| [`ch01_exercices_11-15.ipynb`](ch01_exercices_11-15.ipynb) | 11 à 15 |
| [`ch01_exercices_16-19.ipynb`](ch01_exercices_16-19.ipynb) | 16 à 19 |

- **Ex. 1** - Définition du ML ; $P$ croît avec $E$ sur les chiffres manuscrits, pas le simple stockage.
- **Ex. 2** - Quatre types de problèmes (règles, pas d'algorithme connu, monde changeant, compréhension), un panneau chacun.
- **Ex. 3** - Jeu étiqueté : tableaux pays et courriels, avec et sans étiquettes.
- **Ex. 4** - Régression et classification sur les mêmes pays.
- **Ex. 5** - Partitionnement, visualisation, réduction de dimension et anomalies sur les indicateurs de l'OCDE.
- **Ex. 6** - Robot sur terrains inconnus : renforcement (Q-learning sur terrains aléatoires).
- **Ex. 7** - Segmentation de clients : k-moyennes et score de silhouette.
- **Ex. 8** - Spam : supervisé ; les k-moyennes regroupent par longueur.
- **Ex. 9** - Apprentissage en ligne : suivi d'une pente qui dérive.
- **Ex. 10** - Hors mémoire : 2 millions de lignes via `numpy.memmap`.
- **Ex. 11** - Mesure de similarité : $k$-ppv avec trois distances et luminosité variable.
- **Ex. 12** - Paramètre contre hyperparamètre : pentes bootstrap pour $\alpha$ fixé.
- **Ex. 13** - Minimiser un coût puis prédire : chemin de descente de gradient, Porto Rico.
- **Ex. 14** - Défis du ML : chaque dégradation isolée multiplie l'erreur.
- **Ex. 15** - Surapprentissage et trois remèdes, comparés.
- **Ex. 16** - Jeu de test contre erreur d'entraînement et vraie erreur.
- **Ex. 17** - Jeu de validation : choix de $k$, évaluation finale unique.
- **Ex. 18** - *Train-dev* : grille de diagnostic sur des chiffres inclinés.
- **Ex. 19** - Régler sur le test : optimisme en fonction du nombre d'essais et de la taille du test.

## Compléments

| Notebook | Contenu |
|---|---|
| [`ch01_complements_2025.ipynb`](ch01_complements_2025.ipynb) | Notions récentes que le chapitre évoque et que les notebooks de cours laissent de côté (architectures et outils apparus après la période couverte par ces notebooks) : voir le notebook. |

## Notions couvertes

- **Définition** : tâche $T$, expérience $E$, performance $P$ ; jeu d'entraînement, instance, modèle, exactitude.
- **Pourquoi le ML** : règles trop nombreuses, problèmes sans algorithme, environnements changeants, fouille de données.
- **Supervision** : supervisé (classification, régression), non supervisé (partitionnement, visualisation, réduction de dimension, anomalies, nouveautés, règles d'association), semi-supervisé, auto-supervisé, renforcement.
- **Par lots / en ligne** : dérive des données, réentraînement, mini-lots, taux d'apprentissage, oubli catastrophique, hors mémoire, surveillance.
- **Instances / modèle** : similarité, $k$-ppv, sélection de modèle, fonction de coût, entraînement, inférence.
- **Défis** : quantité, représentativité (bruit et biais d'échantillonnage), qualité, caractéristiques ; surapprentissage, régularisation, hyperparamètres, sous-apprentissage ; déploiement.
- **Évaluation** : jeu de test, erreur de généralisation, jeu de validation, validation croisée, décalage des données et *train-dev*, théorème « pas de repas gratuit ».

Données : `lifesat/lifesat.csv`, `lifesat_full.csv` et `oecd_bli.csv` du dépôt de données du livre
(téléchargés dans `datasets/lifesat/`), chiffres manuscrits de Scikit-Learn, données simulées.
