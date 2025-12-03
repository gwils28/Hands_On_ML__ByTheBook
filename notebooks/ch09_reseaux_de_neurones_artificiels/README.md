# Chapitre 9 - Introduction aux réseaux de neurones artificiels (*Introduction to Artificial Neural Networks*)

Notebooks d'accompagnement du chapitre 9 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). On remonte aux origines des réseaux de neurones (neurones logiques de
McCulloch et Pitts, perceptron de Rosenblatt et son échec sur le XOR), on construit le perceptron
multicouche et on calcule la rétropropagation à la main, chiffres à l'appui, avant de l'implémenter
en NumPy et de la vérifier par différences finies. On étudie ensuite les fonctions d'activation,
puis on entraîne des MLP de régression et de classification avec Scikit-Learn, et l'on met à
l'épreuve les conseils de réglage des hyperparamètres. Les expériences de *TensorFlow Playground*
sont reproduites en local, figures à l'appui.

Les implémentations « à la main » (neurones logiques, perceptron avec historique, activations et
dérivées, MLP NumPy avec rétropropagation, différences finies, test du taux d'apprentissage, jeux
2D façon Playground, cartes de sortie et de neurones, chargement de Fashion-MNIST) sont dans
[`homl/ch09_neurones.py`](../../homl/ch09_neurones.py), testées par
[`tests/test_ch09.py`](../../tests/test_ch09.py).

## Cours

| Notebook | Sections du livre | Contenu | Notions |
|---|---|---|---|
| [Cours 1 : des neurones biologiques au perceptron](ch09_cours_1_neurones_et_perceptron.ipynb) | *From Biological to Artificial Neurons* ; *Biological Neurons* ; *Logical Computations with Neurons* ; *The Perceptron* | Histoire et loi de Moore, neurone biologique et seuil, neurones logiques, TLU, couche dense, règle du perceptron pas à pas, convergence, XOR | hivers de l'IA, GPU, dendrites / axone / synapses, intègre-et-tire, neurone de McCulloch et Pitts (ET, OU, NON, majorité), TLU, Heaviside, signe, géométrie de la frontière, couche dense, $\mathbf Y = \phi(\mathbf X\mathbf W + \mathbf b)$, diffusion, règle de Hebb, règle du perceptron, borne de Novikoff $(R/\gamma)^2$, `Perceptron` = `SGDClassifier(loss="perceptron")`, marge, impossibilité du XOR |
| [Cours 2 : le MLP et la rétropropagation](ch09_cours_2_mlp_et_retropropagation.ipynb) | *The Multilayer Perceptron and Backpropagation* | XOR résolu et espace caché, architecture, pourquoi la marche bloque, rétropropagation calculée à la main sur un réseau 2-2-1, forme matricielle et vérification, entraînement, symétrie | couches cachées, FNN, DNN, nombre de paramètres, paysage en escalier, autodiff en mode inverse (Linnainmaa), Rumelhart et al., règle de la chaîne, $\delta = \hat y - y$, $\boldsymbol\Delta_{l-1} = (\boldsymbol\Delta_l\mathbf W_l^\top)\odot\phi'$, différences finies centrées, choix de $\varepsilon$, coût comparé, minima locaux d'un petit réseau, deux lunes, initialisation aléatoire |
| [Cours 3 : les fonctions d'activation](ch09_cours_3_fonctions_d_activation.ipynb) | *The Multilayer Perceptron and Backpropagation* | Pourquoi une non-linéarité, sigmoïde / tanh / ReLU et leurs dérivées, effet sur les frontières (façon Playground), régions linéaires et approximation universelle, gradients qui s'évanouissent | composition de couches linéaires, $\tanh(z) = 2\sigma(2z) - 1$, dérivées, cartes des neurones cachés, frontières polygonales, fonction affine par morceaux, approximation universelle, L-BFGS, saturation, *vanishing gradients*, neurones morts |
| [Cours 4 : MLP avec Scikit-Learn](ch09_cours_4_mlp_scikit_learn.ipynb) | *Building and Training MLPs with Scikit-Learn* ; *Regression MLPs* ; *Classification MLPs* | `MLPRegressor` sur les logements californiens, mise à l'échelle, activations de sortie et perte de Huber, architectures de classification, `MLPClassifier` sur Fashion-MNIST, excès de confiance | early stopping, $R^2$, perte = MSE/2, comparaison forêt / linéaire, `StandardScaler`, softplus, MSE / MAE / Huber, sigmoïde / softmax, multilabel, `MinMaxScaler` vs `StandardScaler` pour des pixels, matrice de confusion, `predict_proba`, diagramme de fiabilité, lissage des étiquettes |
| [Cours 5 : régler les hyperparamètres](ch09_cours_5_reglage_hyperparametres.ipynb) | *Hyperparameter Tuning Guidelines* et ses sous-sections | Profondeur (construction exacte et Fashion-MNIST), transfert, largeur et goulots (ACP), test du taux d'apprentissage (NumPy et Scikit-Learn), taille des lots, optimiseurs, recherche aléatoire | efficacité paramétrique, fonction en scie, apprentissage par transfert, pyramide vs largeur constante, « pantalon extensible », 95 % de variance, *LR range test*, `warm_start` vs `partial_fit`, débit vs pas par époque, taux optimal selon la taille des lots, SGD vs Adam, `RandomizedSearchCV` |

## Exercices

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 4](ch09_exercices_01-04.ipynb) | **Réplique locale de TensorFlow Playground** (motifs appris par couche, ReLU vs tanh, minima locaux et taille du réseau, plateaux et gradients par couche, ingénierie des caractéristiques, taux, surapprentissage) ; XOR avec des neurones logiques ; perceptron vs régression logistique (non-séparabilité, trajectoire des poids, généralisation) ; rôle de la sigmoïde (gradients nuls avec des marches) |
| [Exercices 5 à 10](ch09_exercices_05-10.ipynb) | Trois activations à dessiner ; dimensions d'un MLP 10-50-3 ; couche de sortie selon la tâche (`out_activation_`) ; rétropropagation vs autodiff en mode inverse (mini-moteur d'autodiff, mode direct vs inverse) ; hyperparamètres et remèdes au surapprentissage ; **MLP profond sur CoverType** (recherche aléatoire puis entraînement complet, plus de 93 % sur le test) |

## Compléments

| Notebook | Contenu |
|---|---|
| [Compléments](ch09_complements_2025.ipynb) | Assistants conversationnels et nouvelle vague ; modèles de fondation et apprentissage en contexte (expérience *few-shot* avec Qwen2.5-0.5B sur CPU) ; raisonnement pas à pas (*chain of thought*) ; activations GELU / SiLU / SwiGLU ; évolutions des outils (`root_mean_squared_error`, `parser` de `fetch_openml`, `loss` de `MLPRegressor`, *Deep Learning Tuning Playbook*) |

Tous les notebooks s'exécutent sur CPU, de quelques secondes à une dizaine de minutes (l'exercice
10 entraîne un MLP sur 465 000 parcelles). Fashion-MNIST, California housing et CoverType sont
téléchargés au premier lancement dans `datasets/`.
