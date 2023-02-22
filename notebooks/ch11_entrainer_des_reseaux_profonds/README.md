# Chapitre 11 - Entraîner des réseaux de neurones profonds (*Training Deep Neural Networks*)

Notebooks d'accompagnement du chapitre 11 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Empiler des dizaines de couches pose quatre problèmes : des gradients qui
disparaissent ou explosent, le manque de données étiquetées, la lenteur de l'entraînement et le
surapprentissage. On les voit apparaître sur de vrais réseaux (histogrammes d'activations et de
gradients couche par couche, neurones morts, divergences), puis on les corrige un par un :
initialisations de Glorot, He et LeCun, activations de la famille ReLU, normalisation par lots et
par couche, écrêtage des gradients, transfert d'apprentissage et pré-entraînement, optimiseurs
rapides, échéanciers de taux d'apprentissage, régularisation ($\ell_1$/$\ell_2$, dropout, MC
dropout, max-norm). Les expériences sont faites sur Fashion-MNIST et, pour le dernier exercice,
CIFAR-10.

Les outils écrits à la main (activations et dérivées, initialisations, mesure des statistiques par
couche, normalisation et fusion d'une BN, écrêtage, max-norm, MC dropout, optimiseurs 2D vérifiés
contre `torch.optim`, échéanciers vérifiés contre `torch.optim.lr_scheduler`, boucle
d'entraînement avec données sur le GPU, test de plage de taux) sont dans
[`homl/ch11_entrainement.py`](../../homl/ch11_entrainement.py), testés par
[`tests/test_ch11.py`](../../tests/test_ch11.py).

## Cours

| Notebook | Sections du livre | Contenu | Notions |
|---|---|---|---|
| [Cours 1 : gradients instables et initialisation](ch11_cours_1_gradients_instables.ipynb) | *The Vanishing/Exploding Gradients Problems* ; *Glorot Initialization and He Initialization* | voir le problème (activations saturées, gradients qui fondent ou explosent couche par couche), calcul de variance, initialisations comparées sur 20 couches, effet sur un vrai entraînement | règle de la chaîne, saturation de la sigmoïde, $\operatorname{Var}(z) = n_\text{in}\operatorname{Var}(w)\operatorname{Var}(x)$, fan-in / fan-out, Glorot, He, LeCun, loi uniforme équivalente, `nn.init`, `model.apply`, défaut de `nn.Linear`, initialisation orthogonale, couche de sortie réduite |
| [Cours 2 : de meilleures fonctions d'activation](ch11_cours_2_activations.ipynb) | *Better Activation Functions* (Leaky ReLU, ELU et SELU, GELU, Swish, SwiGLU, Mish, ReLU²) | courbes et dérivées, ReLU mourants mesurés selon le taux d'apprentissage, auto-normalisation de SELU sur 100 couches, instabilité de ReLU², comparaison de 9 activations sur un MLP de 10 couches | ReLU, neurones morts, Leaky ReLU, RReLU, PReLU, He ajusté $1+\alpha^2$, ELU, SELU et ses conditions, GELU $\approx z\sigma(1{,}702z)$, Swish/SiLU, SwiGLU (porte), Mish, ReLU², versions « Hard », quelle activation choisir |
| [Cours 3 : normalisation et écrêtage](ch11_cours_3_normalisation_et_ecretage.ipynb) | *Batch Normalization* ; *Implementing batch norm with PyTorch* ; *Batch norm 1D, 2D, and 3D* ; *Layer Normalization* ; *Gradient Clipping* | BN à la main, moyennes glissantes, piège de `eval()`, distributions d'activations et vitesse avec et sans BN (dont un réseau sigmoïde de 20 couches rendu entraînable), fusion de la BN, LN et taille des lots, écrêtage qui évite une divergence | statistiques de lot, $\gamma$/$\beta$, `running_mean`/`running_var`, `momentum` (convention PyTorch), BN avant ou après l'activation, fusion $\mathbf W'$, $\mathbf b'$, `BatchNorm2d`/`3d`, séquences et `permute`, `nn.LayerNorm`, `clip_grad_norm_`, `clip_grad_value_` |
| [Cours 4 : réutiliser des couches pré-entraînées](ch11_cours_4_reutiliser_des_couches.ipynb) | *Reusing Pretrained Layers* ; *Transfer Learning with PyTorch* ; *Unsupervised Pretraining* ; *Pretraining on an Auxiliary Task* | modèle A (8 classes) réutilisé pour une tâche B à 20 images, 25 répétitions pour mesurer honnêtement le gain (p-hacking), pré-entraînement par autoencodeur et par prédiction de rotation comparés à un départ de zéro | transfert d'apprentissage, `deepcopy`, geler / dégeler, taux réduit, groupes de paramètres, p-hacking, pré-entraînement glouton couche par couche, autoencodeur, tâche auxiliaire, auto-supervision |
| [Cours 5 : des optimiseurs plus rapides](ch11_cours_5_optimiseurs.ipynb) | *Faster Optimizers* (Momentum, Nesterov, AdaGrad, RMSProp, Adam, AdaMax, NAdam, AdamW) ; *Training Sparse Models* | optimiseurs écrits à la main et vérifiés contre PyTorch, trajectoires sur la fonction de Rosenbrock et un bol allongé, correction de biais d'Adam, comparaison réglée sur Fashion-MNIST, élagage | vitesse terminale $1/(1-\beta)$, gradient anticipé, taux adaptatif, moyennes exponentielles, premier et second moments, décroissance des poids découplée, généralisation des méthodes adaptatives, hessienne, Shampoo, `torch.nn.utils.prune` |
| [Cours 6 : échéanciers de taux d'apprentissage](ch11_cours_6_echeanciers.ipynb) | *Learning Rate Scheduling* | effet du taux constant, échéanciers tracés et vérifiés contre PyTorch, échauffement qui sauve un taux trop grand, comparaison de 6 échéanciers à budget égal | `ExponentialLR`, `CosineAnnealingLR`, `ReduceLROnPlateau`, `LinearLR`, `LambdaLR`, `SequentialLR`, `CosineAnnealingWarmRestarts`, `OneCycleLR` et momentum cyclique, super-convergence |
| [Cours 7 : régularisation et règles pratiques](ch11_cours_7_regularisation.ipynb) | *Avoiding Overfitting Through Regularization* ($\ell_1$/$\ell_2$, Dropout, Monte Carlo Dropout, Max-Norm) ; *Practical Guidelines* | weight decay et groupes de paramètres, parcimonie de $\ell_1$, Adam + $\ell_2$ contre AdamW, dropout et ses courbes, MC dropout et incertitude visualisée, max-norm, configuration par défaut | décroissance des poids, groupes de paramètres, dropout et facteur $1/(1-p)$, alpha dropout, MC dropout, moyenne des probabilités, incertitude, max-norm, configuration par défaut d'un réseau profond |

## Exercices

| Notebook | Exercices |
|---|---|
| [Exercices 1 à 4](ch11_exercices_01-04.ipynb) | ce que corrigent Glorot et He ; tous les poids à la même valeur (symétrie) ; biais initialisés à zéro ; quand utiliser chaque activation |
| [Exercices 5 à 7](ch11_exercices_05-07.ipynb) | momentum trop proche de 1 ; trois façons d'obtenir un modèle creux ; coût du dropout et du MC dropout à l'entraînement et à l'inférence |
| [Exercice 8](ch11_exercices_08.ipynb) | **MLP de 20 couches sur CIFAR-10** : He + Swish, NAdam et arrêt précoce avec recherche du taux, batch-norm, SELU auto-normalisant, alpha dropout et MC dropout, 1cycle (environ 48 % d'exactitude de test pour la base, 52 % avec BN, 55 % avec BN + 1cycle) |

Les notebooks utilisent le GPU s'il est disponible (chacun s'exécute en quelques minutes sur une
carte grand public) ; ils restent exécutables sur CPU, plus lentement. Les tailles des jeux et le
nombre d'époques ont été réduits ; la configuration du livre et l'ordre de grandeur des résultats
à pleine échelle sont indiqués dans les notebooks.
