# Annexe A - La différentiation automatique (*Autodiff*)

Notebooks d'accompagnement de l'annexe A de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Comment PyTorch calcule-t-il les gradients nécessaires à la descente de
gradient ? On passe en revue les quatre approches possibles (dérivation manuelle, différences
finies, autodiff en mode direct, autodiff en mode inverse), on construit un mini-moteur
d'autodiff en mode inverse et on le compare à l'autograd de PyTorch. Les implémentations « à
la main » sont dans le module [`homl/annexeA_autodiff.py`](../../homl/annexeA_autodiff.py),
testé contre `torch.autograd` par [`tests/test_annexeA.py`](../../tests/test_annexeA.py).

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : dériver à la main et par différences finies](annexeA_cours_1_differences_finies.ipynb) | Pourquoi il faut des gradients, ce que coûtent la dérivation manuelle et l'approximation numérique | gradient, dérivées partielles, règles de dérivation, quotient de Newton, différence centrée, erreur de troncature, erreur d'arrondi, cancellation catastrophique, epsilon machine, pas optimal, coût en $n + 1$ évaluations, vérification de gradient, erreur relative |
| [Cours 2 : l'autodiff en mode direct et en mode inverse](annexeA_cours_2_modes_direct_et_inverse.ipynb) | Le graphe de calcul, la différentiation symbolique, les nombres duaux, la rétropropagation pas à pas et un mini-moteur d'autodiff | graphe de calcul, passe avant, mode direct symbolique, élagage, explosion des expressions, dérivées d'ordre supérieur, nombres duaux, $h(a + b\varepsilon) = h(a) + b\,h'(a)\varepsilon$, mode inverse, règle de la chaîne, dérivées locales, ordre topologique, mini-moteur `Value`, jacobienne, coût selon le nombre d'entrées et de sorties |
| [Cours 3 : l'autodiff de PyTorch (autograd)](annexeA_cours_3_autograd_pytorch.ipynb) | `requires_grad`, `grad_fn` et `backward()`, graphe dynamique, accumulation des gradients, points non dérivables ; le mini-moteur contre PyTorch | feuilles et `grad_fn`, `next_functions`, `AccumulateGrad`, gradients de tenseurs, `gradcheck`, graphe construit à la volée (*define-by-run*), `zero_grad`, `no_grad`, `detach`, `retain_graph`, conventions en un point anguleux, ReLU, `nan` et `inf` dans les gradients, entraînement identique d'un MLP avec les deux moteurs |

## Exercices

L'annexe du livre n'a pas d'exercices : ceux-ci ont été conçus pour ce dépôt.

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 6](annexeA_exercices_01-06.ipynb) | Pourquoi le mode inverse pour entraîner un réseau ; vérifier un gradient (softmax) par différences finies ; le pas optimal des différences finies ; dérivées secondes par duaux imbriqués et méthode de Newton ; **étendre le mini-moteur à `tanh` et `exp`** ; la jacobienne en mode direct et en mode inverse |
| [Exercices 7 à 12](annexeA_exercices_07-12.ipynb) | **Régression logistique avec le mini-moteur** ; simuler un grand lot par accumulation de gradients ; jacobienne et hessienne avec `torch.autograd.functional` ; le produit hessienne-vecteur sans former la hessienne ; dériver à travers un algorithme itératif ; les pièges (`torch.where`, opérations en place, norme en zéro) |

Tous les notebooks s'exécutent sur CPU en moins d'une minute chacun.
