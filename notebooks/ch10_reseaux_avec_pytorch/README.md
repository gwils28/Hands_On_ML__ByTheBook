# Chapitre 10 - Construire des réseaux de neurones avec PyTorch (*Building Neural Networks with PyTorch*)

Notebooks d'accompagnement du chapitre 10 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Après le MLP écrit à la main en NumPy au chapitre 9, on passe à PyTorch :
tenseurs et GPU, différentiation automatique, modules, optimiseurs et chargeurs de données,
évaluation, architectures sur mesure, classification d'images, réglage des hyperparamètres avec
Optuna, sauvegarde et TorchScript. La boucle d'entraînement générique, les fonctions
d'évaluation et les helpers de figures du chapitre sont dans le module
[`homl/ch10_pytorch.py`](../../homl/ch10_pytorch.py), testé par
[`tests/test_ch10.py`](../../tests/test_ch10.py).

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : tenseurs et accélération matérielle](ch10_cours_1_tenseurs_et_gpu.ipynb) | La structure de données de PyTorch et la façon de faire calculer un GPU | *define-by-run*, tenseur, forme, `dtype`, indexation, réductions (`dim`, `keepdim`), diffusion, `float32` contre `float64`, `torch.tensor` / `FloatTensor` / `from_numpy` (mémoire partagée), opérations en place (`_`), devices (`cuda`, `mps`), `.to()`, `device=`, coût des transferts, mémoire verrouillée, mesure CPU contre GPU, synchronisation CUDA |
| [Cours 2 : autograd](ch10_cours_2_autograd.ipynb) | La différentiation automatique en mode inverse, vue de l'intérieur | `requires_grad`, `grad_fn`, `backward()`, `.grad`, graphe de calcul dessiné, graphe dynamique, accumulation des gradients, `retain_graph`, `no_grad()`, `detach()`, `zero_()`, opérations en place et tenseurs sauvegardés, compteur de versions, différences finies, `gradcheck` |
| [Cours 3 : de la régression linéaire au MLP, par mini-lots](ch10_cours_3_regression_et_dataloaders.ipynb) | California housing : régression linéaire avec autograd, puis avec l'API de haut niveau, MLP et mini-lots | standardisation par tenseurs, vecteurs colonnes et piège de la diffusion, reproductibilité, `nn.Linear`, `nn.Parameter`, `parameters()`, crochets (*hooks*), `optim.SGD`, `nn.MSELoss`, critère, `nn.Sequential`, `TensorDataset`, `DataLoader`, `model.train()` / `eval()`, `pin_memory`, `non_blocking`, `num_workers`, `persistent_workers`, petit contre gros modèle sur GPU |
| [Cours 4 : évaluation et modèles sur mesure](ch10_cours_4_evaluation_et_modeles_sur_mesure.ipynb) | Mesurer correctement, suivre l'apprentissage, sortir des piles de couches | fonction `evaluate`, RMSE par lots et inégalité de Jensen, TorchMetrics (`reset` / `update` / `compute`, `MetricCollection`), courbes d'apprentissage, surapprentissage, `nn.Module` sur mesure, Wide & Deep, `torch.nn.functional`, `nn.ModuleList`, entrées multiples (`*`, `**`, `Dataset` à dictionnaire), sorties multiples et perte auxiliaire |
| [Cours 5 : un classifieur d'images Fashion-MNIST](ch10_cours_5_classification_images.ipynb) | Classification multiclasse d'images avec un MLP sur GPU | TorchVision, `transform`, `ToTensor()`, `random_split`, canal en premier, `nn.Flatten`, logits, `nn.CrossEntropyLoss` et log-sum-exp, `NLLLoss`, `BCEWithLogitsLoss`, `BCELoss`, multi-étiquette, `Accuracy`, CPU contre GPU, courbes d'apprentissage, `argmax`, `F.softmax`, `topk`, `label_smoothing`, matrice de confusion, erreurs les plus confiantes, classes déséquilibrées et `weight` |
| [Cours 6 : Optuna, sauvegarde et TorchScript](ch10_cours_6_reglage_et_sauvegarde.ipynb) | Régler les hyperparamètres, puis sauvegarder et optimiser le modèle | échelle log, Skorch, Optuna (`Trial`, `suggest_*`, `Study`, `optimize`), TPE contre recherche aléatoire, `functools.partial`, `MedianPruner`, `TrialPruned`, stockage SQL, modèle final et jeu de test, `torch.save` / `torch.load`, risques de pickle, `state_dict`, tampons, `weights_only`, points de contrôle, TorchScript (`trace`, `script`, `optimize_for_inference`, `save` / `jit.load`), ONNX |

## Exercices

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 5](ch10_exercices_01-05.ipynb) | Ce que PyTorch ajoute à NumPy ; `exp()` contre `exp_()` (mémoire GPU) ; deux façons de créer un tenseur sur GPU ; calculer sans autograd (`no_grad`, `detach`, `inference_mode`) ; prévoir les `RuntimeError` des opérations en place |
| [Exercices 6 à 10](ch10_exercices_06-10.ipynb) | Formes d'un `Linear(100, 200)` ; étapes de la boucle d'entraînement (et ce que coûte l'oubli de chacune) ; optimiseur créé après `model.to()` ; options de `DataLoader` pour le GPU ; choix d'une perte de classification (gradients, multi-étiquette) |
| [Exercices 11 à 15](ch10_exercices_11-15.ipynb) | `train()` / `eval()` avec dropout et normalisation par lots ; `trace` contre `script` ; gradient de $\sin(x^2 y)$ ; module `Dense` de deux façons ; **MLP sur CoverType réglé par Optuna (objectif 93 %)** |

## Compléments

| Notebook | Contenu |
|---|---|
| [Compléments](ch10_complements_2025.ipynb) | Évolutions récentes : `torch.compile()` (Dynamo, TorchInductor, Triton), TorchScript en maintenance, `torch.load()` sûr par défaut et safetensors, transformations v2 de TorchVision, Keras 3 multi-moteur |

Les cours 1, 3, 5 et 6 et les exercices utilisent le GPU s'il est disponible (le code
fonctionne aussi sur CPU, plus lentement) ; chaque notebook s'exécute en quelques minutes au
plus.
