# Chapitre 12 - Vision par ordinateur avec des réseaux convolutifs (*Deep Computer Vision Using Convolutional Neural Networks*)

Notebooks d'accompagnement du chapitre 12 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Des champs récepteurs du cortex visuel aux détecteurs et segmenteurs
modernes : couches de convolution et de pooling, grandes architectures (LeNet-5, AlexNet,
GoogLeNet, VGG, ResNet, Xception, SENet, EfficientNet, ConvNeXt), modèles pré-entraînés et
transfert d'apprentissage, localisation, détection, suivi et segmentation. La convolution, le
pooling, la convolution transposée, l'IoU (et GIoU, CIoU), la NMS et la mAP sont implémentés à la
main en NumPy (module [`homl/ch12_cnn.py`](../../homl/ch12_cnn.py), testé par
[`tests/test_ch12.py`](../../tests/test_ch12.py)) puis comparés à PyTorch, TorchVision et
TorchMetrics.

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : du cortex visuel aux couches de convolution](ch12_cours_1_couches_de_convolution.ipynb) | Pourquoi les CNN, comment une couche de convolution calcule, et ce qu'elle coûte | champs récepteurs locaux, sélectivité à l'orientation (Gabor), connexions partielles et partage des poids, zero padding, stride, taille de sortie, filtres et cartes de caractéristiques, Sobel, équation 12-1, corrélation croisée, convolution à la main (boucles, im2col) contre `F.conv2d`, `nn.Conv2d`, padding « valid » / « same », forme des poids, initialisation, nécessité de l'activation, paramètres / multiplications / mémoire |
| [Cours 2 : le pooling et un premier CNN complet](ch12_cours_2_pooling_et_premier_cnn.ipynb) | Sous-échantillonner, assembler un CNN, l'entraîner sur Fashion-MNIST et regarder ce qu'il a appris | max pooling à la main, invariance aux petites translations (démontrée), équivariance, pooling moyen, pooling en profondeur (`DepthPool`, invariance à la rotation), pooling moyen global, architecture typique, deux 3 x 3 contre un 5 x 5, `nn.LazyLinear`, CNN contre MLP (exactitude, robustesse aux décalages), filtres et cartes d'activation, *hooks* |
| [Cours 3 : les grandes architectures de CNN](ch12_cours_3_architectures_cnn.ipynb) | L'histoire des gagnants d'ImageNet et leurs idées clés | ILSVRC et erreur top-5, LeNet-5, AlexNet, augmentation de données, LRN, TTA, GoogLeNet et module inception, convolutions 1 x 1 goulots, VGGNet, ResNet et apprentissage résiduel (gradients à l'initialisation), unités goulots, profondeur stochastique, Xception et convolutions séparables (`groups`), SENet et bloc SE (MobileNetV3), ResNeXt, DenseNet, MobileNet, CSPNet, EfficientNet et redimensionnement composé, ConvNeXt, choix d'une architecture |
| [Cours 4 : la mémoire du GPU et un ResNet-34 fait main](ch12_cours_4_memoire_et_resnet34.ipynb) | Où part la mémoire, comment l'économiser, et un ResNet-34 codé puis entraîné | mémoire à l'inférence et à l'entraînement (mesures GPU), accumulation de gradients, 16 bits, *checkpointing* des activations, RevNets (couches réversibles), `ResidualUnit` et `ResNet34`, ResNet-34 réduit sur CIFAR-10 (environ 90 %), réseau ordinaire contre réseau résiduel |
| [Cours 5 : modèles pré-entraînés et transfert d'apprentissage](ch12_cours_5_modeles_pre_entraines.ipynb) | Classer avec un modèle de TorchVision, puis le réutiliser pour 102 espèces de fleurs | poids pré-entraînés, `weights.transforms()`, `weights.meta`, top-k, filtres d'AlexNet et de ResNet-34, cartes d'activation par étage, Flowers102, remplacement de la tête, gel, extraction de caractéristiques, augmentation, dégel et taux différenciés, analyse des erreurs |
| [Cours 6 : localisation et détection d'objets](ch12_cours_6_localisation_et_detection.ipynb) | Du « quoi » au « où » : boîtes, détection, évaluation et suivi | formats de boîtes, tête de localisation, `BoundingBoxes` et transformations v2, IoU / GIoU / CIoU (et optimisation d'une boîte), score d'objet, fenêtre glissante, NMS à la main, réseaux entièrement convolutifs (équivalence exacte), YOLO (encodage des cibles), Faster R-CNN, SSD, RetinaNet et perte focale, FCOS, AP et mAP (à la main contre TorchMetrics, sur Penn-Fudan), DeepSORT (Kalman, algorithme hongrois) |
| [Cours 7 : segmentation sémantique et segmentation d'instance](ch12_cours_7_segmentation.ipynb) | Une classe par pixel, puis un masque par objet | perte de résolution, convolution transposée à la main, noyau bilinéaire, `nn.Conv1d`, `nn.Conv3d`, convolution à trous, FCN-32s / 16s / 8s et connexions de saut, FCN-ResNet50 pré-entraîné, Mask R-CNN |

## Exercices

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 5](ch12_exercices_01-05.ipynb) | Avantages d'un CNN sur un réseau dense (expérience à budget de données variable) ; paramètres et mémoire d'un CNN à 3 couches ; cinq parades à un manque de mémoire GPU ; max pooling contre convolution de même stride ; innovations d'AlexNet à ConvNeXt |
| [Exercices 6 à 10](ch12_exercices_06-10.ipynb) | Réseau entièrement convolutif (conversion d'un CNN MNIST qui lit une bande de chiffres) ; difficulté de la segmentation (borne d'IoU selon le stride) ; **un CNN de zéro à plus de 99,5 % sur MNIST** ; **transfert d'apprentissage complet** (fourmis et abeilles) ; **réglage fin de Mask R-CNN** sur Penn-Fudan (tutoriel PyTorch) |

## Compléments

| Notebook | Contenu |
|---|---|
| [Compléments](ch12_complements_2025.ipynb) | Place des CNN face aux Transformers, YOLO récents (v9 et suivants) et bibliothèque Ultralytics (détection, suivi BoT-SORT), coût de la NMS, évolutions récentes de TorchVision (noms de classes de Flowers102, `clamping_mode` des boîtes) |

Les cours 1, 3, 6 et 7, les exercices 1 à 5 et les compléments s'exécutent sur CPU ; les cours
2, 4 et 5 et les exercices 6 à 10 utilisent le GPU (chacun en quelques minutes). Configurations
réduites par rapport au livre : ConvNeXt-Tiny au lieu de ConvNeXt-Base pour le transfert, ResNet-34
à largeurs divisées par 2 sur CIFAR-10 au lieu d'ImageNet.
