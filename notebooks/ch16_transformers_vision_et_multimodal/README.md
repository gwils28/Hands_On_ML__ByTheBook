# Chapitre 16 - Transformers pour la vision et transformers multimodaux (*Vision and Multimodal Transformers*)

Notebooks d'accompagnement du chapitre 16 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Après les transformers de texte du chapitre 15, on leur ouvre les yeux :
d'abord les transformers de vision (ViT, DeiT, PVT, Swin, DINO et l'auto-supervision), puis les
transformers multimodaux qui mêlent texte, images, vidéo ou son (VideoBERT, ViLBERT, CLIP,
DALL·E, Perceiver, Flamingo, BLIP-2). Les implémentations à la main du chapitre (découpage en
patchs, petit ViT avec jeton de distillation, coûts d'attention et masques de Swin, pertes de
DINO et de CLIP, encodage de Fourier et petit Perceiver, attention croisée à porte de
Flamingo, k-moyennes hiérarchiques, propagation et affichage des cartes d'attention) sont dans
le module [`homl/ch16_vision_multimodal.py`](../../homl/ch16_vision_multimodal.py), testé par
[`tests/test_ch16.py`](../../tests/test_ch16.py).

Toutes les images utilisées sont libres de droits : jeux de données CIFAR-10, Fashion-MNIST et
Flowers102 (TorchVision), Oxford-IIIT Pet et un extrait de Food-101 (Hub Hugging Face), et les
deux images d'exemple de Scikit-Learn.

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : de l'attention visuelle au ViT](ch16_cours_1_attention_visuelle_et_vit.ipynb) | Les ancêtres du ViT, puis le ViT écrit à la main | carte du chapitre, attention visuelle (*Show, Attend and Tell*), requête et carte d'attention, explicabilité, occlusion, LIME, DETR, requêtes d'objets, appariement hongrois, découpage en patchs, $L = HW/P^2$, plongement des patchs = convolution de pas $P$, filtres de plongement, jeton `[CLS]`, positions apprises, encodeur pré-normalisé, ViT-B/16 (86 M de paramètres), biais inductif, champ récepteur |
| [Cours 2 : entraîner un petit ViT](ch16_cours_2_entrainer_un_vit.ipynb) | Un ViT-Mini entraîné de zéro sur CIFAR-10 face à un CNN de même taille | patchs 4 x 4, AdamW, échauffement et cosinus, augmentation, comparaison à budget égal, biais inductif mesuré (5 000 contre 50 000 images), similarité des plongements positionnels appris, distance d'attention moyenne, têtes locales et globales, propagation de l'attention (*rollout*) |
| [Cours 3 : réutiliser et affiner un ViT pré-entraîné](ch16_cours_3_vit_pre_entraine.ipynb) | ViT du Hub Hugging Face : prédiction, sonde linéaire et réglage fin sur Flowers102 | *pipeline* `image-classification`, `AutoImageProcessor`, normalisation dans [-1, 1], `do_convert_rgb`, sonde linéaire, `ViTForImageClassification` et tête neuve, fonction d'assemblage, `Trainer`, `remove_unused_columns=False`, analyse des erreurs, `output_attentions`, `attn_implementation="eager"` |
| [Cours 4 : DeiT, PVT et Swin](ch16_cours_4_deit_pvt_swin.ipynb) | Des ViT plus économes en données, puis hiérarchiques et rapides | distillation, jeton `[DIST]`, distillation dure et douce, DeiT-Mini sur CIFAR-10, `[CLS]` contre `[DIST]` dans un vrai DeiT, prédiction dense, pyramide de PVT, attention à réduction spatiale, attention par fenêtres (W-MSA), coût linéaire, masque bloc-diagonal, fenêtres décalées (SW-MSA), roulement cyclique et masque, Swin v2, cartes multi-échelles d'un Swin pré-entraîné |
| [Cours 5 : DINO et l'auto-supervision](ch16_cours_5_dino_et_auto_supervision.ipynb) | Apprendre des représentations visuelles sans étiquettes | auto-distillation, enseignant à momentum (EMA), vues globales et locales, effondrement, centrage, affûtage, information mutuelle, cartes d'attention de DINO, plus proche centroïde, $k$-NN, ACP des plongements de patchs, DINOv2, BEiT, MAE et masquage à 75 %, EVA, *model soups*, I-JEPA, panorama des autres modèles de vision |
| [Cours 6 : de VideoBERT à ViLBERT](ch16_cours_6_multimodal_videobert_vilbert.ipynb) | Les défis du multimodal et les premiers transformers multimodaux | hétérogénéité des modalités, fusion, alignement, ancrage visuel, un flux contre deux flux, VideoBERT, S3D, k-moyennes hiérarchiques, vocabulaire visuel, alignement linguistico-visuel, classification d'actions zéro-shot, ViLBERT, co-attention, encodage spatial 5D, jeton `[IMG]`, produit terme à terme |
| [Cours 7 : CLIP](ch16_cours_7_clip.ipynb) | Aligner images et textes par apprentissage contrastif | double encodeur, vecteurs aléatoires presque orthogonaux, perte InfoNCE, température apprise, taille de lot, mini-CLIP entraîné de zéro, classification zéro-shot, ingénierie de prompt, `get_image_features` / `get_text_features`, `logit_scale`, matrice de similarité, recherche d'images par texte et par image, zéro-shot contre sonde linéaire |
| [Cours 8 : DALL·E, Perceiver, Flamingo, BLIP-2](ch16_cours_8_generation_perceiver_flamingo_blip.ipynb) | Génération d'images, goulot latent, VLM à modèles gelés, légendes, panorama | jetons visuels (dVAE, quantification vectorielle), GPT texte puis image, DALL·E 2 et 3, diffusion conditionnée, guidage sans classifieur, Perceiver, encodage de Fourier, goulot latent, TinyPerceiver sur les pixels, Perceiver IO et requêtes de sortie, Perceiver AR, Flamingo, Resampler, porte $\tanh(\alpha)$, masque image-texte, BLIP, CapFilt, BLIP-2, Q-Former et ses trois masques, légendes avec BLIP, autres modèles multimodaux, modèles commerciaux par API |

## Exercices

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 7](ch16_exercices_01-07.ipynb) | L'architecture du ViT et la famille ViT-Ti à ViT-H ; usages et limites des ViT ordinaires (coût mesuré selon la résolution) ; DeiT et la généralisation de la distillation (CNN distillé dans un MLP) ; les ViT hiérarchiques ; PVT et Swin face aux hautes résolutions (propagation de l'information à travers les fenêtres décalées) ; DINO, DINOv2 et quand l'utiliser (ACP des patchs de DINO et DINOv2) ; JEPA (prédire des représentations plutôt que des pixels) |
| [Exercices 8 à 14](ch16_exercices_08-14.ipynb) | Modèles et tâches multimodales ; fusion et alignement (alignement mot-région avec CLIP) ; une ligne par grand modèle ; coût d'un Perceiver IO quand on double entrées et sorties (mesuré) ; **ViT affiné sur Food-101 contre CLIP zéro-shot** ; **moteur de recherche de photos avec CLIP** ; **légendes automatiques de photos avec BLIP** |

Les notebooks 1 et 6 et les exercices 1 à 7 s'exécutent sur CPU en moins d'une minute ; les
autres utilisent le GPU (5 à 12 minutes chacun sur un GPU de portable de 8 Go partagé).
