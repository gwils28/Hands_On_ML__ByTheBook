# Annexe B - Précision mixte et quantification (*Mixed Precision and Quantization*)

Notebooks d'accompagnement de l'annexe B de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Comment faire tenir un modèle dans moins de mémoire, le faire tourner plus
vite et l'entraîner sur un petit GPU ? On démonte les formats flottants bit à bit (fp32, fp16,
bf16, fp8) et entiers, on observe les pièges des 16 bits (sous-dépassement, dépassement,
absorption) et on les répare avec l'entraînement en précision mixte (`autocast`, `GradScaler`).
On construit ensuite la quantification linéaire (affine et symétrique, par tenseur, par canal,
par groupe), on quantifie des modèles entiers avec `torch.ao` (dynamique, statique, QAT), puis
de vrais LLM avec bitsandbytes (LLM.int8(), NF4), on réimplémente GPTQ et AWQ, on affine un LLM
en QLoRA, et l'on termine par l'élagage, la fusion de couches, le rang faible et la distillation.
Les implémentations « à la main » (décodage et encodage des formats flottants, empaquetage 4 bits
et ternaire, quantification affine / symétrique / par groupe, code NF4, LLM.int8() simplifié, STE,
GPTQ, AWQ, facteur d'échelle dynamique, SVD tronquée, fusion BN) sont dans le module
[`homl/annexeB_quantification.py`](../../homl/annexeB_quantification.py), testé par
[`tests/test_annexeB.py`](../../tests/test_annexeB.py).

Prérequis : chapitres 10 à 12 (PyTorch, entraînement, CNN) et 15 (transformers, GPT-2, LoRA,
perplexité).

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : les nombres en machine](annexeB_cours_1_formats_flottants.ipynb) | Pourquoi la taille des nombres compte, fp32 démonté bit à bit, fp16 / bf16 / fp8 comparés (plage et précision), tous les nombres d'un format 8 bits, entiers et empaquetage, pièges des 16 bits sur de vrais gradients, conversion d'un modèle en demi-précision | budget mémoire (16 octets par paramètre avec Adam), IEEE 754, signe / exposant biaisé / fraction, significande, sous-normaux, ±0, infini, NaN, epsilon machine, ulp, E4M3 / E5M2, int8 / uint8 / int4, 2 poids par octet, ternaire en base 3 (1,6 bit), sous-dépassement, dépassement, plage dynamique, absorption (123 + 0,045), `half()`, `dtype`, `set_default_dtype` |
| [Cours 2 : l'entraînement en précision mixte](annexeB_cours_2_precision_mixte.ipynb) | Échec d'un entraînement tout en 16 bits, facteur d'échelle de la perte, algorithme de la précision mixte écrit à la main, `autocast` et `GradScaler`, mesures de temps et de mémoire sur GPU, bf16 contre fp16 | mises à jour absorbées, *loss scaling*, fenêtre de bons facteurs, copie maîtresse fp32, opérations promues en fp32, facteur dynamique (recul x0,5, croissance x2), pas sautés, *tensor cores*, téraflops, pic mémoire, TF32, `fp16=True` / `bf16=True` |
| [Cours 3 : la quantification linéaire](annexeB_cours_3_quantification_lineaire.ipynb) | Quantification affine et symétrique sur des exemples et sur les poids et activations de GPT-2, granularité, valeurs aberrantes, bruit de quantification et perplexité | échelle, zéro-point, 0 exact, déquantification, `quantize_per_tensor`, `quantize_per_channel`, *absmax*, symétrique restreinte / non restreinte, par tenseur / canal / groupe, bits par poids réels, écrêtage optimal, SQNR (6 dB par bit), accumulation avec la profondeur, fausse quantification |
| [Cours 4 : PTQ et QAT avec torch.ao](annexeB_cours_4_ptq_et_qat.ipynb) | Moteurs de quantification, quantification dynamique d'un MLP (refaite à la main), quantification statique d'un CNN avec calibration et observateurs, estimateur *straight-through*, QAT jusqu'à 2 bits, déploiement | FBGEMM / x86 / QNNPACK, `quantize_dynamic`, `reduce_range`, `QuantStub` / `DeQuantStub`, `fuse_modules`, `qconfig`, `prepare` / `convert`, MinMax / MovingAverage / Histogram, `prepare_qat`, STE, ExecuTorch, ONNX Runtime, TFLite, TVM, TorchAO |
| [Cours 5 : quantifier les LLM](annexeB_cours_5_quantification_des_llm.ipynb) | NF4 reconstruit à la main et comparé à bitsandbytes, activations aberrantes et LLM.int8(), Qwen2.5-0.5B chargé en bf16 / int8 / NF4 / FP4 (mémoire, perplexité, vitesse), GPTQ et AWQ réimplémentés sur une vraie couche, modèles pré-quantifiés et GGUF | quantiles de la loi normale, quantification par blocs, double quantification, quantification vecteur par vecteur, décomposition en précision mixte, `BitsAndBytesConfig`, `Linear8bitLt`, `Linear4bit`, `bnb_4bit_compute_dtype`, hessienne $2X^\top X$, compensation d'erreur, calibration, poids saillants, mise à l'échelle par canal, *weight-only*, Q4_K_M, `revision`, `gguf_file` |
| [Cours 6 : QLoRA et autres compressions](annexeB_cours_6_qlora_et_compression.ipynb) | Optimiseurs 8 bits, budget mémoire et principe de QLoRA, QLoRA contre LoRA sur SmolLM2-360M, élagage, fusion de couches, rang faible, distillation | `AdamW8bit`, `PagedAdamW8bit`, mémoire unifiée, `prepare_model_for_kbit_training`, *checkpointing*, `torch.nn.utils.prune`, élagage structuré / non structuré, fusion Linear + BatchNorm, SVD tronquée, Eckart-Young, enseignant / élève, cibles douces, température, partage de poids |

## Exercices

L'annexe du livre n'a pas d'exercices : ceux-ci ont été conçus pour ce dépôt.

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 6](annexeB_exercices_01-06.ipynb) | Budget mémoire d'un modèle de 7 milliards de paramètres ; **encoder un nombre en fp16 à la main** ; quand bf16 bloque l'apprentissage (copie maîtresse, sommation de Kahan) ; **un facteur d'échelle dynamique écrit à la main** ; affine ou symétrique ? ; **empaqueter des poids 4 bits et ternaires** |
| [Exercices 7 à 12](annexeB_exercices_07-12.ipynb) | **Choisir la taille des groupes** (perplexité de GPT-2) ; statique ou dynamique, quand la calibration trompe ; **des poids ternaires grâce à la QAT** ; LLM.int8(), jusqu'où baisser le seuil ? ; **GPTQ face à la recherche exhaustive** ; **combiner rang faible et quantification** |

Les cours 2, 5 et 6 utilisent un GPU (bitsandbytes fonctionne sur les GPU Nvidia, y compris
l'architecture Blackwell utilisée ici) ; les autres notebooks s'exécutent sur CPU.
