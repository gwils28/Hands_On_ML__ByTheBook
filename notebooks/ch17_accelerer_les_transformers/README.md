# Chapitre 17 - Accélérer les transformers (*Speeding Up Transformers*)

Notebooks d'accompagnement du chapitre 17 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Ce chapitre est **publié uniquement en ligne** (homl.info) : le livre
imprimé n'en contient que l'introduction, qui annonce le programme. Les notebooks suivent ce
plan, avec nos propres explications, implémentations et mesures : accélérer le **décodage**
(cache clé/valeur, décodage spéculatif, génération parallèle), accélérer l'**attention
multi-tête** (attention creuse et fenêtrée, attention approchée et linéaire, partage des
projections MQA/GQA, FlashAttention), le **mélange d'experts** pour les modèles gigantesques,
puis **entraîner efficacement** (PEFT et LoRA, recalcul des activations, empaquetage de
séquences, accumulation de gradient, parallélismes). La réduction de la précision et la
quantification sont traitées dans l'annexe B. Les implémentations « à la main » (mini-décodeur
avec cache KV et GQA, décodage spéculatif glouton et par échantillonnage, masques creux,
attention linéaire et Performer, attention par tuiles avec softmax en ligne, routeur top-k,
pertes d'équilibrage, couche MoE en boucle et par tampons, LoRA, empaquetage, mémoire ZeRO, calendriers de pipeline) sont
dans le module [`homl/ch17_acceleration.py`](../../homl/ch17_acceleration.py), testé par
[`tests/test_ch17.py`](../../tests/test_ch17.py).

Prérequis : le chapitre 15 ([`ch15_transformers_nlp_et_chatbots`](../ch15_transformers_nlp_et_chatbots/)),
en particulier les cours 5 (décodeurs, premier contact avec le cache KV) et 7 (LoRA, `peft`).

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : accélérer le décodage](ch17_cours_1_accelerer_le_decodage.ipynb) | Pourquoi la génération est lente, le cache KV construit à la main puis mesuré sur GPT-2, le décodage spéculatif (glouton puis par échantillonnage) avec SmolLM2-135M comme brouillon et SmolLM2-360M comme cible, génération parallèle | décodage limité par la mémoire, intensité arithmétique, cache clé/valeur, `past_key_values`, `DynamicCache`, taille du cache, brouillon et cible, taux d'acceptation, acceptation-rejet $\min(1, p/q)$, loi résiduelle, jetons par tour, accélération théorique et mesurée, `assistant_model`, regroupement continu, PagedAttention, Medusa, prédiction multi-jetons, décodage de Jacobi, modèles par diffusion, *prompt lookup decoding* |
| [Cours 2 : accélérer l'attention multi-tête](ch17_cours_2_accelerer_l_attention.ipynb) | Coût quadratique, masques creux visualisés et champ récepteur, fenêtre glissante imposée à GPT-2 (puits d'attention), attention linéaire et Performer, MQA/GQA (caches de vrais modèles, vitesse de décodage), FlashAttention par tuiles, `scaled_dot_product_attention` mesurée | FLOP et mémoire de l'attention, fenêtre glissante, dilatée, à pas, Longformer, BigBird, puits d'attention, masque 4D, noyaux, associativité, ELU + 1, caractéristiques aléatoires, Linformer, Reformer, RNN à état matriciel, MQA, GQA, `enable_gqa`, MLA, HBM et SRAM, softmax en ligne, tuiles sautées, `sdpa_kernel`, eager contre sdpa |
| [Cours 3 : le mélange d'experts](ch17_cours_3_melange_d_experts.ipynb) | Paramètres totaux et actifs, routeur top-k sur un problème jouet, effondrement du routage et perte d'équilibrage, capacité des experts, petit modèle de langue MoE (implémentation par tampons) comparé à trois modèles denses, spécialisation des experts, parallélisme d'experts | calcul conditionnel, experts, routeur, top-k, *noisy gating*, perte d'équilibrage $E\sum f_e P_e$, perte z, facteur de capacité, jetons abandonnés, *expert choice*, `BatchedMoELayer`, MoE de caractères sur WikiText-2, all-to-all, experts fins et partagés, *sparse upcycling* |
| [Cours 4 : entraîner efficacement](ch17_cours_4_entrainer_efficacement.ipynb) | Famille PEFT et comptage LoRA, affinage de SmolLM2-135M sur IMDb (LoRA contre affinage complet, fusion), recalcul des activations mesuré, empaquetage de séquences (masque bloc-diagonal, débit), accumulation de gradient et son piège, parallélismes de données, de tenseurs, de pipeline et FSDP | adaptateurs, *prompt tuning*, *prefix tuning*, LoRA, rang, $\alpha/r$, `inject_lora`, `merge_lora`, `peft`, `checkpoint_sequential`, `gradient_checkpointing_enable`, $O(\sqrt n)$, *bin packing*, `position_ids`, contamination croisée, micro-lots, normalisation par jeton, all-reduce, Megatron, GPipe, 1F1B, bulle, ZeRO 1-2-3, FSDP, parallélisme 3D |

## Exercices

Le livre ne propose pas d'exercices pour ce chapitre : ces douze exercices sont les nôtres.

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 6](ch17_exercices_01-06.ipynb) | Pourquoi pas de cache KV pour un encodeur ; quand le cache dépasse les poids ; choisir $\gamma$ au décodage spéculatif ; l'exactitude du décodage spéculatif (loi jointe vérifiée) ; champ récepteur d'une attention fenêtrée et dilatée ; l'attention linéaire causale est un RNN |
| [Exercices 7 à 12](ch17_exercices_07-12.ipynb) | Softmax en ligne en float16 et intensité arithmétique de FlashAttention ; **convertir GPT-2 en GQA** en moyennant ses têtes ; paramètres de Mixtral et effet de $k$ ; LoRA : rang, initialisation de B, fusion ; accumulation de gradient et BatchNorm ; choisir une stratégie de parallélisme pour 13 milliards de paramètres |

## Exécution

Les quatre cours utilisent le GPU (8 Go suffisent, moins de 2,5 Go par notebook) et durent de
1 à 7 minutes chacun ; les deux notebooks d'exercices tournent sur CPU en moins de 2 minutes.
Les modèles sont petits (GPT-2, SmolLM2-135M et 360M, Qwen2.5-0.5B pour la mesure de son
cache) et les entraînements courts (300 pas d'affinage LoRA sur IMDb, 2 000 pas pour les
modèles de langue de caractères) ; les notebooks indiquent les configurations typiques à
pleine échelle (cibles de 7 à 70 milliards de paramètres, MoE comme Mixtral, entraînements
multi-GPU). Les temps et la mémoire mesurés dépendent du matériel : sur un GPU partagé, les
mesures du décodage spéculatif en particulier sont bruitées.
