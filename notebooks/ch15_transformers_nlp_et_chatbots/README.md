# Chapitre 15 - Les transformers pour le traitement du langage et les chatbots

Notebooks d'accompagnement du chapitre 15 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron), *Transformers for Natural Language Processing and Chatbots*. On ouvre
l'architecture du Transformer (attention par produit scalaire, attention multi-tête, encodages
positionnels, blocs encodeur et décodeur), on l'entraîne sur une tâche jouet puis sur une
traduction anglais-espagnol, avant de parcourir les trois familles de modèles : les encodeurs
(BERT et sa descendance), les décodeurs (GPT, génération et décodage) et les encodeurs-décodeurs
(T5, BART). La seconde moitié construit un chatbot : prompts, outils, RAG, génération structurée,
MCP, puis affinage SFT et DPO avec LoRA. Les implémentations « à la main » (attention, multi-tête,
positions, blocs, petit transformer, masques, top-k / top-p, recherche en faisceau, masquage MLM,
distillation, perte DPO, LoRA) sont dans le module
[`homl/ch15_transformers.py`](../../homl/ch15_transformers.py), testé par
[`tests/test_ch15.py`](../../tests/test_ch15.py).

Le chapitre 14 ([`ch14_nlp_rnn_et_attention`](../ch14_nlp_rnn_et_attention/)) introduit la
tokenisation, l'encodeur-décodeur à RNN et l'attention de Luong, utilisés ici comme prérequis.

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : l'attention et les encodages positionnels](ch15_cours_1_attention_et_positions.ipynb) | Le Transformer vu de loin, l'attention pas à pas avec ses matrices, le facteur $1/\sqrt{d_k}$, les masques, l'attention multi-tête construite à la main, les encodages positionnels | encodeur-décodeur sans récurrence, plongements contextualisés, requêtes / clés / valeurs, attention par produit scalaire mis à l'échelle, softmax par ligne, saturation, masque de remplissage, masque causal, $-\infty$ avant la softmax, têtes, `split_heads`, `nn.MultiheadAttention`, équivariance par permutation, encodages appris et sinusoïdaux, positions relatives (RPB, RoPE, ALiBi) |
| [Cours 2 : le Transformer complet, de la tâche jouet à la traduction](ch15_cours_2_transformer_complet.ipynb) | Blocs encodeur et décodeur vérifiés contre PyTorch, architecture complète, entraînement sur « inverser une séquence » puis traduction anglais-espagnol, cartes d'attention croisée | post-LN, FFN en goulot inversé, raccourcis, attention croisée, mémoire, `nn.Transformer`, 65 M de paramètres, *teacher forcing*, `ignore_index`, décodage glouton, BPE niveau octet, lissage des étiquettes, alignement source-cible, libération de la mémoire GPU |
| [Cours 3 : BERT, l'encodeur qui comprend](ch15_cours_3_bert.ipynb) | Les trois masques des trois familles, l'architecture de BERT, le préentraînement MLM (dont un mini-BERT), de vraies cartes d'attention, l'affinage de DistilBERT, NER, NLI et questions-réponses | attention bidirectionnelle, `[CLS]`, `[SEP]`, plongements de segment, pré-LN et post-LN, MLM 80 / 10 / 10, NSP, `DataCollatorForLanguageModeling`, `Trainer`, `fill-mask`, `output_attentions`, têtes spécialisées, tête de classification, plongements gelés contre affinage, classification de jetons, paires de phrases, scores de début et de fin |
| [Cours 4 : la famille des encodeurs](ch15_cours_4_famille_des_encodeurs.ipynb) | Plongements de phrases avec SBERT, recherche sémantique et regroupement, RoBERTa, DistilBERT, ALBERT, ELECTRA, DeBERTa, la ménagerie du Hub | similarité cosinus, *mean pooling*, STS, recherche sémantique, reclassement, k-moyennes, UMAP, ARI, bases vectorielles, masquage dynamique, distillation, température, savoir sombre, plongements factorisés, partage des poids, SOP, détection de jetons remplacés, positions relatives, attention démêlée, modèles compressés, adaptateurs |
| [Cours 5 : les décodeurs, GPT et l'art de générer du texte](ch15_cours_5_decodeurs_et_generation.ipynb) | GPT-1 et GPT-2, probabilités et attention causale, stratégies de décodage comparées, cache KV, apprentissage zéro-shot et en contexte, modèles plus gros | prédiction du jeton suivant, `MiniGPT`, affinage de GPT-1, `AutoModelForCausalLM`, `device_map`, `dtype`, glouton, échantillonnage, température, top-k, top-p, recherche en faisceau, diversité contre vraisemblance, cache clé-valeur, ZSL, OSL, FSL, ICL, loi d'échelle, modèles à accès contrôlé, jetons d'accès, mémoire des poids |
| [Cours 6 : du modèle de langue au chatbot, prompts, outils et RAG](ch15_cours_6_chatbots_prompts_et_outils.ipynb) | Bob le chatbot à partir d'un modèle de base, ingénierie des prompts mesurée (CoT, auto-cohérence), modèles instruct et gabarits, appel d'outils, RAG, génération structurée, MCP | balises de rôle, contexte, chaînage de prompts, chaîne de pensée, CoT-SC, ToT, débat multi-agents, hallucinations, *chat template*, message système, *jailbreak*, orchestrateur, calculatrice, appel de fonctions, recherche web, mémoire, agents, RAG, `LogitsProcessor`, hôte / client / serveur MCP, LangChain, Ollama, llama.cpp |
| [Cours 7 : affiner un chatbot, SFT, LoRA, RLHF et DPO](ch15_cours_7_affiner_un_chatbot.ipynb) | Les étapes de fabrication d'un chatbot, SFT avec masquage de la perte, LoRA à la main puis avec `peft`, RLHF et sa laisse KL, DPO écrite à la main sur hh-rlhf | modèle de base, modèle de fondation, instruct, Alpaca, balises Human / Assistant, perte sur la réponse, rang faible, `LoraConfig`, `merge_and_unload`, modèle de récompense, PPO, pénalité KL, piratage de la récompense, politique optimale, DPO, log-probabilités de séquence, `torch.gather`, référence gelée, `disable_adapter`, TRL |
| [Cours 8 : les modèles encodeur-décodeur et la galaxie des transformers](ch15_cours_8_encodeurs_decodeurs_et_galaxie.ipynb) | T5 et le texte vers texte, attention croisée d'un vrai modèle, corruption de segments, mT5, ByT5, FLAN-T5, UL2, BART, carte des transformers de 2017 à 2025 | préfixes de tâche, `AutoModelForSeq2SeqLM`, `cross_attentions`, sentinelles, octets contre jetons, instruction tuning, débruitage, mBART, poids ouverts et modèles propriétaires, mélange d'experts, choisir une famille |

## Exercices

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 5](ch15_exercices_01-05.ipynb) | La couche la plus importante (ablation des attentions d'un petit transformer) ; pourquoi des encodages positionnels (entraînement sans positions) ; quelle famille pour quelle tâche (coût de génération d'un encodeur) ; le MLM de BERT (test à trous sur WikiText-2) ; quatre variantes de BERT (taille et vitesse comparées) |
| [Exercices 6 à 10](ch15_exercices_06-10.ipynb) | La prédiction du jeton suivant (**mini-GPT préentraîné sur Shakespeare**) ; les arguments de `generate()` mesurés ; cinq techniques de prompt (classification IMDb) ; les étapes d'un chatbot (base contre Instruct face à une demande dangereuse) ; un chatbot avec calculatrice |
| [Exercices 11 à 15](ch15_exercices_11-15.ipynb) | MCP (échange JSON-RPC simulé) ; **affiner BERT sur IMDb** ; **affiner GPT-2 sur Shakespeare** ; **recherche sémantique dans Wikipedia Movie Plots** avec SBERT ; **chatbot expert en cinéma avec RAG** |

## Exécution

Les cours 1 et 8 et les exercices 1 à 10 s'exécutent sur CPU ; les autres notebooks utilisent le
GPU (8 Go suffisent) et durent chacun moins de 15 minutes. Les modèles sont petits (DistilBERT,
BERT-base, GPT-2, T5-small, FLAN-T5-small, SmolLM2-360M, Qwen2.5 de 0,5 à 1,5 milliard de
paramètres) et les jeux de données réduits ; chaque notebook rappelle la configuration du livre
(Mistral-7B, Alpaca complet, IMDb complet, 20 époques de traduction...) et l'ordre de grandeur du
résultat attendu à pleine échelle.
