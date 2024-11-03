# Chapitre 14 - Traitement du langage avec des RNN et l'attention (*Natural Language Processing with RNNs and Attention*)

Notebooks d'accompagnement du chapitre 14 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Trois grandes étapes : un char-RNN qui génère du « Shakespeare »,
l'analyse de sentiment sur IMDb (tokenisation en sous-mots, embeddings appris puis
pré-entraînés, BERT et les bibliothèques Hugging Face), et la traduction anglais-espagnol avec
un encodeur-décodeur, la recherche en faisceau et l'attention. Les outils écrits à la main
(tokenisation caractère, BPE et Unigram LM simplifiés, échantillonnage avec température,
top-k / top-p, attention de Bahdanau et de Luong, beam search et son arbre, BLEU, softmax
échantillonnée, grammaires de Reber, dates) sont dans
[`homl/ch14_nlp.py`](../../homl/ch14_nlp.py), testés par
[`tests/test_ch14.py`](../../tests/test_ch14.py).

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : un RNN de caractères](ch14_cours_1_char_rnn.ipynb) | Générer du texte caractère par caractère, et ce que le modèle apprend en passant | tokenisation caractère, fenêtres et cibles décalées, `DataLoader` contre lots vectorisés, embeddings (`nn.Embedding` = one-hot + linéaire, apprentissage de représentations), char-RNN GRU, décodage glouton, `torch.multinomial`, température et entropie, top-k, top-p, compromis qualité / diversité, RNN stateful contre stateless, BPTT tronquée, sonde linéaire, « neurone du sentiment » |
| [Cours 2 : la tokenisation en sous-mots](ch14_cours_2_tokenisation.ipynb) | Du jeu IMDb aux tokeniseurs pré-entraînés | Hugging Face Datasets, loi de Zipf et mots inconnus, BPE à la main puis avec Tokenizers, pré-tokeniseur, jetons spéciaux, remplissage, troncature, masque d'attention, offsets, BPE au niveau de l'octet, WordPiece (score), Unigram LM (Viterbi, probabilité d'un mot), régularisation par sous-mots, `AutoTokenizer` (GPT-2, BERT, ALBERT), `PreTrainedTokenizerFast` |
| [Cours 3 : l'analyse de sentiment](ch14_cours_3_analyse_de_sentiment.ipynb) | Des embeddings appris à BERT affiné | `collate_fn`, modèle séquence-vers-vecteur, `padding_idx`, effet du remplissage, séquences compactées, RNN bidirectionnels, embeddings pré-entraînés (gel / dégel), visualisation 2D d'embeddings, analogies (roi - homme + femme), biais, embeddings contextuels (ELMo, ULMFiT, BERT), extraction de caractéristiques, `[CLS]` et pooler, `BertForSequenceClassification`, API Trainer, précision mixte, pipelines, tests contrefactuels, MNLI |
| [Cours 4 : un encodeur-décodeur pour traduire](ch14_cours_4_traduction_encodeur_decodeur.ipynb) | Traduction anglais-espagnol de zéro | encodeur-décodeur, teacher forcing, `<s>` / `</s>`, scheduled sampling, Tatoeba, tokeniseur BPE commun, `NmtPair`, `ignore_index`, décodage glouton, score BLEU (à la main et TorchMetrics), BLEU selon la longueur, softmax échantillonnée, softmax adaptative, poids liés |
| [Cours 5 : recherche en faisceau et attention](ch14_cours_5_beam_search_et_attention.ipynb) | Mieux décoder, puis mieux mémoriser | beam search (arbre de recherche, normalisation de longueur, `generate(num_beams=...)`), attention de Bahdanau (additive), attention de Luong (dot, general), requête / clé / valeur, masque des `<pad>`, coût quadratique, traducteur avec attention, cartes d'attention, *Attention Is All You Need* |

## Exercices

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 4](ch14_exercices_01-04.ipynb) | RNN stateful ou stateless (tâche à mémoire longue) ; encodeur-décodeur contre RNN séquence-vers-séquence (renverser une suite) ; longueurs variables (bucketing, perte masquée) ; recherche en faisceau contre optimum exact et `generate(num_beams=...)` de GPT-2 |
| [Exercices 5 à 8](ch14_exercices_05-08.ipynb) | L'attention et la longueur des séquences ; quand utiliser la softmax échantillonnée (modèle de langage à 30 000 mots) ; **reconnaître une grammaire de Reber imbriquée avec un GRU** ; **convertir des dates avec un encodeur-décodeur à attention** |

Les cours 1, 3, 4 et 5 et les exercices 5 à 8 utilisent le GPU (de 3 à 10 minutes chacun sur
un GPU portable de 8 Go, avec des données ou des durées d'entraînement réduites par rapport au
livre, indiquées dans les notebooks) ; le cours 2 et les exercices 1 à 4 tournent sur CPU.
