# Chapitre 13 - Traiter des séquences avec des RNN et des CNN (*Processing Sequences Using RNNs and CNNs*)

Notebooks d'accompagnement du chapitre 13 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). On y découvre les réseaux de neurones récurrents, de la cellule simple aux
cellules LSTM et GRU, on les applique à la prévision d'une série temporelle réelle (la
fréquentation quotidienne des transports de Chicago) en les comparant aux références classiques
(prévision naïve, SARIMA), puis on traite les séquences longues avec des convolutions 1D et un
WaveNet simplifié. Les cellules récurrentes sont écrites à la main en PyTorch (module
[`homl/ch13_sequences.py`](../../homl/ch13_sequences.py), testé par
[`tests/test_ch13.py`](../../tests/test_ch13.py)) et comparées à `nn.RNN`, `nn.LSTM` et `nn.GRU`.

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : neurones et couches récurrents](ch13_cours_1_neurones_recurrents.ipynb) | Le neurone récurrent, la couche récurrente pour un mini-lot, l'état caché, les formes d'entrées / sorties, l'entraînement par BPTT | déroulement dans le temps, poids partagés, équations 13-1 et 13-2, `nn.RNN` (deux biais cuDNN), cellule de mémoire, état caché, rayon spectral et portée de la mémoire, séquence -> séquence, séquence -> vecteur, vecteur -> séquence, encodeur-décodeur, rétropropagation dans le temps, somme des gradients des copies, gradients qui s'évanouissent, BPTT tronquée |
| [Cours 2 : séries temporelles, prévision naïve et modèles ARMA](ch13_cours_2_series_temporelles.ipynb) | Explorer la fréquentation de Chicago, se donner des références, ajuster un SARIMA, préparer des fenêtres pour l'apprentissage | série univariée / multivariée, saisonnalité hebdomadaire et annuelle, prévision naïve (saisonnière), MAE, MAPE, autocorrélation (ACF), tendance, moyenne mobile, différenciation, stationnarité, AR, MA, ARMA, ARIMA, SARIMA, `statsmodels`, recherche sur grille, AIC / BIC, fenêtres glissantes, `Dataset` / `DataLoader`, découpage temporel |
| [Cours 3 : prévoir une série temporelle avec des RNN](ch13_cours_3_prevision_rnn.ipynb) | Du modèle linéaire au RNN séquence à séquence, sur la fréquentation des trains | modèle linéaire (AR(56)), perte de Huber, RNN écrit à la main, `nn.RNN` et `batch_first`, RNN profond, séries multivariées, covariables connues à l'avance, multitâche, prévision pas à pas vs directe, séquence à séquence, `unfold()`, `nn.Linear` sur des tenseurs 3D, causalité |
| [Cours 4 : séquences longues, cellules LSTM et GRU](ch13_cours_4_lstm_et_gru.ipynb) | Gradients instables, normalisation et dropout, mémoire courte mesurée, LSTM et GRU écrites à la main, portes visualisées | ReLU vs tanh dans un RNN, écrêtage de gradient, normalisation par lots vs par couche, dropout entre couches, dropout de Monte-Carlo, problème de l'addition, LSTM (équation 13-4), biais de la porte d'oubli, `nn.LSTMCell`, GRU (équation 13-5), `reset_after`, comparaison RNN / LSTM / GRU |
| [Cours 5 : convolutions 1D et WaveNet](ch13_cours_5_cnn_et_wavenet.ipynb) | Convolutions 1D, modèle convolution + GRU, convolutions causales dilatées, WaveNet, bilan et période de test | `nn.Conv1d` et permutation des axes, longueur de sortie, remplissage « valid » / « same », pas, alignement des cibles, convolution causale, dilatation, champ récepteur exponentiel, WaveNet simplifié, comparaison des modèles, rupture de 2020 et données hors distribution, surveillance en production |

## Exercices

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 6](ch13_exercices_01-06.ipynb) | Applications des trois formes de RNN (avec un RNN vecteur -> séquence) ; dimensions des entrées et sorties ; RNN séquence à séquence profond (deux écritures équivalentes) ; prévoir 7 jours (pas à pas vs direct) ; difficultés de l'entraînement (sensibilité aux entrées passées) ; esquisse d'une LSTM et LSTM réglée à la main |
| [Exercices 7 à 12](ch13_exercices_07-12.ipynb) | Pourquoi des convolutions 1D (mesure de vitesse) ; classer des vidéos (CNN + GRU vs sac d'images) ; **seq2seq trains + bus à 28 sorties** ; **chorals de Bach générés note à note** ; **classification de croquis QuickDraw** (séquences emballées) ; **reconnaissance « oui » / « non »** sur enregistrements synthétiques (découpage aux silences, spectrogrammes de Mel, GRU) |

Les tailles des modèles et des jeux de données sont réduites pour que chaque notebook s'exécute
en quelques minutes ; les réglages du livre sont rappelés en commentaire. Ce chapitre ne
contient pas de notion postérieure à sa période : il n'a pas de notebook de compléments.
