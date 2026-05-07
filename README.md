# Hands-On Machine Learning - *By The Book*

Notebooks Jupyter pédagogiques qui accompagnent la lecture de **Hands-On Machine Learning
with Scikit-Learn and PyTorch** (Aurélien Géron, O'Reilly) : cours illustrés, implémentations
« à la main », expériences et **solutions détaillées de tous les exercices**, chapitre par
chapitre.

## Objectif et public

Les notebooks sont écrits en français pour un lecteur de **niveau Licence** : algèbre
linéaire, probabilités et Python de base. Toute notion qui dépasse ce niveau est introduite
avant d'être utilisée. L'accent est mis sur la **compréhension** plutôt que sur la recette :
chaque notion suit le même fil.

1. **Le problème** : pourquoi on en a besoin ;
2. **L'intuition** : une analogie, un petit exemple chiffré, un schéma ;
3. **La formalisation** : les équations, avec des notations définies ;
4. **L'expérience** : du code court et une figure qui rend l'idée visible, souvent avec une
   implémentation NumPy / PyTorch écrite à la main puis comparée à Scikit-Learn ou PyTorch ;
5. **À retenir** : l'essentiel en deux ou trois phrases.

Les exercices suivent le plan **énoncé reformulé / rappels / solution / vérification
(expérience ou figure) / à retenir**. Les questions de compréhension sont, elles aussi,
démontrées par l'expérience dès que c'est possible.

## Organisation du dépôt

```
notebooks/chXX_<theme>/   cours (chXX_cours_*), exercices (chXX_exercices_*) et compléments
homl/                     paquet Python : style graphique, schémas, utilitaires et
                          implémentations « à la main » de chaque chapitre (homl/chXX_*.py)
tests/                    tests unitaires (pytest) des implémentations
```

Les figures utilisent la charte graphique de [mon blog](https://gwils28.github.io/charte/) :
vert mousse en couleur principale, ambre pour les mises en avant, neutres teintés, titres en
Archivo et texte en IBM Plex (polices sous licence OFL, embarquées dans `homl/fonts`). La
palette catégorielle a été vérifiée pour les principales formes de daltonisme.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
jupyter lab
```

Les jeux de données sont téléchargés à la demande dans `datasets/` (non versionné). Les
chapitres de deep learning tournent sur un GPU grand public (8 Go) : les entraînements sont
volontairement réduits pour s'exécuter en quelques minutes, et la configuration du livre
est indiquée en commentaire.

Lancer les tests : `pytest tests/`.

## Avancement

### Partie I - Les fondamentaux du Machine Learning

| Chapitre | Thème | Statut |
|---|---|---|
| 1 | [Le paysage du Machine Learning](notebooks/ch01_paysage_du_ml) | ✅ |
| 2 | [Un projet de bout en bout](notebooks/ch02_projet_de_bout_en_bout) | ✅ |
| 3 | [Classification](notebooks/ch03_classification) | ✅ |
| 4 | [Entraîner des modèles](notebooks/ch04_entrainer_des_modeles) | ✅ |
| 5 | [Arbres de décision](notebooks/ch05_arbres_de_decision) | ✅ |
| 6 | [Apprentissage d'ensemble et forêts aléatoires](notebooks/ch06_ensembles_et_forets_aleatoires) | ✅ |
| 7 | [Réduction de dimension](notebooks/ch07_reduction_de_dimension) | ✅ |
| 8 | [Apprentissage non supervisé](notebooks/ch08_apprentissage_non_supervise) | ✅ |

### Partie II - Réseaux de neurones et deep learning

| Chapitre | Thème | Statut |
|---|---|---|
| A | [Annexe A : différentiation automatique](notebooks/annexeA_differentiation_automatique) | ✅ |
| 9 | [Introduction aux réseaux de neurones artificiels](notebooks/ch09_reseaux_de_neurones_artificiels) | ✅ |
| 10 | [Construire des réseaux de neurones avec PyTorch](notebooks/ch10_reseaux_avec_pytorch) | ✅ |
| 11 | [Entraîner des réseaux de neurones profonds](notebooks/ch11_entrainer_des_reseaux_profonds) | ✅ |
| 12 | [Vision par ordinateur avec des CNN](notebooks/ch12_vision_par_cnn) | ✅ |
| 13 | [Traiter des séquences avec des RNN et des CNN](notebooks/ch13_sequences_rnn_et_cnn) | ✅ |
| 14 | [NLP avec des RNN et l'attention](notebooks/ch14_nlp_rnn_et_attention) | ✅ |
| 15 | [Transformers pour le NLP et les chatbots](notebooks/ch15_transformers_nlp_et_chatbots) | ✅ |
| 16 | [Transformers pour la vision et le multimodal](notebooks/ch16_transformers_vision_et_multimodal) | ✅ |
| 17 | [Accélérer les transformers](notebooks/ch17_accelerer_les_transformers) | ✅ |
| 18 | [Autoencodeurs, GAN et modèles de diffusion](notebooks/ch18_autoencodeurs_gan_diffusion) | ✅ |
| 19 | [Apprentissage par renforcement](notebooks/ch19_apprentissage_par_renforcement) | ✅ |
| B | [Annexe B : précision mixte et quantification](notebooks/annexeB_precision_mixte_et_quantification) | ✅ |

Chaque dossier de chapitre contient un `README.md` qui détaille ses notebooks et ses notions.
Les notebooks `chXX_complements_2025` couvrent les développements récents abordés par la
dernière édition du livre (outils et API apparus depuis, nouveaux modèles).

## Licence

Code et textes sous licence MIT. Le livre lui-même n'est pas reproduit : les explications et
les énoncés sont reformulés, et les figures sont produites par les notebooks.
