# Chapitre 19 - L'apprentissage par renforcement (*Reinforcement Learning*)

Notebooks d'accompagnement du chapitre 19 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Un agent agit dans un environnement et apprend, par essais et erreurs, à
maximiser ses récompenses. On part de la recherche de politique et des gradients de politique
(REINFORCE sur CartPole avec Gymnasium), on passe par les processus de décision markoviens et
les méthodes fondées sur la valeur (itération de valeur, Q-learning, Deep Q-Learning et ses
améliorations), puis on termine par les méthodes acteur-critique (A2C, PPO), un agent PPO de
Stable-Baselines3 sur Atari Breakout et un panorama (MCTS, RL avec modèle, curiosité,
apprentissage ouvert). Les implémentations « à la main » sont dans le module
[`homl/ch19_renforcement.py`](../../homl/ch19_renforcement.py), testé par
[`tests/test_ch19.py`](../../tests/test_ch19.py).

Paquets supplémentaires : `gymnasium[box2d]` (LunarLander, BipedalWalker), `ale-py` (jeux
Atari), `stable-baselines3` et `opencv-python-headless` (prétraitement des images Atari).

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : optimiser des récompenses, recherche de politique](ch19_cours_1_recherche_de_politique.ipynb) | Le cadre du RL, la recherche de politique sans gradient, Gymnasium et CartPole, les politiques par réseau de neurones | agent, environnement, observation, action, récompense, épisode, politique stochastique, aspirateur aveugle, force brute, recherche aléatoire, algorithme génétique (sélection, mutation, diversité), `gym.make`, `reset`, `step`, `done` / `truncated`, rendu `rgb_array`, politique codée à la main (41,7 pas), politique linéaire, réseau de politique, loi de Bernoulli / catégorielle / gaussienne, exploration et exploitation, observabilité partielle |
| [Cours 2 : attribution du crédit et gradients de politique](ch19_cours_2_gradients_de_politique.ipynb) | Juger une action par son rendement, l'astuce de la log-dérivée, REINFORCE, son instabilité et ses remèdes | attribution du crédit, rendement actualisé, facteur $\gamma$ et demi-vie, standardisation des rendements, théorème du gradient de politique, $\nabla\pi = \pi\nabla\log\pi$, estimateur sans biais et variance, ligne de base, perte REINFORCE, efficacité en échantillons, données non IID, oubli catastrophique, sensibilité aux graines, façonnage des récompenses, clonage de comportement |
| [Cours 3 : MDP, apprentissage TD et Q-learning](ch19_cours_3_mdp_et_q_learning.ipynb) | Chaînes de Markov et MDP, Bellman, itération de valeur et de Q-valeur, TD, Q-learning, exploration | chaîne de Markov, état terminal, MDP ($T$, $R$, $\gamma$), équation d'optimalité de Bellman, itération de valeur, contraction, programmation dynamique, Q-valeurs, politique optimale et $\gamma$, évaluation exacte d'une politique, TD(0), erreur TD, taux décroissant, Q-learning, hors politique / sur politique, $\varepsilon$-glouton, CliffWalking, SARSA, bonus de curiosité $\kappa/(1+N)$ |
| [Cours 4 : Deep Q-Learning et ses améliorations](ch19_cours_4_deep_q_learning.ipynb) | Du tableau au réseau, le DQN du livre, puis réseau cible, double DQN, rejeu prioritaire, dueling | discrétisation, malédiction de la dimension, Q-learning approximatif, cible de Bellman, perte de Huber, DQN, mémoire de rejeu (`deque`, tampon circulaire), `gather`, divergence des Q-valeurs, réseau cible (copie dure, mise à jour douce), surestimation et double DQN, rejeu prioritaire (priorités, $\zeta$, $\beta$, arbre de sommes), dueling DQN ($V + A - \max A$), Rainbow |
| [Cours 5 : acteur-critique, A2C et PPO](ch19_cours_5_acteur_critique_et_ppo.ipynb) | Combiner politique et valeur : acteur-critique du livre, avantage et GAE, A2C, PPO, SAC, comparaison des familles | acteur, critique, corps partagé, erreur TD comme signal, avantage, compromis biais-variance, GAE($\lambda$), A3C, A2C, environnements vectorisés, objectif écrêté de PPO, rapport $\rho$, divergence KL, entropie, TRPO, SAC et maximisation d'entropie, efficacité en échantillons, choix d'un algorithme |
| [Cours 6 : PPO sur Atari Breakout et panorama](ch19_cours_6_ppo_atari_et_panorama.ipynb) | Stable-Baselines3 sur des pixels, puis AlphaGo, RL avec modèle, curiosité et apprentissage ouvert | ALE, ROM, `make_atari_env`, prétraitement 84 x 84, saut et empilement d'images, `VecFrameStack`, `CnnPolicy`, hyperparamètres de PPO, rappels et points de contrôle, TensorBoard, évaluation, MCTS (UCB1, sélection, expansion, simulation, rétropropagation), Nim, AlphaGo / AlphaZero / MuZero, avec ou sans modèle, récompense intrinsèque, POET, curriculum |

## Exercices

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 6](ch19_exercices_01-06.ipynb) | Définir le RL (supervisé contre bandit) ; trois applications (**un carrefour jouet**) ; le facteur d'actualisation et la bascule de la politique ; mesurer les performances (graines, intervalles) ; l'attribution du crédit selon le délai ; l'utilité de la mémoire de rejeu |
| [Exercices 7 à 11](ch19_exercices_07-11.ipynb) | Hors politique (apprentissage hors ligne sur CliffWalking) ; RL avec modèle contre Q-learning ; **LunarLander avec un gradient de politique (REINFORCE, PPO)** ; **BipedalWalker avec PPO gaussien** ; **un robot simulé qui cherche la lumière** (environnement Gymnasium sur mesure, transfert vers un Raspberry Pi) |

Tous les notebooks s'exécutent sur CPU (petits réseaux : le GPU n'apporte rien ici), en moins
de 15 minutes chacun. Les budgets sont réduits par rapport au livre (par exemple 150 000 pas au
lieu de 30 millions pour Breakout) ; chaque notebook indique la configuration du livre et les
performances attendues à pleine échelle.
