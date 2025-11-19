# Chapitre 4 - Entraîner des modèles (*Training Models*)

Notebooks d'accompagnement du chapitre 4 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). On ouvre les premières boîtes noires : comment s'entraînent la régression
linéaire, la régression polynomiale, les modèles régularisés, la régression logistique et la
régression softmax. Les algorithmes sont implémentés à la main en NumPy (module
[`homl/ch04_modeles.py`](../../homl/ch04_modeles.py), testé par
[`tests/test_ch04.py`](../../tests/test_ch04.py)) puis comparés à Scikit-Learn.

## Cours

| Notebook | Contenu | Notions |
|---|---|---|
| [Cours 1 : régression linéaire et équation normale](ch04_cours_1_regression_lineaire.ipynb) | Le modèle linéaire, la MSE comme surface de coût, la solution exacte et son coût de calcul | modèle linéaire, fonction d'hypothèse, MSE, surface de coût, équation normale, orthogonalité des résidus, `LinearRegression`, `lstsq`, pseudo-inverse, SVD, colinéarité, solution de norme minimale, complexité $O(n^{2,4})$ à $O(n^3)$ |
| [Cours 2 : descente de gradient](ch04_cours_2_descente_de_gradient.ipynb) | Descendre la pente : taux d'apprentissage, convexité, mise à l'échelle, variantes batch, stochastique et mini-lots | taux d'apprentissage, minima locaux et plateaux, convexité, forme du bol et conditionnement, `StandardScaler`, GD batch, tolérance, vitesse de convergence, SGD, échéancier, recuit simulé, IID et mélange, `SGDRegressor`, `partial_fit` / `warm_start`, mini-lots, trajectoires dans l'espace des paramètres |
| [Cours 3 : régression polynomiale, courbes d'apprentissage, biais/variance](ch04_cours_3_polynomiale_biais_variance.ipynb) | Ajuster des courbes avec un modèle linéaire et diagnostiquer sous- et surapprentissage | `PolynomialFeatures`, termes d'interaction, explosion combinatoire $\binom{n+d}{d}$, courbe de validation, `learning_curve`, sous-/surapprentissage, décomposition biais² + variance + bruit |
| [Cours 4 : modèles régularisés et early stopping](ch04_cours_4_regularisation.ipynb) | Contraindre les poids : ridge, lasso, elastic net ; arrêter l'entraînement au bon moment | colinéarité, ridge (forme fermée, `RidgeCV`), lasso (sous-gradient, descente par coordonnées, parcimonie), géométrie $\ell_1$ / $\ell_2$, chemins de régularisation, elastic net, early stopping, `deepcopy` vs `clone` |
| [Cours 5 : régression logistique, softmax, entropie croisée](ch04_cours_5_logistique_softmax.ipynb) | Classer avec un modèle linéaire qui estime des probabilités | fonction logistique, logit / log-odds, log loss, convexité, frontière de décision, iris, lignes d'iso-probabilité, `C`, régression softmax, argmax, entropie, entropie croisée, divergence KL, softmax en NumPy |

## Exercices

| Notebook | Contenu |
|---|---|
| [Exercices 1 à 6](ch04_exercices_01-06.ipynb) | Millions de caractéristiques ; échelles différentes ; minima locaux en régression logistique ; les descentes mènent-elles au même modèle ; erreur de validation qui monte ; arrêter les mini-lots à la première hausse |
| [Exercices 7 à 12](ch04_exercices_07-12.ipynb) | Vitesse et convergence des descentes ; écart entre courbes d'apprentissage ; biais élevé en ridge ; ridge vs lasso vs elastic net ; deux logistiques ou une softmax ; **régression softmax avec early stopping en NumPy pur** |

## Compléments

| Notebook | Contenu |
|---|---|
| [Compléments](ch04_complements_2025.ipynb) | Double descente (seuil d'interpolation, solution de norme minimale, effet du nombre de paramètres et d'instances, rôle de la régularisation) et évolutions récentes des API NumPy / Scikit-Learn |

Tous les notebooks s'exécutent sur CPU en quelques secondes à quelques minutes.
