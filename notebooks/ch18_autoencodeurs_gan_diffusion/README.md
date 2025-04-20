# Chapitre 18 - Autoencodeurs, GAN et modèles de diffusion

Notebooks d'accompagnement du chapitre 18 de *Hands-On Machine Learning with Scikit-Learn and
PyTorch* (A. Géron). Trois familles de modèles non supervisés capables de **générer** des
données : les **autoencodeurs** (recopier ses entrées sous contrainte : goulot, bruit,
parcimonie, loi latente imposée), les **GAN** (un générateur et un discriminateur qui
s'affrontent) et les **modèles de diffusion** (apprendre à retirer du bruit, puis partir de
bruit pur). Tout est construit et entraîné sur Fashion-MNIST et MNIST, à une échelle réduite
pour tenir en quelques minutes sur un GPU portable ; la configuration du livre et la qualité
attendue à pleine échelle sont indiquées au fil des notebooks.

Les briques réutilisables (autoencodeurs empilé, lié, convolutif, parcimonieux, VAE dense et
convolutif avec astuce de reparamétrisation, VAE discret à Gumbel-softmax, générateurs et
discriminateurs dense et DCGAN, discrimination par mini-lots, tampon de rejeu, itération
d'entraînement d'un GAN en deux phases, échéanciers de variance linéaire et cosinus, processus
direct, petit U-Net conditionné par le temps et la classe, échantillonnage DDPM et DDIM,
guidage sans classifieur, débruiteur MLP pour la diffusion latente) sont dans
[`homl/ch18_generatifs.py`](../../homl/ch18_generatifs.py), testées par
[`tests/test_ch18.py`](../../tests/test_ch18.py).

## Cours

| Notebook | Sections du livre | Contenu | Notions |
|---|---|---|---|
| [Cours 1 : les autoencodeurs, de la PCA au pré-entraînement](ch18_cours_1_autoencodeurs.ipynb) | introduction, *Efficient Data Representations*, *Performing PCA with an Undercomplete Linear Autoencoder*, *Stacked Autoencoders* | Un autoencodeur linéaire retrouve le plan de la PCA (vérifié) ; autoencodeur empilé sur Fashion-MNIST, reconstructions et taille du codage ; espace latent en 2D et t-SNE ; détection d'anomalies ; pré-entraînement avec peu d'étiquettes ; poids liés et entraînement glouton | encodeur, décodeur, codage, perte de reconstruction, sous-complet, auto-supervisé, Eckart-Young, angles principaux, autoencodeur empilé, sigmoïde de sortie, flou de la MSE, t-SNE sur les codages, hors distribution, score d'anomalie, seuil par quantile, AUC, encodeur gelé ou ajusté, poids liés $\mathbf W_{\text{déc}} = \mathbf W_{\text{enc}}^\top$, entraînement couche par couche |
| [Cours 2 : autoencodeurs convolutifs, débruiteurs et parcimonieux](ch18_cours_2_convolutifs_debruiteurs_parcimonieux.ipynb) | *Convolutional Autoencoders*, *Denoising Autoencoders*, *Sparse Autoencoders* | Formes couche par couche et comparaison dense / convolutif ; débruitage par bruit gaussien et par dropout, courbe de débruitage selon le bruit ; pénalités $\ell_1$ et KL, activations visualisées, images qui activent chaque neurone ; bilan des contraintes | convolution transposée, taille de sortie, partage des poids, entrée corrompue et cible propre, dropout en entrée, sur-complet, parcimonie cible, divergence KL de Bernoulli, gradients de la KL, codages interprétables |
| [Cours 3 : les autoencodeurs variationnels](ch18_cours_3_autoencodeurs_variationnels.ipynb) | *Variational Autoencoders*, *Generating Fashion MNIST Images*, *Discrete Variational Autoencoders* | Les trous de l'espace latent d'un autoencodeur ordinaire ; astuce de reparamétrisation (gradients sans biais vérifiés) ; KL expliquée et perte latente dérivée ; espace latent 2D régulier ; génération, interpolation sémantique, poids $\beta$ ; Gumbel-softmax et quantification vectorielle | encodeur probabiliste, $\boldsymbol\mu$ et $\log\boldsymbol\sigma^2$, $\mathbf z = \boldsymbol\mu + \boldsymbol\sigma\otimes\boldsymbol\varepsilon$, KL entre gaussiennes, perte latente, ELBO, interpolation dans l'espace latent, compromis netteté / régularité, VAE discret, loi de Gumbel, température, VQ-VAE, dictionnaire, estimateur direct, Transformer sur des jetons d'image, VAE hiérarchique |
| [Cours 4 : les réseaux antagonistes génératifs (GAN)](ch18_cours_4_gan.ipynb) | *Generative Adversarial Networks*, *The Difficulties of Training GANs* | Principe et entraînement en deux phases ; jeu min-max, discriminateur optimal, perte non saturante ; GAN jouet en 2D ; GAN dense sur Fashion-MNIST ; effondrement des modes illustré et combattu par la discrimination par mini-lots ; DCGAN ; GAN progressifs et StyleGAN expliqués (fondu, AdaIN vérifié) | générateur, discriminateur, $\min_G\max_D V(D,G)$, $D^* = p_{\text{data}}/(p_{\text{data}} + p_g)$, Jensen-Shannon, équilibre de Nash, mode collapse, instabilité, rejeu d'expérience, discrimination par mini-lots, règles DCGAN, croissance progressive, écart type de mini-lot, taux d'apprentissage égalisé, normalisation par pixel, réseau de correspondance, AdaIN, bruit, mélange de styles |
| [Cours 5 : les modèles de diffusion](ch18_cours_5_diffusion.ipynb) | *Diffusion Models* | Processus direct visualisé pas à pas ; convergence vers $\mathcal N(0, 1)$ et raccourci vérifié ; échéanciers linéaire et cosinus ; entraînement d'un petit DDPM sur Fashion-MNIST ; échantillonnage DDPM (trajectoires) et DDIM (temps et qualité selon le nombre de pas) ; mini diffusion latente dans l'espace d'un VAE | processus direct et inverse, $q(\mathbf x_t\mid\mathbf x_{t-1})$, $\bar\alpha_t$, $\mathbf x_t = \sqrt{\bar\alpha_t}\,\mathbf x_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol\varepsilon$, échéancier cosinus, prédiction du bruit, U-Net, encodage sinusoïdal du temps, DDPM, DDIM, $\eta$, diffusion latente, conditionnement, inpainting, outpainting |

## Exercices

| Notebook | Exercices |
|---|---|
| [Exercices 1 à 5](ch18_exercices_01-05.ipynb) | Les usages des autoencodeurs (un même modèle pour quatre tâches) ; beaucoup de données, peu d'étiquettes ; une reconstruction parfaite est-elle un bon signe ? ; sous-complet et sur-complet (balayage de la taille du codage) ; lier les poids (gradient partagé, régularisation) |
| [Exercices 6 à 9](ch18_exercices_06-09.ipynb) | Qu'est-ce qu'un modèle génératif ? (mélange gaussien et VAE, plus proches voisins) ; les GAN et leurs applications (complétion d'image par inversion d'un DCGAN) ; les difficultés des GAN (sensibilité au taux d'apprentissage et à $\beta_1$) ; forces et limite de la diffusion (temps de génération contre un GAN) |
| [Exercices 10 à 13](ch18_exercices_10-13.ipynb) | **Pré-entraînement par autoencodeur débruiteur sur MNIST avec 500 étiquettes** ; **VAE convolutif qui génère des chiffres** ; **DCGAN avec et sans rejeu d'expérience** ; **modèle de diffusion conditionné par la classe, guidage sans classifieur** |

Tous les notebooks s'exécutent sur GPU (8 Go suffisent), chacun en quelques minutes.
