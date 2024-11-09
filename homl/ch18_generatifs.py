"""Chapitre 18 : autoencodeurs, GAN et modèles de diffusion.

Briques réutilisées par les notebooks du chapitre :

- données : Fashion-MNIST et MNIST en tenseurs, nuage 3D proche d'un plan ;
- entraînement générique d'un autoencodeur sur des tenseurs en mémoire ;
- autoencodeurs : linéaire, empilé, à poids liés, convolutif, parcimonieux, variationnel
  (astuce de reparamétrisation, divergence KL), variationnel discret (Gumbel-softmax) ;
- GAN : générateur et discriminateur (MLP et DCGAN), couche d'écart type sur le mini-lot,
  tampon de rejeu, une itération d'entraînement en deux phases, boucle complète ;
- diffusion : échéanciers de variance (linéaire et cosinus), processus direct (raccourci et
  version pas à pas), petit U-Net conditionné par le temps (et, en option, par la classe),
  boucle d'entraînement, échantillonnage DDPM et DDIM, débruiteur MLP pour la diffusion
  latente ;
- figures : mosaïque d'images.

Toutes les fonctions acceptent des tenseurs sur CPU ou GPU.
"""

import math
from collections import namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AEOutput = namedtuple("AEOutput", ["output", "codings"])
VAEOutput = namedtuple("VAEOutput", ["output", "codings_mean", "codings_logvar"])
DiscreteVAEOutput = namedtuple("DiscreteVAEOutput", ["output", "logits", "codings_prob"])


# =========================================================================== données
def load_fashion(device="cpu", n_valid=5_000, seed=42):
    """Fashion-MNIST en tenseurs ``[m, 1, 28, 28]`` à valeurs dans [0, 1], sur ``device``.

    Renvoie un dictionnaire (``X_train``, ``y_train``, ``X_valid``, ``y_valid``, ``X_test``,
    ``y_test``) et la liste des noms de classes en français.
    """
    from homl.ch10_pytorch import fashion_mnist_tensors, FASHION_CLASSES_FR

    d, _ = fashion_mnist_tensors(n_valid=n_valid, seed=seed)
    return {k: v.to(device) for k, v in d.items()}, list(FASHION_CLASSES_FR)


def load_mnist_images(n=None, device="cpu"):
    """Images MNIST ``[m, 1, 28, 28]`` dans [0, 1] et étiquettes entières (les 60 000 premières
    sont le jeu d'entraînement officiel)."""
    from homl.ch03_classification import load_mnist

    X, y = load_mnist()
    X = torch.as_tensor(X[:n] if n else X, dtype=torch.float32).reshape(-1, 1, 28, 28) / 255.0
    y = torch.as_tensor(np.asarray(y[:n] if n else y).astype(np.int64))
    return X.to(device), y.to(device)


def make_3d_dataset(m=200, noise=0.1, seed=42):
    """Nuage 3D proche d'un plan incliné (comme au chapitre 7), en ``float32``."""
    from homl.ch07_dimension import make_3d_near_plane

    return torch.as_tensor(make_3d_near_plane(m=m, noise=noise, rng=seed), dtype=torch.float32)


def make_ring(n=512, n_modes=8, radius=2.0, std=0.05, generator=None):
    """Mélange de ``n_modes`` gaussiennes disposées en cercle (jeu jouet classique des GAN)."""
    k = torch.randint(0, n_modes, (n,), generator=generator)
    angles = 2 * math.pi * k.float() / n_modes
    centers = torch.stack([radius * torch.cos(angles), radius * torch.sin(angles)], dim=1)
    return centers + std * torch.randn(n, 2, generator=generator), k


# =========================================================================== entraînement AE
def output_of(y_pred):
    """La reconstruction d'une sortie de modèle (tenseur simple ou ``namedtuple``)."""
    return y_pred.output if hasattr(y_pred, "output") else y_pred


def mse_loss(y_pred, target):
    """Perte de reconstruction par défaut : la MSE sur tous les pixels."""
    return F.mse_loss(output_of(y_pred), target)


def iterate_batches(n, batch_size, shuffle=True, generator=None, device="cpu"):
    """Indices des mini-lots (tirés sans remise si ``shuffle``)."""
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    idx = idx.to(device)
    for k in range(0, n, batch_size):
        yield idx[k:k + batch_size]


def fit_autoencoder(model, X, loss_fn=None, n_epochs=10, batch_size=128, lr=1e-3, X_valid=None,
                    corrupt=None, optimizer=None, seed=42, verbose=True, print_every=1):
    """Entraîne un autoencodeur à reproduire ``X`` (les entrées servent aussi de cibles).

    - ``loss_fn(y_pred, X_batch)`` : MSE par défaut (accepte les sorties ``namedtuple``) ;
    - ``corrupt(X_batch)`` : corruption éventuelle des entrées (autoencodeur débruiteur), la
      cible restant l'entrée propre ;
    - renvoie l'historique ``{"train": [...], "valid": [...]}`` des pertes moyennes.
    """
    loss_fn = loss_fn or mse_loss
    optimizer = optimizer or torch.optim.NAdam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist = {"train": [], "valid": []}
    for epoch in range(n_epochs):
        model.train()
        tot, cnt = 0.0, 0
        for b in iterate_batches(len(X), batch_size, generator=g, device=X.device):
            xb = X[b]
            inp = corrupt(xb) if corrupt is not None else xb
            loss = loss_fn(model(inp), xb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            tot += loss.item() * len(b)
            cnt += len(b)
        hist["train"].append(tot / cnt)
        if X_valid is not None:
            hist["valid"].append(evaluate_loss(model, X_valid, loss_fn))
        if verbose and ((epoch + 1) % print_every == 0 or epoch == n_epochs - 1):
            msg = f"époque {epoch + 1:2d}/{n_epochs} : perte {hist['train'][-1]:.4f}"
            if X_valid is not None:
                msg += f", validation {hist['valid'][-1]:.4f}"
            print(msg)
    return hist


@torch.no_grad()
def evaluate_loss(model, X, loss_fn=None, batch_size=2048):
    """Perte moyenne (mode évaluation) d'un autoencodeur sur ``X``."""
    loss_fn = loss_fn or mse_loss
    model.eval()
    tot = 0.0
    for k in range(0, len(X), batch_size):
        xb = X[k:k + batch_size]
        tot += loss_fn(model(xb), xb).item() * len(xb)
    return tot / len(X)


@torch.no_grad()
def predict(fn, X, batch_size=2048):
    """Applique ``fn`` (encodeur, décodeur, autoencodeur) par lots, en mode évaluation."""
    if isinstance(fn, nn.Module):
        fn.eval()
    outs = [output_of(fn(X[k:k + batch_size])) for k in range(0, len(X), batch_size)]
    return torch.cat(outs)


@torch.no_grad()
def reconstruction_errors(model, X, batch_size=2048):
    """Erreur quadratique moyenne de reconstruction de chaque instance (tenseur ``[m]``)."""
    R = predict(model, X, batch_size)
    return ((R - X) ** 2).flatten(1).mean(1)


# =========================================================================== autoencodeurs
def linear_autoencoder(n_inputs=3, n_codings=2):
    """Autoencodeur linéaire sous-complet : ``(encodeur, décodeur, autoencodeur)``."""
    encoder = nn.Linear(n_inputs, n_codings)
    decoder = nn.Linear(n_codings, n_inputs)
    return encoder, decoder, nn.Sequential(encoder, decoder)


class StackedAutoencoder(nn.Module):
    """Autoencodeur empilé (en sandwich) pour des images ``[1, 28, 28]``.

    784 -> ``n_hidden`` -> ``n_codings`` -> ``n_hidden`` -> 784. ``coding_activation`` vaut
    ``"relu"`` (comme dans le livre) ou ``None`` (codages linéaires, préférables pour un espace
    latent en 2D afin qu'aucune dimension ne « meure »).
    """

    def __init__(self, n_codings=32, n_hidden=128, coding_activation="relu"):
        super().__init__()
        act = [nn.ReLU()] if coding_activation == "relu" else []
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, n_hidden), nn.ReLU(),
                                     nn.Linear(n_hidden, n_codings), *act)
        self.decoder = nn.Sequential(nn.Linear(n_codings, n_hidden), nn.ReLU(),
                                     nn.Linear(n_hidden, 784), nn.Sigmoid(),
                                     nn.Unflatten(1, (1, 28, 28)))

    def forward(self, X):
        return self.decoder(self.encoder(X))


class TiedAutoencoder(nn.Module):
    """Autoencodeur empilé à poids liés : les couches du décodeur réutilisent les matrices
    transposées de l'encodeur (seuls leurs biais sont propres)."""

    def __init__(self, n_codings=32, n_hidden=128):
        super().__init__()
        self.enc1 = nn.Linear(784, n_hidden)
        self.enc2 = nn.Linear(n_hidden, n_codings)
        self.dec1_bias = nn.Parameter(torch.zeros(n_hidden))
        self.dec2_bias = nn.Parameter(torch.zeros(784))

    def encode(self, X):
        Z = F.relu(self.enc1(X.reshape(-1, 784)))
        return F.relu(self.enc2(Z))

    def decode(self, Z):
        Z = F.relu(F.linear(Z, self.enc2.weight.t(), self.dec1_bias))
        Z = torch.sigmoid(F.linear(Z, self.enc1.weight.t(), self.dec2_bias))
        return Z.reshape(-1, 1, 28, 28)

    def forward(self, X):
        return self.decode(self.encode(X))


def conv_encoder(n_codings=32):
    """Encodeur convolutif du livre : 28x28 -> 14 -> 7 -> 3 -> vecteur de ``n_codings``."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding="same"), nn.ReLU(), nn.MaxPool2d(2),   # 16 x 14 x 14
        nn.Conv2d(16, 32, 3, padding="same"), nn.ReLU(), nn.MaxPool2d(2),  # 32 x 7 x 7
        nn.Conv2d(32, 64, 3, padding="same"), nn.ReLU(), nn.MaxPool2d(2),  # 64 x 3 x 3
        nn.Conv2d(64, n_codings, 3, padding="same"), nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())                         # n_codings


def conv_decoder(n_codings=32):
    """Décodeur convolutif du livre (convolutions transposées) : vecteur -> 1 x 28 x 28."""
    return nn.Sequential(
        nn.Linear(n_codings, 16 * 3 * 3), nn.Unflatten(1, (16, 3, 3)),
        nn.ConvTranspose2d(16, 32, 3, stride=2), nn.ReLU(),                   # 32 x 7 x 7
        nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
        nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid())


class ConvAutoencoder(nn.Module):
    """Autoencodeur convolutif (encodeur et décodeur du livre)."""

    def __init__(self, n_codings=32):
        super().__init__()
        self.encoder = conv_encoder(n_codings)
        self.decoder = conv_decoder(n_codings)

    def forward(self, X):
        return self.decoder(self.encoder(X))


class SparseAutoencoder(nn.Module):
    """Autoencodeur sur-complet à codages sigmoïdes (256 par défaut), renvoie ``AEOutput``."""

    def __init__(self, n_codings=256, n_hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, n_hidden), nn.ReLU(),
                                     nn.Linear(n_hidden, n_codings), nn.Sigmoid())
        self.decoder = nn.Sequential(nn.Linear(n_codings, n_hidden), nn.ReLU(),
                                     nn.Linear(n_hidden, 784), nn.Sigmoid(),
                                     nn.Unflatten(1, (1, 28, 28)))

    def forward(self, X):
        codings = self.encoder(X)
        return AEOutput(self.decoder(codings), codings)


def kl_bernoulli(p, q, eps=1e-8):
    """Divergence KL entre deux lois de Bernoulli de paramètres ``p`` (cible) et ``q``."""
    q = torch.as_tensor(q).clamp(eps, 1 - eps)
    p = torch.as_tensor(p, dtype=q.dtype, device=q.device)
    return p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))


def mse_plus_sparsity_loss(y_pred, target, target_sparsity=0.1, kl_weight=1e-3):
    """MSE + ``kl_weight`` x somme sur les neurones de KL(cible || activation moyenne du lot)."""
    q = y_pred.codings.mean(dim=0)
    return F.mse_loss(y_pred.output, target) + kl_weight * kl_bernoulli(target_sparsity, q).sum()


def mse_plus_l1_loss(y_pred, target, l1_weight=1e-4):
    """MSE + ``l1_weight`` x norme L1 moyenne des codages."""
    return F.mse_loss(y_pred.output, target) + l1_weight * y_pred.codings.abs().sum(1).mean()


# --------------------------------------------------------------------------- VAE
def reparameterize(mean, logvar, noise=None):
    """Astuce de reparamétrisation : ``z = mu + sigma * eps`` avec ``eps ~ N(0, I)``.

    Le hasard est isolé dans ``eps`` : ``z`` est une fonction dérivable de ``mu`` et de
    ``logvar = log(sigma^2)``, si bien que le gradient remonte jusqu'à l'encodeur.
    """
    std = torch.exp(0.5 * logvar)
    noise = torch.randn_like(std) if noise is None else noise
    return mean + noise * std


def gaussian_kl(mean, logvar):
    """KL( N(mu, diag(sigma^2)) || N(0, I) ) pour chaque instance (somme sur les dimensions).

    ``-1/2 * sum(1 + gamma - exp(gamma) - mu^2)`` avec ``gamma = log(sigma^2)``.
    """
    return -0.5 * torch.sum(1 + logvar - logvar.exp() - mean.square(), dim=-1)


class VAE(nn.Module):
    """Autoencodeur variationnel dense (architecture du livre, avec ``log(sigma^2)``)."""

    def __init__(self, n_codings=32, n_hidden=128):
        super().__init__()
        self.n_codings = n_codings
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, n_hidden), nn.ReLU(),
                                     nn.Linear(n_hidden, 2 * n_codings))
        self.decoder = nn.Sequential(nn.Linear(n_codings, n_hidden), nn.ReLU(),
                                     nn.Linear(n_hidden, 784), nn.Sigmoid(),
                                     nn.Unflatten(1, (1, 28, 28)))

    def encode(self, X):
        return self.encoder(X).chunk(2, dim=-1)  # (moyenne, log-variance)

    def decode(self, Z):
        return self.decoder(Z)

    def forward(self, X):
        mean, logvar = self.encode(X)
        return VAEOutput(self.decode(reparameterize(mean, logvar)), mean, logvar)


class ConvVAE(VAE):
    """VAE convolutif : encodeur et décodeur convolutifs (même interface que ``VAE``)."""

    def __init__(self, n_codings=16, width=32):
        nn.Module.__init__(self)
        self.n_codings = n_codings
        w = width
        self.encoder = nn.Sequential(
            nn.Conv2d(1, w, 3, stride=2, padding=1), nn.ReLU(),           # w x 14 x 14
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), nn.ReLU(),       # 2w x 7 x 7
            nn.Flatten(), nn.Linear(2 * w * 49, 256), nn.ReLU(),
            nn.Linear(256, 2 * n_codings))
        self.decoder = nn.Sequential(
            nn.Linear(n_codings, 256), nn.ReLU(), nn.Linear(256, 2 * w * 49), nn.ReLU(),
            nn.Unflatten(1, (2 * w, 7, 7)),
            nn.ConvTranspose2d(2 * w, w, 4, stride=2, padding=1), nn.ReLU(),  # w x 14 x 14
            nn.ConvTranspose2d(w, 1, 4, stride=2, padding=1), nn.Sigmoid())  # 1 x 28 x 28


def vae_loss(y_pred, target, kl_weight=1.0):
    """Perte du VAE du livre : MSE moyenne par pixel + KL moyenne / nombre de pixels."""
    output, mean, logvar = y_pred
    n_pixels = target[0].numel()
    return F.mse_loss(output, target) + kl_weight * gaussian_kl(mean, logvar).mean() / n_pixels


class DiscreteVAE(nn.Module):
    """VAE discret : ``coding_length`` codes à ``n_codes`` valeurs, échantillonnés par
    Gumbel-softmax (« dur » en passe avant, dérivable en passe arrière)."""

    def __init__(self, coding_length=32, n_codes=16, n_hidden=256, temperature=1.0):
        super().__init__()
        self.coding_length, self.n_codes, self.temperature = coding_length, n_codes, temperature
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, n_hidden), nn.ReLU(),
                                     nn.Linear(n_hidden, coding_length * n_codes),
                                     nn.Unflatten(1, (coding_length, n_codes)))
        self.decoder = nn.Sequential(nn.Flatten(), nn.Linear(coding_length * n_codes, n_hidden),
                                     nn.ReLU(), nn.Linear(n_hidden, 784), nn.Sigmoid(),
                                     nn.Unflatten(1, (1, 28, 28)))

    def forward(self, X):
        logits = self.encoder(X)
        probs = F.gumbel_softmax(logits, tau=self.temperature, hard=True)
        return DiscreteVAEOutput(self.decoder(probs), logits, probs)


def discrete_vae_loss(y_pred, target, kl_weight=1.0):
    """MSE + KL(catégorielle prédite || uniforme sur les ``k`` codes), mise à l'échelle par pixel."""
    output, logits, _ = y_pred
    log_p = F.log_softmax(logits, -1)
    k = logits.size(-1)
    kl = (log_p.exp() * (log_p + math.log(k))).sum(dim=(1, 2))
    return F.mse_loss(output, target) + kl_weight * kl.mean() / target[0].numel()


# =========================================================================== GAN
def mlp_generator(codings_dim=32, out_shape=(1, 28, 28), hidden=(128, 256), out_act="sigmoid"):
    """Générateur dense (comme dans le livre) ; ``out_act`` : ``"sigmoid"``, ``"tanh"`` ou None."""
    layers, n = [], codings_dim
    for h in hidden:
        layers += [nn.Linear(n, h), nn.ReLU()]
        n = h
    layers.append(nn.Linear(n, int(np.prod(out_shape))))
    if out_act == "sigmoid":
        layers.append(nn.Sigmoid())
    elif out_act == "tanh":
        layers.append(nn.Tanh())
    if len(out_shape) > 1:
        layers.append(nn.Unflatten(1, out_shape))
    return nn.Sequential(*layers)


def mlp_discriminator(n_inputs=784, hidden=(256, 128), activation=nn.ReLU):
    """Discriminateur dense qui renvoie un **logit** (la sigmoïde est dans la perte)."""
    layers, n = [nn.Flatten()], n_inputs
    for h in hidden:
        layers += [nn.Linear(n, h), activation()]
        n = h
    layers.append(nn.Linear(n, 1))
    return nn.Sequential(*layers)


class MinibatchStd(nn.Module):
    """Ajoute une caractéristique : l'écart type moyen des caractéristiques à travers le lot.

    Variante simple de la *discrimination par mini-lots* (utilisée par les GAN progressifs) :
    un lot de faux trop semblables entre eux a un écart type anormalement faible, ce que le
    discriminateur peut détecter.
    """

    def forward(self, X):
        std = X.std(dim=0, unbiased=False).mean()
        extra = std.expand(X.shape[0], 1, *X.shape[2:])
        return torch.cat([X, extra], dim=1)


class MinibatchDiscrimination(nn.Module):
    """Discrimination par mini-lots (Salimans et al., 2016).

    Chaque instance est projetée en ``n_kernels`` petits vecteurs de taille ``kernel_dim`` ;
    pour chaque noyau, on mesure sa proximité ``exp(-||M_i - M_j||_1)`` avec toutes les autres
    instances du lot et on fait la moyenne. Ces ``n_kernels`` statistiques sont concaténées aux
    caractéristiques : un lot de faux tous semblables se trahit par des proximités énormes.
    """

    def __init__(self, n_features, n_kernels=16, kernel_dim=8):
        super().__init__()
        self.T = nn.Parameter(0.1 * torch.randn(n_features, n_kernels * kernel_dim))
        self.n_kernels, self.kernel_dim = n_kernels, kernel_dim

    def forward(self, H):
        M = (H @ self.T).view(-1, self.n_kernels, self.kernel_dim)
        dist = (M.unsqueeze(0) - M.unsqueeze(1)).abs().sum(-1)       # [B, B, n_kernels]
        # moyenne sur les autres instances (sans soi-même) : une valeur entre 0 et 1, qui ne
        # dépend pas de la taille du lot (une somme brute sature le discriminateur au départ)
        closeness = (torch.exp(-dist).sum(1) - 1) / max(H.shape[0] - 1, 1)
        return torch.cat([H, closeness], dim=1)


def mbd_discriminator(n_inputs=2, hidden=(128, 128, 128), n_kernels=16, kernel_dim=8):
    """Discriminateur dense avec une couche de discrimination par mini-lots avant la sortie."""
    layers, n = [nn.Flatten()], n_inputs
    for h in hidden:
        layers += [nn.Linear(n, h), nn.ReLU()]
        n = h
    layers += [MinibatchDiscrimination(n, n_kernels, kernel_dim), nn.Linear(n + n_kernels, 1)]
    return nn.Sequential(*layers)


class DCGANGenerator(nn.Module):
    """Générateur DCGAN pour du 28 x 28 : dense -> 7x7 -> convolutions transposées -> tanh."""

    def __init__(self, codings_dim=64, width=64, n_channels=1):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Linear(codings_dim, 2 * w * 7 * 7, bias=False), nn.Unflatten(1, (2 * w, 7, 7)),
            nn.BatchNorm2d(2 * w), nn.ReLU(),
            nn.ConvTranspose2d(2 * w, w, 4, stride=2, padding=1, bias=False),  # 14 x 14
            nn.BatchNorm2d(w), nn.ReLU(),
            nn.ConvTranspose2d(w, n_channels, 4, stride=2, padding=1), nn.Tanh())  # 28 x 28

    def forward(self, Z):
        return self.net(Z)


class DCGANDiscriminator(nn.Module):
    """Discriminateur DCGAN : convolutions à pas de 2, LeakyReLU, dropout, sortie en logit.

    Pas de normalisation par lots ici, mais du dropout (comme le DCGAN du notebook du livre) :
    sur Fashion-MNIST, un discriminateur avec BN l'emporte trop vite sur le générateur.
    """

    def __init__(self, width=64, n_channels=1, minibatch_std=False, dropout=0.4):
        super().__init__()
        w = width
        extra = 1 if minibatch_std else 0
        self.net = nn.Sequential(
            nn.Conv2d(n_channels, w, 5, stride=2, padding=2), nn.LeakyReLU(0.2),    # 14 x 14
            nn.Dropout(dropout),
            nn.Conv2d(w, 2 * w, 5, stride=2, padding=2), nn.LeakyReLU(0.2),        # 7 x 7
            nn.Dropout(dropout),
            *([MinibatchStd()] if minibatch_std else []),
            nn.Flatten(), nn.Linear((2 * w + extra) * 49, 1))

    def forward(self, X):
        return self.net(X)


class ReplayBuffer:
    """Tampon de rejeu circulaire de faux exemples (les plus anciens sont écrasés)."""

    def __init__(self, capacity, generator=None):
        self.capacity, self.data, self.pos, self.size = capacity, None, 0, 0
        self.generator = generator

    def add(self, X):
        X = X.detach()
        if self.data is None:
            self.data = torch.empty((self.capacity, *X.shape[1:]), dtype=X.dtype, device=X.device)
        n = min(len(X), self.capacity)
        idx = (self.pos + torch.arange(n, device=X.device)) % self.capacity
        self.data[idx] = X[:n]
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n):
        idx = torch.randint(0, self.size, (n,), device=self.data.device)
        return self.data[idx]

    def __len__(self):
        return self.size


def set_requires_grad(model, flag):
    """Gèle (``False``) ou dégèle (``True``) tous les paramètres d'un module."""
    for p in model.parameters():
        p.requires_grad_(flag)


def gan_step(generator, discriminator, real, g_opt, d_opt, codings_dim, replay=None,
             replay_fraction=0.5):
    """Une itération d'entraînement d'un GAN, en deux phases.

    1. **Discriminateur** : vrais exemples (cible 1) + faux détachés (cible 0) ; si ``replay``
       est un ``ReplayBuffer``, une fraction des faux est tirée dans le tampon.
    2. **Générateur** : nouveaux faux, cible 1, discriminateur gelé.

    Les sorties du discriminateur sont des logits (perte ``BCEWithLogits``, numériquement plus
    stable qu'une sigmoïde suivie de ``BCELoss``). Renvoie un dictionnaire de statistiques.
    """
    bce = nn.BCEWithLogitsLoss()
    n = real.size(0)
    dev = real.device
    ones, zeros = torch.ones(n, 1, device=dev), torch.zeros(n, 1, device=dev)
    # phase 1 : le discriminateur
    with torch.no_grad():
        fake = generator(torch.randn(n, codings_dim, device=dev))
    if replay is not None:
        replay.add(fake)
        n_old = int(replay_fraction * n)
        if n_old > 0 and len(replay) > n:
            fake = torch.cat([fake[:n - n_old], replay.sample(n_old)])
    logit_real, logit_fake = discriminator(real), discriminator(fake)
    d_loss = bce(logit_real, ones) + bce(logit_fake, zeros)
    d_opt.zero_grad(set_to_none=True)
    d_loss.backward()
    d_opt.step()
    # phase 2 : le générateur, discriminateur gelé
    set_requires_grad(discriminator, False)
    fake = generator(torch.randn(n, codings_dim, device=dev))
    g_loss = bce(discriminator(fake), ones)
    g_opt.zero_grad(set_to_none=True)
    g_loss.backward()
    g_opt.step()
    set_requires_grad(discriminator, True)
    return {"d_loss": d_loss.item(), "g_loss": g_loss.item(),
            "d_real": torch.sigmoid(logit_real).mean().item(),
            "d_fake": torch.sigmoid(logit_fake).mean().item()}


def train_gan(generator, discriminator, X, codings_dim, n_epochs=5, batch_size=128, g_lr=2e-4,
              d_lr=2e-4, betas=(0.5, 0.999), replay=None, callback=None, seed=42, verbose=True):
    """Boucle d'entraînement d'un GAN sur un tenseur ``X`` en mémoire.

    ``callback(epoch, generator)`` est appelé à la fin de chaque époque (pour garder des
    échantillons). Renvoie l'historique des statistiques moyennes par époque.
    """
    g_opt = torch.optim.Adam(generator.parameters(), lr=g_lr, betas=betas)
    d_opt = torch.optim.Adam(discriminator.parameters(), lr=d_lr, betas=betas)
    gen = torch.Generator().manual_seed(seed)
    hist = {"d_loss": [], "g_loss": [], "d_real": [], "d_fake": []}
    for epoch in range(n_epochs):
        generator.train()
        discriminator.train()
        acc = {k: 0.0 for k in hist}
        steps = 0
        for b in iterate_batches(len(X), batch_size, generator=gen, device=X.device):
            if len(b) < batch_size:
                continue
            s = gan_step(generator, discriminator, X[b], g_opt, d_opt, codings_dim, replay)
            for k in hist:
                acc[k] += s[k]
            steps += 1
        for k in hist:
            hist[k].append(acc[k] / max(steps, 1))
        if verbose:
            print(f"époque {epoch + 1:2d}/{n_epochs} : perte D {hist['d_loss'][-1]:.3f}, "
                  f"perte G {hist['g_loss'][-1]:.3f}, D(vrai) {hist['d_real'][-1]:.2f}, "
                  f"D(faux) {hist['d_fake'][-1]:.2f}")
        if callback is not None:
            callback(epoch, generator)
    return hist


@torch.no_grad()
def generate(generator, n, codings_dim, device="cpu", seed=None):
    """Tire ``n`` codages gaussiens et renvoie les images générées (mode évaluation)."""
    g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    generator.eval()
    Z = torch.randn(n, codings_dim, device=device, generator=g)
    return generator(Z)


# =========================================================================== diffusion
def cosine_schedule(T, s=0.008, max_beta=0.999):
    """Échéancier « cosinus » (DDPM amélioré) : tenseurs ``alphas, betas, alpha_bars`` de
    longueur ``T + 1`` ; l'indice 0 correspond à l'image propre (``beta_0 = 0``)."""
    t = torch.linspace(0, T, T + 1, dtype=torch.float64)
    f = torch.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bars = f / f[0]
    betas = (1 - f[1:] / f[:-1]).clamp(max=max_beta)
    betas = torch.cat([torch.zeros(1, dtype=torch.float64), betas])
    alphas = 1 - betas
    alpha_bars = torch.cumprod(alphas, 0)  # cohérent avec les betas écrêtés
    return alphas.float(), betas.float(), alpha_bars.float()


def linear_schedule(T, beta_1=1e-4, beta_T=0.02):
    """Échéancier linéaire du DDPM original (``beta`` croît linéairement), même format."""
    betas = torch.cat([torch.zeros(1, dtype=torch.float64),
                       torch.linspace(beta_1, beta_T, T, dtype=torch.float64)])
    alphas = 1 - betas
    return alphas.float(), betas.float(), torch.cumprod(alphas, 0).float()


def _bcast(v, x):
    """Met un vecteur ``[B]`` à la forme ``[B, 1, 1, ...]`` pour le diffuser sur ``x``."""
    return v.reshape(-1, *([1] * (x.dim() - 1)))


def forward_diffusion(x0, t, alpha_bars, eps=None):
    """Raccourci du processus direct : ``x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps``.

    ``t`` : entier ou tenseur d'entiers ``[B]``. Renvoie ``(x_t, eps)``.
    """
    eps = torch.randn_like(x0) if eps is None else eps
    ab = alpha_bars.to(x0.device)[torch.as_tensor(t, device=x0.device)]
    if ab.dim() > 0:
        ab = _bcast(ab, x0)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps, eps


def forward_diffusion_steps(x0, betas, t_max, generator=None):
    """Processus direct pas à pas : ``x_t = sqrt(1 - beta_t) x_{t-1} + sqrt(beta_t) z``.

    Renvoie la liste ``[x_0, x_1, ..., x_{t_max}]`` (utile pour vérifier le raccourci).
    """
    xs = [x0]
    x = x0
    for t in range(1, t_max + 1):
        z = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        x = (1 - betas[t]).sqrt() * x + betas[t].sqrt() * z
        xs.append(x)
    return xs


def sinusoidal_embedding(t, dim, max_period=10_000):
    """Encodage sinusoïdal des pas de temps (comme les encodages de position des Transformers)."""
    t = torch.as_tensor(t).float().reshape(-1, 1)
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    angles = t * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ResBlock(nn.Module):
    """Bloc résiduel conditionné par le temps : conv -> (+ projection du temps) -> conv."""

    def __init__(self, c_in, c_out, emb_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, c_out)
        self.norm2 = nn.GroupNorm(groups, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class TinyUNet(nn.Module):
    """Petit U-Net pour des images ``[C, 28, 28]`` qui prédit le bruit ``eps``.

    Trois niveaux (28, 14, 7), connexions de saut entre les niveaux de même résolution, pas de
    temps encodé de façon sinusoïdale puis injecté dans chaque bloc. Si ``n_classes`` est
    donné, une étiquette de classe (ou ``n_classes`` pour « pas de classe ») est plongée et
    ajoutée à l'encodage du temps : le modèle devient conditionnel.
    """

    def __init__(self, channels=(32, 64, 128), emb_dim=128, n_channels=1, n_classes=None):
        super().__init__()
        c1, c2, c3 = channels
        self.emb_dim = emb_dim
        self.time_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(),
                                      nn.Linear(emb_dim, emb_dim))
        self.n_classes = n_classes
        if n_classes is not None:
            self.class_emb = nn.Embedding(n_classes + 1, emb_dim)  # +1 : « sans classe »
        self.inp = nn.Conv2d(n_channels, c1, 3, padding=1)
        self.down1 = ResBlock(c1, c1, emb_dim)
        self.pool1 = nn.Conv2d(c1, c1, 3, stride=2, padding=1)       # 28 -> 14
        self.down2 = ResBlock(c1, c2, emb_dim)
        self.pool2 = nn.Conv2d(c2, c2, 3, stride=2, padding=1)       # 14 -> 7
        self.mid1 = ResBlock(c2, c3, emb_dim)
        self.mid2 = ResBlock(c3, c3, emb_dim)
        self.up2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)  # 7 -> 14
        self.dec2 = ResBlock(2 * c2, c2, emb_dim)
        self.up1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)  # 14 -> 28
        self.dec1 = ResBlock(2 * c1, c1, emb_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, n_channels, 3,
                                                                          padding=1))

    def forward(self, xt, t, y=None):
        emb = self.time_mlp(sinusoidal_embedding(t, self.emb_dim).to(xt.dtype))
        if self.n_classes is not None:
            if y is None:
                y = torch.full((xt.size(0),), self.n_classes, device=xt.device, dtype=torch.long)
            emb = emb + self.class_emb(y)
        h1 = self.down1(self.inp(xt), emb)                   # c1 x 28 x 28
        h2 = self.down2(self.pool1(h1), emb)                 # c2 x 14 x 14
        h = self.mid2(self.mid1(self.pool2(h2), emb), emb)   # c3 x 7 x 7
        h = self.dec2(torch.cat([self.up2(h), h2], 1), emb)  # c2 x 14 x 14
        h = self.dec1(torch.cat([self.up1(h), h1], 1), emb)  # c1 x 28 x 28
        return self.out(h)


class MLPDenoiser(nn.Module):
    """Débruiteur dense pour des vecteurs (diffusion dans un espace latent ou jeu 2D)."""

    def __init__(self, dim, hidden=256, emb_dim=64, n_layers=3):
        super().__init__()
        self.emb_dim = emb_dim
        self.time_mlp = nn.Sequential(nn.Linear(emb_dim, hidden), nn.SiLU())
        self.inp = nn.Linear(dim, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])
        self.out = nn.Linear(hidden, dim)

    def forward(self, xt, t, y=None):
        h = self.inp(xt) + self.time_mlp(sinusoidal_embedding(t, self.emb_dim).to(xt.dtype))
        for layer in self.layers:
            h = h + layer(F.silu(h))
        return self.out(F.silu(h))


def diffusion_loss(model, x0, alpha_bars, T, y=None, loss="mse", t=None):
    """Perte de débruitage : on tire ``t`` uniforme dans 1..T, on bruite ``x0`` et on demande
    au modèle de retrouver le bruit ``eps`` (MSE, MAE ou Huber)."""
    if t is None:
        t = torch.randint(1, T + 1, (x0.size(0),), device=x0.device)
    xt, eps = forward_diffusion(x0, t, alpha_bars)
    eps_pred = model(xt, t, y) if y is not None else model(xt, t)
    if loss == "mse":
        return F.mse_loss(eps_pred, eps)
    if loss == "mae":
        return F.l1_loss(eps_pred, eps)
    return F.huber_loss(eps_pred, eps)


def train_diffusion(model, X, alpha_bars, T, n_epochs=5, batch_size=128, lr=2e-3, y=None,
                    p_uncond=0.0, loss="mse", amp=True, seed=42, verbose=True, max_minutes=None):
    """Entraîne un modèle de diffusion à prédire le bruit sur le tenseur ``X`` (valeurs dans
    [-1, 1]). Taux d'apprentissage en cosinus (avec court échauffement linéaire).

    Si ``y`` (classes) est donné, le modèle est conditionnel ; avec ``p_uncond > 0``, la
    classe est remplacée par « sans classe » avec cette probabilité (pour le guidage sans
    classifieur). ``max_minutes`` coupe l'entraînement s'il dépasse ce budget.
    """
    import time

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(X) / batch_size)
    total = n_epochs * steps_per_epoch
    warm = max(1, total // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    use_amp = amp and X.is_cuda
    gen = torch.Generator().manual_seed(seed)
    alpha_bars = alpha_bars.to(X.device)
    hist = []
    t0 = time.time()
    for epoch in range(n_epochs):
        model.train()
        tot, cnt = 0.0, 0
        for b in iterate_batches(len(X), batch_size, generator=gen, device=X.device):
            yb = None
            if y is not None:
                yb = y[b].clone()
                if p_uncond > 0:
                    drop = torch.rand(len(b), device=X.device) < p_uncond
                    yb[drop] = model.n_classes
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                l = diffusion_loss(model, X[b], alpha_bars, T, yb, loss)
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += l.item() * len(b)
            cnt += len(b)
        hist.append(tot / cnt)
        if verbose:
            print(f"époque {epoch + 1:2d}/{n_epochs} : perte {hist[-1]:.4f} "
                  f"({time.time() - t0:.0f} s)")
        if max_minutes is not None and time.time() - t0 > 60 * max_minutes:
            print("budget de temps atteint, arrêt anticipé")
            break
    return hist


def _predict_eps(model, xt, t, y=None, guidance=0.0, n_classes=None):
    """Bruit prédit, avec guidage sans classifieur éventuel :
    ``eps = eps_u + (1 + w) (eps_c - eps_u)``."""
    tt = torch.full((xt.size(0),), t, device=xt.device, dtype=torch.long)
    if y is None:
        return model(xt, tt)
    eps_c = model(xt, tt, y)
    if guidance == 0:
        return eps_c
    eps_u = model(xt, tt, torch.full_like(y, n_classes))
    return eps_u + (1 + guidance) * (eps_c - eps_u)


@torch.no_grad()
def ddpm_sample(model, shape, alphas, betas, alpha_bars, T, device="cpu", y=None, guidance=0.0,
                keep=(), x_T=None, seed=None):
    """Échantillonnage DDPM (processus inverse, un pas à la fois, de ``T`` à 1).

    ``x_{t-1} = (x_t - beta_t / sqrt(1 - abar_t) * eps) / sqrt(alpha_t) + sigma_t z`` avec
    ``sigma_t^2 = beta_t`` et ``z = 0`` au dernier pas. ``keep`` : pas de temps dont on garde
    une copie. Renvoie ``(x_0, {t: x_t})``.
    """
    if hasattr(model, "eval"):
        model.eval()
    g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    alphas, betas, alpha_bars = (a.to(device) for a in (alphas, betas, alpha_bars))
    x = torch.randn(shape, device=device, generator=g) if x_T is None else x_T.to(device)
    n_classes = getattr(model, "n_classes", None)
    saved = {T: x.clone()} if T in keep else {}
    for t in range(T, 0, -1):
        eps = _predict_eps(model, x, t, y, guidance, n_classes).float()
        x = (x - betas[t] / (1 - alpha_bars[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 1:
            x = x + betas[t].sqrt() * torch.randn(x.shape, device=device, generator=g)
        if t - 1 in keep:
            saved[t - 1] = x.clone()
    return x, saved


@torch.no_grad()
def ddim_sample(model, shape, alpha_bars, betas, T, num_steps=50, eta=0.0, device="cpu", y=None,
                guidance=0.0, x_T=None, seed=None, clip_x0=True):
    """Échantillonnage DDIM : on saute de ``t`` à ``p < t`` en ``num_steps`` pas.

    On estime ``x0`` à partir du bruit prédit, puis on recompose ``x_p``. ``eta = 0`` :
    déterministe ; ``eta = 1`` : aussi stochastique que DDPM. Pour la variance, on utilise la
    formule générale ``sigma^2 = eta (1 - abar_p)/(1 - abar_t) (1 - abar_t / abar_p)``, qui
    se réduit à celle du livre quand ``p = t - 1``. ``clip_x0`` : ``True`` écrête l'estimation
    de ``x0`` dans [-1, 1] (images), un nombre ``c`` dans [-c, c] (codages standardisés),
    ``False`` désactive l'écrêtage (près de ``t = T``, ``abar_t`` est presque nul et l'estimation
    de ``x0`` peut exploser).
    """
    if hasattr(model, "eval"):
        model.eval()
    g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    ab = alpha_bars.to(device)
    x = torch.randn(shape, device=device, generator=g) if x_T is None else x_T.to(device)
    times = torch.linspace(T, 0, num_steps + 1).round().long().tolist()
    n_classes = getattr(model, "n_classes", None)
    for t, p in zip(times[:-1], times[1:]):
        eps = _predict_eps(model, x, t, y, guidance, n_classes).float()
        x0 = (x - (1 - ab[t]).sqrt() * eps) / ab[t].sqrt()
        if clip_x0:
            c = 1.0 if clip_x0 is True else float(clip_x0)
            x0 = x0.clamp(-c, c)
            eps = (x - ab[t].sqrt() * x0) / (1 - ab[t]).sqrt()
        var = eta * (1 - ab[p]) / (1 - ab[t]) * (1 - ab[t] / ab[p])
        sigma = var.clamp(min=0).sqrt()
        x = ab[p].sqrt() * x0 + (1 - ab[p] - var).clamp(min=0).sqrt() * eps
        if p > 0:
            x = x + sigma * torch.randn(x.shape, device=device, generator=g)
    return x


# =========================================================================== figures
def image_grid(images, nrow=None, pad=1, pad_value=1.0):
    """Assemble des images ``[n, 1, H, W]`` (ou ``[n, H, W]``) en une mosaïque 2D NumPy.

    ``pad_value`` : valeur des séparateurs (1 = blanc avec ``gray``, noir avec ``gray_r``).
    """
    imgs = torch.as_tensor(images).detach().float().cpu()
    if imgs.dim() == 4:
        imgs = imgs[:, 0]
    n, H, W = imgs.shape
    ncol = nrow or int(math.ceil(math.sqrt(n)))
    nrows = int(math.ceil(n / ncol))
    grid = torch.full((nrows * (H + pad) + pad, ncol * (W + pad) + pad), float(pad_value),
                      dtype=torch.float32)
    for i in range(n):
        r, c = divmod(i, ncol)
        grid[pad + r * (H + pad):pad + r * (H + pad) + H,
             pad + c * (W + pad):pad + c * (W + pad) + W] = imgs[i]
    return grid.numpy()


#: Fashion-MNIST en 5 familles (la palette n'a que 6 couleurs) : classe -> (couleur, marqueur).
FASHION_GROUPS = {"hauts": (0, 2, 4, 6), "pantalon": (1,), "robe": (3,),
                  "chaussures": (5, 7, 9), "sac": (8,)}


def fashion_style(k):
    """Couleur (selon la famille) et marqueur (selon la classe dans la famille) de la classe k."""
    from homl.plotting import GREEN, BLUE, PLUM, AMBER, TEAL

    colors = {"hauts": GREEN, "pantalon": BLUE, "robe": PLUM, "chaussures": AMBER, "sac": TEAL}
    markers = ["o", "s", "^", "D"]
    for name, members in FASHION_GROUPS.items():
        if k in members:
            return colors[name], markers[members.index(k)]
    raise ValueError(k)


def scatter_fashion(ax, Z, y, class_names, s=6, alpha=0.6, label_classes=True, fontsize=8):
    """Nuage 2D de Fashion-MNIST : couleur par famille, marqueur par classe, nom de chaque
    classe écrit à la médiane de ses points."""
    from homl.plotting import INK, BG

    Z = np.asarray(Z)
    y = np.asarray(y)
    for k in range(10):
        m = y == k
        if not m.any():
            continue
        c, mk = fashion_style(k)
        ax.scatter(Z[m, 0], Z[m, 1], s=s, color=c, marker=mk, alpha=alpha, linewidths=0)
        if label_classes:
            med = np.median(Z[m], axis=0)
            ax.text(med[0], med[1], class_names[k], fontsize=fontsize, color=INK, ha="center",
                    va="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=0.75))
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def to_unit(x):
    """Ramène des images de [-1, 1] vers [0, 1] (et écrête)."""
    return ((x + 1) / 2).clamp(0, 1)


def to_signed(x):
    """Ramène des images de [0, 1] vers [-1, 1]."""
    return x * 2 - 1


# =========================================================================== évaluation
def small_cnn_classifier(n_classes=10):
    """Petit CNN pour juger des images générées (classes prédites, mesure de diversité)."""
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 49, 128), nn.ReLU(),
        nn.Linear(128, n_classes))


def fit_classifier(model, X, y, n_epochs=3, batch_size=256, lr=1e-3, seed=42, X_valid=None,
                   y_valid=None, verbose=True):
    """Entraînement minimal d'un classifieur sur des tenseurs ; renvoie l'exactitude de
    validation finale (ou ``None``)."""
    opt = torch.optim.NAdam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for epoch in range(n_epochs):
        model.train()
        for b in iterate_batches(len(X), batch_size, generator=g, device=X.device):
            loss = F.cross_entropy(model(X[b]), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    if X_valid is None:
        return None
    acc = accuracy(model, X_valid, y_valid)
    if verbose:
        print(f"exactitude de validation : {acc:.3f}")
    return acc


@torch.no_grad()
def accuracy(model, X, y, batch_size=2048):
    """Exactitude d'un classifieur sur ``(X, y)`` (mode évaluation)."""
    pred = predict(model, X, batch_size).argmax(1)
    return (pred == y).float().mean().item()


def class_entropy(counts):
    """Entropie (en bits) d'une répartition de classes : log2(10) = 3,32 si parfaitement
    équilibrée sur 10 classes, 0 si une seule classe est produite."""
    p = np.asarray(counts, dtype=float)
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0  # + 0.0 : évite d'afficher « -0,00 »
