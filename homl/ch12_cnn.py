"""Outils du chapitre 12 : vision par ordinateur avec des réseaux de neurones convolutifs.

Ce module regroupe les implémentations « à la main » utilisées dans les notebooks :

- convolution 2D (boucles explicites et version ``im2col``), padding, stride, dilatation,
  convolution transposée, pooling max / moyen / global / en profondeur, en NumPy ;
- calcul de la taille de sortie, du nombre de paramètres, des multiplications et de la mémoire
  d'une couche de convolution ;
- briques d'architectures en PyTorch : module inception, unité résiduelle, ResNet-34
  (paramétrable pour une version réduite), convolution séparable, bloc SE, LeNet-5 ;
- boîtes englobantes : conversions de formats, IoU, GIoU, CIoU, suppression des non-maxima
  (NMS), précision moyenne (AP) et mAP ;
- aides à l'affichage : grilles de cartes de caractéristiques et de filtres, boîtes sur une
  image, grille de convolution pour les schémas ;
- une boucle d'entraînement compacte pour les CNN, données sur le device, avec augmentation
  optionnelle et précision mixte.

Toutes les fonctions sont documentées en français et testées dans ``tests/test_ch12.py``.
"""

import copy
import math
import time

import numpy as np

try:  # PyTorch est requis pour les modules, pas pour les fonctions NumPy
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = nn = F = None


# =========================================================================== tailles et coûts
def conv_output_size(n, kernel_size, stride=1, padding=0, dilation=1):
    """Taille de sortie (le long d'un axe) d'une convolution ou d'un pooling.

    ``padding`` est le nombre de zéros ajoutés **de chaque côté**. Formule :
    ``floor((n + 2p - d (f - 1) - 1) / s) + 1``.
    """
    return (n + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def same_padding(kernel_size, dilation=1):
    """Padding (de chaque côté) qui conserve la taille avec un stride de 1 (noyau impair)."""
    return dilation * (kernel_size - 1) // 2


def conv_layer_cost(height, width, in_channels, out_channels, kernel_size, stride=1,
                    padding="same", batch_size=1, bytes_per_float=4):
    """Coût d'une couche de convolution 2D : dict ``params``, ``mults``, ``out_shape``,
    ``out_floats`` et ``out_bytes`` (mémoire occupée par les sorties pour tout le lot).

    ``padding`` vaut ``"same"``, ``"valid"`` ou un entier. ``kernel_size`` : entier ou couple.
    """
    fh, fw = (kernel_size, kernel_size) if np.isscalar(kernel_size) else kernel_size
    if padding == "same":
        oh, ow = math.ceil(height / stride), math.ceil(width / stride)
    else:
        p = 0 if padding == "valid" else int(padding)
        oh = conv_output_size(height, fh, stride, p)
        ow = conv_output_size(width, fw, stride, p)
    params = (fh * fw * in_channels + 1) * out_channels
    mults = oh * ow * out_channels * fh * fw * in_channels * batch_size
    out_floats = oh * ow * out_channels * batch_size
    return {"params": params, "mults": mults, "out_shape": (out_channels, oh, ow),
            "out_floats": out_floats, "out_bytes": out_floats * bytes_per_float}


def dense_equivalent_params(height, width, in_channels, out_channels):
    """Nombre de paramètres d'une couche dense produisant la même sortie qu'une convolution
    « same » de stride 1 (une connexion par couple entrée/sortie, plus un biais par sortie)."""
    n_out = height * width * out_channels
    return n_out * (height * width * in_channels + 1)


def receptive_field(layers):
    """Taille du champ récepteur (en pixels d'entrée) d'un empilement de couches.

    ``layers`` : liste de couples ``(kernel_size, stride)``. Renvoie la liste des tailles du
    champ récepteur après chaque couche (formule récursive ``r += (f - 1) * saut``, où le
    saut est le produit des strides précédents).
    """
    r, jump, out = 1, 1, []
    for f, s in layers:
        r += (f - 1) * jump
        jump *= s
        out.append(r)
    return out


# =========================================================================== convolution NumPy
def pad2d(X, padding):
    """Ajoute ``padding`` zéros de chaque côté des deux derniers axes (hauteur, largeur).

    ``padding`` : entier ou couple ``(ph, pw)``.
    """
    ph, pw = (padding, padding) if np.isscalar(padding) else padding
    widths = [(0, 0)] * (X.ndim - 2) + [(ph, ph), (pw, pw)]
    return np.pad(X, widths)


def _as_batch(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        return X[None, None], 2
    if X.ndim == 3:
        return X[None], 3
    return X, 4


def _restore(Z, ndim):
    if ndim == 2:
        return Z[0, 0]
    if ndim == 3:
        return Z[0]
    return Z


def conv2d_naive(X, W, b=None, stride=1, padding=0, dilation=1):
    """Convolution 2D (en fait une corrélation croisée, comme en PyTorch) avec des boucles.

    - ``X`` : ``(N, C_in, H, W)`` (ou ``(C_in, H, W)``, ou ``(H, W)``) ;
    - ``W`` : ``(C_out, C_in, f_h, f_w)`` (ou ``(f_h, f_w)`` si une seule carte) ;
    - ``b`` : ``(C_out,)`` ou ``None``.

    Applique littéralement l'équation 12-1 :
    ``z[i, j, k] = b[k] + somme_{u, v, k'} x[i s + u, j s + v, k'] w[u, v, k', k]``.
    Les boucles portent sur les positions de sortie ; la somme sur (u, v, k') est vectorisée.
    """
    X, nd = _as_batch(X)
    W = np.asarray(W, dtype=np.float64)
    if W.ndim == 2:
        W = W[None, None]
    if dilation > 1:
        W = dilate_kernel(W, dilation)
    if padding == "same":
        padding = (W.shape[2] // 2, W.shape[3] // 2)
    Xp = pad2d(X, padding)
    n, c, h, w = Xp.shape
    co, ci, fh, fw = W.shape
    assert ci == c, f"{ci} canaux attendus, {c} reçus"
    oh, ow = (h - fh) // stride + 1, (w - fw) // stride + 1
    Z = np.zeros((n, co, oh, ow))
    for i in range(oh):
        for j in range(ow):
            patch = Xp[:, :, i * stride:i * stride + fh, j * stride:j * stride + fw]
            Z[:, :, i, j] = np.einsum("nchw,ochw->no", patch, W)
    if b is not None:
        Z += np.asarray(b, dtype=np.float64)[None, :, None, None]
    return _restore(Z, nd) if nd != 2 else Z[0, 0]


def im2col(X, fh, fw, stride=1):
    """Déplie chaque champ récepteur en une ligne : ``(N, oh, ow, C f_h f_w)``.

    Une convolution devient alors un simple produit matriciel par les filtres aplatis : c'est
    ainsi que les bibliothèques ramènent la convolution aux routines BLAS (GEMM).
    """
    n, c, h, w = X.shape
    oh, ow = (h - fh) // stride + 1, (w - fw) // stride + 1
    s0, s1, s2, s3 = X.strides
    view = np.lib.stride_tricks.as_strided(
        X, shape=(n, oh, ow, c, fh, fw),
        strides=(s0, s2 * stride, s3 * stride, s1, s2, s3), writeable=False)
    return view.reshape(n, oh, ow, c * fh * fw)


def conv2d_im2col(X, W, b=None, stride=1, padding=0):
    """Même calcul que :func:`conv2d_naive`, mais par ``im2col`` + produit matriciel."""
    X, nd = _as_batch(X)
    W = np.asarray(W, dtype=np.float64)
    if W.ndim == 2:
        W = W[None, None]
    if padding == "same":
        padding = (W.shape[2] // 2, W.shape[3] // 2)
    Xp = np.ascontiguousarray(pad2d(X, padding))
    co, ci, fh, fw = W.shape
    cols = im2col(Xp, fh, fw, stride)                    # (N, oh, ow, K)
    Z = cols @ W.reshape(co, -1).T                       # (N, oh, ow, C_out)
    if b is not None:
        Z = Z + np.asarray(b, dtype=np.float64)
    Z = Z.transpose(0, 3, 1, 2)
    return _restore(Z, nd) if nd != 2 else Z[0, 0]


def dilate_kernel(W, dilation):
    """Insère ``dilation - 1`` zéros entre les coefficients du noyau (convolution à trous)."""
    W = np.asarray(W, dtype=np.float64)
    if dilation == 1:
        return W
    fh, fw = W.shape[-2:]
    out = np.zeros(W.shape[:-2] + ((fh - 1) * dilation + 1, (fw - 1) * dilation + 1))
    out[..., ::dilation, ::dilation] = W
    return out


def stretch(X, stride):
    """Étire une image en insérant ``stride - 1`` lignes et colonnes de zéros entre les pixels."""
    X = np.asarray(X, dtype=np.float64)
    h, w = X.shape[-2:]
    out = np.zeros(X.shape[:-2] + ((h - 1) * stride + 1, (w - 1) * stride + 1))
    out[..., ::stride, ::stride] = X
    return out


def conv_transpose2d_naive(X, W, b=None, stride=1, padding=0):
    """Convolution transposée (sur-échantillonnage appris), à la PyTorch.

    ``W`` a la forme ``(C_in, C_out, f_h, f_w)`` comme ``nn.ConvTranspose2d``. Méthode du
    livre : on étire l'entrée avec des zéros (``stride``), on la borde de ``f - 1 - padding``
    zéros, puis on applique une convolution ordinaire avec le noyau retourné de 180 degrés.
    Taille de sortie : ``(n - 1) s - 2 p + f``.
    """
    X, nd = _as_batch(X)
    W = np.asarray(W, dtype=np.float64)
    fh, fw = W.shape[-2:]
    Xs = stretch(X, stride)
    Xs = pad2d(Xs, (fh - 1 - padding, fw - 1 - padding))
    Wc = np.flip(W, axis=(-2, -1)).transpose(1, 0, 2, 3)  # (C_out, C_in, f_h, f_w)
    Z = conv2d_naive(Xs, Wc, b)
    return _restore(Z, nd)


# =========================================================================== pooling NumPy
def pool2d(X, kernel_size=2, stride=None, padding=0, mode="max"):
    """Pooling 2D (``mode`` = ``"max"`` ou ``"avg"``), canal par canal, sans paramètres.

    ``stride`` vaut par défaut ``kernel_size`` (comme ``nn.MaxPool2d``). Pour le max, le
    padding est rempli de ``-inf`` (il ne gagne jamais).
    """
    X, nd = _as_batch(X)
    stride = stride or kernel_size
    if padding:
        fill = -np.inf if mode == "max" else 0.0
        X = np.pad(X, [(0, 0), (0, 0), (padding, padding), (padding, padding)],
                   constant_values=fill)
    n, c, h, w = X.shape
    k = kernel_size
    oh, ow = (h - k) // stride + 1, (w - k) // stride + 1
    Z = np.empty((n, c, oh, ow))
    agg = np.max if mode == "max" else np.mean
    for i in range(oh):
        for j in range(ow):
            Z[:, :, i, j] = agg(X[:, :, i * stride:i * stride + k, j * stride:j * stride + k],
                                axis=(2, 3))
    return _restore(Z, nd)


def global_avg_pool(X):
    """Moyenne de chaque carte entière : ``(N, C, H, W) -> (N, C)``."""
    return np.asarray(X, dtype=np.float64).mean(axis=(-2, -1))


def depth_pool(X, kernel_size, mode="max"):
    """Pooling le long des canaux : regroupe les canaux par paquets de ``kernel_size``."""
    X, nd = _as_batch(X)
    n, c, h, w = X.shape
    G = X[:, : c // kernel_size * kernel_size].reshape(n, c // kernel_size, kernel_size, h, w)
    Z = G.max(axis=2) if mode == "max" else G.mean(axis=2)
    return _restore(Z, nd)


# =========================================================================== filtres classiques
def line_filter(size=7, orientation="vertical"):
    """Filtre du livre : des 0 partout sauf la colonne (ou la ligne) centrale, à 1."""
    W = np.zeros((size, size))
    if orientation == "vertical":
        W[:, size // 2] = 1
    else:
        W[size // 2, :] = 1
    return W


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)  #: bords verticaux
SOBEL_Y = SOBEL_X.T.copy()                                            #: bords horizontaux
BLUR3 = np.ones((3, 3)) / 9                                           #: flou (moyenne 3x3)


# =========================================================================== modules PyTorch
if nn is not None:

    class DepthPool(nn.Module):
        """Max pooling le long des canaux (absent de PyTorch), comme dans le livre."""

        def __init__(self, kernel_size, stride=None, padding=0):
            super().__init__()
            self.kernel_size = kernel_size
            self.stride = stride if stride is not None else kernel_size
            self.padding = padding

        def forward(self, inputs):
            batch, channels, height, width = inputs.shape
            Z = inputs.reshape(batch, channels, height * width).permute(0, 2, 1)
            Z = F.max_pool1d(Z, kernel_size=self.kernel_size, stride=self.stride,
                             padding=self.padding)
            return Z.permute(0, 2, 1).reshape(batch, -1, height, width)

    class InceptionModule(nn.Module):
        """Module inception de GoogLeNet : quatre branches concaténées le long des canaux.

        ``c1`` (1x1), ``(c3r, c3)`` (goulot 1x1 puis 3x3), ``(c5r, c5)`` (goulot 1x1 puis
        5x5), ``cp`` (max pooling 3x3 stride 1 puis 1x1). Toutes les branches conservent la
        hauteur et la largeur.
        """

        def __init__(self, in_channels, c1, c3r, c3, c5r, c5, cp):
            super().__init__()
            conv = lambda i, o, k: nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2), nn.ReLU())
            self.b1 = conv(in_channels, c1, 1)
            self.b3 = nn.Sequential(conv(in_channels, c3r, 1), conv(c3r, c3, 3))
            self.b5 = nn.Sequential(conv(in_channels, c5r, 1), conv(c5r, c5, 5))
            self.bp = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), conv(in_channels, cp, 1))

        def forward(self, X):
            return torch.cat([self.b1(X), self.b3(X), self.b5(X), self.bp(X)], dim=1)

    class ResidualUnit(nn.Module):
        """Unité résiduelle de ResNet-34 : deux convolutions 3x3 + BN, plus le raccourci.

        Quand ``stride > 1`` (ou que le nombre de canaux change), le raccourci passe par une
        convolution 1x1 de même stride suivie d'une BN pour que les formes coïncident.
        ``residual=False`` supprime le raccourci (réseau « ordinaire » de même profondeur).
        """

        def __init__(self, in_channels, out_channels, stride=1, residual=True):
            super().__init__()
            conv3 = lambda i, o, s=1: nn.Conv2d(i, o, 3, stride=s, padding=1, bias=False)
            self.main_layers = nn.Sequential(
                conv3(in_channels, out_channels, stride), nn.BatchNorm2d(out_channels), nn.ReLU(),
                conv3(out_channels, out_channels), nn.BatchNorm2d(out_channels))
            self.residual = residual
            if stride > 1 or in_channels != out_channels:
                self.skip_connection = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_channels))
            else:
                self.skip_connection = nn.Identity()

        def forward(self, inputs):
            Z = self.main_layers(inputs)
            if self.residual:
                Z = Z + self.skip_connection(inputs)
            return F.relu(Z)

    class ResNet34(nn.Module):
        """ResNet-34 (3, 4, 6, 3 unités résiduelles de 64, 128, 256, 512 filtres).

        Paramètres pour une version réduite : ``widths`` (filtres de chaque étage),
        ``blocks`` (unités par étage), ``small_input=True`` remplace la tige 7x7 stride 2 +
        max pooling par une convolution 3x3 stride 1 (adaptée aux images 32x32), et
        ``residual=False`` retire tous les raccourcis.
        """

        def __init__(self, n_classes=10, in_channels=3, widths=(64, 128, 256, 512),
                     blocks=(3, 4, 6, 3), small_input=False, residual=True):
            super().__init__()
            w0 = widths[0]
            if small_input:
                stem = [nn.Conv2d(in_channels, w0, 3, padding=1, bias=False),
                        nn.BatchNorm2d(w0), nn.ReLU()]
            else:
                stem = [nn.Conv2d(in_channels, w0, 7, stride=2, padding=3, bias=False),
                        nn.BatchNorm2d(w0), nn.ReLU(), nn.MaxPool2d(3, stride=2, padding=1)]
            layers = stem
            prev = w0
            for filters, n_units in zip(widths, blocks):
                for _ in range(n_units):
                    stride = 1 if filters == prev else 2
                    layers.append(ResidualUnit(prev, filters, stride, residual=residual))
                    prev = filters
            layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(prev, n_classes)]
            self.resnet = nn.Sequential(*layers)

        def forward(self, inputs):
            return self.resnet(inputs)

    class SeparableConv2d(nn.Module):
        """Convolution séparable en profondeur : un filtre spatial par canal (``groups``),
        puis une convolution 1x1 qui mélange les canaux."""

        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
            super().__init__()
            self.depthwise_conv = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride,
                                            padding=padding, groups=in_channels)
            self.pointwise_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        def forward(self, inputs):
            return self.pointwise_conv(self.depthwise_conv(inputs))

    class SEBlock(nn.Module):
        """Bloc « squeeze-and-excitation » : pooling global, goulot dense ReLU, sortie
        sigmoïde ; les cartes sont multipliées par ce vecteur de recalibrage."""

        def __init__(self, channels, ratio=16):
            super().__init__()
            hidden = max(1, channels // ratio)
            self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                     nn.Linear(channels, hidden), nn.ReLU(),
                                     nn.Linear(hidden, channels), nn.Sigmoid())
            self.last_scale = None

        def forward(self, X):
            s = self.net(X)
            self.last_scale = s.detach()
            return X * s[:, :, None, None]

    class LeNet5(nn.Module):
        """LeNet-5 modernisé a minima (tanh, pooling moyen, sortie en logits).

        Entrée 1x32x32 (les chiffres 28x28 sont bordés de 2 pixels). C1 6@28x28, S2 6@14x14,
        C3 16@10x10, S4 16@5x5, C5 120@1x1, F6 84, sortie 10.
        """

        def __init__(self, n_classes=10):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 6, 5), nn.Tanh(), nn.AvgPool2d(2),
                nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),
                nn.Conv2d(16, 120, 5), nn.Tanh(), nn.Flatten(),
                nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, n_classes))

        def forward(self, X):
            if X.shape[-1] == 28:
                X = F.pad(X, (2, 2, 2, 2))
            return self.net(X)

    def fashion_cnn(n_classes=10, in_channels=1):
        """CNN du livre pour Fashion-MNIST (environ 92 % d'exactitude en test)."""
        from functools import partial

        C = partial(nn.Conv2d, kernel_size=3, padding="same")
        return nn.Sequential(
            C(in_channels, 64, kernel_size=7), nn.ReLU(), nn.MaxPool2d(2),
            C(64, 128), nn.ReLU(), C(128, 128), nn.ReLU(), nn.MaxPool2d(2),
            C(128, 256), nn.ReLU(), C(256, 256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(2304, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(64, n_classes))


def activation_memory(model, x):
    """Mémoire (en octets) des sorties de chaque feuille du modèle pour l'entrée ``x``.

    Renvoie une liste ``(nom, forme, octets)`` dans l'ordre d'exécution.
    """
    out = []
    hooks = []
    for name, m in model.named_modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(
                lambda mod, i, o, name=name: out.append(
                    (name, tuple(o.shape), o.numel() * o.element_size()))))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return out


def get_activations(model, x, layers):
    """Sorties (détachées, sur CPU) des sous-modules ``layers`` (dict nom -> module)."""
    acts, hooks = {}, []
    for name, m in layers.items():
        hooks.append(m.register_forward_hook(
            lambda mod, i, o, name=name: acts.__setitem__(name, o.detach().float().cpu())))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return acts


# =========================================================================== entraînement
def fit_classifier(model, data, optimizer, n_epochs=10, batch_size=128, augment=None,
                   scheduler=None, step_per="batch", amp=True, seed=42, verbose=True,
                   loss_fn=None):
    """Boucle d'entraînement compacte pour un classifieur d'images, données sur le device.

    ``data`` : dict ``train`` / ``valid`` -> ``(X, y)`` ; ``augment(xb)`` : transformation
    aléatoire appliquée à chaque lot d'entraînement (sur GPU) ; ``amp`` : calcul en bfloat16
    sur GPU (précision mixte), plus rapide et moins gourmand en mémoire. Renvoie l'historique
    (pertes, exactitudes de validation, temps).
    """
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    Xtr, ytr = data["train"]
    Xva, yva = data["valid"]
    use_amp = amp and Xtr.is_cuda
    g = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "valid_loss": [], "valid_acc": [], "time": []}
    t0 = time.perf_counter()
    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(Xtr.device)
        tot, n = 0.0, 0
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            if augment is not None:
                xb = augment(xb)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if scheduler is not None and step_per == "batch":
                scheduler.step()
            tot += loss.detach().float() * len(yb)
            n += len(yb)
        if scheduler is not None and step_per == "epoch":
            scheduler.step()
        vl, va = evaluate_classifier(model, Xva, yva, loss_fn, amp=amp)
        hist["train_loss"].append(float(tot) / n)
        hist["valid_loss"].append(vl)
        hist["valid_acc"].append(va)
        hist["time"].append(time.perf_counter() - t0)
        if verbose and (epoch in (0, n_epochs - 1) or (epoch + 1) % max(1, n_epochs // 5) == 0):
            print(f"époque {epoch + 1:>2}/{n_epochs}  perte entr. {hist['train_loss'][-1]:.4f}"
                  f"  perte valid. {vl:.4f}  exactitude valid. {va:.4f}"
                  f"  ({hist['time'][-1]:.0f} s)")
    return hist


def evaluate_classifier(model, X, y, loss_fn=None, batch_size=1024, amp=True):
    """(perte moyenne, exactitude) en mode évaluation, par lots, sans gradient."""
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    was = model.training
    model.eval()
    tot, correct = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=amp and X.is_cuda):
        for i in range(0, len(X), batch_size):
            out = model(X[i:i + batch_size]).float()
            yb = y[i:i + batch_size]
            tot += float(loss_fn(out, yb)) * len(yb)
            correct += int((out.argmax(1) == yb).sum())
    model.train(was)
    return tot / len(X), correct / len(X)


def random_shift_flip(xb, max_shift=2, flip=True):
    """Augmentation GPU minimale : translation aléatoire (avec bord nul) et retournement
    horizontal, la même pour tout le lot (rapide, suffisant pour la régularisation)."""
    dx, dy = np.random.randint(-max_shift, max_shift + 1, size=2)
    xb = torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))
    if flip:
        mask = torch.rand(len(xb), device=xb.device) < 0.5
        xb = torch.where(mask[:, None, None, None], xb.flip(3), xb)
    return xb


# =========================================================================== boîtes englobantes
def box_convert(boxes, in_fmt, out_fmt):
    """Convertit des boîtes ``(n, 4)`` entre les formats ``xyxy``, ``xywh`` et ``cxcywh``."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if in_fmt == "xywh":
        b = np.c_[b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]
    elif in_fmt == "cxcywh":
        b = np.c_[b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                  b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]
    if out_fmt == "xywh":
        b = np.c_[b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]
    elif out_fmt == "cxcywh":
        b = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                  b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]
    return b


def box_area(boxes):
    """Aire de boîtes ``xyxy``."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def box_iou(a, b):
    """Matrice des IoU (indice de Jaccard) entre deux ensembles de boîtes ``xyxy``.

    ``IoU = |A inter B| / |A union B|``, entre 0 (disjointes) et 1 (identiques).
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return inter / np.maximum(union, 1e-12)


def generalized_iou(a, b):
    """GIoU (Rezatofighi et al., 2019) : ``IoU - |S - (A union B)| / |S|`` où ``S`` est la
    plus petite boîte qui contient A et B. Vaut entre -1 et 1."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    iou = box_iou(a, b)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    s_lt = np.minimum(a[:, None, :2], b[None, :, :2])
    s_rb = np.maximum(a[:, None, 2:], b[None, :, 2:])
    s = np.prod(s_rb - s_lt, axis=2)
    return iou - (s - union) / np.maximum(s, 1e-12)


def complete_iou(a, b):
    """CIoU (Zheng et al., 2020) entre boîtes appariées ``a[i]``, ``b[i]`` (vecteur).

    ``CIoU = IoU - rho^2 / c^2 - alpha v`` : distance des centres normalisée par la diagonale
    de la boîte englobante ``S``, et pénalité ``v`` d'écart des rapports largeur/hauteur.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    iou = np.diag(box_iou(a, b))
    ca, cb = (a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2
    rho2 = ((ca - cb) ** 2).sum(1)
    s_lt, s_rb = np.minimum(a[:, :2], b[:, :2]), np.maximum(a[:, 2:], b[:, 2:])
    c2 = ((s_rb - s_lt) ** 2).sum(1) + 1e-12
    wa, ha = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    wb, hb = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    v = 4 / np.pi ** 2 * (np.arctan(wb / hb) - np.arctan(wa / ha)) ** 2
    alpha = v / np.maximum(1 - iou + v, 1e-12)
    return iou - rho2 / c2 - alpha * v


def nms(boxes, scores, iou_threshold=0.5, score_threshold=None):
    """Suppression des non-maxima, à la main.

    1. (optionnel) on écarte les boîtes de score < ``score_threshold`` ;
    2. on garde la boîte de meilleur score et l'on supprime celles qui la recouvrent avec une
       IoU > ``iou_threshold`` ;
    3. on recommence avec les boîtes restantes. Renvoie les indices gardés (scores décroissants).
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64)
    idx = np.argsort(-scores, kind="stable")
    if score_threshold is not None:
        idx = idx[scores[idx] >= score_threshold]
    keep = []
    while len(idx):
        best = idx[0]
        keep.append(int(best))
        if len(idx) == 1:
            break
        ious = box_iou(boxes[best], boxes[idx[1:]])[0]
        idx = idx[1:][ious <= iou_threshold]
    return np.array(keep, dtype=np.int64)


# =========================================================================== précision moyenne
def match_detections(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    """Étiquette chaque détection vrai positif (1) ou faux positif (0), pour une image et une
    classe : par score décroissant, une détection est correcte si elle recouvre (IoU >= seuil)
    une vérité terrain **pas encore appariée**. Renvoie ``(scores triés, tp)``."""
    pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    order = np.argsort(-np.asarray(pred_scores, dtype=np.float64), kind="stable")
    used = np.zeros(len(gt_boxes), dtype=bool)
    tp = np.zeros(len(order))
    if len(gt_boxes):
        ious = box_iou(pred_boxes[order], gt_boxes)
        for r in range(len(order)):
            cand = np.where(~used & (ious[r] >= iou_threshold))[0]
            if len(cand):
                j = cand[np.argmax(ious[r, cand])]
                used[j] = True
                tp[r] = 1
    return np.asarray(pred_scores, dtype=np.float64)[order], tp


def precision_recall(scores, tp, n_gt):
    """Courbe précision/rappel à partir de détections (toutes images confondues)."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(tp, dtype=np.float64)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    return precision, recall


def average_precision(precision, recall, method="all"):
    """Précision moyenne (aire sous la courbe P/R « enveloppée »).

    On remplace d'abord chaque précision par la **meilleure précision atteignable à un rappel
    au moins égal** (enveloppe décroissante). ``method="11"`` : moyenne de cette enveloppe aux
    rappels 0 ; 0,1 ; ... ; 1 (PASCAL VOC 2007, version du livre) ; ``"all"`` : aire exacte
    sous l'enveloppe ; ``"101"`` : 101 points (COCO).
    """
    p = np.concatenate([[0.0], np.asarray(precision, float), [0.0]])
    r = np.concatenate([[0.0], np.asarray(recall, float), [1.0]])
    env = np.maximum.accumulate(p[::-1])[::-1]
    if method == "all":
        i = np.where(r[1:] != r[:-1])[0]
        return float(np.sum((r[i + 1] - r[i]) * env[i + 1]))
    n = 11 if method == "11" else 101
    pts = np.linspace(0, 1, n)
    vals = []
    for t in pts:
        m = r[1:-1] >= t - 1e-12
        vals.append(env[1:-1][m].max() if m.any() else 0.0)
    return float(np.mean(vals))


def mean_average_precision(preds, targets, iou_thresholds=(0.5,), method="101"):
    """mAP « à la COCO » simplifiée, sans gestion des zones ignorées.

    ``preds`` / ``targets`` : listes (une entrée par image) de dicts ``boxes`` (``xyxy``),
    ``labels`` et, pour les prédictions, ``scores``. Pour chaque seuil d'IoU et chaque
    classe présente dans les vérités terrain, on calcule l'AP ; on moyenne sur les classes
    (mAP) puis sur les seuils (``mAP@[.50:.95]`` si l'on passe ``np.arange(0.5, 1, 0.05)``).
    Renvoie ``(mAP, dict seuil -> mAP)``.
    """
    classes = sorted({int(c) for t in targets for c in np.asarray(t["labels"]).ravel()})
    per_thr = {}
    for thr in iou_thresholds:
        aps = []
        for c in classes:
            all_s, all_tp, n_gt = [], [], 0
            for p, t in zip(preds, targets):
                pm = np.asarray(p["labels"]) == c
                tm = np.asarray(t["labels"]) == c
                n_gt += int(tm.sum())
                s, tp = match_detections(np.asarray(p["boxes"])[pm], np.asarray(p["scores"])[pm],
                                         np.asarray(t["boxes"])[tm], thr)
                all_s.append(s)
                all_tp.append(tp)
            s, tp = np.concatenate(all_s), np.concatenate(all_tp)
            prec, rec = precision_recall(s, tp, n_gt)
            aps.append(average_precision(prec, rec, method) if len(s) else 0.0)
        per_thr[float(thr)] = float(np.mean(aps))
    return float(np.mean(list(per_thr.values()))), per_thr


# =========================================================================== affichage
def show_feature_maps(fmaps, ncols=8, size=1.4, cmap="gray", titles=None, axes=None,
                      normalize="each"):
    """Grille de cartes de caractéristiques ``(C, H, W)`` (tenseur ou tableau).

    ``normalize="each"`` : chaque carte est ramenée à [0, 1] séparément (on voit la forme de
    chaque carte) ; ``"global"`` : échelle commune (on compare les intensités).
    """
    import matplotlib.pyplot as plt

    A = fmaps.detach().cpu().numpy() if hasattr(fmaps, "detach") else np.asarray(fmaps)
    n = len(A)
    if axes is None:
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * A.shape[1]
                                                        / A.shape[2] + 0.25 * nrows))
    axes = np.atleast_1d(axes).ravel()
    lo, hi = A.min(), A.max()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            a = A[i]
            if normalize == "each":
                vmin, vmax = a.min(), a.max()
            else:
                vmin, vmax = lo, hi
            ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax if vmax > vmin else vmin + 1)
            if titles is not None:
                ax.set_title(str(titles[i]), fontsize=8, pad=2, loc="center",
                             fontweight="normal")
    return axes[0].figure


def show_filters(weights, ncols=8, size=0.9, cmap=None, axes=None):
    """Affiche des filtres ``(C_out, C_in, f, f)`` : en couleur si ``C_in == 3`` (chaque
    filtre normalisé), sinon le premier canal avec la palette divergente ``DIV``."""
    import matplotlib.pyplot as plt
    from .plotting import DIV

    Wt = weights.detach().cpu().float().numpy() if hasattr(weights, "detach") else np.asarray(weights)
    n = len(Wt)
    if axes is None:
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= n:
            continue
        w = Wt[i]
        if w.shape[0] == 3 and cmap is None:
            img = w.transpose(1, 2, 0)
            img = (img - img.min()) / (img.max() - img.min() + 1e-12)
            ax.imshow(img)
        else:
            m = np.abs(w[0]).max() + 1e-12
            ax.imshow(w[0], cmap=cmap or DIV, vmin=-m, vmax=m)
    return axes[0].figure


def draw_boxes(ax, boxes, labels=None, colors=None, fmt="xyxy", lw=2, fontsize=8,
               linestyle="-", alpha=1.0):
    """Dessine des boîtes englobantes (et leurs étiquettes) sur un axe matplotlib."""
    from matplotlib.patches import Rectangle
    from .plotting import COLORS, BG

    b = box_convert(boxes, fmt, "xyxy")
    for k, (x0, y0, x1, y1) in enumerate(b):
        c = (colors[k] if isinstance(colors, (list, tuple)) else colors) or COLORS[k % len(COLORS)]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=lw,
                               ls=linestyle, alpha=alpha))
        if labels is not None and labels[k]:
            ax.text(x0, y0, str(labels[k]), fontsize=fontsize, color=BG, va="bottom",
                    bbox=dict(fc=c, ec="none", pad=1.2, alpha=0.9))
    return ax


def draw_grid(ax, values=None, shape=None, x0=0.0, y0=0.0, cell=1.0, highlight=None,
              highlight_color=None, pad=0, fontsize=9, face=None, fmt="{:g}", ec=None,
              pad_face=None):
    """Dessine une grille de cases (valeurs optionnelles) pour les schémas de convolution.

    ``highlight`` : liste de ``(ligne, colonne, hauteur, largeur)`` (en cases, padding
    compris) entourées ; ``pad`` : nombre de cases de padding (grisées) autour.
    """
    from matplotlib.patches import Rectangle
    from .plotting import NEUTRAL, INK, INK2, AMBER

    if values is not None:
        values = np.asarray(values)
        shape = values.shape
    h, w = shape
    H, W = h + 2 * pad, w + 2 * pad
    for i in range(H):
        for j in range(W):
            is_pad = i < pad or j < pad or i >= h + pad or j >= w + pad
            fc = (pad_face or NEUTRAL[200]) if is_pad else (face or NEUTRAL[50])
            ax.add_patch(Rectangle((x0 + j * cell, y0 - (i + 1) * cell), cell, cell, fc=fc,
                                   ec=ec or NEUTRAL[400], lw=0.8))
            if values is not None and not is_pad:
                ax.text(x0 + (j + 0.5) * cell, y0 - (i + 0.5) * cell,
                        fmt.format(values[i - pad, j - pad]).replace(".", ","), ha="center", va="center",
                        fontsize=fontsize, color=INK)
            elif is_pad and values is not None:
                ax.text(x0 + (j + 0.5) * cell, y0 - (i + 0.5) * cell, "0", ha="center",
                        va="center", fontsize=fontsize * 0.85, color=INK2)
    for k, hl in enumerate(highlight or []):
        r, c, hh, ww = hl
        col = highlight_color[k] if isinstance(highlight_color, (list, tuple)) else (
            highlight_color or AMBER)
        ax.add_patch(Rectangle((x0 + c * cell, y0 - (r + hh) * cell), ww * cell, hh * cell,
                               fill=False, ec=col, lw=2.4))
    return ax
