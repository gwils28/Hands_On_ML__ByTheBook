"""Outils du chapitre 11 : entraîner des réseaux de neurones profonds.

Ce module regroupe les implémentations « à la main » utilisées dans les notebooks :

- fonctions d'activation (NumPy) et leurs dérivées ;
- initialisations de poids (Glorot, He, LeCun...) et réseaux profonds de test ;
- mesure des activations et des gradients couche par couche ;
- normalisation par lots / par couche, fusion d'une couche BN dans la couche linéaire ;
- écrêtage de gradient, régularisation max-norm, dropout de Monte-Carlo ;
- optimiseurs écrits à la main sur une fonction 2D (momentum, Nesterov, AdaGrad, RMSProp,
  Adam, AdaMax, NAdam, AdamW) ;
- échéanciers de taux d'apprentissage (exponentiel, cosinus, redémarrages, 1cycle...) ;
- une boucle d'entraînement compacte, avec les données entièrement chargées sur le device.

Toutes les fonctions sont documentées en français et testées dans ``tests/test_ch11.py``.
"""

import copy
import math
import time

import numpy as np

try:  # PyTorch est requis pour la plupart des outils, mais pas pour les fonctions NumPy
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = nn = F = None


# =========================================================================== activations
def _erf(z):
    from scipy.special import erf

    return erf(z)


def sigmoid(z):
    """Fonction logistique, stable numériquement."""
    z = np.asarray(z, dtype=float)
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def softplus(z):
    """softplus(z) = log(1 + exp(z)), stable."""
    z = np.asarray(z, dtype=float)
    return np.logaddexp(0, z)


def relu(z):
    return np.maximum(0, z)


def leaky_relu(z, alpha=0.2):
    return np.where(z >= 0, z, alpha * z)


def elu(z, alpha=1.0):
    z = np.asarray(z, dtype=float)
    return np.where(z >= 0, z, alpha * np.expm1(np.minimum(z, 0)))


#: constantes de SELU (Klambauer et al., 2017)
SELU_ALPHA = 1.6732632423543772
SELU_SCALE = 1.0507009873554805


def selu(z):
    return SELU_SCALE * elu(z, SELU_ALPHA)


def gelu(z):
    """GELU exacte : z * Phi(z), Phi étant la fonction de répartition de N(0, 1)."""
    z = np.asarray(z, dtype=float)
    return z * 0.5 * (1 + _erf(z / np.sqrt(2)))


def swish(z, beta=1.0):
    """Swish (ou SiLU quand beta = 1) : z * sigmoid(beta z)."""
    return z * sigmoid(beta * np.asarray(z, dtype=float))


def mish(z):
    return z * np.tanh(softplus(z))


def relu2(z):
    """ReLU au carré."""
    return np.maximum(0, z) ** 2


#: nom -> fonction (NumPy), dans l'ordre de présentation du cours
ACTIVATIONS = {
    "sigmoïde": sigmoid,
    "tanh": np.tanh,
    "ReLU": relu,
    "Leaky ReLU": leaky_relu,
    "ELU": elu,
    "SELU": selu,
    "GELU": gelu,
    "Swish": swish,
    "Mish": mish,
    "ReLU²": relu2,
}


def derivative(f, z, eps=1e-5):
    """Dérivée numérique centrée de ``f`` en ``z`` (suffisant pour tracer les courbes)."""
    z = np.asarray(z, dtype=float)
    return (f(z + eps) - f(z - eps)) / (2 * eps)


# =========================================================================== initialisations
def init_std(fan_in, fan_out, scheme):
    """Écart-type de la loi normale pour une initialisation donnée.

    ``scheme`` : ``"glorot"`` (1 / fan_avg), ``"he"`` (2 / fan_in), ``"lecun"`` (1 / fan_in),
    ``"normal"`` (écart-type 1, l'ancienne pratique), ou un nombre (écart-type fixe).
    """
    if isinstance(scheme, (int, float)):
        return float(scheme)
    if scheme == "normal":
        return 1.0
    if scheme == "glorot":
        return math.sqrt(2 / (fan_in + fan_out))
    if scheme == "he":
        return math.sqrt(2 / fan_in)
    if scheme == "lecun":
        return math.sqrt(1 / fan_in)
    if scheme == "pytorch":  # nn.Linear par défaut : uniforme sur +-1/sqrt(fan_in)
        return math.sqrt(1 / (3 * fan_in))
    raise ValueError(f"initialisation inconnue : {scheme}")


def init_weights(fan_in, fan_out, scheme="he", dist="normal", rng=None):
    """Matrice de poids (fan_in, fan_out) tirée selon ``scheme``.

    ``dist="uniform"`` tire dans [-r, r] avec r = sqrt(3) sigma (même variance).
    """
    rng = np.random.default_rng(rng)
    s = init_std(fan_in, fan_out, scheme)
    if dist == "uniform":
        r = math.sqrt(3) * s
        return rng.uniform(-r, r, (fan_in, fan_out))
    return rng.normal(0, s, (fan_in, fan_out))


def init_module(module, scheme="he", zero_bias=True):
    """Fonction à passer à ``model.apply`` : initialise chaque ``nn.Linear`` (loi normale)."""
    if isinstance(module, nn.Linear):
        fan_out, fan_in = module.weight.shape
        if scheme == "pytorch":
            module.reset_parameters()
        elif scheme == "orthogonal":
            nn.init.orthogonal_(module.weight)
        else:
            with torch.no_grad():
                module.weight.normal_(0, init_std(fan_in, fan_out, scheme))
        if zero_bias and module.bias is not None and scheme != "pytorch":
            nn.init.zeros_(module.bias)


TORCH_ACTIVATIONS = {
    "sigmoid": lambda: nn.Sigmoid(),
    "tanh": lambda: nn.Tanh(),
    "relu": lambda: nn.ReLU(),
    "leaky_relu": lambda: nn.LeakyReLU(0.2),
    "elu": lambda: nn.ELU(),
    "selu": lambda: nn.SELU(),
    "gelu": lambda: nn.GELU(),
    "swish": lambda: nn.SiLU(),
    "mish": lambda: nn.Mish(),
    "identity": lambda: nn.Identity(),
}


def make_mlp(n_inputs, n_outputs, width=100, depth=5, activation="relu", init="he",
             norm=None, dropout=0.0, dropout_cls=None, flatten=False):
    """MLP « en couches empilées » : ``depth`` couches cachées de ``width`` neurones.

    ``norm`` : ``None``, ``"bn"`` (BatchNorm1d avant l'activation, couche sans biais) ou
    ``"ln"`` (LayerNorm avant l'activation). ``dropout`` : taux appliqué avant chaque
    couche linéaire cachée et de sortie (``dropout_cls`` permet ``nn.AlphaDropout``...).
    """
    layers = [nn.Flatten()] if flatten else []
    dropout_cls = dropout_cls or nn.Dropout
    n_in = n_inputs
    for _ in range(depth):
        if dropout:
            layers.append(dropout_cls(dropout))
        layers.append(nn.Linear(n_in, width, bias=(norm != "bn")))
        if norm == "bn":
            layers.append(nn.BatchNorm1d(width))
        elif norm == "ln":
            layers.append(nn.LayerNorm(width))
        layers.append(TORCH_ACTIVATIONS[activation]())
        n_in = width
    if dropout:
        layers.append(dropout_cls(dropout))
    layers.append(nn.Linear(n_in, n_outputs))
    model = nn.Sequential(*layers)
    if init is not None:
        model.apply(lambda m: init_module(m, init))
    return model


def layer_stats(model, X, y=None, loss_fn=None):
    """Activations et gradients, couche par couche, pour un lot ``X``.

    Renvoie un dict avec ``"activations"`` (sorties de chaque module d'activation, en NumPy),
    ``"grads"`` (gradient de la perte par rapport aux poids de chaque ``nn.Linear``) et
    ``"pre"`` (entrées de chaque activation). Si ``y`` est absent, la perte est la somme des
    sorties (seule la forme des gradients nous intéresse alors).
    """
    acts, pres = [], []
    act_types = tuple(type(f()) for f in TORCH_ACTIVATIONS.values() if not isinstance(f(), nn.Identity))
    def hook(m, inp, out):
        pres.append(inp[0].detach().cpu().numpy().ravel())
        acts.append(out.detach().cpu().numpy().ravel())

    hooks = [mod.register_forward_hook(hook) for mod in model.modules()
             if isinstance(mod, act_types)]
    model.zero_grad()
    out = model(X)
    loss = out.sum() if y is None else loss_fn(out, y)
    loss.backward()
    for h in hooks:
        h.remove()
    grads = [m.weight.grad.detach().cpu().numpy().ravel() for m in model.modules()
             if isinstance(m, nn.Linear)]
    return {"activations": acts, "pre": pres, "grads": grads, "loss": float(loss.detach())}


def dead_fraction(model, X):
    """Proportion de neurones ReLU « morts » (sortie nulle pour toutes les instances de X)."""
    outs = []
    def hook(m, i, o):
        outs.append(o.detach())

    hooks = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.ReLU)]
    with torch.no_grad():
        model(X)
    for h in hooks:
        h.remove()
    return [float((o.reshape(o.shape[0], -1) <= 0).all(dim=0).float().mean()) for o in outs]


# =========================================================================== normalisations
def batchnorm_forward(X, gamma, beta, eps=1e-5):
    """Normalisation par lots (équation du livre), en NumPy, sur un lot (m, n)."""
    mu = X.mean(axis=0)
    var = X.var(axis=0)
    Xhat = (X - mu) / np.sqrt(var + eps)
    return gamma * Xhat + beta, mu, var


def layernorm_forward(X, gamma, beta, eps=1e-5):
    """Normalisation par couche : mêmes calculs, mais le long des caractéristiques."""
    mu = X.mean(axis=-1, keepdims=True)
    var = X.var(axis=-1, keepdims=True)
    return gamma * (X - mu) / np.sqrt(var + eps) + beta


def fuse_linear_bn(linear, bn):
    """Fusionne ``Linear`` suivie de ``BatchNorm1d`` (mode évaluation) en une seule ``Linear``.

    W' = gamma W / sigma, b' = gamma (b - mu) / sigma + beta, avec sigma = sqrt(var + eps).
    """
    fused = nn.Linear(linear.in_features, linear.out_features, bias=True)
    sigma = torch.sqrt(bn.running_var + bn.eps)
    g = bn.weight / sigma
    b = linear.bias if linear.bias is not None else torch.zeros_like(bn.running_mean)
    with torch.no_grad():
        fused.weight.copy_(linear.weight * g[:, None])
        fused.bias.copy_(g * (b - bn.running_mean) + bn.bias)
    return fused


# =========================================================================== gradients
def clip_by_norm(g, max_norm):
    """Réduit le vecteur ``g`` pour que sa norme ne dépasse pas ``max_norm`` (direction gardée)."""
    g = np.asarray(g, dtype=float)
    n = np.linalg.norm(g)
    return g * (max_norm / n) if n > max_norm else g


def clip_by_value(g, clip_value):
    """Écrête chaque composante dans [-clip_value, clip_value] (direction modifiée)."""
    return np.clip(np.asarray(g, dtype=float), -clip_value, clip_value)


def apply_max_norm(model, max_norm=2.0, eps=1e-8, dim=1):
    """Régularisation max-norm : la norme des poids entrants de chaque neurone est <= max_norm."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "bias" not in name and p.ndim > 1:
                norm = p.norm(p=2, dim=dim, keepdim=True)
                p *= torch.clamp(norm, 0, max_norm) / (eps + norm)


# =========================================================================== dropout
if nn is not None:
    class McDropout(nn.Dropout):
        """Dropout qui reste actif même en mode évaluation (dropout de Monte-Carlo)."""

        def forward(self, x):
            return F.dropout(x, self.p, training=True)


def mc_predict(model, X, n_samples=100, batch_size=None):
    """Prédictions MC dropout : (moyenne, écart-type) des probabilités sur ``n_samples`` passes.

    Le modèle est passé en mode évaluation, puis ses couches de dropout sont remises en mode
    entraînement. Renvoie aussi le tableau complet (n_samples, m, n_classes).
    """
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.AlphaDropout)):
            m.train()
    with torch.no_grad():
        probas = torch.stack([F.softmax(model(X), dim=-1) for _ in range(n_samples)])
    model.eval()
    return probas.mean(0), probas.std(0), probas


# =========================================================================== optimiseurs 2D
def rosenbrock(x, y, a=1.0, b=100.0):
    """Fonction de Rosenbrock : vallée courbe et étroite, minimum en (a, a²)."""
    return (a - x) ** 2 + b * (y - x ** 2) ** 2


def rosenbrock_grad(p, a=1.0, b=100.0):
    x, y = p
    return np.array([-2 * (a - x) - 4 * b * x * (y - x ** 2), 2 * b * (y - x ** 2)])


def elongated_bowl(x, y, k=20.0):
    """Bol quadratique allongé : courbure 1 selon x et k selon y."""
    return 0.5 * (x ** 2 + k * y ** 2)


def elongated_bowl_grad(p, k=20.0):
    return np.array([p[0], k * p[1]])


def optimize_2d(grad, theta0, method="sgd", lr=0.01, n_steps=200, beta=0.9, beta1=0.9,
                beta2=0.999, alpha=0.9, eps=1e-8, weight_decay=0.0):
    """Applique un optimiseur, écrit à la main, à partir de ``theta0`` ; renvoie la trajectoire.

    Méthodes : ``sgd``, ``momentum``, ``nesterov``, ``adagrad``, ``rmsprop``, ``adam``,
    ``adamax``, ``nadam``, ``adamw``. Les formules suivent celles du livre. Pour Nesterov,
    on utilise la forme équivalente de PyTorch (gradient évalué au point courant, puis
    correction ``g + beta v``) afin d'être comparable à ``torch.optim.SGD(nesterov=True)``.
    """
    th = np.array(theta0, dtype=float)
    path = [th.copy()]
    m = np.zeros_like(th)
    s = np.zeros_like(th)
    for t in range(1, n_steps + 1):
        g = grad(th)
        if method == "sgd":
            th = th - lr * g
        elif method == "momentum":  # m <- beta m - eta g ; theta <- theta + m
            m = beta * m - lr * g
            th = th + m
        elif method == "nesterov":  # forme PyTorch : v <- beta v + g ; theta -= eta (g + beta v)
            m = beta * m + g
            th = th - lr * (g + beta * m)
        elif method == "adagrad":
            s = s + g * g
            th = th - lr * g / (np.sqrt(s) + 1e-10)
        elif method == "rmsprop":
            s = alpha * s + (1 - alpha) * g * g
            th = th - lr * g / (np.sqrt(s) + eps)
        elif method in ("adam", "adamw"):
            if method == "adamw":
                th = th * (1 - lr * weight_decay)
            m = beta1 * m + (1 - beta1) * g
            s = beta2 * s + (1 - beta2) * g * g
            mh = m / (1 - beta1 ** t)
            sh = s / (1 - beta2 ** t)
            th = th - lr * mh / (np.sqrt(sh) + eps)
        elif method == "adamax":
            m = beta1 * m + (1 - beta1) * g
            s = np.maximum(beta2 * s, np.abs(g) + eps)
            th = th - lr / (1 - beta1 ** t) * m / s
        elif method == "nadam":  # version simplifiée (sans décroissance du moment)
            m = beta1 * m + (1 - beta1) * g
            s = beta2 * s + (1 - beta2) * g * g
            mh = beta1 * m / (1 - beta1 ** (t + 1)) + (1 - beta1) * g / (1 - beta1 ** t)
            sh = s / (1 - beta2 ** t)
            th = th - lr * mh / (np.sqrt(sh) + eps)
        else:
            raise ValueError(method)
        path.append(th.copy())
    return np.array(path)


def torch_optimize_2d(grad, theta0, opt_factory, n_steps=200):
    """Même expérience avec un optimiseur PyTorch (``opt_factory(params) -> optimiseur``)."""
    p = torch.tensor(np.array(theta0, dtype=float), requires_grad=True)
    opt = opt_factory([p])
    path = [p.detach().numpy().copy()]
    for _ in range(n_steps):
        opt.zero_grad()
        p.grad = torch.tensor(grad(p.detach().numpy()))
        opt.step()
        path.append(p.detach().numpy().copy())
    return np.array(path)


# =========================================================================== échéanciers
def lr_schedule(kind, n_steps, lr_max=0.1, lr_min=0.0, gamma=0.9, t0=10, t_mult=2,
                warmup=0, start_factor=0.1, final_div=100.0, pct_up=0.45):
    """Taux d'apprentissage à chaque pas (0 à n_steps - 1) pour un échéancier donné.

    - ``constant`` ; ``exponential`` : lr_max * gamma**t ;
    - ``cosine`` : lr_min + (lr_max - lr_min) (1 + cos(pi t / T)) / 2 avec T = n_steps ;
    - ``cosine_restarts`` : cosinus répété, première période ``t0``, multipliée par ``t_mult`` ;
    - ``onecycle`` (version de L. Smith) : montée linéaire de lr_max/10 à lr_max pendant
      ``pct_up`` du temps, redescente symétrique, puis chute linéaire jusqu'à
      lr_max / (10 * final_div) pendant le reste ;
    - ``warmup`` (pas de montée linéaire depuis start_factor * lr_max) peut préfixer
      ``constant``, ``exponential`` ou ``cosine``.
    """
    t = np.arange(n_steps, dtype=float)
    if kind == "constant":
        lr = np.full(n_steps, lr_max)
    elif kind == "exponential":
        lr = lr_max * gamma ** t
    elif kind == "cosine":
        lr = lr_min + (lr_max - lr_min) * (1 + np.cos(np.pi * t / n_steps)) / 2
    elif kind == "cosine_restarts":
        lr = np.empty(n_steps)
        start, T = 0, t0
        while start < n_steps:
            seg = np.arange(min(T, n_steps - start))
            lr[start:start + len(seg)] = lr_min + (lr_max - lr_min) * (1 + np.cos(np.pi * seg / T)) / 2
            start += T
            T *= t_mult
    elif kind == "onecycle":
        lr0 = lr_max / 10
        n_up = int(pct_up * n_steps)
        n_down = n_up
        lr = np.empty(n_steps)
        lr[:n_up] = np.linspace(lr0, lr_max, n_up, endpoint=False)
        lr[n_up:n_up + n_down] = np.linspace(lr_max, lr0, n_down, endpoint=False)
        rest = n_steps - 2 * n_up
        lr[2 * n_up:] = np.linspace(lr0, lr0 / final_div, rest)
    else:
        raise ValueError(kind)
    if warmup:
        w = min(warmup, n_steps)
        lr[:w] = lr_max * (start_factor + (1 - start_factor) * t[:w] / w)
        if kind in ("exponential", "cosine"):  # l'échéancier principal démarre après le warm-up
            rest = lr_schedule(kind, n_steps - w, lr_max, lr_min, gamma)
            lr[w:] = rest
    return lr


def record_torch_schedule(make_scheduler, n_steps, lr=0.1, momentum=None):
    """Taux (et momentum) appliqués à chaque pas par un échéancier PyTorch."""
    p = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([p], lr=lr, momentum=0.9 if momentum is None else momentum)
    sched = make_scheduler(opt)
    lrs, moms = [], []
    for _ in range(n_steps):
        lrs.append(opt.param_groups[0]["lr"])
        moms.append(opt.param_groups[0]["momentum"])
        opt.step()
        sched.step()
    return np.array(lrs), np.array(moms)


# =========================================================================== données
def split_tensors(X, y, n_valid, device, standardize=True, scale=255.0):
    """Découpe (X, y) en entraînement / validation, met à l'échelle et envoie sur ``device``."""
    X = torch.as_tensor(np.asarray(X, dtype=np.float32) / scale)
    y = torch.as_tensor(np.asarray(y, dtype=np.int64))
    Xtr, ytr, Xva, yva = X[:-n_valid], y[:-n_valid], X[-n_valid:], y[-n_valid:]
    if standardize:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-7
        Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    return Xtr.to(device), ytr.to(device), Xva.to(device), yva.to(device)


def load_fashion(device, n_train=None, n_valid=5000, standardize=True):
    """Fashion-MNIST sur ``device`` : dict ``train``/``valid``/``test`` de tenseurs aplatis.

    Les 60 000 images d'entraînement sont coupées en 55 000 + 5 000 (validation) ;
    ``n_train`` limite au besoin la taille du jeu d'entraînement.
    """
    from homl.ch09_neurones import load_fashion_mnist

    X, y = load_fashion_mnist()
    X = X.astype(np.float32) / 255.0
    Xtr_full, ytr_full, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]
    Xtr, ytr = Xtr_full[:-n_valid], ytr_full[:-n_valid]
    Xva, yva = Xtr_full[-n_valid:], ytr_full[-n_valid:]
    if n_train is not None:
        Xtr, ytr = Xtr[:n_train], ytr[:n_train]
    if standardize:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
        Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    return {"train": (t(Xtr), t(ytr, torch.long)), "valid": (t(Xva), t(yva, torch.long)),
            "test": (t(Xte), t(yte, torch.long))}


def load_cifar10(device, n_valid=5000, flatten=True):
    """CIFAR-10 (torchvision) sur ``device`` : dict ``train``/``valid``/``test``.

    Pixels ramenés dans [0, 1] ; la standardisation est laissée au modèle ou à l'appelant.
    """
    import torchvision
    from homl.utils import data_path

    root = data_path("torchvision")
    tr = torchvision.datasets.CIFAR10(root=root, train=True, download=True)
    te = torchvision.datasets.CIFAR10(root=root, train=False, download=True)

    def conv(ds):
        X = torch.as_tensor(ds.data).permute(0, 3, 1, 2).float() / 255.0  # (m, 3, 32, 32)
        if flatten:
            X = X.reshape(len(X), -1)
        return X, torch.as_tensor(ds.targets)

    Xtr, ytr = conv(tr)
    Xte, yte = conv(te)
    return {"train": (Xtr[:-n_valid].to(device), ytr[:-n_valid].to(device)),
            "valid": (Xtr[-n_valid:].to(device), ytr[-n_valid:].to(device)),
            "test": (Xte.to(device), yte.to(device))}


# =========================================================================== entraînement
@torch.no_grad() if torch is not None else (lambda f: f)
def evaluate(model, X, y, loss_fn=None, batch_size=2048):
    """(perte moyenne, exactitude) du modèle en mode évaluation."""
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    was_training = model.training
    model.eval()
    tot_loss, correct = 0.0, 0
    for i in range(0, len(X), batch_size):
        out = model(X[i:i + batch_size])
        yb = y[i:i + batch_size]
        tot_loss += float(loss_fn(out, yb)) * len(yb)
        if yb.is_floating_point() and yb.ndim > 1:  # régression (autoencodeur...) : pas d'exactitude
            continue
        if out.ndim == 2 and out.shape[1] > 1:
            correct += int((out.argmax(1) == yb).sum())
        else:
            correct += int(((out.squeeze(-1) > 0).long() == yb.long()).sum())
    model.train(was_training)
    return tot_loss / len(X), correct / len(X)


def train(model, data, optimizer, n_epochs=10, batch_size=64, loss_fn=None, scheduler=None,
          step_per="epoch", clip_norm=None, max_norm=None, extra_loss=None, patience=None,
          eval_train=False, seed=42, log_every_step=False):
    """Boucle d'entraînement compacte, données déjà sur le device (``data`` : dict de tenseurs).

    - ``scheduler`` : échéancier PyTorch, appelé à chaque époque (``step_per="epoch"``), à
      chaque lot (``"batch"``) ou avec l'exactitude de validation (``"plateau"``) ;
    - ``clip_norm`` : écrêtage de la norme du gradient ; ``max_norm`` : régularisation max-norm ;
    - ``extra_loss(model)`` : terme ajouté à la perte (régularisation l1/l2 manuelle) ;
    - ``patience`` : arrêt précoce sur l'exactitude de validation (meilleurs poids restaurés).

    Renvoie un historique (dict de listes) : pertes et exactitudes par époque, taux
    d'apprentissage, temps écoulé et, si ``log_every_step``, la perte de chaque lot.
    """
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    Xtr, ytr = data["train"]
    Xva, yva = data["valid"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    hist = {k: [] for k in ("train_loss", "valid_loss", "valid_acc", "train_acc", "lr", "time",
                            "step_loss")}
    best, best_state, wait = -1.0, None, 0
    t0 = time.perf_counter()
    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(Xtr.device)
        tot, n = 0.0, 0
        hist["lr"].append(optimizer.param_groups[0]["lr"])
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx], ytr[idx]
            out = model(xb)
            loss = loss_fn(out, yb)
            full = loss + extra_loss(model) if extra_loss is not None else loss
            optimizer.zero_grad()
            full.backward()
            if clip_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()
            if max_norm is not None:
                apply_max_norm(model, max_norm)
            if scheduler is not None and step_per == "batch":
                scheduler.step()
            lv = loss.detach()
            tot += lv * len(yb)
            n += len(yb)
            if log_every_step:
                hist["step_loss"].append(lv)
        tr_loss = float(tot) / n
        if not math.isfinite(tr_loss):
            tr_loss = float("nan")
        vl, va = evaluate(model, Xva, yva, loss_fn)
        hist["train_loss"].append(tr_loss)
        hist["valid_loss"].append(vl)
        hist["valid_acc"].append(va)
        if eval_train:
            hist["train_acc"].append(evaluate(model, Xtr, ytr, loss_fn)[1])
        hist["time"].append(time.perf_counter() - t0)
        if scheduler is not None:
            if step_per == "epoch":
                scheduler.step()
            elif step_per == "plateau":
                scheduler.step(va)
        if patience is not None:
            if va > best:
                best, wait = va, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= patience:
                    break
        if not math.isfinite(tr_loss):
            break
    if patience is not None and best_state is not None:
        model.load_state_dict(best_state)
    hist["step_loss"] = [float(v) for v in hist["step_loss"]]
    return hist


def lr_find(make_model, make_optimizer, data, lr_min=1e-5, lr_max=1.0, n_iter=300,
            batch_size=64, loss_fn=None, seed=42):
    """Test de plage de taux : taux multiplié à chaque lot, de lr_min à lr_max.

    Renvoie (taux, pertes lissées). Le bon taux est environ 10 fois plus petit que celui
    où la perte remonte franchement.
    """
    torch.manual_seed(seed)
    model = make_model()
    opt = make_optimizer(model.parameters(), lr_min)
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    Xtr, ytr = data["train"]
    factor = (lr_max / lr_min) ** (1 / n_iter)
    lrs, losses, avg = [], [], None
    g = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for it in range(n_iter):
        idx = torch.randint(0, len(Xtr), (batch_size,), generator=g).to(Xtr.device)
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        lv = float(loss.detach())
        avg = lv if avg is None else 0.95 * avg + 0.05 * lv
        lrs.append(opt.param_groups[0]["lr"])
        losses.append(avg / (1 - 0.95 ** (it + 1)) if it < 50 else avg)
        if not math.isfinite(lv) or (it > 20 and avg > 4 * min(losses)):
            break
        for pg in opt.param_groups:
            pg["lr"] *= factor
    return np.array(lrs), np.array(losses)


def suggest_lr(lrs, losses):
    """Taux suggéré : dix fois plus petit que celui qui minimise la perte lissée."""
    return float(lrs[int(np.nanargmin(losses))] / 10)
