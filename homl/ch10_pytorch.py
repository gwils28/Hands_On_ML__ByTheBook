"""Chapitre 10 : outils réutilisables pour construire et entraîner des réseaux avec PyTorch.

Contenu
-------
- chargement des données du chapitre : California housing (découpage entraînement /
  validation / test identique à celui du chapitre 9) et Fashion-MNIST via TorchVision, sous
  forme de tenseurs en mémoire ;
- ``TensorBatchLoader`` : un chargeur de mini-lots minimaliste pour des tenseurs déjà en
  mémoire (éventuellement déjà sur le GPU), beaucoup plus rapide que ``DataLoader`` quand le
  jeu de données tient en mémoire ;
- ``to_device`` / ``call_model`` : déplacer un lot (tenseur, liste ou dictionnaire de
  tenseurs) vers un device et appeler un modèle à une, plusieurs ou des entrées nommées ;
- une boucle d'entraînement générique ``fit`` (mini-lots, suivi de la perte et d'une métrique
  sur l'entraînement et la validation, sorties multiples pondérées) et les fonctions
  d'évaluation ``evaluate`` (métrique par lot puis agrégation) et ``evaluate_tm`` (métrique
  « en flux » de TorchMetrics) ;
- ``predict`` : logits et cibles d'un chargeur complet ;
- helpers de figures : courbes d'apprentissage, graphe de calcul d'autograd dessiné aux
  couleurs de la charte (en parcourant ``grad_fn.next_functions``) ;
- ``time_it`` : chronométrage correct sur CPU comme sur GPU (synchronisation CUDA).

Conventions : les chargeurs renvoient des tuples ``(entrées..., cible)`` ; les entrées
peuvent être un tenseur, plusieurs tenseurs, ou un dictionnaire ``{nom: tenseur}`` dont les
clés correspondent aux arguments de ``forward()``.
"""

import math
import time

import numpy as np
import torch
from torch import nn

from .utils import data_path

FASHION_CLASSES_FR = ["T-shirt/haut", "Pantalon", "Pull", "Robe", "Manteau", "Sandale",
                      "Chemise", "Basket", "Sac", "Bottine"]


# --------------------------------------------------------------------------- données


def load_california_split(random_state=42):
    """California housing découpé comme au chapitre 9 (NumPy, non standardisé).

    Renvoie ``(X_train, X_valid, X_test, y_train, y_valid, y_test)`` : 11 610 / 3 870 /
    5 160 instances, 8 caractéristiques, cible en centaines de milliers de dollars.
    """
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split

    housing = fetch_california_housing(data_home=data_path("sklearn"))
    X_full, X_test, y_full, y_test = train_test_split(housing.data, housing.target,
                                                      random_state=random_state)
    X_train, X_valid, y_train, y_valid = train_test_split(X_full, y_full,
                                                          random_state=random_state)
    return X_train, X_valid, X_test, y_train, y_valid, y_test


def california_tensors(random_state=42):
    """California housing en tenseurs float32 standardisés (statistiques du seul jeu
    d'entraînement), cibles en vecteurs colonnes. Renvoie un dictionnaire."""
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_california_split(random_state)
    X_train, X_valid, X_test = (torch.FloatTensor(a) for a in (X_train, X_valid, X_test))
    means = X_train.mean(dim=0, keepdim=True)
    stds = X_train.std(dim=0, keepdim=True)
    d = {"X_train": (X_train - means) / stds, "X_valid": (X_valid - means) / stds,
         "X_test": (X_test - means) / stds}
    for k, v in (("y_train", y_train), ("y_valid", y_valid), ("y_test", y_test)):
        d[k] = torch.FloatTensor(v).reshape(-1, 1)
    d["means"], d["stds"] = means, stds
    return d


def fashion_mnist_tensors(n_valid=5_000, seed=42):
    """Fashion-MNIST via TorchVision, converti une fois pour toutes en tenseurs float32.

    Les images ont la forme ``[1, 28, 28]`` (canal en premier) et des intensités dans
    [0, 1], exactement comme avec la transformation ``ToTensor()``. Les ``n_valid`` images de
    validation sont tirées au hasard dans les 60 000 images d'entraînement (comme
    ``random_split``). Renvoie un dictionnaire de tenseurs (``X_train``, ``y_train``,
    ``X_valid``, ``y_valid``, ``X_test``, ``y_test``) et la liste des classes.
    """
    import torchvision

    root = data_path("torchvision")
    tv = torchvision.datasets.FashionMNIST(root=root, train=True, download=True)
    te = torchvision.datasets.FashionMNIST(root=root, train=False, download=True)
    X = tv.data.unsqueeze(1).float() / 255.0
    y = tv.targets.clone()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    tr, va = perm[n_valid:], perm[:n_valid]
    d = {"X_train": X[tr], "y_train": y[tr], "X_valid": X[va], "y_valid": y[va],
         "X_test": te.data.unsqueeze(1).float() / 255.0, "y_test": te.targets.clone()}
    return d, list(tv.classes)


class TensorBatchLoader:
    """Itérable de mini-lots sur des tenseurs en mémoire (même premier axe).

    Fait le même travail qu'un ``DataLoader(TensorDataset(...), batch_size, shuffle)`` mais
    découpe les tenseurs par indexation vectorisée au lieu d'assembler les lots instance par
    instance : sur de petits modèles, c'est souvent dix fois plus rapide. Si les tenseurs sont
    déjà sur le GPU, aucun transfert n'a lieu pendant l'entraînement.
    """

    def __init__(self, *tensors, batch_size=32, shuffle=False, seed=None, drop_last=False):
        n = len(tensors[0])
        assert all(len(t) == n for t in tensors), "tous les tenseurs doivent avoir la même longueur"
        self.tensors = tensors
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.generator = torch.Generator().manual_seed(seed) if seed is not None else None

    def __len__(self):
        n = len(self.tensors[0])
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self):
        n = len(self.tensors[0])
        device = self.tensors[0].device
        if self.shuffle:
            idx = torch.randperm(n, generator=self.generator).to(device)
        else:
            idx = torch.arange(n, device=device)
        for k in range(len(self)):
            b = idx[k * self.batch_size:(k + 1) * self.batch_size]
            yield tuple(t[b] for t in self.tensors)


# --------------------------------------------------------------------------- lots et modèles


def to_device(obj, device, non_blocking=False):
    """Déplace un tenseur, une liste/tuple ou un dictionnaire de tenseurs vers ``device``."""
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: to_device(v, device, non_blocking) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device, non_blocking) for v in obj)
    return obj


def split_batch(batch):
    """Sépare un lot ``(entrées..., cible)`` en ``(entrées, cible)``.

    Les entrées valent un tenseur s'il n'y en a qu'une, un dictionnaire si le lot est de la
    forme ``(dict, cible)``, sinon une liste de tenseurs.
    """
    *inputs, y = batch
    if len(inputs) == 1:
        inputs = inputs[0]
    return inputs, y


def call_model(model, inputs):
    """Appelle ``model`` avec un tenseur, une liste de tenseurs (``*``) ou un dict (``**``)."""
    if isinstance(inputs, dict):
        return model(**inputs)
    if isinstance(inputs, (list, tuple)):
        return model(*inputs)
    return model(inputs)


def _main_output(y_pred):
    """Sortie principale d'un modèle (la première s'il en renvoie plusieurs)."""
    return y_pred[0] if isinstance(y_pred, (tuple, list)) else y_pred


# --------------------------------------------------------------------------- entraînement


def train_epoch(model, optimizer, criterion, loader, device="cpu", loss_weights=None,
                metric=None):
    """Une époque de descente de gradient par mini-lots ; renvoie ``(perte moyenne, métrique)``.

    ``loss_weights`` : pour un modèle à plusieurs sorties qui visent toutes la même cible,
    poids de chaque perte dans la perte totale (ex. ``(0.8, 0.2)``). ``metric`` : métrique
    TorchMetrics (sur la sortie principale) mise à jour à chaque lot, ou ``None``.
    """
    model.train()
    total, n = 0.0, 0
    if metric is not None:
        metric.reset()
    for batch in loader:
        inputs, y = split_batch(to_device(batch, device))
        y_pred = call_model(model, inputs)
        if loss_weights is None:
            loss = criterion(y_pred, y)
        else:
            loss = sum(w * criterion(out, y) for w, out in zip(loss_weights, y_pred))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        bs = len(y)
        total += loss.item() * bs
        n += bs
        if metric is not None:
            metric.update(_main_output(y_pred).detach(), y)
    return total / n, (metric.compute().item() if metric is not None else None)


def fit(model, optimizer, criterion, train_loader, n_epochs, valid_loader=None, metric=None,
        device="cpu", loss_weights=None, verbose=1, scheduler=None, callback=None):
    """Boucle d'entraînement générique ; renvoie l'historique sous forme de dictionnaire.

    À chaque époque : une passe d'entraînement (``train_epoch``), puis, si ``valid_loader``
    est fourni, une évaluation de la perte et de ``metric`` sur la validation. ``verbose`` :
    0 (silencieux), 1 (quelques lignes), 2 (une ligne par époque). ``callback(epoch, hist)``
    est appelé après chaque époque ; s'il renvoie ``True``, l'entraînement s'arrête.

    Clés de l'historique : ``train_loss``, ``valid_loss``, ``train_metric``,
    ``valid_metric`` (listes, une valeur par époque) et ``time`` (secondes cumulées).
    """
    hist = {"train_loss": [], "valid_loss": [], "train_metric": [], "valid_metric": [],
            "time": []}
    t0 = time.perf_counter()
    show = set()
    if verbose == 1:
        show = {0, n_epochs - 1} | set(range(0, n_epochs, max(1, n_epochs // 5)))
    for epoch in range(n_epochs):
        tl, tm = train_epoch(model, optimizer, criterion, train_loader, device, loss_weights,
                             metric)
        hist["train_loss"].append(tl)
        hist["train_metric"].append(tm)
        if valid_loader is not None:
            vl = evaluate(model, valid_loader, criterion, device=device)
            hist["valid_loss"].append(vl)
            vm = evaluate_tm(model, valid_loader, metric, device) if metric is not None else None
            hist["valid_metric"].append(vm)
        if scheduler is not None:
            scheduler.step()
        hist["time"].append(time.perf_counter() - t0)
        if verbose == 2 or epoch in show:
            msg = f"époque {epoch + 1:>3}/{n_epochs}  perte entr. {tl:.4f}"
            if tm is not None:
                msg += f"  métrique entr. {tm:.4f}"
            if valid_loader is not None:
                msg += f"  perte valid. {hist['valid_loss'][-1]:.4f}"
                if hist["valid_metric"][-1] is not None:
                    msg += f"  métrique valid. {hist['valid_metric'][-1]:.4f}"
            print(msg)
        if callback is not None and callback(epoch, hist):
            break
    return hist


def evaluate(model, loader, metric_fn, aggregate_fn=None, device="cpu", weighted=True):
    """Évalue ``metric_fn(y_pred, y)`` lot par lot puis agrège.

    Par défaut (``aggregate_fn=None``) : moyenne des valeurs par lot pondérée par la taille
    des lots (``weighted=True``), ce qui donne exactement la valeur globale pour une métrique
    additive comme la MSE. ``aggregate_fn`` reçoit sinon le tenseur des valeurs par lot (ex.
    ``torch.mean`` pour la moyenne simple du livre). Renvoie un flottant Python.
    """
    model.eval()
    values, sizes = [], []
    with torch.no_grad():
        for batch in loader:
            inputs, y = split_batch(to_device(batch, device))
            y_pred = _main_output(call_model(model, inputs))
            values.append(torch.as_tensor(metric_fn(y_pred, y)).float())
            sizes.append(len(y))
    values = torch.stack(values)
    if aggregate_fn is not None:
        return float(aggregate_fn(values))
    if weighted:
        w = torch.tensor(sizes, dtype=torch.float32, device=values.device)
        return float((values * w).sum() / w.sum())
    return float(values.mean())


def evaluate_tm(model, loader, metric, device="cpu"):
    """Évalue une métrique « en flux » de TorchMetrics (``reset`` / ``update`` / ``compute``)."""
    model.eval()
    metric.reset()
    with torch.no_grad():
        for batch in loader:
            inputs, y = split_batch(to_device(batch, device))
            metric.update(_main_output(call_model(model, inputs)), y)
    return metric.compute().item()


def predict(model, loader, device="cpu"):
    """Sorties (logits) et cibles d'un chargeur complet, concaténées sur le CPU."""
    model.eval()
    outs, ys = [], []
    with torch.no_grad():
        for batch in loader:
            inputs, y = split_batch(to_device(batch, device))
            outs.append(_main_output(call_model(model, inputs)).cpu())
            ys.append(y.cpu())
    return torch.cat(outs), torch.cat(ys)


# --------------------------------------------------------------------------- modèles du chapitre


class ImageClassifier(nn.Module):
    """MLP de classification d'images : ``Flatten`` puis deux couches cachées ReLU.

    La sortie est un vecteur de **logits** (pas de softmax) : la perte
    ``nn.CrossEntropyLoss`` les attend tels quels.
    """

    def __init__(self, n_inputs=28 * 28, n_hidden1=300, n_hidden2=100, n_classes=10):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_inputs, n_hidden1), nn.ReLU(),
            nn.Linear(n_hidden1, n_hidden2), nn.ReLU(),
            nn.Linear(n_hidden2, n_classes),
        )

    def forward(self, X):
        return self.mlp(X)


# --------------------------------------------------------------------------- chronométrage


def time_it(fn, n_repeat=20, n_warmup=3, device=None):
    """Durée médiane (en secondes) d'un appel à ``fn()``.

    Sur GPU, les noyaux CUDA sont lancés de façon asynchrone : sans
    ``torch.cuda.synchronize()``, on ne mesurerait que le temps de lancement. On synchronise
    donc avant et après chaque appel si ``device`` est un GPU.
    """
    sync = (lambda: torch.cuda.synchronize()) if str(device).startswith("cuda") else (lambda: None)
    for _ in range(n_warmup):
        fn()
    sync()
    times = []
    for _ in range(n_repeat):
        t = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


# --------------------------------------------------------------------------- figures


def plot_learning_curves(ax, hist, key="loss", labels=("entraînement", "validation"),
                         colors=None, direct_labels=True):
    """Trace ``train_<key>`` et ``valid_<key>`` d'un historique ``fit`` en fonction de l'époque."""
    from .plotting import GREEN, BLUE, label_line

    colors = colors or (GREEN, BLUE)
    for split, lab, c in zip(("train", "valid"), labels, colors):
        vals = [v for v in hist.get(f"{split}_{key}", []) if v is not None]
        if not vals:
            continue
        ep = np.arange(1, len(vals) + 1)
        ax.plot(ep, vals, "o-", color=c, ms=3.5, label=lab)
        if direct_labels:
            label_line(ax, ep[-1], vals[-1], lab, color=c)
    ax.set_xlabel("époque")
    return ax


def autograd_graph(tensor, params=None):
    """Parcourt le graphe de calcul d'autograd en partant de ``tensor.grad_fn``.

    ``params`` : dictionnaire ``{nom: tenseur feuille}`` pour nommer les feuilles. Renvoie
    ``(noeuds, arêtes)`` : ``noeuds`` est un dict ``id -> (étiquette, type)`` avec un type
    parmi ``"output"``, ``"op"``, ``"leaf"`` ; ``arêtes`` une liste ``(source, destination)``
    orientée dans le sens de la propagation avant (des feuilles vers la sortie).
    """
    names = {id(v): k for k, v in (params or {}).items()}
    nodes, edges, seen = {}, [], set()
    keep = []  # garde en vie les objets grad_fn : sinon leurs id() peuvent être réutilisés
    out_id = "out"
    nodes[out_id] = (f"sortie {tuple(tensor.shape) if tensor.dim() else ''}".strip(), "output")

    def visit(fn):
        if fn is None or id(fn) in seen:
            return
        seen.add(id(fn))
        keep.append(fn)
        if hasattr(fn, "variable"):  # AccumulateGrad : une feuille avec requires_grad
            v = fn.variable
            nodes[id(fn)] = (names.get(id(v), f"feuille {tuple(v.shape)}"), "leaf")
            return
        nodes[id(fn)] = (type(fn).__name__, "op")
        for nxt, _ in fn.next_functions:
            if nxt is not None:
                keep.append(nxt)
                visit(nxt)
                edges.append((id(nxt), id(fn)))

    visit(tensor.grad_fn)
    if tensor.grad_fn is not None:
        edges.append((id(tensor.grad_fn), out_id))
    return nodes, edges


def draw_autograd_graph(tensor, params=None, ax=None, title_text=None, subtitle=None,
                        scale=0.75):
    """Dessine le graphe d'autograd de ``tensor`` (feuilles à gauche, sortie à droite).

    Couleurs : feuilles (paramètres) en vert, opérations (``grad_fn``) en ardoise, sortie en
    ambre. Les flèches suivent la propagation avant ; la rétropropagation les parcourt en
    sens inverse. Une flèche qui saute des colonnes est courbée pour ne pas traverser les
    boîtes intermédiaires.
    """
    from .diagrams import Diagram

    nodes, edges = autograd_graph(tensor, params)
    # profondeur = plus long chemin depuis une feuille
    preds = {k: [] for k in nodes}
    for a, b in edges:
        preds[b].append(a)
    depth = {}

    def d(k):
        if k not in depth:
            depth[k] = 0 if not preds[k] else 1 + max(d(p) for p in preds[k])
        return depth[k]

    for k in nodes:
        d(k)
    n_col = max(depth.values()) + 1
    cols = {}
    for k, v in depth.items():
        cols.setdefault(v, []).append(k)
    n_row = max(len(v) for v in cols.values())
    step, bw = 2.7, 2.3
    W, H = max(6.0, step * n_col + 0.4), max(2.6, 1.3 * n_row + 1.2)
    if ax is None:
        dg = Diagram(W, H, title=title_text, subtitle=subtitle, scale=scale)
    else:
        dg = Diagram(W, H, title=title_text, subtitle=subtitle, ax=ax)
    boxes = {}
    kinds = {"leaf": "primary", "op": "blue", "output": "accent"}
    for c in range(n_col):
        ks = cols[c]
        ys = np.linspace(H - 0.8, 0.8, len(ks)) if len(ks) > 1 else [H / 2]
        for k, y in zip(ks, ys):
            lab, kind = nodes[k]
            boxes[k] = dg.box(0.2 + step / 2 + c * step, y, lab, kind=kinds[kind],
                              fontsize=8.5, mono=(kind == "op"), w=bw)
    for a, b in edges:
        jump = depth[b] - depth[a]
        if jump > 1:
            dg.arrow(boxes[a], boxes[b], curve=-0.25 / (jump - 1) ** 0.5, src="top", dst="top")
        else:
            dg.arrow(boxes[a], boxes[b])
    return dg
