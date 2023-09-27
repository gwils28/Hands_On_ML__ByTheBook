"""Outils du chapitre 13 : traiter des séquences avec des RNN et des CNN.

Ce module regroupe les implémentations « à la main » utilisées dans les notebooks :

- chargement du jeu de données de fréquentation des transports de Chicago (CTA), des
  chorals de Bach et d'un extrait de QuickDraw ;
- métriques de prévision (MAE, MAPE) et prévision naïve (saisonnière) ;
- fenêtrage des séries temporelles : classes ``Dataset`` du livre et version vectorisée
  :func:`make_windows` (toutes les fenêtres d'un coup, pratique sur GPU) ;
- cellules récurrentes écrites à la main en PyTorch (RNN simple, LSTM, GRU), avec un
  déroulement explicite dans le temps qui peut renvoyer les portes à chaque pas ;
- modèles de prévision (RNN, LSTM, GRU, seq2seq, convolution 1D, WaveNet simplifié) ;
- une boucle d'entraînement compacte avec arrêt précoce, données déjà sur le device ;
- quelques schémas (déroulement dans le temps, formes d'entrées / sorties, BPTT, cellules
  LSTM et GRU, champ récepteur d'une pile de convolutions dilatées).

Toutes les fonctions sont documentées en français et testées dans ``tests/test_ch13.py``.
"""

import copy
import json
import math
import tarfile
import time
import urllib.request

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = nn = F = None

from .utils import data_path

RIDERSHIP_URL = "https://github.com/ageron/data/raw/main/ridership.tgz"
CHORALES_URL = "https://github.com/ageron/data/raw/main/jsb_chorales.tgz"
QUICKDRAW_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson"


# =========================================================================== données
def _fetch_tgz(url, name):
    """Télécharge et extrait une archive ``.tgz`` dans ``datasets/`` (une seule fois)."""
    archive = data_path(name, f"{name}.tgz")
    if not archive.exists():
        urllib.request.urlretrieve(url, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(data_path(mkdir=True), filter="data")


def load_ridership():
    """Fréquentation quotidienne bus / train de Chicago (2001-2021), nettoyée comme le livre.

    Renvoie un ``DataFrame`` indexé par la date, colonnes ``day_type`` (W : jour ouvré,
    A : samedi, U : dimanche ou jour férié), ``bus`` et ``rail``.
    """
    import pandas as pd

    csv = data_path("ridership", "CTA_-_Ridership_-_Daily_Boarding_Totals.csv")
    if not csv.exists():
        _fetch_tgz(RIDERSHIP_URL, "ridership")
    df = pd.read_csv(csv)
    df["service_date"] = pd.to_datetime(df["service_date"], format="%m/%d/%Y")
    df.columns = ["date", "day_type", "bus", "rail", "total"]
    df = df.sort_values("date").set_index("date")
    df = df.drop("total", axis=1)  # total = bus + rail
    df = df.drop_duplicates()  # deux mois en double dans le fichier (2011-10 et 2014-07)
    return df


def load_chorales():
    """Chorals de Bach : dict ``{"train", "valid", "test"}`` -> liste de tableaux (T, 4).

    Chaque pas de temps contient 4 entiers (soprano, alto, ténor, basse) : l'indice d'une
    touche de piano (36 à 81 environ), ou 0 si la voix se tait.
    """
    import pandas as pd

    root = data_path("jsb_chorales", mkdir=False)
    if not (root / "train").exists():
        _fetch_tgz(CHORALES_URL, "jsb_chorales")
    out = {}
    for split in ("train", "valid", "test"):
        files = sorted((root / split).glob("chorale_*.csv"))
        out[split] = [pd.read_csv(f).values.astype(np.int64) for f in files]
    return out


def load_quickdraw(classes, n_per_class=2000, max_bytes=6_000_000, recognized_only=True):
    """Extrait de QuickDraw (format simplifié) : liste de dessins et d'étiquettes.

    Pour rester léger, on ne télécharge que les ``max_bytes`` premiers octets de chaque
    fichier NDJSON (requête HTTP partielle), mis en cache dans ``datasets/quickdraw``.
    Chaque dessin est une liste de traits ``[[x0, x1, ...], [y0, y1, ...]]`` (0 à 255).
    """
    drawings, labels = [], []
    for k, cls in enumerate(classes):
        path = data_path("quickdraw", f"{cls}_head.ndjson")
        if not path.exists():
            req = urllib.request.Request(QUICKDRAW_URL.format(cls),
                                         headers={"Range": f"bytes=0-{max_bytes - 1}"})
            with urllib.request.urlopen(req) as resp:
                raw = resp.read()
            raw = raw[:raw.rfind(b"\n") + 1]  # on jette la dernière ligne, incomplète
            path.write_bytes(raw)
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if recognized_only and not obj.get("recognized", True):
                    continue
                drawings.append(obj["drawing"])
                labels.append(k)
                n += 1
                if n >= n_per_class:
                    break
    return drawings, np.array(labels)


def drawing_to_sequence(drawing):
    """Concatène les traits d'un dessin en une séquence (T, 3) : x, y, avancement du trait.

    x et y sont ramenés dans [0, 1] ; la 3e caractéristique va de 0 (début du trait) à 1
    (fin du trait), ce qui permet au RNN de savoir où commence chaque trait.
    """
    parts = []
    for xs, ys in drawing:
        n = len(xs)
        prog = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(1)
        parts.append(np.stack([np.asarray(xs, float) / 255, np.asarray(ys, float) / 255, prog], 1))
    return np.concatenate(parts).astype(np.float32)


# =========================================================================== métriques
def mae(y_true, y_pred):
    """Erreur absolue moyenne (ignore les NaN, pratique avec ``shift``)."""
    return float(np.nanmean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def mape(y_true, y_pred):
    """Erreur absolue moyenne en pourcentage de la cible (renvoyée comme fraction)."""
    y_true = np.asarray(y_true, float)
    return float(np.nanmean(np.abs(y_true - np.asarray(y_pred, float)) / np.abs(y_true)))


def naive_forecast(series, lag=1):
    """Prévision naïve : la valeur d'il y a ``lag`` pas (``lag=7`` : naïf saisonnier hebdo)."""
    return series.shift(lag)


def difference(x, lag=1, order=1):
    """Différenciation répétée ``order`` fois : x[t] - x[t - lag] (tableau NumPy)."""
    x = np.asarray(x, float)
    for _ in range(order):
        x = x[lag:] - x[:-lag]
    return x


# =========================================================================== fenêtrage
if torch is not None:
    class TimeSeriesDataset(torch.utils.data.Dataset):
        """Toutes les fenêtres de longueur ``window_length``, cible = la valeur suivante."""

        def __init__(self, series, window_length):
            self.series = series
            self.window_length = window_length

        def __len__(self):
            return len(self.series) - self.window_length

        def __getitem__(self, idx):
            if idx >= len(self):
                raise IndexError("dataset index out of range")
            end = idx + self.window_length  # premier indice après la fenêtre
            return self.series[idx:end], self.series[end]

    class MulvarTimeSeriesDataset(TimeSeriesDataset):
        """Série multivariée : on ne garde que les ``n_targets`` premières colonnes en cible."""

        def __init__(self, series, window_length, n_targets=1):
            super().__init__(series, window_length)
            self.n_targets = n_targets

        def __getitem__(self, idx):
            window, target = super().__getitem__(idx)
            return window, target[:self.n_targets]

    class ForecastAheadDataset(TimeSeriesDataset):
        """Cible = les ``horizon`` valeurs suivantes de la colonne 0 (vecteur)."""

        def __init__(self, series, window_length, horizon=14):
            super().__init__(series, window_length)
            self.horizon = horizon

        def __len__(self):
            return len(self.series) - self.window_length - self.horizon + 1

        def __getitem__(self, idx):
            if idx >= len(self):
                raise IndexError("dataset index out of range")
            end = idx + self.window_length
            return self.series[idx:end], self.series[end:end + self.horizon, 0]

    class Seq2SeqDataset(ForecastAheadDataset):
        """Cible = à chaque pas t de la fenêtre, les ``horizon`` valeurs suivantes (t+1...)."""

        def __getitem__(self, idx):
            if idx >= len(self):
                raise IndexError("dataset index out of range")
            end = idx + self.window_length
            target_period = self.series[idx + 1:end + self.horizon, 0]
            return self.series[idx:end], target_period.unfold(0, self.horizon, 1)


def make_windows(series, window_length, horizon=1, target_cols=(0,), seq2seq=False):
    """Toutes les fenêtres d'une série (tenseur [T, D]) d'un coup, sans boucle.

    Renvoie ``(X, Y)`` avec ``X`` de forme [n, window_length, D] et :

    - ``seq2seq=False`` : ``Y`` de forme [n, n_cibles * horizon], les ``horizon`` valeurs qui
      suivent la fenêtre, colonne cible par colonne cible ;
    - ``seq2seq=True`` : ``Y`` de forme [n, window_length, n_cibles * horizon] : à chaque pas
      t de la fenêtre, les ``horizon`` valeurs de t+1 à t+horizon.

    C'est l'équivalent vectorisé des classes ``*Dataset`` ci-dessus (même ordre).
    """
    series = torch.as_tensor(series)
    if series.ndim == 1:
        series = series[:, None]
    cols = list(target_cols)
    T = len(series)
    n = T - window_length - horizon + 1
    t = torch.arange(n)[:, None] + torch.arange(window_length)[None]  # [n, w]
    X = series[t]
    tgt = series[:, cols]  # [T, c]
    if seq2seq:
        idx = t[:, :, None] + 1 + torch.arange(horizon)[None, None]  # [n, w, h]
        Y = tgt[idx]  # [n, w, h, c]
        Y = Y.permute(0, 1, 3, 2).reshape(n, window_length, len(cols) * horizon)
    else:
        idx = window_length + torch.arange(n)[:, None] + torch.arange(horizon)[None]  # [n, h]
        Y = tgt[idx].permute(0, 2, 1).reshape(n, len(cols) * horizon)  # [n, c * h]
    return X, Y


# =========================================================================== cellules
if nn is not None:
    class SimpleRNNCell(nn.Module):
        """Cellule récurrente simple : h(t) = phi([x(t), h(t-1)] W + b).

        ``layer_norm=True`` insère une normalisation de couche juste avant l'activation.
        """

        def __init__(self, input_size, hidden_size, activation="tanh", layer_norm=False):
            super().__init__()
            self.hidden_size = hidden_size
            self.linear = nn.Linear(input_size + hidden_size, hidden_size)
            self.norm = nn.LayerNorm(hidden_size) if layer_norm else nn.Identity()
            self.activation = {"tanh": torch.tanh, "relu": torch.relu,
                               "identity": lambda z: z}[activation]

        def init_state(self, batch_size, device=None):
            return torch.zeros(batch_size, self.hidden_size, device=device)

        def forward(self, x, h):
            h = self.activation(self.norm(self.linear(torch.cat((x, h), dim=1))))
            return h, h, {}

        @classmethod
        def from_torch(cls, rnn_cell):
            """Copie les poids d'un ``nn.RNNCell`` (les deux biais de cuDNN sont additionnés)."""
            cell = cls(rnn_cell.input_size, rnn_cell.hidden_size,
                       activation="relu" if rnn_cell.nonlinearity == "relu" else "tanh")
            with torch.no_grad():
                cell.linear.weight.copy_(torch.cat([rnn_cell.weight_ih, rnn_cell.weight_hh], 1))
                cell.linear.bias.copy_(rnn_cell.bias_ih + rnn_cell.bias_hh)
            return cell

    class LSTMCellManual(nn.Module):
        """Cellule LSTM écrite à la main (équation 13-4 du livre).

        Quatre couches denses calculées d'un bloc, dans l'ordre de PyTorch : porte d'entrée
        i, porte d'oubli f, couche principale g, porte de sortie o.

            c(t) = f * c(t-1) + i * g        h(t) = y(t) = o * tanh(c(t))
        """

        def __init__(self, input_size, hidden_size, layer_norm=False):
            super().__init__()
            self.hidden_size = hidden_size
            self.x2z = nn.Linear(input_size, 4 * hidden_size)
            self.h2z = nn.Linear(hidden_size, 4 * hidden_size)
            self.norm = nn.LayerNorm(4 * hidden_size) if layer_norm else nn.Identity()

        def init_state(self, batch_size, device=None):
            z = torch.zeros(batch_size, self.hidden_size, device=device)
            return (z, z.clone())

        def forward(self, x, state):
            h, c = state
            z = self.norm(self.x2z(x) + self.h2z(h))
            zi, zf, zg, zo = z.chunk(4, dim=1)
            i, f, o = torch.sigmoid(zi), torch.sigmoid(zf), torch.sigmoid(zo)
            g = torch.tanh(zg)
            c = f * c + i * g
            h = o * torch.tanh(c)
            return h, (h, c), {"i": i, "f": f, "g": g, "o": o, "c": c}

        @classmethod
        def from_torch(cls, lstm_cell):
            """Construit la cellule à partir d'un ``nn.LSTMCell`` (mêmes poids)."""
            cell = cls(lstm_cell.input_size, lstm_cell.hidden_size)
            with torch.no_grad():
                cell.x2z.weight.copy_(lstm_cell.weight_ih)
                cell.x2z.bias.copy_(lstm_cell.bias_ih)
                cell.h2z.weight.copy_(lstm_cell.weight_hh)
                cell.h2z.bias.copy_(lstm_cell.bias_hh)
            return cell

    class GRUCellManual(nn.Module):
        """Cellule GRU écrite à la main (équation 13-5 du livre).

        Ordre des blocs comme PyTorch : porte de réinitialisation r, porte de mise à jour z,
        couche principale g (appelée n dans la documentation de PyTorch).

            h(t) = z * h(t-1) + (1 - z) * g

        ``reset_after=True`` (choix de PyTorch et de cuDNN) applique r *après* la couche
        dense : g = tanh(W_xg x + r * (W_hg h + b_hg)). ``reset_after=False`` suit
        l'équation du livre : g = tanh(W_xg x + W_hg (r * h) + b). Les deux variantes
        apprennent aussi bien ; seule la première est compatible avec ``nn.GRU``.
        """

        def __init__(self, input_size, hidden_size, reset_after=True):
            super().__init__()
            self.hidden_size = hidden_size
            self.reset_after = reset_after
            self.x2z = nn.Linear(input_size, 3 * hidden_size)
            self.h2z = nn.Linear(hidden_size, 3 * hidden_size)

        def init_state(self, batch_size, device=None):
            return torch.zeros(batch_size, self.hidden_size, device=device)

        def forward(self, x, h):
            H = self.hidden_size
            xr, xz, xg = self.x2z(x).chunk(3, dim=1)
            W, b = self.h2z.weight, self.h2z.bias
            hr = F.linear(h, W[:H], b[:H])
            hz = F.linear(h, W[H:2 * H], b[H:2 * H])
            r = torch.sigmoid(xr + hr)
            z = torch.sigmoid(xz + hz)
            if self.reset_after:
                g = torch.tanh(xg + r * F.linear(h, W[2 * H:], b[2 * H:]))
            else:
                g = torch.tanh(xg + F.linear(r * h, W[2 * H:], b[2 * H:]))
            h = z * h + (1 - z) * g
            return h, h, {"r": r, "z": z, "g": g}

        @classmethod
        def from_torch(cls, gru_cell):
            """Construit la cellule à partir d'un ``nn.GRUCell`` (mêmes poids)."""
            cell = cls(gru_cell.input_size, gru_cell.hidden_size, reset_after=True)
            with torch.no_grad():
                cell.x2z.weight.copy_(gru_cell.weight_ih)
                cell.x2z.bias.copy_(gru_cell.bias_ih)
                cell.h2z.weight.copy_(gru_cell.weight_hh)
                cell.h2z.bias.copy_(gru_cell.bias_hh)
            return cell

    class ManualRNN(nn.Module):
        """Déroule une cellule (``SimpleRNNCell``, ``LSTMCellManual``, ``GRUCellManual``)
        sur une séquence ``X`` de forme [batch, temps, caractéristiques].

        Renvoie ``(outputs, state)`` (comme ``nn.RNN`` avec ``batch_first=True``), ou
        ``(outputs, state, gates)`` si ``return_gates=True`` : ``gates`` est un dict de
        tenseurs [batch, temps, hidden] (portes à chaque pas de temps).
        """

        def __init__(self, cell, dropout=0.0):
            super().__init__()
            self.cell = cell
            self.dropout = nn.Dropout(dropout)  # dropout sur les entrées, à chaque pas

        def forward(self, X, state=None, return_gates=False):
            B = X.shape[0]
            if state is None:
                state = self.cell.init_state(B, device=X.device)
            outputs, gates = [], {}
            for x_t in X.transpose(0, 1):  # on parcourt le temps
                y_t, state, g = self.cell(self.dropout(x_t), state)
                outputs.append(y_t)
                if return_gates:
                    for k, v in g.items():
                        gates.setdefault(k, []).append(v)
            outputs = torch.stack(outputs, dim=1)
            if return_gates:
                return outputs, state, {k: torch.stack(v, 1) for k, v in gates.items()}
            return outputs, state


# =========================================================================== modèles
if nn is not None:
    class RecurrentRegressor(nn.Module):
        """Couche(s) récurrente(s) puis couche linéaire de sortie.

        - ``cell`` : ``"rnn"``, ``"lstm"``, ``"gru"`` (modules optimisés de PyTorch) ou
          ``"manual"`` / ``"manual_ln"`` (cellule simple à la main, sans / avec
          normalisation de couche), ``"manual_lstm"``, ``"manual_gru"`` ;
        - ``seq2seq=False`` : séquence -> vecteur (dernière sortie seulement) ;
          ``seq2seq=True`` : séquence -> séquence (la couche de sortie est appliquée à
          chaque pas de temps).
        """

        def __init__(self, input_size, hidden_size, output_size, cell="rnn", num_layers=1,
                     seq2seq=False, dropout=0.0, nonlinearity="tanh"):
            super().__init__()
            self.seq2seq = seq2seq
            self.kind = cell
            if cell in ("rnn", "lstm", "gru"):
                Cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
                kw = {"nonlinearity": nonlinearity} if cell == "rnn" else {}
                self.rnn = Cls(input_size, hidden_size, num_layers=num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0, **kw)
            else:
                assert num_layers == 1, "cellules manuelles : une seule couche ici"
                if cell in ("manual", "manual_ln"):
                    c = SimpleRNNCell(input_size, hidden_size, activation=nonlinearity,
                                      layer_norm=cell == "manual_ln")
                elif cell == "manual_lstm":
                    c = LSTMCellManual(input_size, hidden_size)
                elif cell == "manual_gru":
                    c = GRUCellManual(input_size, hidden_size)
                else:
                    raise ValueError(cell)
                self.rnn = ManualRNN(c, dropout=dropout)
            self.output = nn.Linear(hidden_size, output_size)

        def forward(self, X):
            outputs, _ = self.rnn(X)
            return self.output(outputs if self.seq2seq else outputs[:, -1])

    class CausalConv1d(nn.Conv1d):
        """Convolution 1D causale : remplissage à gauche seulement, longueur conservée."""

        def forward(self, X):
            padding = (self.kernel_size[0] - 1) * self.dilation[0]
            return super().forward(F.pad(X, (padding, 0)))

    class WavenetModel(nn.Module):
        """WaveNet simplifié : convolutions causales de noyau 2, dilatations doublées.

        Entrées / sorties : [batch, temps, caractéristiques] (séquence -> séquence).
        """

        def __init__(self, input_size, hidden_size, output_size, dilations=(1, 2, 4, 8) * 2,
                     kernel_size=2):
            super().__init__()
            layers = []
            for d in dilations:
                layers += [CausalConv1d(input_size, hidden_size, kernel_size=kernel_size,
                                        dilation=d), nn.ReLU()]
                input_size = hidden_size
            self.convs = nn.Sequential(*layers)
            self.output = nn.Linear(hidden_size, output_size)

        def forward(self, X):
            Z = self.convs(X.permute(0, 2, 1)).permute(0, 2, 1)
            return self.output(Z)

    class DownsamplingModel(nn.Module):
        """Convolution 1D (noyau 4, pas 2) qui divise la longueur par 2, puis GRU, puis sortie."""

        def __init__(self, input_size, hidden_size, output_size, kernel_size=4, stride=2):
            super().__init__()
            self.conv = nn.Conv1d(input_size, hidden_size, kernel_size=kernel_size, stride=stride)
            self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
            self.linear = nn.Linear(hidden_size, output_size)

        def forward(self, X):
            Z = self.conv(X.permute(0, 2, 1)).permute(0, 2, 1)
            Z, _ = self.gru(torch.relu(Z))
            return self.linear(Z)


def receptive_field(kernel_size, dilations):
    """Champ récepteur d'une pile de convolutions 1D de pas 1 : 1 + somme (k - 1) d."""
    return 1 + sum((kernel_size - 1) * d for d in dilations)


def conv_dependencies(t, dilations, kernel_size=2):
    """Pas d'entrée dont dépend la sortie au temps ``t`` d'une pile de convolutions causales.

    Renvoie la liste, couche par couche (de la sortie vers l'entrée), des ensembles de pas
    de temps impliqués.
    """
    levels = [{t}]
    for d in reversed(list(dilations)):
        prev = set()
        for s in levels[-1]:
            prev.update(s - j * d for j in range(kernel_size))
        levels.append({s for s in prev if s >= 0})
    return levels


# =========================================================================== entraînement
def fit(model, train, valid=None, n_epochs=100, lr=0.01, batch_size=32, optimizer="adam",
        momentum=0.9, weight_decay=0.0, loss_fn=None, patience=None, clip_norm=None,
        metric=None, seed=42, max_time=None):
    """Entraîne ``model`` sur ``train = (X, Y)`` (tenseurs déjà sur le device).

    - ``metric(y_pred, y_true) -> float`` : métrique de validation (défaut : MAE) ; plus
      petit = meilleur. Avec ``patience``, arrêt précoce et restauration des meilleurs poids ;
    - ``clip_norm`` : écrêtage de la norme du gradient ;
    - ``max_time`` : budget en secondes (sécurité pour les notebooks).

    Renvoie un historique : ``train_loss``, ``valid_metric``, ``grad_norm`` (norme moyenne
    du gradient par époque), ``best``, ``best_epoch``, ``time``.
    """
    loss_fn = loss_fn or nn.HuberLoss()
    metric = metric or (lambda p, y: float((p - y).abs().mean()))
    if optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                              weight_decay=weight_decay)
    elif optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = optimizer
    Xtr, Ytr = train
    g = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "valid_metric": [], "grad_norm": [], "time": []}
    best, best_state, best_epoch, wait = math.inf, None, -1, 0
    t0 = time.perf_counter()
    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(Xtr.device)
        tot, n, gn = 0.0, 0, 0.0
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            out = model(Xtr[idx])
            loss = loss_fn(out, Ytr[idx])
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(),
                                            clip_norm if clip_norm else float("inf"))
            gn += norm.detach()
            opt.step()
            tot += loss.detach() * len(idx)
            n += len(idx)
        hist["train_loss"].append(float(tot) / n)
        hist["grad_norm"].append(float(gn) / math.ceil(len(Xtr) / batch_size))
        if valid is not None:
            v = metric(predict(model, valid[0]), valid[1])
            hist["valid_metric"].append(v)
            if v < best:
                best, best_epoch, wait = v, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                wait += 1
        hist["time"].append(time.perf_counter() - t0)
        if not math.isfinite(hist["train_loss"][-1]):
            break
        if patience is not None and wait >= patience:
            break
        if max_time is not None and hist["time"][-1] > max_time:
            break
    if best_state is not None and patience is not None:
        model.load_state_dict(best_state)
    hist["best"], hist["best_epoch"] = best, best_epoch
    return hist


@torch.no_grad() if torch is not None else (lambda f: f)
def predict(model, X, batch_size=1024):
    """Prédictions par lots, en mode évaluation (le mode d'origine est restauré)."""
    was = model.training
    model.eval()
    out = torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])
    model.train(was)
    return out


def autoregressive_forecast(model, window, n_steps):
    """Prévoit ``n_steps`` valeurs une à une en réinjectant chaque prévision dans l'entrée.

    ``window`` : [temps, 1] (série univariée) ; le modèle doit renvoyer [batch, 1].
    """
    was = model.training
    model.eval()
    X = window.unsqueeze(0)
    with torch.no_grad():
        for _ in range(n_steps):
            y = model(X)  # [1, 1]
            X = torch.cat([X, y.unsqueeze(1)], dim=1)
    model.train(was)
    return X[0, -n_steps:, 0]


# =========================================================================== schémas
def _diagram(ax, width, height):
    from .diagrams import Diagram

    d = Diagram(width, height, ax=ax)
    return d


def draw_unrolled_rnn(ax, n_steps=4, folded=True, layer=False, cell_label=None,
                      state_label=r"$\hat{\mathbf{y}}$", title_text=None, subtitle=None):
    """Neurone (ou couche) récurrent replié à gauche, déroulé dans le temps à droite."""
    from .plotting import title as _title, AMBER, BLUE, INK2, NEUTRAL

    x0 = 2.6 if folded else 0.6
    width = x0 + 2.0 * n_steps + 0.2
    d = _diagram(ax, width, 4.2)
    bold = r"\mathbf" if layer else ""
    xs = lambda s: rf"${bold}{{x}}_{{({s})}}$" if layer else rf"$x_{{({s})}}$"
    ys = lambda s: rf"$\hat{{\mathbf{{y}}}}_{{({s})}}$" if layer else rf"$\hat{{y}}_{{({s})}}$"
    lab = cell_label or ("couche" if layer else "neurone")
    if folded:
        c = d.box(1.0, 2.0, lab, w=1.5, kind="primary")
        xi = d.box(1.0, 0.5, xs("t"), w=1.0, kind="blue")
        yo = d.box(1.0, 3.55, ys("t"), w=1.0, kind="accent")
        d.arrow(xi, c)
        d.arrow(c, yo)
        d.arrow((1.75, 2.2), (1.75, 1.8), color=AMBER, curve=-2.2, lw=1.6)
        d.text(2.05, 2.75, "boucle", color=AMBER, fontsize=8.5)
        ax.plot([2.45, 2.45], [0.3, 3.9], color=NEUTRAL[300], lw=1, ls=":")
    steps = [f"t-{n_steps - 1 - k}" if k < n_steps - 1 else "t" for k in range(n_steps)]
    prev = None
    for k, s in enumerate(steps):
        x = x0 + 1.0 + 2.0 * k
        c = d.box(x, 2.0, lab, w=1.4, kind="primary", fontsize=9)
        xi = d.box(x, 0.5, xs(s), w=1.1, kind="blue", fontsize=9)
        yo = d.box(x, 3.55, ys(s), w=1.1, kind="accent", fontsize=9)
        d.arrow(xi, c)
        d.arrow(c, yo)
        if prev is None:
            d.arrow((x - 1.3, 2.0), c, text="0", color=AMBER)
        else:
            d.arrow(prev, c, color=AMBER)
        prev = c
    if title_text:
        _title(ax, title_text, subtitle)
    return ax


def draw_io_patterns(axes):
    """Les quatre formes d'entrées / sorties : seq2seq, seq2vec, vec2seq, encodeur-décodeur."""
    from .plotting import title as _title, AMBER, NEUTRAL

    def chain(ax, n, ins, outs, kinds, x_off=0.0, d=None, prev=None, labels_in=None,
              labels_out=None):
        boxes = []
        for k in range(n):
            x = x_off + 0.9 + 1.5 * k
            c = d.box(x, 1.9, "", w=0.9, h=0.7, kind=kinds[k])
            if ins[k]:
                xi = d.box(x, 0.45, labels_in[k] if labels_in else "x", w=0.9, h=0.55,
                           kind="blue", fontsize=8.5)
                d.arrow(xi, c)
            if outs[k]:
                yo = d.box(x, 3.35, labels_out[k] if labels_out else "y", w=0.9, h=0.55,
                           kind="accent", fontsize=8.5)
                d.arrow(c, yo)
            if prev is not None:
                d.arrow(prev, c, color=AMBER)
            prev = c
            boxes.append(c)
        return boxes

    specs = [
        ("Séquence -> séquence", "une sortie à chaque pas (ex. prévision décalée d'un jour)"),
        ("Séquence -> vecteur", "seule la dernière sortie compte (ex. note d'une critique)"),
        ("Vecteur -> séquence", "une même entrée à chaque pas (ex. légende d'une image)"),
        ("Encodeur -> décodeur", "seq -> vecteur puis vecteur -> seq (ex. traduction)"),
    ]
    n = 5
    for ax, (t, s) in zip(np.ravel(axes), specs):
        d = _diagram(ax, 1.5 * (6 if "Encodeur" in t else n) + 0.3, 3.8)
        if t.startswith("Séquence -> séquence"):
            chain(ax, n, [1] * n, [1] * n, ["primary"] * n, d=d)
        elif t.startswith("Séquence -> vecteur"):
            chain(ax, n, [1] * n, [0] * (n - 1) + [1], ["primary"] * n, d=d,
                  labels_out=[""] * (n - 1) + ["y"])
            for k in range(n - 1):
                d.text(0.9 + 1.5 * k, 3.35, "ignorée", fontsize=7.5, color=NEUTRAL[400])
        elif t.startswith("Vecteur"):
            chain(ax, n, [1] * n, [1] * n, ["primary"] * n, d=d,
                  labels_in=["v"] * n)
        else:
            enc = chain(ax, 3, [1, 1, 1], [0, 0, 0], ["primary"] * 3, d=d,
                        labels_in=["x1", "x2", "x3"])
            chain(ax, 3, [0, 0, 0], [1, 1, 1], ["blue"] * 3, x_off=4.5, d=d, prev=enc[-1],
                  labels_out=["y1", "y2", "y3"])
            d.text(2.4, 2.75, "encodeur", fontsize=8.5)
            d.text(6.9, 1.05, "décodeur", fontsize=8.5)
        _title(ax, t, s)


def draw_bptt(ax, n_steps=5, loss_steps=(2, 3, 4)):
    """Rétropropagation dans le temps : passe avant (pointillés) et gradients (ambre)."""
    from .plotting import title as _title, AMBER, NEUTRAL, PRIMARY

    width = 1.0 + 2.0 * n_steps
    d = _diagram(ax, width, 5.6)
    cells, outs = [], []
    for k in range(n_steps):
        x = 1.2 + 2.0 * k
        xi = d.box(x, 0.5, rf"$\mathbf{{X}}_{{({k})}}$", w=1.0, kind="blue", fontsize=9)
        c = d.box(x, 1.9, r"$\mathbf{W}, \mathbf{b}$", w=1.2, kind="primary", fontsize=9)
        yo = d.box(x, 3.3, rf"$\hat{{\mathbf{{Y}}}}_{{({k})}}$", w=1.0,
                   kind="accent" if k in loss_steps else "ghost", fontsize=9)
        d.arrow(xi, c, ls="--", color=NEUTRAL[400])
        d.arrow(c, yo, ls="--", color=NEUTRAL[400])
        if cells:
            d.arrow(cells[-1], c, ls="--", color=NEUTRAL[400])
        cells.append(c)
        outs.append(yo)
    xs = [1.2 + 2.0 * k for k in loss_steps]
    loss = d.box(np.mean(xs), 4.9, r"perte $\mathcal{L}$", w=2.6, kind="dark", fontsize=9.5)
    for k in loss_steps:
        d.arrow(outs[k], loss, ls="--", color=NEUTRAL[400])
        d.arrow((1.2 + 2.0 * k + 0.25, 4.45), (1.2 + 2.0 * k + 0.25, 3.62), color=AMBER, lw=2)
        d.arrow((1.2 + 2.0 * k + 0.25, 2.98), (1.2 + 2.0 * k + 0.25, 2.27), color=AMBER, lw=2)
    for k in range(max(loss_steps), 0, -1):
        d.arrow((1.2 + 2.0 * k - 0.6, 1.65), (1.2 + 2.0 * (k - 1) + 0.6, 1.65), color=AMBER,
                lw=2)
    for k in range(n_steps):
        if k not in loss_steps:
            d.text(1.2 + 2.0 * k, 3.95, "non utilisée", fontsize=7.5, color=NEUTRAL[400])
    _title(ax, "Rétropropagation dans le temps (BPTT)",
           "pointillés gris : passe avant ; flèches ambre : gradients ; mêmes W et b à chaque pas")


def _gate(d, x, y, sym, kind="accent"):
    return d.box(x, y, sym, w=0.55, h=0.55, kind=kind, fontsize=11)


def draw_lstm_cell(ax, title_text="Une cellule LSTM", subtitle=None):
    """Schéma d'une cellule LSTM : état long c (en haut), état court h, trois portes."""
    from .plotting import title as _title, AMBER, BLUE, GREEN, INK2, NEUTRAL, PLUM

    d = _diagram(ax, 12.5, 7.2)
    ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(
        (1.6, 0.9), 8.6, 5.6, boxstyle="round,pad=0.02,rounding_size=0.3", fc="none",
        ec=NEUTRAL[300], lw=1.2, ls="--"))
    # état long
    c_in = d.box(0.7, 5.8, r"$\mathbf{c}_{(t-1)}$", w=1.2, kind="ghost", fontsize=10)
    mul_f = _gate(d, 3.4, 5.8, r"$\otimes$")
    add = _gate(d, 6.2, 5.8, r"$\oplus$")
    c_out = d.box(11.5, 5.8, r"$\mathbf{c}_{(t)}$", w=1.2, kind="ghost", fontsize=10)
    d.arrow(c_in, mul_f, color=GREEN, lw=2.2)
    d.arrow(mul_f, add, color=GREEN, lw=2.2)
    d.arrow(add, c_out, color=GREEN, lw=2.2)
    d.text(4.8, 6.15, "oublier", fontsize=8.5, color=GREEN)
    d.text(8.0, 6.15, "état long : quasi en ligne droite", fontsize=8.5, color=GREEN)
    # entrées
    h_in = d.box(0.7, 1.6, r"$\mathbf{h}_{(t-1)}$", w=1.2, kind="ghost", fontsize=10)
    x_in = d.box(3.1, 0.45, r"$\mathbf{x}_{(t)}$", w=1.0, h=0.6, kind="blue", fontsize=10)
    # couches denses
    layers = [(3.4, "f", r"$\sigma$", "porte d'oubli"), (5.0, "i", r"$\sigma$", "porte d'entrée"),
              (6.2, "g", "tanh", "couche principale"), (8.2, "o", r"$\sigma$", "porte de sortie")]
    boxes = {}
    for x, name, act, lab in layers:
        boxes[name] = d.box(x, 2.6, act, w=0.9, h=0.6, kind="primary" if name == "g" else "blue",
                            fontsize=9.5)
        d.text(x + 0.38, 2.0, rf"${name}_{{(t)}}$", fontsize=8.5)
    ax.plot([1.3, 8.2], [1.6, 1.6], color=NEUTRAL[500], lw=1.4)
    ax.plot([3.1, 3.1], [0.75, 1.6], color=NEUTRAL[500], lw=1.4)
    for x, name, _, _ in layers:
        d.arrow((x, 1.6), (x, 2.3), color=NEUTRAL[500])
    mul_i = _gate(d, 6.2, 4.3, r"$\otimes$")
    d.arrow(boxes["f"], mul_f, color=PLUM)
    d.arrow(boxes["i"], mul_i, color=PLUM, dst="left")
    d.arrow(boxes["g"], mul_i)
    d.arrow(mul_i, add)
    d.text(6.85, 4.95, "ajouter", fontsize=8.5, color=INK2)
    # sortie
    tanh_c = d.box(9.4, 4.6, "tanh", w=0.9, h=0.5, kind="ghost", fontsize=9)
    d.arrow((7.6, 5.8), tanh_c, color=GREEN, curve=-0.25)
    mul_o = _gate(d, 9.4, 3.3, r"$\otimes$")
    d.arrow(tanh_c, mul_o)
    d.arrow(boxes["o"], mul_o, color=PLUM)
    h_out = d.box(11.5, 1.6, r"$\mathbf{h}_{(t)}$", w=1.2, kind="ghost", fontsize=10)
    y_out = d.box(11.5, 3.3, r"$\mathbf{y}_{(t)}$", w=1.2, kind="accent", fontsize=10)
    d.arrow(mul_o, y_out)
    d.arrow((9.4, 3.0), h_out, curve=0.2)
    d.text(7.4, 0.45, "contrôleurs de portes (logistique : 0 = fermé, 1 = ouvert)",
           fontsize=8, color=PLUM)
    _title(ax, title_text, subtitle or "vert : état long c ; violet : signaux des portes ; "
                                       r"$\otimes$ produit terme à terme, $\oplus$ somme")


def draw_gru_cell(ax, title_text="Une cellule GRU", subtitle=None):
    """Schéma d'une cellule GRU : un seul état h, portes z (mise à jour) et r (réinitialisation)."""
    from .plotting import title as _title, AMBER, BLUE, GREEN, INK2, NEUTRAL, PLUM

    d = _diagram(ax, 12.5, 7.0)
    ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(
        (1.6, 0.9), 8.6, 5.5, boxstyle="round,pad=0.02,rounding_size=0.3", fc="none",
        ec=NEUTRAL[300], lw=1.2, ls="--"))
    h_in = d.box(0.7, 5.7, r"$\mathbf{h}_{(t-1)}$", w=1.2, kind="ghost", fontsize=10)
    mul_z = _gate(d, 4.2, 5.7, r"$\otimes$")
    add = _gate(d, 7.6, 5.7, r"$\oplus$")
    h_out = d.box(11.5, 5.7, r"$\mathbf{h}_{(t)}$", w=1.2, kind="ghost", fontsize=10)
    y_out = d.box(11.5, 3.6, r"$\mathbf{y}_{(t)}$", w=1.2, kind="accent", fontsize=10)
    d.arrow(h_in, mul_z, color=GREEN, lw=2.2)
    d.arrow(mul_z, add, color=GREEN, lw=2.2)
    d.arrow(add, h_out, color=GREEN, lw=2.2)
    d.arrow((10.3, 5.7), y_out, curve=-0.2)
    x_in = d.box(3.1, 0.45, r"$\mathbf{x}_{(t)}$", w=1.0, h=0.6, kind="blue", fontsize=10)
    ax.plot([1.3, 6.6], [1.6, 1.6], color=NEUTRAL[500], lw=1.4)
    ax.plot([3.1, 3.1], [0.75, 1.6], color=NEUTRAL[500], lw=1.4)
    ax.plot([1.3, 1.3], [1.6, 5.4], color=NEUTRAL[500], lw=1.4)
    z = d.box(4.2, 2.6, r"$\sigma$", w=0.9, h=0.6, kind="blue", fontsize=9.5)
    r = d.box(2.4, 2.6, r"$\sigma$", w=0.9, h=0.6, kind="blue", fontsize=9.5)
    g = d.box(7.6, 3.4, "tanh", w=0.9, h=0.6, kind="primary", fontsize=9.5)
    d.text(4.6, 2.0, r"$z_{(t)}$", fontsize=8.5)
    d.text(2.8, 2.0, r"$r_{(t)}$", fontsize=8.5)
    d.text(8.35, 3.0, r"$g_{(t)}$", fontsize=8.5)
    d.arrow((2.4, 1.6), r, color=NEUTRAL[500])
    d.arrow((4.2, 1.6), z, color=NEUTRAL[500])
    mul_r = _gate(d, 5.6, 3.4, r"$\otimes$")
    d.arrow(r, mul_r, color=PLUM, curve=-0.3)
    d.arrow((1.3, 4.4), mul_r, color=NEUTRAL[500], curve=-0.1, dst="top")
    d.arrow(mul_r, g)
    d.arrow((6.6, 1.6), (7.6, 3.1), color=NEUTRAL[500], curve=0.25)
    one_minus = d.box(6.2, 4.6, "1 -", w=0.7, h=0.5, kind="ghost", fontsize=9)
    mul_g = _gate(d, 7.6, 4.6, r"$\otimes$")
    d.arrow(z, mul_z, color=PLUM)
    d.arrow((4.5, 2.9), one_minus, color=PLUM, curve=-0.2)
    d.arrow(one_minus, mul_g, color=PLUM)
    d.arrow(g, mul_g)
    d.arrow(mul_g, add)
    d.text(3.25, 6.1, "garder (z)", fontsize=8.5, color=GREEN)
    d.text(8.9, 4.75, "écrire (1 - z)", fontsize=8.5, color=INK2)
    _title(ax, title_text, subtitle or "z décide à la fois ce qu'on oublie et ce qu'on écrit ; "
                                       "r filtre l'état montré à la couche principale")


def draw_dilated_stack(ax, dilations=(1, 2, 4, 8), n_steps=16, t=None, kernel_size=2,
                       title_text=None, subtitle=None):
    """Pile de convolutions causales dilatées : en couleur, les liens dont dépend la sortie t."""
    from .plotting import title as _title, AMBER, BLUE, GREEN, INK2, NEUTRAL, PRIMARY

    t = n_steps - 1 if t is None else t
    L = len(dilations)
    levels = conv_dependencies(t, dilations, kernel_size)[::-1]  # de l'entrée vers la sortie
    ys = np.arange(L + 1)
    for li in range(L):  # liens de la couche li vers la couche li + 1
        dil = dilations[li]
        for s in range(n_steps):
            for j in range(kernel_size):
                src = s - j * dil
                if src < 0:
                    continue
                active = s in levels[li + 1] and src in levels[li]
                ax.plot([src, s], [ys[li], ys[li + 1]], color=AMBER if active else NEUTRAL[200],
                        lw=2.0 if active else 0.7, zorder=2 if active else 1)
    for li in range(L + 1):
        act = levels[li]
        cols = [GREEN if s in act else NEUTRAL[300] for s in range(n_steps)]
        if li == 0:
            cols = [BLUE if s in act else NEUTRAL[300] for s in range(n_steps)]
        if li == L:
            cols = [AMBER if s == t else NEUTRAL[300] for s in range(n_steps)]
        ax.scatter(range(n_steps), [ys[li]] * n_steps, s=60, color=cols, zorder=3,
                   edgecolors="white", linewidths=0.8)
    names = ["entrées"] + [f"couche {k + 1}\ndilatation {d}" for k, d in enumerate(dilations)]
    ax.set_yticks(ys, names)
    ax.set_xticks(range(0, n_steps, max(1, n_steps // 8)))
    ax.set_xlabel("pas de temps")
    ax.grid(False)
    ax.set_xlim(-0.8, n_steps - 0.2)
    ax.set_ylim(-0.5, L + 0.5)
    rf = receptive_field(kernel_size, dilations)
    if title_text is not None:
        _title(ax, title_text, subtitle or f"champ récepteur : {rf} pas (en couleur)")
    return rf
