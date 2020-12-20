"""Chapitre 9 : réseaux de neurones artificiels « à la main » avec NumPy.

Contenu
-------
- neurones logiques de McCulloch et Pitts (entrées binaires, connexions excitatrices et
  inhibitrices, seuil) et portes logiques ET, OU, NON, XOR construites avec eux ;
- fonctions de seuil (Heaviside, signe) et perceptron de Rosenblatt avec sa règle
  d'apprentissage, en conservant tout l'historique des mises à jour ;
- fonctions d'activation (sigmoïde, tanh, ReLU, softplus, identité, marche) et leurs
  dérivées, softmax ;
- perceptron multicouche (MLP) en NumPy : propagation avant, rétropropagation écrite à la
  main, vérification par différences finies, descente de gradient par mini-lots ;
- test du taux d'apprentissage (*learning rate range test*) ;
- jeux de données 2D façon « TensorFlow Playground » (cercle, XOR, gaussiennes, spirale)
  et petits helpers de figures (carte de sortie d'un réseau, carte de chaque neurone) ;
- chargement de Fashion-MNIST avec cache.

Conventions : ``X`` est une matrice ``(m, n)`` (une instance par ligne). Une couche dense
calcule ``A = phi(X @ W + b)`` avec ``W`` de forme ``(n_entrées, n_neurones)`` et ``b`` de
forme ``(n_neurones,)``, comme dans l'équation du livre (PyTorch stocke la transposée).
"""

import numpy as np

from .utils import data_path

# --------------------------------------------------------------------------- neurones logiques


def mcp_neuron(excitatory, inhibitory=(), threshold=2):
    """Neurone de McCulloch et Pitts.

    ``excitatory`` : états binaires (0/1) reçus par les connexions excitatrices (une entrée
    branchée deux fois apparaît deux fois) ; ``inhibitory`` : états des connexions
    inhibitrices. Le neurone s'active (renvoie 1) si aucune connexion inhibitrice n'est
    active et si au moins ``threshold`` connexions excitatrices le sont.
    """
    if any(int(v) for v in inhibitory):
        return 0
    return int(sum(int(v) for v in excitatory) >= threshold)


def gate_identity(a):
    """C = A : A est branché deux fois sur C."""
    return mcp_neuron([a, a])


def gate_and(a, b):
    """C = A ET B : une connexion de chaque, seuil 2."""
    return mcp_neuron([a, b])


def gate_or(a, b):
    """C = A OU B : deux connexions de chaque, seuil 2."""
    return mcp_neuron([a, a, b, b])


def gate_a_and_not_b(a, b):
    """C = A ET NON B : A branché deux fois, B inhibiteur."""
    return mcp_neuron([a, a], inhibitory=[b])


def gate_not(b):
    """C = NON B : cas particulier de A ET NON B avec A toujours actif."""
    return gate_a_and_not_b(1, b)


def gate_xor(a, b):
    """A XOR B = (A ET NON B) OU (NON A ET B), avec trois neurones logiques."""
    return gate_or(gate_a_and_not_b(a, b), gate_a_and_not_b(b, a))


def truth_table(gate, n_inputs=2):
    """Table de vérité d'une porte : tableau ``(2**n, n + 1)`` (entrées puis sortie)."""
    rows = []
    for k in range(2 ** n_inputs):
        bits = [(k >> (n_inputs - 1 - i)) & 1 for i in range(n_inputs)]
        rows.append(bits + [gate(*bits)])
    return np.array(rows)


# --------------------------------------------------------------------------- activations


def heaviside(z):
    """Marche de Heaviside : 0 si z < 0, 1 si z >= 0."""
    return (np.asarray(z) >= 0).astype(float)


def sign(z):
    """Fonction signe : -1, 0 ou +1."""
    return np.sign(z).astype(float)


def sigmoid(z):
    """Fonction logistique 1 / (1 + exp(-z)), calculée de façon stable."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out


def softplus(z):
    """softplus(z) = log(1 + exp(z)), version lisse de ReLU (calcul stable)."""
    z = np.asarray(z, dtype=float)
    return np.logaddexp(0, z)


def softmax(Z):
    """Softmax ligne par ligne (on soustrait le maximum pour éviter les débordements)."""
    Z = np.asarray(Z, dtype=float)
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


#: activation -> (fonction, dérivée exprimée en fonction de z)
ACTIVATIONS = {
    "identity": (lambda z: np.asarray(z, dtype=float), lambda z: np.ones_like(z, dtype=float)),
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda z: (np.asarray(z) > 0).astype(float)),
    "softplus": (softplus, sigmoid),
    "step": (heaviside, lambda z: np.zeros_like(z, dtype=float)),
}


def activation(name):
    """Renvoie la fonction d'activation ``name``."""
    return ACTIVATIONS[name][0]


def activation_derivative(name):
    """Renvoie la dérivée de l'activation ``name`` (en z ; 0 pour ReLU en z = 0)."""
    return ACTIVATIONS[name][1]


# --------------------------------------------------------------------------- perceptron


class Perceptron:
    """Perceptron de Rosenblatt à une sortie (une TLU avec la marche de Heaviside).

    Règle d'apprentissage, instance par instance : ``w <- w + eta (y - y_hat) x`` et
    ``b <- b + eta (y - y_hat)``. L'entraînement s'arrête dès qu'une époque entière ne
    produit plus aucune erreur (ou après ``max_epochs``).

    Attributs après ``fit`` : ``w_``, ``b_``, ``history_`` (liste de dictionnaires, un par
    instance vue : époque, indice, prédiction, poids et biais *après* l'éventuelle mise à
    jour), ``errors_per_epoch_`` et ``n_updates_``.
    """

    def __init__(self, eta=1.0, max_epochs=100, shuffle=True, random_state=42, w0=None, b0=0.0):
        self.eta = eta
        self.max_epochs = max_epochs
        self.shuffle = shuffle
        self.random_state = random_state
        self.w0 = w0
        self.b0 = b0

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.w_ + self.b_

    def predict(self, X):
        return heaviside(self.decision_function(X)).astype(int)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        rng = np.random.default_rng(self.random_state)
        self.w_ = np.zeros(X.shape[1]) if self.w0 is None else np.array(self.w0, dtype=float)
        self.b_ = float(self.b0)
        self.history_, self.errors_per_epoch_ = [], []
        self.n_updates_ = 0
        for epoch in range(self.max_epochs):
            order = rng.permutation(len(X)) if self.shuffle else np.arange(len(X))
            errors = 0
            for i in order:
                y_hat = int(X[i] @ self.w_ + self.b_ >= 0)
                err = y[i] - y_hat
                if err != 0:
                    self.w_ = self.w_ + self.eta * err * X[i]
                    self.b_ = self.b_ + self.eta * err
                    errors += 1
                    self.n_updates_ += 1
                self.history_.append(dict(epoch=epoch, i=int(i), y=int(y[i]), y_hat=y_hat,
                                          update=err != 0, w=self.w_.copy(), b=self.b_))
            self.errors_per_epoch_.append(errors)
            if errors == 0:
                break
        return self


# --------------------------------------------------------------------------- MLP NumPy


class MLP:
    """Perceptron multicouche entièrement écrit en NumPy.

    ``layer_sizes`` : ``[n_entrées, n_cachés_1, ..., n_sorties]``.
    ``hidden_activation`` : nom d'une activation de ``ACTIVATIONS`` (``"relu"``, ``"tanh"``,
    ``"sigmoid"``...) ou liste d'un nom par couche cachée.
    ``output`` : ``"identity"`` (régression, perte = MSE / 2), ``"sigmoid"`` (classification
    binaire ou multilabel, entropie croisée binaire) ou ``"softmax"`` (multiclasse, entropie
    croisée). Avec ces trois couples (sortie, perte), le gradient de la perte par rapport aux
    entrées de la couche de sortie vaut simplement ``(sortie - cible) / m``.
    ``init`` : ``"he"`` (gaussienne de variance 2 / n_in), ``"glorot"`` (uniforme, comme
    Scikit-Learn), ``"zeros"`` (piège de la symétrie) ou ``"normal"`` (écart type ``scale``).
    ``alpha`` : coefficient de régularisation l2 (perte + alpha / (2 m) * somme des w²).
    """

    def __init__(self, layer_sizes, hidden_activation="relu", output="identity", init="he",
                 scale=1.0, alpha=0.0, random_state=42):
        self.layer_sizes = list(layer_sizes)
        n_hidden = len(self.layer_sizes) - 2
        if isinstance(hidden_activation, str):
            hidden_activation = [hidden_activation] * n_hidden
        self.activations = list(hidden_activation) + [output]
        self.output = output
        self.alpha = alpha
        rng = np.random.default_rng(random_state)
        self.W, self.b = [], []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            if init == "he":
                W = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))
            elif init == "glorot":
                lim = np.sqrt(6 / (n_in + n_out))
                W = rng.uniform(-lim, lim, (n_in, n_out))
            elif init == "zeros":
                W = np.zeros((n_in, n_out))
            elif init == "normal":
                W = rng.normal(0, scale, (n_in, n_out))
            else:
                raise ValueError(f"initialisation inconnue : {init}")
            self.W.append(W)
            self.b.append(np.zeros(n_out))

    # ---- paramètres
    @property
    def n_params(self):
        return int(sum(W.size + b.size for W, b in zip(self.W, self.b)))

    def get_params(self):
        """Tous les paramètres aplatis en un seul vecteur (W1, b1, W2, b2, ...)."""
        return np.concatenate([np.r_[W.ravel(), b] for W, b in zip(self.W, self.b)])

    def set_params(self, theta):
        k = 0
        for li, (W, b) in enumerate(zip(self.W, self.b)):
            self.W[li] = theta[k:k + W.size].reshape(W.shape)
            k += W.size
            self.b[li] = theta[k:k + b.size].copy()
            k += b.size
        return self

    def copy(self):
        new = MLP.__new__(MLP)
        new.__dict__.update(self.__dict__)
        new.W = [W.copy() for W in self.W]
        new.b = [b.copy() for b in self.b]
        return new

    # ---- propagation avant
    def forward(self, X):
        """Propagation avant ; renvoie ``(Zs, As)`` avec ``As[0] = X`` et ``As[-1]`` la sortie.

        ``Zs[l]`` contient les entrées pondérées (avant activation) de la couche ``l + 1``.
        """
        A = np.asarray(X, dtype=float)
        Zs, As = [], [A]
        for W, b, act in zip(self.W, self.b, self.activations):
            Z = A @ W + b
            if act == "softmax":
                A = softmax(Z)
            else:
                A = activation(act)(Z)
            Zs.append(Z)
            As.append(A)
        return Zs, As

    def predict_output(self, X):
        """Sortie brute du réseau (valeur, probabilité ou vecteur de probabilités)."""
        return self.forward(X)[1][-1]

    def hidden_outputs(self, X):
        """Liste des sorties de chaque couche cachée (pour visualiser ce qu'elles calculent)."""
        return self.forward(X)[1][1:-1]

    def predict_proba(self, X):
        P = self.predict_output(X)
        if self.output == "sigmoid" and P.shape[1] == 1:
            return np.c_[1 - P, P]
        return P

    def predict(self, X):
        P = self.predict_output(X)
        if self.output == "identity":
            return P
        if self.output == "sigmoid":
            return (P >= 0.5).astype(int).ravel() if P.shape[1] == 1 else (P >= 0.5).astype(int)
        return P.argmax(axis=1)

    # ---- perte
    def _targets(self, y, m):
        y = np.asarray(y)
        n_out = self.layer_sizes[-1]
        if self.output == "softmax" and y.ndim == 1:
            Y = np.zeros((m, n_out))
            Y[np.arange(m), y.astype(int)] = 1
            return Y
        return y.reshape(m, -1).astype(float)

    def loss(self, X, y):
        """Perte moyenne (plus le terme l2 éventuel)."""
        out = self.predict_output(X)
        return self._loss_from_output(out, self._targets(y, len(out)))

    def _loss_from_output(self, out, Y):
        m = len(out)
        eps = 1e-12
        if self.output == "identity":
            data = 0.5 * np.sum((out - Y) ** 2) / m
        elif self.output == "sigmoid":
            p = np.clip(out, eps, 1 - eps)
            data = -np.sum(Y * np.log(p) + (1 - Y) * np.log(1 - p)) / m
        else:
            data = -np.sum(Y * np.log(np.clip(out, eps, 1))) / m
        reg = 0.5 * self.alpha * sum(np.sum(W ** 2) for W in self.W) / m
        return float(data + reg)

    # ---- rétropropagation
    def backward(self, X, y, return_cache=False):
        """Rétropropagation : gradients de la perte par rapport à chaque ``W`` et ``b``.

        Couche de sortie : ``delta = (sortie - cible) / m`` ; puis, en redescendant,
        ``dW = A_prec^T delta``, ``db = somme(delta)``, ``delta_prec = (delta W^T) * phi'(Z_prec)``.
        """
        Zs, As = self.forward(X)
        m = len(As[0])
        Y = self._targets(y, m)
        delta = (As[-1] - Y) / m
        dWs, dbs, deltas = [None] * len(self.W), [None] * len(self.W), [None] * len(self.W)
        for li in range(len(self.W) - 1, -1, -1):
            deltas[li] = delta
            dWs[li] = As[li].T @ delta + self.alpha * self.W[li] / m
            dbs[li] = delta.sum(axis=0)
            if li > 0:
                delta = (delta @ self.W[li].T) * activation_derivative(self.activations[li - 1])(Zs[li - 1])
        if return_cache:
            return dWs, dbs, dict(Zs=Zs, As=As, deltas=deltas)
        return dWs, dbs

    def gradient_vector(self, X, y):
        dWs, dbs = self.backward(X, y)
        return np.concatenate([np.r_[dW.ravel(), db] for dW, db in zip(dWs, dbs)])

    def step(self, dWs, dbs, eta):
        for li in range(len(self.W)):
            self.W[li] -= eta * dWs[li]
            self.b[li] -= eta * dbs[li]

    # ---- entraînement
    def fit(self, X, y, eta=0.1, n_epochs=100, batch_size=32, random_state=42, X_val=None,
            y_val=None, record_every=1, callback=None, eval_X=None, eval_y=None):
        """Descente de gradient par mini-lots (SGD simple, sans momentum).

        Renvoie un historique ``{"epoch", "loss", "val_loss"}`` (une valeur toutes les
        ``record_every`` époques ; ``loss`` mesurée sur ``eval_X``/``eval_y`` si fournis,
        sinon sur tout le jeu d'entraînement). ``callback(model, epoch)`` est appelé aux
        mêmes moments.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        rng = np.random.default_rng(random_state)
        m = len(X)
        ex, ey = (X, y) if eval_X is None else (eval_X, eval_y)
        hist = {"epoch": [0], "loss": [self.loss(ex, ey)], "val_loss": []}
        if X_val is not None:
            hist["val_loss"].append(self.loss(X_val, y_val))
        if callback:
            callback(self, 0)
        for epoch in range(1, n_epochs + 1):
            order = rng.permutation(m)
            for start in range(0, m, batch_size):
                idx = order[start:start + batch_size]
                dWs, dbs = self.backward(X[idx], y[idx])
                self.step(dWs, dbs, eta)
            if epoch % record_every == 0 or epoch == n_epochs:
                hist["epoch"].append(epoch)
                hist["loss"].append(self.loss(ex, ey))
                if X_val is not None:
                    hist["val_loss"].append(self.loss(X_val, y_val))
                if callback:
                    callback(self, epoch)
        self.history_ = hist
        return hist


def numerical_gradient(model, X, y, eps=1e-6):
    """Gradient de la perte par différences finies centrées, paramètre par paramètre."""
    theta = model.get_params().copy()
    grad = np.zeros_like(theta)
    for k in range(len(theta)):
        old = theta[k]
        theta[k] = old + eps
        model.set_params(theta)
        lp = model.loss(X, y)
        theta[k] = old - eps
        model.set_params(theta)
        lm = model.loss(X, y)
        theta[k] = old
        grad[k] = (lp - lm) / (2 * eps)
    model.set_params(theta)
    return grad


def relative_error(a, b):
    """Erreur relative ``||a - b|| / max(||a|| + ||b||, 1e-12)``."""
    a, b = np.ravel(a), np.ravel(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12))


def xor_mlp_step():
    """Le MLP à marches de Heaviside du livre qui calcule XOR (2 entrées, 2 cachés, 1 sortie).

    Neurone caché 1 : x1 + x2 - 3/2 (un ET) ; neurone caché 2 : x1 + x2 - 1/2 (un OU) ;
    sortie : -h1 + h2 - 1/2 (« OU mais pas ET »).
    """
    net = MLP([2, 2, 1], hidden_activation="step", output="identity", init="zeros")
    net.activations = ["step", "step"]
    net.W = [np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([[-1.0], [1.0]])]
    net.b = [np.array([-1.5, -0.5]), np.array([-0.5])]
    return net


def lr_range_test(make_model, X, y, lr_min=1e-5, lr_max=10.0, n_iter=500, batch_size=32,
                  random_state=42, diverge_factor=4.0):
    """Test du taux d'apprentissage : on multiplie eta par un facteur constant à chaque pas.

    Renvoie ``(lrs, losses)`` (perte du mini-lot courant avant chaque pas). On s'arrête si la
    perte dépasse ``diverge_factor`` fois la meilleure perte vue.
    """
    model = make_model()
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    factor = (lr_max / lr_min) ** (1 / n_iter)
    lr, lrs, losses, best = lr_min, [], [], np.inf
    for _ in range(n_iter):
        idx = rng.integers(0, len(X), batch_size)
        loss = model.loss(X[idx], y[idx])
        if not np.isfinite(loss) or loss > diverge_factor * best:
            break
        best = min(best, loss)
        lrs.append(lr)
        losses.append(loss)
        dWs, dbs = model.backward(X[idx], y[idx])
        model.step(dWs, dbs, lr)
        lr *= factor
    return np.array(lrs), np.array(losses)


def smooth(values, beta=0.9):
    """Moyenne mobile exponentielle avec correction du biais (pour lisser une courbe bruitée)."""
    out, avg = [], 0.0
    for k, v in enumerate(values, 1):
        avg = beta * avg + (1 - beta) * v
        out.append(avg / (1 - beta ** k))
    return np.array(out)


# --------------------------------------------------------------------------- données 2D


def make_playground(kind, n=400, noise=0.0, random_state=0, turns=1.3):
    """Jeux 2D inspirés de TensorFlow Playground, coordonnées dans [-1, 1] environ.

    ``kind`` : ``"circle"`` (un disque entouré d'un anneau), ``"xor"`` (quadrants),
    ``"gauss"`` (deux nuages gaussiens) ou ``"spiral"`` (deux spirales imbriquées).
    ``noise`` : écart type du bruit gaussien ajouté aux coordonnées ; ``turns`` : nombre de
    tours de chaque spirale. Renvoie ``(X, y)``
    avec ``y`` dans {0, 1}.
    """
    rng = np.random.default_rng(random_state)
    h = n // 2
    if kind == "circle":
        r_in = rng.uniform(0, 0.42, h)
        r_out = rng.uniform(0.62, 0.95, n - h)
        r = np.r_[r_in, r_out]
        t = rng.uniform(0, 2 * np.pi, n)
        X = np.c_[r * np.cos(t), r * np.sin(t)]
        y = np.r_[np.ones(h), np.zeros(n - h)]
    elif kind == "xor":
        X = rng.uniform(-1, 1, (n, 2))
        X += np.sign(X) * 0.05  # petite marge autour des axes
        y = (X[:, 0] * X[:, 1] > 0).astype(float)
    elif kind == "gauss":
        X = np.r_[rng.normal([0.45, 0.45], 0.18, (h, 2)), rng.normal([-0.45, -0.45], 0.18, (n - h, 2))]
        y = np.r_[np.ones(h), np.zeros(n - h)]
    elif kind == "spiral":
        t = np.sqrt(rng.uniform(0, 1, h)) * 2 * turns * np.pi + 0.3
        r = t / (2 * turns * np.pi + 0.6)
        A = np.c_[r * np.cos(t), r * np.sin(t)]
        X = np.r_[A, -A[: n - h]]
        y = np.r_[np.ones(h), np.zeros(n - h)]
    else:
        raise ValueError(f"jeu inconnu : {kind}")
    X = X + noise * rng.standard_normal(X.shape)
    perm = rng.permutation(n)
    return X[perm], y[perm].astype(int)


# --------------------------------------------------------------------------- figures


def grid_2d(lim=1.15, n=200):
    """Grille carrée ``[-lim, lim]^2`` ; renvoie ``(xx, yy, points)``."""
    t = np.linspace(-lim, lim, n)
    xx, yy = np.meshgrid(t, t)
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def class_style(k):
    """Couleur et marqueur de la classe ``k`` (0 : ambre, rond ; 1 : vert, carré).

    Les teintes correspondent aux deux extrémités de la palette divergente utilisée par
    ``plot_output_map`` (probabilité 0 en ambre, 1 en vert).
    """
    from .plotting import AMBER, GREEN

    return (AMBER, "o") if k == 0 else (GREEN, "s")


def scatter_classes(ax, X, y, s=12, **kw):
    """Nuage de points d'un problème binaire avec le style ``class_style``."""
    for k in (0, 1):
        c, mk = class_style(k)
        msk = np.asarray(y) == k
        ax.scatter(X[msk, 0], X[msk, 1], s=s, color=c, marker=mk, edgecolors="white",
                   linewidths=0.6, zorder=3, label=f"classe {k}", **kw)


def plot_output_map(ax, f, X=None, y=None, lim=1.15, n=200, s=12, contour=True, vmin=0, vmax=1):
    """Carte continue de la sortie ``f(points)`` d'un modèle 2D (palette divergente).

    ``f`` reçoit une matrice ``(k, 2)`` et renvoie ``k`` valeurs (par exemple une
    probabilité). La ligne noire est le niveau 0,5 (la frontière de décision).
    """
    from .plotting import DIV, INK

    xx, yy, pts = grid_2d(lim, n)
    zz = np.asarray(f(pts), dtype=float).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=np.linspace(vmin, vmax, 11), cmap=DIV, alpha=0.32,
                extend="both")
    if contour and zz.min() < (vmin + vmax) / 2 < zz.max():
        ax.contour(xx, yy, zz, levels=[(vmin + vmax) / 2], colors=[INK], linewidths=1.1)
    if X is not None:
        scatter_classes(ax, X, y, s=s)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    return ax


def plot_neuron_maps(model, lim=1.15, n=120, axes=None, size=1.5):
    """Dessine, pour chaque neurone caché, sa sortie sur le plan (une colonne par couche).

    Renvoie la figure. Les cartes utilisent la palette divergente, centrée sur 0 pour tanh
    et ReLU, sur 0,5 pour la sigmoïde.
    """
    import matplotlib.pyplot as plt

    from .plotting import DIV, NEUTRAL

    xx, yy, pts = grid_2d(lim, n)
    hs = model.hidden_outputs(pts)
    n_cols = len(hs)
    n_rows = max(h.shape[1] for h in hs)
    if axes is None:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(size * n_cols, size * n_rows),
                                 squeeze=False)
    else:
        fig = axes[0, 0].figure
    for c, (h, act) in enumerate(zip(hs, model.activations)):
        for r in range(n_rows):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if r >= h.shape[1]:
                ax.axis("off")
                continue
            v = h[:, r].reshape(xx.shape)
            if act == "sigmoid":
                lo, hi = 0, 1
            else:
                a = max(np.abs(v).max(), 1e-6)
                lo, hi = -a, a
            ax.imshow(v, extent=(-lim, lim, -lim, lim), origin="lower", cmap=DIV, vmin=lo, vmax=hi)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(NEUTRAL[300])
    return fig


# --------------------------------------------------------------------------- Fashion-MNIST

#: noms des classes de Fashion-MNIST (en anglais, comme dans le jeu de données)
FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt",
                   "Sneaker", "Bag", "Ankle boot"]
#: traduction française des classes
FASHION_CLASSES_FR = ["T-shirt/haut", "Pantalon", "Pull", "Robe", "Manteau", "Sandale",
                      "Chemise", "Basket", "Sac", "Bottine"]


def load_fashion_mnist(cache=True):
    """Charge Fashion-MNIST (70 000 images 28x28 aplaties, intensités 0 à 255).

    Source : OpenML (``fetch_openml("Fashion-MNIST")``), mise en cache dans
    ``datasets/fashion_mnist.npz``. Renvoie ``X`` (float64) et ``y`` (entiers 0 à 9). Les
    60 000 premières images servent à l'entraînement, les 10 000 dernières au test.
    """
    path = data_path("fashion_mnist.npz")
    if cache and path.exists():
        d = np.load(path, allow_pickle=False)
        return d["X"].astype(np.float64), d["y"].astype(np.int64)
    from sklearn.datasets import fetch_openml

    try:
        f = fetch_openml("Fashion-MNIST", as_frame=False, data_home=data_path("openml"))
    except Exception:  # analyseur pandas incompatible : repli sur l'analyseur ARFF pur Python
        f = fetch_openml("Fashion-MNIST", as_frame=False, data_home=data_path("openml"),
                         parser="liac-arff")
    X = np.asarray(f.data, dtype=np.float64)
    y = np.asarray(f.target).astype(int)
    if cache:
        np.savez_compressed(path, X=X.astype(np.uint8), y=y.astype(np.int8))
    return X, y.astype(np.int64)
