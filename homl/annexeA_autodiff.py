"""Annexe A : différentiation automatique (autodiff) « à la main ».

Contenu
-------
- différences finies : quotient de Newton (décentré) et différence centrée, gradient
  numérique d'une fonction de plusieurs variables ;
- différentiation symbolique simple : petites expressions (``Const``, ``Var``, ``Add``,
  ``Mul``, ``Pow``, ``Exp``, ``Sin``, ``Cos``) que l'on sait dériver, simplifier, évaluer,
  mesurer et dessiner ;
- mode direct numérique avec les nombres duaux (``Dual``), y compris des duaux imbriqués
  pour les dérivées secondes ;
- mode inverse : un mini-moteur d'autodiff scalaire (``Value``, dans l'esprit de
  « micrograd ») qui enregistre le graphe de calcul pendant la passe avant puis
  rétropropage les gradients ; petit perceptron multicouche construit dessus ;
- dessins de graphes de calcul (expressions, graphes ``Value``, graphes PyTorch) avec
  ``homl.diagrams``.

Le mini-moteur ne sert qu'à comprendre : il manipule des scalaires Python un par un, il
est donc des milliers de fois plus lent que PyTorch.
"""

import math
from itertools import count

import numpy as np

# =========================================================================== différences finies


def finite_difference(f, x, eps=1e-5, scheme="forward"):
    """Approximation de ``f'(x)`` par différences finies.

    ``scheme="forward"`` : quotient de Newton ``(f(x + eps) - f(x)) / eps`` (erreur en
    ``O(eps)``) ; ``scheme="central"`` : ``(f(x + eps) - f(x - eps)) / (2 eps)`` (erreur en
    ``O(eps**2)``).
    """
    if scheme == "forward":
        return (f(x + eps) - f(x)) / eps
    if scheme == "central":
        return (f(x + eps) - f(x - eps)) / (2 * eps)
    raise ValueError("scheme doit valoir 'forward' ou 'central'")


def numerical_gradient(f, x, eps=1e-6, scheme="central"):
    """Gradient numérique de ``f : R^n -> R`` au point ``x`` (tableau NumPy).

    Coûte ``n + 1`` appels à ``f`` en schéma décentré et ``2n`` en schéma centré.
    """
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    fx = f(x) if scheme == "forward" else None
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = eps
        if scheme == "forward":
            g.flat[i] = (f(x + e) - fx) / eps
        else:
            g.flat[i] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


# =========================================================================== symbolique


def as_expr(v):
    """Convertit un nombre en ``Const`` (laisse les expressions telles quelles)."""
    return v if isinstance(v, Expr) else Const(v)


class Expr:
    """Nœud d'une expression symbolique (arbre dont les feuilles sont des constantes et des
    variables). Les opérateurs Python ``+ - * **`` construisent de nouvelles expressions."""

    children = ()

    def __add__(self, o):
        return Add(self, as_expr(o))

    def __radd__(self, o):
        return Add(as_expr(o), self)

    def __sub__(self, o):
        return Add(self, Mul(Const(-1), as_expr(o)))

    def __rsub__(self, o):
        return Add(as_expr(o), Mul(Const(-1), self))

    def __mul__(self, o):
        return Mul(self, as_expr(o))

    def __rmul__(self, o):
        return Mul(as_expr(o), self)

    def __neg__(self):
        return Mul(Const(-1), self)

    def __pow__(self, n):
        return Pow(self, n)

    # -- à définir dans les sous-classes
    def diff(self, var):
        """Dérivée symbolique par rapport à la variable de nom ``var``."""
        raise NotImplementedError

    def evaluate(self, **env):
        """Valeur numérique, les variables étant données par mot-clé (``x=3, y=4``)."""
        raise NotImplementedError

    def simplify(self):
        """Élague les opérations inutiles (``0 + a``, ``1 * a``, ``0 * a``, ``2 * 3``...)."""
        return self

    @property
    def label(self):
        return type(self).__name__

    def tree_size(self):
        """Nombre de nœuds de l'expression **écrite** (sous-expressions partagées comptées
        autant de fois qu'elles apparaissent). Calcul mémoïsé, donc rapide."""
        memo = {}

        def size(e):
            k = id(e)
            if k not in memo:
                memo[k] = 1 + sum(size(c) for c in e.children)
            return memo[k]

        return size(self)

    def dag_size(self):
        """Nombre de nœuds **distincts** (sous-expressions partagées comptées une fois)."""
        seen = set()
        stack = [self]
        while stack:
            e = stack.pop()
            if id(e) not in seen:
                seen.add(id(e))
                stack.extend(e.children)
        return len(seen)


class Const(Expr):
    def __init__(self, value):
        self.value = value

    def diff(self, var):
        return Const(0)

    def evaluate(self, **env):
        return self.value

    @property
    def label(self):
        v = self.value
        return str(int(v)) if float(v).is_integer() else f"{v:g}"

    def __str__(self):
        return self.label


class Var(Expr):
    def __init__(self, name):
        self.name = name

    def diff(self, var):
        return Const(1 if self.name == var else 0)

    def evaluate(self, **env):
        return env[self.name]

    @property
    def label(self):
        return self.name

    def __str__(self):
        return self.name


class Add(Expr):
    def __init__(self, a, b):
        self.children = (a, b)

    def diff(self, var):
        a, b = self.children
        return Add(a.diff(var), b.diff(var))

    def evaluate(self, **env):
        a, b = self.children
        return a.evaluate(**env) + b.evaluate(**env)

    def simplify(self):
        a, b = (c.simplify() for c in self.children)
        if isinstance(a, Const) and isinstance(b, Const):
            return Const(a.value + b.value)
        if isinstance(a, Const) and a.value == 0:
            return b
        if isinstance(b, Const) and b.value == 0:
            return a
        return Add(a, b)

    label = "+"

    def __str__(self):
        a, b = self.children
        return f"({a} + {b})"


class Mul(Expr):
    def __init__(self, a, b):
        self.children = (a, b)

    def diff(self, var):
        # règle du produit : (u v)' = u' v + u v'
        a, b = self.children
        return Add(Mul(a.diff(var), b), Mul(a, b.diff(var)))

    def evaluate(self, **env):
        a, b = self.children
        return a.evaluate(**env) * b.evaluate(**env)

    def simplify(self):
        a, b = (c.simplify() for c in self.children)
        if isinstance(a, Const) and isinstance(b, Const):
            return Const(a.value * b.value)
        for u, v in ((a, b), (b, a)):
            if isinstance(u, Const) and u.value == 0:
                return Const(0)
            if isinstance(u, Const) and u.value == 1:
                return v
        return Mul(a, b)

    label = "×"

    def __str__(self):
        a, b = self.children
        return f"{a} × {b}"


class Pow(Expr):
    """``a ** n`` avec un exposant ``n`` constant (entier ou réel)."""

    def __init__(self, a, n):
        self.children = (a,)
        self.n = n

    def diff(self, var):
        (a,) = self.children
        return Mul(Mul(Const(self.n), Pow(a, self.n - 1)), a.diff(var))

    def evaluate(self, **env):
        return self.children[0].evaluate(**env) ** self.n

    def simplify(self):
        a = self.children[0].simplify()
        if self.n == 0:
            return Const(1)
        if self.n == 1:
            return a
        if isinstance(a, Const):
            return Const(a.value ** self.n)
        return Pow(a, self.n)

    @property
    def label(self):
        return f"^{Const(self.n).label}"

    def __str__(self):
        return f"({self.children[0]})^{Const(self.n).label}"


class _Unary(Expr):
    fn = None
    name = "?"

    def __init__(self, a):
        self.children = (a,)

    def evaluate(self, **env):
        return self.fn(self.children[0].evaluate(**env))

    def simplify(self):
        a = self.children[0].simplify()
        if isinstance(a, Const):
            return Const(self.fn(a.value))
        return type(self)(a)

    @property
    def label(self):
        return self.name

    def __str__(self):
        return f"{self.name}({self.children[0]})"


class Exp(_Unary):
    fn = staticmethod(math.exp)
    name = "exp"

    def diff(self, var):
        return Mul(Exp(self.children[0]), self.children[0].diff(var))


class Sin(_Unary):
    fn = staticmethod(math.sin)
    name = "sin"

    def diff(self, var):
        return Mul(Cos(self.children[0]), self.children[0].diff(var))


class Cos(_Unary):
    fn = staticmethod(math.cos)
    name = "cos"

    def diff(self, var):
        return Mul(Mul(Const(-1), Sin(self.children[0])), self.children[0].diff(var))


def logistic_map_expr(n, x=None):
    """Expression symbolique de ``l_n`` pour la suite logistique ``l_{k+1} = 4 l_k (1 - l_k)``,
    ``l_1 = x``. Exemple classique d'« explosion des expressions » en dérivation symbolique."""
    l = Var("x") if x is None else x
    for _ in range(n - 1):
        l = 4 * l * (1 - l)
    return l


# =========================================================================== nombres duaux


class Dual:
    """Nombre dual ``a + b ε`` avec ``ε² = 0``, stocké comme une paire ``(a, b)``.

    Propriété clé : ``h(a + b ε) = h(a) + b h'(a) ε``. En évaluant une fonction sur
    ``x + 1 ε`` on obtient donc à la fois sa valeur et sa dérivée (mode direct).
    Les composantes peuvent elles-mêmes être des ``Dual`` (duaux imbriqués) : on obtient
    alors des dérivées d'ordre 2.
    """

    __slots__ = ("a", "b")

    def __init__(self, a, b=0.0):
        self.a, self.b = a, b

    @staticmethod
    def _lift(o):
        return o if isinstance(o, Dual) else Dual(o, 0.0)

    def __add__(self, o):
        o = Dual._lift(o)
        return Dual(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.a, -self.b)

    def __sub__(self, o):
        return self + (-Dual._lift(o))

    def __rsub__(self, o):
        return Dual._lift(o) - self

    def __mul__(self, o):
        o = Dual._lift(o)
        # (a + b ε)(c + d ε) = ac + (ad + bc) ε + bd ε², et ε² = 0
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Dual._lift(o)
        return Dual(self.a / o.a, (self.b * o.a - self.a * o.b) / (o.a * o.a))

    def __rtruediv__(self, o):
        return Dual._lift(o) / self

    def __pow__(self, n):
        if isinstance(n, Dual):  # a^n = exp(n log a)
            return exp(n * log(self))
        return Dual(self.a ** n, n * self.a ** (n - 1) * self.b)

    def __rpow__(self, c):  # c ** dual, c constant > 0
        return exp(self * math.log(c))

    def __repr__(self):
        return f"Dual({self.a!r} + {self.b!r}ε)"


def _dual_unary(fn, dfn):
    def h(x):
        if isinstance(x, Dual):
            return Dual(h(x.a), x.b * dfn(x.a))
        return fn(x)

    return h


exp = _dual_unary(math.exp, lambda a: exp(a))
log = _dual_unary(math.log, lambda a: 1 / a)
sin = _dual_unary(math.sin, lambda a: cos(a))
cos = _dual_unary(math.cos, lambda a: -sin(a))
tanh = _dual_unary(math.tanh, lambda a: 1 - tanh(a) * tanh(a))
exp.__doc__ = "Exponentielle compatible avec les nombres duaux (imbriqués ou non)."


def dual_derivative(f, x):
    """``(f(x), f'(x))`` par une seule évaluation de ``f`` sur le dual ``x + ε``."""
    out = f(Dual(x, 1.0))
    return out.a, out.b


def dual_gradient(f, *xs):
    """Gradient de ``f(x1, ..., xn)`` en mode direct : **n passes**, une par entrée."""
    grad = []
    for i in range(len(xs)):
        args = [Dual(x, 1.0 if j == i else 0.0) for j, x in enumerate(xs)]
        grad.append(f(*args).b)
    return grad


def dual_second_derivative(f, x):
    """``f''(x)`` avec des duaux imbriqués : on évalue ``f`` sur ``(x + ε1) + (1 + 0 ε1) ε2``."""
    out = f(Dual(Dual(x, 1.0), Dual(1.0, 0.0)))
    return out.b.b


# =========================================================================== mode inverse

_ids = count()


class Value:
    """Scalaire qui se souvient de la façon dont il a été calculé (mini-moteur d'autodiff).

    Chaque opération crée un nouveau nœud qui mémorise ses parents (``_prev``), le nom de
    l'opération (``_op``) et les **dérivées locales** ``∂(sortie)/∂(parent)`` (``_local``),
    calculées pendant la passe avant. ``backward()`` parcourt ensuite le graphe dans l'ordre
    topologique inverse et applique la règle de la chaîne :
    ``parent.grad += local * noeud.grad``.

    Pour ajouter une opération, il suffit de créer
    ``Value(valeur, (parents...), "nom", (dérivées locales...))``.
    """

    __array_priority__ = 1000

    def __init__(self, data, children=(), op="", local=(), label=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = tuple(children)
        self._op = op
        self._local = tuple(float(v) for v in local)
        self.label = label
        self._id = next(_ids)

    # -- opérations de base
    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data + o.data, (self, o), "+", (1.0, 1.0))

    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data * o.data, (self, o), "×", (o.data, self.data))

    def __pow__(self, n):
        assert isinstance(n, (int, float)), "exposant constant uniquement"
        return Value(self.data ** n, (self,), f"^{n:g}", (n * self.data ** (n - 1),))

    def relu(self):
        return Value(max(self.data, 0.0), (self,), "relu", (1.0 if self.data > 0 else 0.0,))

    def log(self):
        return Value(math.log(self.data), (self,), "log", (1.0 / self.data,))

    # -- opérations dérivées des précédentes
    def __neg__(self):
        return self * -1

    def __sub__(self, o):
        return self + (-o)

    def __truediv__(self, o):
        return self * o ** -1

    def __radd__(self, o):
        return self + o

    def __rmul__(self, o):
        return self * o

    def __rsub__(self, o):
        return (-self) + o

    def __rtruediv__(self, o):
        return Value(o) * self ** -1

    # -- rétropropagation
    def topological_order(self):
        """Nœuds du graphe, chaque nœud après tous ses parents (entrées d'abord)."""
        topo, seen = [], set()

        def build(v):
            if id(v) not in seen:
                seen.add(id(v))
                for c in v._prev:
                    build(c)
                topo.append(v)

        build(self)
        return topo

    def backward(self):
        """Passe arrière : ``self.grad = 1`` puis règle de la chaîne de la sortie vers les
        entrées. Les gradients **s'accumulent** (``+=``), comme dans PyTorch."""
        topo = self.topological_order()
        self.grad = 1.0
        for v in reversed(topo):
            for c, l in zip(v._prev, v._local):
                c.grad += l * v.grad

    def zero_grad(self):
        """Remet à zéro les gradients de tout le graphe qui mène à ``self``."""
        for v in self.topological_order():
            v.grad = 0.0

    def __repr__(self):
        lab = f"{self.label}, " if self.label else ""
        return f"Value({lab}data={self.data:.4g}, grad={self.grad:.4g})"


def value_gradient(f, *xs):
    """Gradient de ``f(x1, ..., xn)`` en mode inverse : une passe avant, une passe arrière."""
    vs = [Value(x) for x in xs]
    out = f(*vs)
    out.backward()
    return [v.grad for v in vs]


class Neuron:
    """Neurone ``activation(w · x + b)`` construit avec des ``Value``."""

    def __init__(self, n_in, rng, activation="relu"):
        self.w = [Value(rng.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        z = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.activation == "relu":
            return z.relu()
        return z

    def parameters(self):
        return self.w + [self.b]


class MLP:
    """Perceptron multicouche scalaire : ``MLP(2, [8, 1])`` = 2 entrées, 8 neurones ReLU,
    1 sortie linéaire."""

    def __init__(self, n_in, sizes, seed=42):
        rng = np.random.default_rng(seed)
        dims = [n_in] + list(sizes)
        self.layers = [[Neuron(dims[i], rng, "relu" if i < len(sizes) - 1 else "linear")
                        for _ in range(dims[i + 1])] for i in range(len(sizes))]

    def __call__(self, x):
        for layer in self.layers:
            x = [n(x) for n in layer]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for n in layer for p in n.parameters()]


# =========================================================================== dessins


def _fmt(v):
    """Nombre court au format français."""
    if abs(v) >= 1e4 or (abs(v) < 1e-3 and v != 0):
        s = f"{v:.2e}"
    else:
        s = f"{v:.4g}"
    return s.replace(".", ",")


def draw_expr(expr, ax=None, title=None, subtitle=None, highlight=None, scale=0.8):
    """Dessine une expression symbolique comme un arbre (racine en haut).

    ``highlight`` : ensemble d'``id`` de nœuds à mettre en évidence (couleur ambre).
    """
    from .diagrams import Diagram

    pos, leaves = {}, [0]

    def place(e, depth):
        if not e.children:
            x = leaves[0]
            leaves[0] += 1
        else:
            xs = [place(c, depth + 1) for c in e.children]
            x = sum(xs) / len(xs)
        pos[id(e), depth] = (x, depth, e)
        return x

    place(expr, 0)
    n_leaves = leaves[0]
    depth = max(d for (_, d) in pos) + 1
    W, H = max(n_leaves * 1.3, 3), depth * 1.2 + 0.4
    d = Diagram(W, H, title=title, subtitle=subtitle, ax=ax, scale=scale)
    boxes = {}
    for key, (x, dep, e) in pos.items():
        kind = "accent" if highlight and id(e) in highlight else (
            "blue" if isinstance(e, Var) else "neutral" if isinstance(e, Const) else "primary")
        boxes[key] = d.box(x * 1.3 + 0.65, H - 0.6 - dep * 1.2, e.label, w=0.9, h=0.6,
                           kind=kind, fontsize=10)
    for (k, dep), (x, _, e) in pos.items():
        for c in e.children:
            d.arrow(boxes[id(c), dep + 1], boxes[k, dep])
    return d


def _layered_layout(keys, parents, leaf_order=None, min_gap=1.0):
    """Disposition en couches : colonne = longueur du plus long chemin depuis une feuille ;
    ordonnée = moyenne des ordonnées des parents (feuilles régulièrement espacées), puis
    écartement minimal ``min_gap`` dans chaque colonne. Renvoie ``{clé: (colonne, y)}``."""
    level = {}

    def lev(k):
        if k not in level:
            level[k] = 0 if not parents[k] else 1 + max(lev(p) for p in parents[k])
        return level[k]

    for k in keys:
        lev(k)
    leaves = [k for k in keys if level[k] == 0]
    if leaf_order is not None:
        rank = {k: i for i, k in enumerate(leaf_order)}
        leaves.sort(key=lambda k: rank.get(k, len(rank)))
    y = {k: (len(leaves) - 1) / 2 - i for i, k in enumerate(leaves)}
    n_lev = max(level.values()) + 1
    for L in range(1, n_lev):
        col = [k for k in keys if level[k] == L]
        for k in col:
            y[k] = sum(y[p] for p in parents[k]) / len(parents[k])
        col.sort(key=lambda k: -y[k])
        mean = sum(y[k] for k in col) / len(col)
        for a, b in zip(col, col[1:]):
            if y[a] - y[b] < min_gap:
                y[b] = y[a] - min_gap
        shift = mean - sum(y[k] for k in col) / len(col)
        for k in col:
            y[k] += shift
    return {k: (level[k], y[k]) for k in keys}


def draw_value_graph(root, ax=None, title=None, subtitle=None, show_data=True,
                     show_grad=False, show_local=False, names=None, scale=0.85, dx=2.0,
                     dy=1.3, leaf_order=None, notes=None):
    """Dessine le graphe de calcul d'un ``Value`` (entrées à gauche, sortie à droite).

    - ``show_data`` : valeur calculée pendant la passe avant (en vert, sous chaque nœud) ;
    - ``show_grad`` : gradient ``∂f/∂nœud`` de la passe arrière (en ambre, au-dessus) ; les
      flèches sont alors orientées de la sortie vers les entrées ;
    - ``show_local`` : dérivée locale ``∂enfant/∂parent`` sur chaque arête (en bleu) ;
    - ``names`` : dictionnaire ``{Value: "n1"}`` pour numéroter les nœuds ;
    - ``leaf_order`` : liste des feuilles, de haut en bas ;
    - ``notes`` : dictionnaire ``{Value: "texte"}`` affiché sous le nœud à la place de la
      valeur (par exemple le nombre dual porté par le nœud en mode direct).
    """
    from .diagrams import Diagram
    from .plotting import AMBER, BLUE, GREEN, SECONDARY, PRIMARY

    topo = root.topological_order()
    byid = {id(v): v for v in topo}
    parents = {id(v): [id(c) for c in v._prev] for v in topo}
    lay = _layered_layout([id(v) for v in topo], parents,
                          None if leaf_order is None else [id(v) for v in leaf_order])
    n_lev = max(L for L, _ in lay.values()) + 1
    ys = [yy for _, yy in lay.values()]
    W, H = n_lev * dx + 0.4, (max(ys) - min(ys)) * dy + 1.8
    d = Diagram(W, H, title=title, subtitle=subtitle, ax=ax, scale=scale)
    xy, boxes = {}, {}
    for k, (L, yy) in lay.items():
        v = byid[k]
        x, y = 0.8 + L * dx, 0.9 + (yy - min(ys)) * dy
        xy[k] = (x, y)
        text = v.label if (not v._prev and v.label) else (v._op or _fmt(v.data))
        if v is root:
            kind = "dark"
        elif v._prev:
            kind = "primary"
        else:
            kind = "blue" if v.label and not v.label[0].isdigit() else "neutral"
        boxes[k] = d.box(x, y, text, w=0.95, h=0.6, kind=kind, fontsize=10)
        if names and v in names:
            d.text(x - 0.62, y + 0.42, names[v], fontsize=8, color=PRIMARY[800],
                   fontweight="bold")
        if notes and v in notes:
            d.text(x + 0.05, y - 0.5, notes[v], fontsize=8.5, color=BLUE)
        elif show_data:
            d.text(x + 0.05, y - 0.48, "= " + _fmt(v.data), fontsize=8.5, color=GREEN)
        if show_grad:
            d.text(x + 0.05, y + 0.48, r"$\partial f/\partial\cdot$ = " + _fmt(v.grad),
                   fontsize=8.5, color=SECONDARY[800])
    for v in topo:
        seen = {}
        for c, l in zip(v._prev, v._local):
            k = seen.get(id(c), 0)
            seen[id(c)] = k + 1
            curve = (-0.25 if k == 0 else 0.25) if v._prev.count(c) > 1 else 0.0
            if show_grad:
                d.arrow(boxes[id(v)], boxes[id(c)], color=AMBER, curve=curve, lw=1.3)
            else:
                d.arrow(boxes[id(c)], boxes[id(v)], curve=curve)
            if show_local:
                (x1, y1), (x2, y2) = xy[id(c)], xy[id(v)]
                off = (0.2 if k else -0.2) if curve else 0.15
                d.text((x1 + x2) / 2, (y1 + y2) / 2 + off, _fmt(l), fontsize=8, color=BLUE,
                       fontstyle="italic")
    return d


def torch_graph(t, names=None):
    """Parcourt le graphe ``grad_fn`` d'un tenseur PyTorch.

    Renvoie ``(noeuds, aretes)`` : ``noeuds`` est une liste de ``(clé, nom)`` (la sortie en
    premier) et ``aretes`` une liste de ``(clé_source, clé_cible)`` orientées des entrées vers
    la sortie. ``names`` : dictionnaire optionnel ``{"x": tenseur_feuille}``.
    """
    alive = []  # garde les objets en vie : sinon Python peut réutiliser leurs id

    def key(fn):
        alive.append(fn)
        if type(fn).__name__ == "AccumulateGrad":
            alive.append(fn.variable)
            return id(fn.variable)
        return id(fn)

    nodes, edges, seen = [], [], set()
    stack = [t.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or key(fn) in seen:
            continue
        k = key(fn)
        seen.add(k)
        name = type(fn).__name__
        if name == "AccumulateGrad":
            var = fn.variable
            name = next((n for n, tv in (names or {}).items() if tv is var), "feuille")
            if var.dim():
                name += f" {tuple(var.shape)}"
        nodes.append((k, name))
        for nxt, _ in fn.next_functions:
            if nxt is not None:
                edges.append((key(nxt), k))
                stack.append(nxt)
    return nodes, edges


def draw_torch_graph(t, ax=None, title=None, subtitle=None, names=None, scale=0.85, dx=2.6,
                     dy=1.2):
    """Dessine le graphe ``grad_fn`` d'un tenseur PyTorch (entrées à gauche, sortie à droite).
    ``names`` : dictionnaire optionnel ``{"x": tenseur_feuille}`` pour nommer les feuilles."""
    from .diagrams import Diagram

    nodes, edges = torch_graph(t, names)
    label = dict(nodes)
    keys = [k for k, _ in reversed(nodes)]
    parents = {k: [s for s, c in edges if c == k] for k in keys}
    leaf_order = None
    if names:
        order = list(names)
        leaf_order = sorted([k for k in keys if not parents[k]],
                            key=lambda k: next((i for i, n in enumerate(order)
                                                if label[k].startswith(n)), 99))
    lay = _layered_layout(keys, parents, leaf_order)
    n_lev = max(L for L, _ in lay.values()) + 1
    ys = [yy for _, yy in lay.values()]
    W, H = n_lev * dx + 0.4, (max(ys) - min(ys)) * dy + 1.4
    d = Diagram(W, H, title=title, subtitle=subtitle, ax=ax, scale=scale)
    boxes = {}
    root = nodes[0][0]
    for k, (L, yy) in lay.items():
        lab = label[k].replace("Backward", "\nBackward")
        kind = "blue" if not parents[k] else ("dark" if k == root else "primary")
        boxes[k] = d.box(1.2 + L * dx, 0.7 + (yy - min(ys)) * dy, lab, w=2.1, kind=kind,
                         fontsize=8.5, mono=True)
    for s, c in edges:
        d.arrow(boxes[s], boxes[c])
    return d
