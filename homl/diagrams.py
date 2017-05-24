"""Petits schémas pédagogiques dessinés avec matplotlib (aux couleurs de la charte).

Exemples ::

    from homl.diagrams import Diagram, draw_network

    d = Diagram(10, 4, title="Pipeline d'un projet de ML")
    a = d.box(1, 2, "Données brutes")
    b = d.box(4, 2, "Nettoyage", kind="primary")
    d.arrow(a, b, "fit / transform")
    d.show()

    draw_network([3, 4, 2], labels=["entrées", "cachée", "sorties"])
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import plotting as _pl
from .plotting import (BG, INK, INK2, NEUTRAL, PRIMARY, SECONDARY, BLUE, TITLE_FONT, MONO_FONT,
                       GREEN, AMBER, set_style)

#: Styles de boîtes : (fond, bord, texte).
KINDS = {
    "neutral": (NEUTRAL[100], NEUTRAL[400], INK),
    "primary": (PRIMARY[100], PRIMARY[600], PRIMARY[900]),
    "accent": (SECONDARY[100], SECONDARY[600], SECONDARY[900]),
    "blue": ("#DCE6F1", BLUE, "#1E3A5A"),
    "dark": (PRIMARY[700], PRIMARY[800], "#FFFFFF"),
    "ghost": (BG, NEUTRAL[300], INK2),
}


class Box:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    @property
    def left(self):
        return (self.x - self.w / 2, self.y)

    @property
    def right(self):
        return (self.x + self.w / 2, self.y)

    @property
    def top(self):
        return (self.x, self.y + self.h / 2)

    @property
    def bottom(self):
        return (self.x, self.y - self.h / 2)


class Diagram:
    """Toile de schéma en coordonnées « données » (0..width, 0..height)."""

    def __init__(self, width=10, height=5, title=None, subtitle=None, scale=0.9, ax=None):
        set_style()
        if ax is None:
            self.fig, self.ax = plt.subplots(figsize=(width * scale, height * scale))
        else:
            self.fig, self.ax = ax.figure, ax
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        if title:
            self.ax.set_title(title, fontfamily=_pl.TITLE_FONT, fontweight=800, fontsize=13,
                              color=INK, loc="left", pad=20 if subtitle else 8)
        if subtitle:
            self.ax.text(0, 1.01, subtitle, transform=self.ax.transAxes, fontsize=9.5,
                         color=INK2, va="bottom")

    def box(self, x, y, text, w=None, h=0.8, kind="neutral", fontsize=10, mono=False, bold=False):
        """Boîte arrondie centrée en (x, y) ; largeur déduite du texte si absente."""
        lines = str(text).split("\n")
        if w is None:
            w = max(1.2, 0.13 * max(len(s) for s in lines) * fontsize / 10 + 0.5)
        h = max(h, 0.38 * len(lines) + 0.2)
        face, edge, color = KINDS[kind]
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                         boxstyle="round,pad=0.02,rounding_size=0.15",
                                         fc=face, ec=edge, lw=1.3))
        self.ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=color,
                     fontfamily=MONO_FONT if mono else None,
                     fontweight="bold" if bold else "normal")
        return Box(x, y, w, h)

    def arrow(self, a, b, text=None, color=None, curve=0.0, style="-|>", lw=1.4, ls="-",
              text_offset=(0, 0.18), fontsize=8.5, src=None, dst=None):
        """Flèche de la boîte ``a`` vers ``b`` (ou entre deux points (x, y))."""
        p, q = self._anchor(a, b, src, dst)
        arr = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=lw, ls=ls,
                              color=color or NEUTRAL[500],
                              connectionstyle=f"arc3,rad={curve}", shrinkA=2, shrinkB=2)
        self.ax.add_patch(arr)
        if text:
            mx, my = (p[0] + q[0]) / 2 + text_offset[0], (p[1] + q[1]) / 2 + text_offset[1]
            self.ax.text(mx, my, text, ha="center", va="bottom", fontsize=fontsize, color=INK2,
                         fontstyle="italic")
        return arr

    def text(self, x, y, s, fontsize=9, color=INK2, **kw):
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        return self.ax.text(x, y, s, fontsize=fontsize, color=color, **kw)

    def note(self, x, y, s, fontsize=8.5):
        """Petite note ambre (pour un point d'attention)."""
        return self.ax.text(x, y, s, fontsize=fontsize, color=SECONDARY[800], ha="center",
                            va="center", bbox=dict(boxstyle="round,pad=0.3", fc=SECONDARY[50],
                                                   ec=SECONDARY[400], lw=0.8))

    @staticmethod
    def _anchor(a, b, src=None, dst=None):
        if not isinstance(a, Box) or not isinstance(b, Box):
            pa = a if not isinstance(a, Box) else (a.x, a.y)
            pb = b if not isinstance(b, Box) else (b.x, b.y)
            if isinstance(a, Box):
                pa = Diagram._side(a, pb, src)
            if isinstance(b, Box):
                pb = Diagram._side(b, pa, dst)
            return pa, pb
        return Diagram._side(a, (b.x, b.y), src), Diagram._side(b, (a.x, a.y), dst)

    @staticmethod
    def _side(box, toward, side=None):
        if side:
            return getattr(box, side)
        dx, dy = toward[0] - box.x, toward[1] - box.y
        if abs(dx) * box.h >= abs(dy) * box.w:
            return box.right if dx > 0 else box.left
        return box.top if dy > 0 else box.bottom

    def show(self):
        """Affiche le schéma (ne renvoie rien, pour éviter un double affichage dans Jupyter)."""
        self.fig.tight_layout()
        plt.show()


def draw_network(layers, labels=None, ax=None, title=None, node_colors=None, weights=None,
                 figsize=(7, 4), node_size=0.22, edge_alpha=0.35):
    """Schéma d'un perceptron multicouche : ``layers`` = nombre de neurones par couche.

    ``weights`` (optionnel) : liste de matrices (n_in, n_out) ; l'épaisseur et la couleur des
    arêtes reflètent alors le signe et l'amplitude des poids.
    """
    import numpy as np

    set_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_aspect("equal")
    n_layers = len(layers)
    xs = np.linspace(0, 2.2 * (n_layers - 1), n_layers)
    top = max(layers)
    pos = []
    for x, n in zip(xs, layers):
        ys = np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * 0.8
        pos.append([(x, y) for y in ys])
    node_colors = node_colors or ([BLUE] + [GREEN] * (n_layers - 2) + [AMBER] if n_layers > 1 else [GREEN])
    for li in range(n_layers - 1):
        W = None if weights is None else np.asarray(weights[li])
        wmax = None if W is None else np.abs(W).max() + 1e-12
        for i, p in enumerate(pos[li]):
            for j, q in enumerate(pos[li + 1]):
                if W is None:
                    ax.plot([p[0], q[0]], [p[1], q[1]], color=NEUTRAL[400], lw=0.8, alpha=edge_alpha,
                            zorder=1)
                else:
                    w = W[i, j]
                    ax.plot([p[0], q[0]], [p[1], q[1]], color=GREEN if w > 0 else AMBER,
                            lw=0.4 + 2.6 * abs(w) / wmax, alpha=0.75, zorder=1)
    for li, layer in enumerate(pos):
        for (x, y) in layer:
            ax.add_patch(plt.Circle((x, y), node_size, fc=node_colors[li], ec=BG, lw=1.5, zorder=3))
        if labels:
            ax.text(xs[li], -(top - 1) / 2 * 0.8 - 0.7, labels[li], ha="center", va="top",
                    fontsize=9, color=INK2)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_ylim(-(top - 1) / 2 * 0.8 - 1.1, (top - 1) / 2 * 0.8 + 0.5)
    if title:
        ax.set_title(title, fontfamily=_pl.TITLE_FONT, fontweight=800, color=INK, loc="left")
    return ax
