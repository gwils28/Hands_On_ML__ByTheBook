"""Style graphique commun à tous les notebooks, calé sur la charte de gwils28.github.io.

Usage typique en tête de notebook ::

    from homl.plotting import set_style, GREEN, BLUE, AMBER, COLORS
    set_style()

Palette
-------
La charte du blog définit deux teintes : le **vert mousse** (couleur principale, teinte 102°)
et l'**ambre** (couleur secondaire, réservée aux chiffres clés et aux mises en avant),
plus des **neutres teintés** tirés vers le vert. Pour les graphiques à plusieurs séries, on
complète par quatre teintes compatibles. L'ordre catégoriel a été validé (lisibilité pour
les daltonismes protan / deutan / tritan, contraste >= 3:1 sur le fond clair) : on le prend
toujours dans cet ordre, sans le faire « tourner ».
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

# --------------------------------------------------------------------------- charte
#: Échelle du vert mousse (primary-50 ... primary-900). La couleur source est le 700.
PRIMARY = {
    50: "#F3F9F0", 100: "#E4F2DE", 200: "#C9E5BD", 300: "#9FD18A", 400: "#73C251",
    500: "#54A630", 600: "#418523", 700: "#2E6218", 800: "#244E12", 900: "#1B390E",
}
#: Échelle de l'ambre (secondary-50 ... secondary-900).
SECONDARY = {
    50: "#FEF8EC", 100: "#FDF0D3", 200: "#FADE9E", 300: "#F7CE6E", 400: "#F3B73F",
    500: "#EC9C13", 600: "#C57D11", 700: "#9B5E0D", 800: "#79460C", 900: "#5C330A",
}
#: Neutres teintés vers le vert (teinte 100°) : un gris pur sale le vert.
NEUTRAL = {
    50: "#F7F8F6", 100: "#ECEFEB", 200: "#D7DDD5", 300: "#B5BEB1", 400: "#919C8B",
    500: "#687463", 600: "#3B4338", 700: "#272D25", 800: "#181D16", 900: "#0F110D",
}

# --------------------------------------------------------------------------- rôles
GREEN = PRIMARY[600]       #: série principale
BLUE = "#3A6EA5"           #: deuxième série (ardoise)
AMBER = SECONDARY[600]     #: troisième série / mise en avant
PLUM = "#8E4585"
TEAL = "#0F9A8C"
RED = "#B8413B"

#: Palette catégorielle, ordre fixe (validée : CVD dE >= 11, contraste >= 3:1).
COLORS = [GREEN, BLUE, AMBER, PLUM, TEAL, RED]

BG = NEUTRAL[50]           #: fond des figures (fond clair du blog)
INK = NEUTRAL[900]         #: texte principal
INK2 = NEUTRAL[600]        #: texte secondaire, étiquettes d'axes
GRAY = NEUTRAL[400]        #: éléments discrets (graduations, séries de contexte)
LIGHT = NEUTRAL[200]       #: grille, remplissages de fond
HIGHLIGHT = SECONDARY[500] #: chiffre clé, point remarquable (avec une étiquette)

#: Deux classes : vert / ardoise (bien séparées pour tous les types de vision).
TWO_CLASS = ListedColormap([GREEN, BLUE])
#: Trois classes : vert / ardoise / ambre.
THREE_CLASS = ListedColormap([GREEN, BLUE, AMBER])
#: Remplissages pâles pour les régions de décision (mêmes teintes, éclaircies).
REGION_LIGHT = ListedColormap([PRIMARY[100], "#DCE6F1", SECONDARY[100], "#EEDDEA", "#D5EFEC", "#F2DAD8"])

#: Carte séquentielle (une seule teinte, du clair au foncé) : le vert de la charte.
SEQ = LinearSegmentedColormap.from_list(
    "homl_seq", [NEUTRAL[50], PRIMARY[200], PRIMARY[400], PRIMARY[600], PRIMARY[900]])
#: Carte divergente : ambre <-> neutre <-> vert.
DIV = LinearSegmentedColormap.from_list(
    "homl_div", [SECONDARY[800], SECONDARY[400], NEUTRAL[100], PRIMARY[400], PRIMARY[800]])

_FONT_DIR = Path(__file__).parent / "fonts"
TITLE_FONT = "Archivo"  # remplacé par le nom réel de la famille au chargement
BODY_FONT = "IBM Plex Sans"
MONO_FONT = "IBM Plex Mono"


def _register_fonts():
    global TITLE_FONT
    for f in _FONT_DIR.glob("*.ttf"):
        try:
            font_manager.fontManager.addfont(str(f))
            if f.name.startswith("Archivo"):
                TITLE_FONT = font_manager.FontProperties(fname=str(f)).get_name()
        except Exception:  # pragma: no cover - police illisible : on garde le repli
            pass


_register_fonts()


def set_style():
    """Applique le style de la charte aux figures matplotlib."""
    _register_fonts()
    mpl.rcParams.update({
        "figure.figsize": (7.5, 4.5),
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "font.family": "sans-serif",
        "font.sans-serif": [BODY_FONT, "DejaVu Sans"],
        "font.monospace": [MONO_FONT, "DejaVu Sans Mono"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "axes.edgecolor": NEUTRAL[300],
        "axes.labelcolor": INK2,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
        "grid.color": NEUTRAL[200],
        "grid.linewidth": 0.6,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK2,
        "lines.linewidth": 2,
        "lines.markersize": 5,
        "scatter.edgecolors": BG,
        "patch.edgecolor": BG,
        "image.cmap": "homl_seq",
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
    })
    for cmap in (SEQ, DIV):
        try:
            mpl.colormaps.register(cmap)
        except ValueError:  # déjà enregistrée
            pass


def title(ax, main, sub=None):
    """Titre en Archivo (le message de la figure) + sous-titre discret (comment la lire)."""
    ax.set_title(main, fontfamily=TITLE_FONT, fontweight=800, fontsize=12.5, color=INK,
                 loc="left", pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    return ax


def suptitle(fig, main, sub=None, y=1.0):
    """Titre de figure à plusieurs panneaux, aligné à gauche."""
    fig.suptitle(main, x=0.01, y=y, ha="left", fontfamily=TITLE_FONT, fontweight=900,
                 fontsize=14, color=INK)
    if sub:
        fig.text(0.01, y - 0.06, sub, ha="left", va="top", fontsize=9.5, color=INK2)
    return fig


def finish(fig, main=None, sub=None):
    """Mise en page finale : titre éventuel puis ``tight_layout``."""
    if main:
        suptitle(fig, main, sub)
        fig.tight_layout(rect=(0, 0, 1, 0.90 if sub else 0.95))
    else:
        fig.tight_layout()
    return fig


def key_figure(ax, value, legend, x=0.98, y=0.95, ha="right"):
    """Chiffre clé façon charte : grand nombre en Archivo, légende en mono."""
    ax.text(x, y, value, transform=ax.transAxes, ha=ha, va="top", fontfamily=TITLE_FONT,
            fontweight=900, fontsize=20, color=SECONDARY[700],
            bbox=dict(fc=BG, ec="none", alpha=0.85, pad=1))
    ax.text(x, y - 0.17, legend, transform=ax.transAxes, ha=ha, va="top",
            fontfamily=MONO_FONT, fontsize=8.5, color=INK2)


def annotate_bars(ax, bars, fmt="{:.2f}", inside=False, color=None, fontsize=8.5):
    """Étiquette chaque barre par sa valeur (à n'utiliser que pour peu de barres)."""
    for b in bars:
        h = b.get_height()
        w = b.get_width()
        ax.annotate(fmt.format(h), (b.get_x() + w / 2, h), xytext=(0, -12 if inside else 3),
                    textcoords="offset points", ha="center", fontsize=fontsize,
                    color=color or INK2)
    return ax


def label_line(ax, x, y, text, color=None, dx=4, dy=0, **kw):
    """Étiquette directe en bout de courbe (évite la légende quand il y a peu de séries)."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center",
                fontsize=9, color=color or INK2, **kw)


def plot_decision_regions(ax, clf, X, y, n=300, pad=0.5, alpha_pts=0.9, proba=False,
                          contour=True, cmap_pts=None, s=18, region_alpha=1.0):
    """Régions de décision d'un classifieur 2D (régions pâles + points aux teintes pleines)."""
    import numpy as np

    x0min, x0max = X[:, 0].min() - pad, X[:, 0].max() + pad
    x1min, x1max = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x0min, x0max, n), np.linspace(x1min, x1max, n))
    grid = np.c_[xx.ravel(), yy.ravel()]
    classes = np.unique(y)
    if proba and hasattr(clf, "predict_proba") and len(classes) == 2:
        zz = clf.predict_proba(grid)[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=10, cmap=DIV, alpha=0.3)
        if contour:
            ax.contour(xx, yy, zz, levels=[0.5], colors=[INK], linewidths=1.2)
    else:
        zz = clf.predict(grid).reshape(xx.shape)
        idx = np.searchsorted(classes, zz)
        ax.contourf(xx, yy, idx, levels=np.arange(len(classes) + 1) - 0.5,
                    cmap=ListedColormap(REGION_LIGHT.colors[:len(classes)]), alpha=region_alpha)
        if contour:
            ax.contour(xx, yy, idx, levels=np.arange(len(classes)) + 0.5, colors=[NEUTRAL[500]],
                       linewidths=0.8)
    markers = ["o", "s", "^", "D", "v", "P"]
    for k, c in enumerate(classes):
        m = y == c
        ax.scatter(X[m, 0], X[m, 1], s=s, color=COLORS[k % len(COLORS)], marker=markers[k % 6],
                   alpha=alpha_pts, edgecolors=BG, linewidths=0.6, label=str(c))
    ax.set_xlim(x0min, x0max)
    ax.set_ylim(x1min, x1max)
    return ax


def show_images(images, labels=None, ncols=8, size=1.2, cmap="gray_r", fig_title=None):
    """Grille d'images (MNIST, Fashion-MNIST, CIFAR...) avec étiquettes optionnelles."""
    import numpy as np

    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * 1.15))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            img = images[i]
            ax.imshow(img, cmap=cmap if np.ndim(img) == 2 else None)
            if labels is not None:
                ax.set_title(str(labels[i]), fontsize=8, color=INK2, loc="center", pad=2,
                             fontweight="normal", fontfamily=BODY_FONT)
    if fig_title:
        finish(fig, fig_title)
    else:
        fig.tight_layout()
    return fig
