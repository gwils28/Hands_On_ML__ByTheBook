"""Outils de l'annexe B : précision réduite, précision mixte et quantification.

Ce module regroupe les implémentations « à la main » utilisées dans les notebooks :

- **formats flottants** décrits champ par champ (fp32, fp16, bf16, fp8 E4M3 et E5M2) :
  décodage bit à bit d'un motif binaire, encodage avec arrondi au plus proche (pair en cas
  d'égalité), sous-normaux, valeurs spéciales, plage, epsilon et pas entre deux nombres
  représentables (*ulp*), dessin des bits ;
- **entiers compacts** : empaquetage de deux poids 4 bits par octet et de cinq poids ternaires
  par octet (base 3) ;
- **quantification linéaire** affine (avec zéro-point) et symétrique (*absmax*, restreinte ou
  non), par tenseur, par canal ou par groupe, et mesures d'erreur (MSE, SQNR) ;
- **quantification 4 bits non linéaire** façon NF4 (code construit sur les quantiles de la loi
  normale), par blocs avec *absmax*, et coût mémoire avec ou sans double quantification ;
- **LLM.int8()** simplifié : produit matriciel int8 vecteur par vecteur et décomposition en
  précision mixte des colonnes aberrantes ;
- **fausse quantification** avec estimateur *straight-through* (STE) et couche linéaire
  consciente de la quantification ;
- **GPTQ** et **AWQ** réduits à leur cœur, pour une seule couche ;
- facteur d'échelle dynamique de la perte (comme ``torch.amp.GradScaler``) ;
- autres techniques de compression : approximation de rang faible par SVD, fusion
  linéaire/convolution + batch-norm ;
- utilitaires : taille mémoire d'un modèle, perplexité, petit entraînement de classifieur.

Toutes les fonctions sont documentées en français et testées dans ``tests/test_annexeB.py``.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================================== formats flottants
@dataclass(frozen=True)
class FloatFormat:
    """Format flottant à la IEEE 754 : 1 bit de signe, ``exp_bits`` bits d'exposant,
    ``man_bits`` bits de fraction (mantisse), biais ``bias``.

    ``fn`` (*finite, NaN*) : variante sans infini où seul le motif « exposant et fraction
    tout à 1 » code NaN (c'est le cas de fp8 E4M3, ``torch.float8_e4m3fn``) ; sinon
    l'exposant tout à 1 est réservé à ±infini (fraction nulle) et NaN (fraction non nulle).
    """

    name: str
    exp_bits: int
    man_bits: int
    bias: int
    fn: bool = False
    torch_dtype: object = None

    @property
    def n_bits(self):
        return 1 + self.exp_bits + self.man_bits

    @property
    def e_max_field(self):
        return 2 ** self.exp_bits - 1

    @property
    def max_finite(self):
        """Plus grande valeur finie représentable."""
        m = self.man_bits
        if self.fn:  # exposant tout à 1 utilisable, sauf la fraction tout à 1 (NaN)
            return 2.0 ** (self.e_max_field - self.bias) * (1 + (2 ** m - 2) / 2 ** m)
        return 2.0 ** (self.e_max_field - 1 - self.bias) * (2 - 2.0 ** -m)

    @property
    def min_normal(self):
        """Plus petite valeur normalisée strictement positive."""
        return 2.0 ** (1 - self.bias)

    @property
    def min_subnormal(self):
        """Plus petite valeur strictement positive (sous-normale)."""
        return 2.0 ** (1 - self.bias - self.man_bits)

    @property
    def eps(self):
        """Epsilon machine : écart entre 1 et le nombre représentable suivant."""
        return 2.0 ** -self.man_bits


FP32 = FloatFormat("fp32", 8, 23, 127, torch_dtype=torch.float32)
FP16 = FloatFormat("fp16", 5, 10, 15, torch_dtype=torch.float16)
BF16 = FloatFormat("bf16", 8, 7, 127, torch_dtype=torch.bfloat16)
FP8_E4M3 = FloatFormat("fp8 E4M3", 4, 3, 7, fn=True, torch_dtype=torch.float8_e4m3fn)
FP8_E5M2 = FloatFormat("fp8 E5M2", 5, 2, 15, torch_dtype=torch.float8_e5m2)
#: Les formats de l'annexe, du plus large au plus étroit.
FORMATS = {f.name: f for f in (FP32, FP16, BF16, FP8_E5M2, FP8_E4M3)}

_INT_VIEW = {32: torch.int32, 16: torch.int16, 8: torch.uint8}


def split_fields(codes, fmt):
    """Sépare des motifs binaires (entiers) en champs ``(S, E, F)`` (tableaux NumPy)."""
    c = np.asarray(codes, dtype=np.int64) & ((1 << fmt.n_bits) - 1)
    s = (c >> (fmt.exp_bits + fmt.man_bits)) & 1
    e = (c >> fmt.man_bits) & fmt.e_max_field
    f = c & ((1 << fmt.man_bits) - 1)
    return s, e, f


def decode(codes, fmt):
    """Décode « à la main » des motifs binaires en valeurs réelles (float64).

    Renvoie ``(valeurs, catégories)`` où la catégorie vaut ``"normal"``, ``"subnormal"``,
    ``"zero"``, ``"inf"`` ou ``"nan"``. Formules (``m`` = nombre de bits de fraction) :

    - normal (``1 <= E <= Emax``) : ``(-1)^S * 2^(E - biais) * (1 + F / 2^m)`` ;
    - sous-normal (``E = 0``, ``F > 0``) : ``(-1)^S * 2^(1 - biais) * (F / 2^m)``.
    """
    s, e, f = split_fields(codes, fmt)
    m = fmt.man_bits
    sign = np.where(s == 1, -1.0, 1.0)
    frac = f / 2.0 ** m
    normal = sign * np.exp2(e.astype(np.float64) - fmt.bias) * (1 + frac)
    sub = sign * 2.0 ** (1 - fmt.bias) * frac
    vals = np.where(e == 0, sub, normal)
    kind = np.where(e == 0, np.where(f == 0, "zero", "subnormal"), "normal").astype(object)
    top = e == fmt.e_max_field
    if fmt.fn:
        is_nan = top & (f == (1 << m) - 1)
        vals = np.where(is_nan, np.nan, vals)
        kind = np.where(is_nan, "nan", kind)
    else:
        vals = np.where(top & (f == 0), sign * np.inf, vals)
        vals = np.where(top & (f != 0), np.nan, vals)
        kind = np.where(top, np.where(f == 0, "inf", "nan"), kind)
    if np.ndim(codes) == 0:
        return float(vals), str(kind)
    return vals, kind


def round_to_format(x, fmt):
    """Arrondit des réels (float64) à la valeur représentable la plus proche dans ``fmt``.

    Arrondi au plus proche, à égalité vers la fraction paire (règle IEEE 754), avec
    sous-normaux. Au-delà de la plus grande valeur finie (plus un demi-pas), on obtient
    ±infini (formats IEEE) ou NaN (formats ``fn`` comme fp8 E4M3).
    """
    x = np.asarray(x, dtype=np.float64)
    ax_ = np.abs(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        _, ex = np.frexp(ax_)  # ax_ = mant * 2**ex avec mant dans [0,5 ; 1[
        e = np.maximum(ex - 1, 1 - fmt.bias)  # exposant réel, borné pour les sous-normaux
        q = np.exp2(e - fmt.man_bits)  # pas (ulp) dans cette tranche
        r = np.round(ax_ / q) * q  # np.round arrondit à égalité vers le pair
        over = r > fmt.max_finite
        r = np.where(over, np.nan if fmt.fn else np.inf, r)
        r = np.where(np.isnan(x), np.nan, r)
        r = np.where(np.isinf(x), np.nan if fmt.fn else np.inf, r)
    out = np.copysign(r, x)
    return float(out) if out.ndim == 0 else out


def encode(x, fmt):
    """Encode « à la main » des réels en motifs binaires (entiers) du format ``fmt``.

    On arrondit d'abord (``round_to_format``) puis on extrait signe, exposant et fraction.
    NaN est codé par le motif canonique (exposant et fraction tout à 1).
    """
    v = np.atleast_1d(round_to_format(x, fmt))
    m, bias = fmt.man_bits, fmt.bias
    s = np.signbit(v).astype(np.int64)
    a = np.abs(v)
    codes = np.zeros(v.shape, dtype=np.int64)
    for i, (si, ai) in enumerate(zip(s, a)):
        if np.isnan(ai):
            e_f, f_f = fmt.e_max_field, (1 << m) - 1
        elif np.isinf(ai):
            e_f, f_f = fmt.e_max_field, 0
        elif ai == 0:
            e_f, f_f = 0, 0
        else:
            _, ex = np.frexp(ai)
            e = int(ex) - 1
            if e < 1 - bias:  # sous-normal
                e_f, f_f = 0, int(round(ai / 2.0 ** (1 - bias) * 2 ** m))
            else:
                e_f, f_f = e + bias, int(round((ai / 2.0 ** e - 1) * 2 ** m))
        codes[i] = (int(si) << (fmt.exp_bits + m)) | (e_f << m) | f_f
    return int(codes[0]) if np.ndim(x) == 0 else codes


def torch_bits(x, fmt):
    """Motifs binaires réels utilisés par PyTorch (conversion puis ``view`` en entier)."""
    t = torch.as_tensor(np.asarray(x, dtype=np.float64)).to(fmt.torch_dtype)
    codes = t.view(_INT_VIEW[fmt.n_bits]).to(torch.int64).numpy() & ((1 << fmt.n_bits) - 1)
    return int(codes) if np.ndim(x) == 0 else codes


def bits_string(code, fmt, sep=" "):
    """Écrit un motif binaire champ par champ : ``'0 01111111 0000...'``."""
    b = format(int(code) & ((1 << fmt.n_bits) - 1), f"0{fmt.n_bits}b")
    return sep.join([b[0], b[1:1 + fmt.exp_bits], b[1 + fmt.exp_bits:]])


def all_values(fmt):
    """Toutes les valeurs d'un format d'au plus 16 bits (ordre des motifs)."""
    if fmt.n_bits > 16:
        raise ValueError("format trop grand pour une énumération exhaustive")
    return decode(np.arange(2 ** fmt.n_bits), fmt)


def ulp(x, fmt):
    """Écart entre ``|x|`` et le nombre représentable suivant (pas local du format)."""
    ax_ = np.abs(np.asarray(x, dtype=np.float64))
    _, ex = np.frexp(ax_)
    e = np.maximum(ex - 1, 1 - fmt.bias)
    return np.exp2(e - fmt.man_bits)


def format_table(formats=None):
    """Résumé des formats : bits, plage, plus petit normal/sous-normal, epsilon, chiffres."""
    rows = []
    for f in (formats or FORMATS.values()):
        rows.append({"format": f.name, "bits": f.n_bits, "exposant": f.exp_bits,
                     "fraction": f.man_bits, "max": f.max_finite, "min normal": f.min_normal,
                     "min sous-normal": f.min_subnormal, "epsilon": f.eps,
                     "chiffres décimaux": (f.man_bits + 1) * math.log10(2)})
    return rows


def draw_bits(ax, code, fmt, y=0.0, x0=0.0, cell=1.0, colors=None, fontsize=8, show_digits=True):
    """Dessine un motif binaire : une case par bit, colorée selon son champ.

    ``colors`` = (signe, exposant, fraction) ; par défaut ambre, ardoise et vert de la charte.
    Renvoie les abscisses des milieux des trois champs (utile pour les étiquettes).
    """
    from matplotlib.patches import Rectangle

    from .plotting import AMBER, BLUE, GREEN

    colors = colors or (AMBER, BLUE, GREEN)
    b = format(int(code) & ((1 << fmt.n_bits) - 1), f"0{fmt.n_bits}b")
    for i, ch in enumerate(b):
        field = 0 if i == 0 else (1 if i <= fmt.exp_bits else 2)
        c = colors[field]
        on = ch == "1"
        ax.add_patch(Rectangle((x0 + i * cell, y), cell * 0.92, cell * 0.92, fc=c if on else "white",
                               ec=c, lw=1.2))
        if show_digits:
            ax.text(x0 + i * cell + 0.46 * cell, y + 0.46 * cell, ch, ha="center", va="center",
                    fontsize=fontsize, color="white" if on else c, fontweight="bold")
    mids = (x0 + 0.46 * cell, x0 + (1 + fmt.exp_bits / 2) * cell - 0.04 * cell,
            x0 + (1 + fmt.exp_bits + fmt.man_bits / 2) * cell - 0.04 * cell)
    return mids


# =========================================================================== entiers compacts
def pack_int4(q):
    """Range des entiers 4 bits signés (-8 à 7) deux par octet (poids faible en premier)."""
    q = torch.as_tensor(q, dtype=torch.int16).flatten()
    if q.numel() % 2:
        q = torch.cat([q, q.new_zeros(1)])
    u = (q & 0xF).to(torch.uint8)
    return (u[0::2] | (u[1::2] << 4)).to(torch.uint8)


def unpack_int4(packed, n=None):
    """Opération inverse de ``pack_int4`` : renvoie des entiers signés de -8 à 7."""
    p = torch.as_tensor(packed, dtype=torch.uint8).to(torch.int16)
    lo, hi = p & 0xF, (p >> 4) & 0xF
    u = torch.stack([lo, hi], dim=1).flatten()
    q = torch.where(u >= 8, u - 16, u).to(torch.int8)
    return q[:n] if n is not None else q


def pack_ternary(t):
    """Range des poids ternaires (-1, 0, +1) cinq par octet, en base 3 (3^5 = 243 <= 256).

    Le premier poids est le chiffre de poids fort : ``[1, -1, 0, 1, 0]`` donne les chiffres
    ``2 0 1 2 1`` en base 3, soit l'octet 178.
    """
    t = torch.as_tensor(t, dtype=torch.int64).flatten() + 1
    if t.numel() % 5:
        t = torch.cat([t, t.new_ones(5 - t.numel() % 5)])  # remplissage par des zéros
    digits = t.view(-1, 5)
    powers = torch.tensor([81, 27, 9, 3, 1])
    return (digits * powers).sum(1).to(torch.uint8)


def unpack_ternary(packed, n=None):
    """Opération inverse de ``pack_ternary``."""
    v = torch.as_tensor(packed, dtype=torch.uint8).to(torch.int64)
    digits = []
    for p in (81, 27, 9, 3, 1):
        digits.append(v // p)
        v = v % p
    t = (torch.stack(digits, dim=1).flatten() - 1).to(torch.int8)
    return t[:n] if n is not None else t


# =========================================================================== quantification linéaire
def affine_qparams(a, b, n_bits=8):
    """Paramètres de la quantification affine (asymétrique) sur ``[a, b]`` (équation B-1).

    ``s = (b - a) / (2^n - 1)`` et ``z = -round(a / s)`` ; renvoie ``(s, z)``.
    """
    a, b = torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32)
    s = (b - a) / (2 ** n_bits - 1)
    s = torch.where(s > 0, s, torch.ones_like(s))  # tenseur constant : échelle arbitraire
    z = -torch.round(a / s)
    return s, z


def quantize_affine(w, s, z, n_bits=8):
    """``q = clamp(round(w / s + z), 0, 2^n - 1)`` (entiers non signés, stockés en int64)."""
    return torch.clamp(torch.round(w / s + z), 0, 2 ** n_bits - 1).to(torch.int64)


def dequantize_affine(q, s, z):
    """Déquantification affine : ``w ≈ s * (q - z)``."""
    return s * (q.to(torch.float32) - z)


def symmetric_scale(w, n_bits=8, restricted=True, dim=None):
    """Échelle *absmax* de la quantification symétrique (équation B-2).

    Restreinte : ``s = max|w| / (2^(n-1) - 1)`` (plage -127..127 pour 8 bits, comme PyTorch) ;
    non restreinte : ``s = max|w| / (2^(n-1) - 0,5)`` (plage -128..127).
    ``dim`` : dimension(s) de réduction (``None`` = tout le tenseur).
    """
    amax = w.abs().amax() if dim is None else w.abs().amax(dim=dim, keepdim=True)
    denom = 2 ** (n_bits - 1) - (1 if restricted else 0.5)
    s = amax / denom
    return torch.where(s > 0, s, torch.ones_like(s))


def quantize_symmetric(w, s, n_bits=8, restricted=True):
    """``q = clamp(round(w / s), -r, r)`` (ou ``-2^(n-1)..2^(n-1)-1`` si non restreinte)."""
    hi = 2 ** (n_bits - 1) - 1
    lo = -hi if restricted else -hi - 1
    return torch.clamp(torch.round(w / s), lo, hi).to(torch.int64)


def dequantize_symmetric(q, s):
    """Déquantification symétrique : ``w ≈ s * q``."""
    return s * q.to(torch.float32)


def _grouped(w, granularity, group_size):
    """Vue 2D ``[n_groupes, taille]`` d'un poids ``[sorties, ...]`` selon la granularité."""
    if granularity == "tensor":
        return w.reshape(1, -1)
    if granularity == "channel":
        return w.reshape(w.shape[0], -1)
    if granularity == "group":
        rows = w.reshape(w.shape[0], -1).shape[1] if w.dim() > 1 else w.numel()
        if rows % group_size:
            raise ValueError("la taille des lignes doit être un multiple de group_size")
        return w.reshape(-1, group_size)
    raise ValueError(f"granularité inconnue : {granularity}")


def quantize(w, n_bits=8, scheme="symmetric", granularity="tensor", group_size=64,
             restricted=True):
    """Quantifie un tenseur par tenseur, par canal de sortie (axe 0) ou par groupe.

    Renvoie ``(q, s, z)`` dans la disposition groupée ``[n_groupes, taille]`` (``z`` vaut
    ``None`` en symétrique). Utiliser ``fake_quantize`` pour revenir directement à des floats.
    """
    g = _grouped(w.float(), granularity, group_size)
    if scheme == "symmetric":
        s = symmetric_scale(g, n_bits, restricted, dim=1)
        return quantize_symmetric(g, s, n_bits, restricted), s, None
    if scheme == "affine":
        a = torch.clamp(g.amin(dim=1, keepdim=True), max=0)  # 0 doit rester représentable
        b = torch.clamp(g.amax(dim=1, keepdim=True), min=0)
        s, z = affine_qparams(a, b, n_bits)
        return quantize_affine(g, s, z, n_bits), s, z
    raise ValueError(f"schéma inconnu : {scheme}")


def fake_quantize(w, n_bits=8, scheme="symmetric", granularity="tensor", group_size=64,
                  restricted=True):
    """Quantifie puis déquantifie immédiatement : renvoie un tenseur float de même forme."""
    q, s, z = quantize(w, n_bits, scheme, granularity, group_size, restricted)
    deq = dequantize_symmetric(q, s) if z is None else dequantize_affine(q, s, z)
    return deq.reshape(w.shape).to(w.dtype)


def bits_per_weight(n_bits, granularity="tensor", shape=None, group_size=64, scheme="symmetric",
                    param_bits=16):
    """Bits stockés par poids, paramètres de quantification compris (échelle, zéro-point)."""
    n_params = 1 if scheme == "symmetric" else 2
    if granularity == "tensor":
        n_groups, numel = 1, int(np.prod(shape))
    elif granularity == "channel":
        n_groups, numel = shape[0], int(np.prod(shape))
    else:
        return n_bits + n_params * param_bits / group_size
    return n_bits + n_params * param_bits * n_groups / numel


def mse(w, w_hat):
    """Erreur quadratique moyenne de quantification."""
    return float(((w.float() - w_hat.float()) ** 2).mean())


def sqnr_db(w, w_hat):
    """Rapport signal sur bruit de quantification, en décibels : ``10 log10(E[w²] / E[(w-ŵ)²])``.

    Pour une quantification uniforme, chaque bit supplémentaire apporte environ 6 dB.
    """
    noise = ((w.float() - w_hat.float()) ** 2).sum()
    return float(10 * torch.log10((w.float() ** 2).sum() / noise.clamp_min(1e-30)))


# =========================================================================== NF4 et quantification par blocs
def normal_float_code(n_bits=4, offset=0.9677083):
    """Code « NormalFloat » (NF4 de QLoRA), version reconstruite à la main.

    Les ``2^n`` niveaux sont des quantiles de la loi normale centrée réduite, renormalisés dans
    ``[-1, 1]`` ; on prend ``2^(n-1)`` niveaux positifs et ``2^(n-1) - 1`` négatifs pour que
    **0 soit exactement représentable**. ``offset`` est la probabilité du quantile extrême
    (choisie par les auteurs pour que les queues ne soient pas trop étirées).
    """
    nd = NormalDist()
    n_pos, n_neg = 2 ** (n_bits - 1), 2 ** (n_bits - 1) - 1
    pos = [nd.inv_cdf(p) for p in np.linspace(offset, 0.5, n_pos + 1)[:-1]]
    neg = [-nd.inv_cdf(p) for p in np.linspace(offset, 0.5, n_neg + 1)[:-1]]
    v = np.sort(np.array(pos + [0.0] + neg))
    return torch.tensor(v / np.abs(v).max(), dtype=torch.float32)


def simple_normal_code(n_bits=4):
    """Variante naïve : quantiles régulièrement espacés de N(0, 1) ramenés dans [-1, 1].

    Plus simple, mais 0 n'y est pas représentable (nombre pair de niveaux symétriques).
    """
    nd = NormalDist()
    k = 2 ** n_bits
    p = (np.arange(k) + 0.5) / k
    v = np.array([nd.inv_cdf(pi) for pi in p])
    return torch.tensor(v / np.abs(v).max(), dtype=torch.float32)


def linear_code(n_bits=4):
    """Niveaux régulièrement espacés de la quantification symétrique (non restreinte) sur [-1, 1]."""
    hi = 2 ** (n_bits - 1)
    return torch.arange(-hi, hi, dtype=torch.float32) / (hi - 0.5)


def quantize_codebook(w, code, block_size=64):
    """Quantification par blocs avec un dictionnaire de niveaux ``code`` (dans [-1, 1]).

    Chaque bloc de ``block_size`` valeurs consécutives est divisé par son *absmax*, puis chaque
    valeur est remplacée par l'indice du niveau le plus proche. Renvoie ``(indices, absmax)``.
    """
    flat = w.float().reshape(-1, block_size)
    absmax = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    x = flat / absmax
    code = code.to(x.device)
    mids = (code[1:] + code[:-1]) / 2
    idx = torch.bucketize(x, mids)
    return idx.to(torch.uint8), absmax


def dequantize_codebook(idx, absmax, code, shape):
    """Opération inverse de ``quantize_codebook``."""
    return (code.to(absmax.device)[idx.long()] * absmax).reshape(shape)


def fake_quantize_codebook(w, code, block_size=64):
    """Quantifie puis déquantifie avec un dictionnaire de niveaux (NF4, linéaire, ...)."""
    idx, absmax = quantize_codebook(w, code, block_size)
    return dequantize_codebook(idx, absmax, code, w.shape).to(w.dtype)


def nf4_bits_per_param(block_size=64, double_quant=False, block_size2=256):
    """Bits par paramètre en NF4 : 4 bits + l'*absmax* de chaque bloc.

    Sans double quantification, l'*absmax* est un float32 (32 bits / bloc). Avec, il est
    quantifié en 8 bits et l'on ne garde qu'un float32 par groupe de ``block_size2`` blocs.
    """
    if not double_quant:
        return 4 + 32 / block_size
    return 4 + 8 / block_size + 32 / (block_size * block_size2)


# =========================================================================== LLM.int8()
def int8_matmul_vectorwise(X, W):
    """Produit ``X @ W`` en int8 « vecteur par vecteur » (``X`` : [T, d], ``W`` : [d, k]).

    Une échelle *absmax* par **ligne** de ``X`` et par **colonne** de ``W`` ; le produit des
    entiers est accumulé exactement (comme un accumulateur int32), puis remis à l'échelle.
    """
    sx = X.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    sw = W.abs().amax(dim=0, keepdim=True).clamp_min(1e-12) / 127
    Xq = torch.round(X / sx).clamp(-127, 127)
    Wq = torch.round(W / sw).clamp(-127, 127)
    acc = Xq.double() @ Wq.double()  # entiers exacts (|somme| < 2^53)
    return (acc * sx.double() * sw.double()).to(X.dtype)


def llm_int8_matmul(X, W, threshold=6.0):
    """LLM.int8() simplifié : décomposition en précision mixte.

    Les dimensions d'entrée (colonnes de ``X``) contenant au moins une valeur de module
    ``>= threshold`` sont traitées en virgule flottante ; tout le reste en int8 vecteur par
    vecteur. Renvoie ``(sortie, indices des colonnes aberrantes)``.
    """
    outl = (X.abs() >= threshold).any(dim=0)
    idx = torch.nonzero(outl).flatten()
    keep = ~outl
    out = X[:, outl] @ W[outl, :]
    if keep.any():
        out = out + int8_matmul_vectorwise(X[:, keep], W[keep, :])
    return out, idx


def outlier_dims(hidden, threshold=6.0):
    """Dimensions cachées où au moins une activation dépasse ``threshold`` en valeur absolue."""
    h = hidden.reshape(-1, hidden.shape[-1])
    return torch.nonzero((h.abs() >= threshold).any(dim=0)).flatten()


# =========================================================================== fausse quantification (QAT)
class RoundSTE(torch.autograd.Function):
    """Arrondi dont le gradient est l'identité (estimateur *straight-through*)."""

    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def fake_quant_ste(w, n_bits=8, per_channel=True):
    """Fausse quantification symétrique dérivable grâce au STE (pour l'entraînement)."""
    dim = tuple(range(1, w.dim())) if (per_channel and w.dim() > 1) else None
    s = symmetric_scale(w.detach(), n_bits, True, dim=dim)
    hi = 2 ** (n_bits - 1) - 1
    return torch.clamp(RoundSTE.apply(w / s), -hi, hi) * s


class QATLinear(nn.Linear):
    """Couche linéaire dont les poids sont faussement quantifiés à chaque passe avant.

    ``n_bits=None`` désactive la quantification (couche linéaire ordinaire). La rétropropagation
    traverse l'arrondi grâce au STE ; les poids « maîtres » restent en float32.
    """

    def __init__(self, in_features, out_features, bias=True, n_bits=4):
        super().__init__(in_features, out_features, bias)
        self.n_bits = n_bits

    def forward(self, x):
        w = self.weight if self.n_bits is None else fake_quant_ste(self.weight, self.n_bits)
        return F.linear(x, w, self.bias)


def quantize_model_weights(model, n_bits, **kw):
    """Copie d'un modèle dont toutes les couches linéaires ont des poids faussement quantifiés
    (quantification post-entraînement des poids seulement, arrondi au plus proche)."""
    import copy

    m = copy.deepcopy(model)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                kw2 = {"scheme": "symmetric", "granularity": "channel", **kw}
                mod.weight.copy_(fake_quantize(mod.weight, n_bits, **kw2))
    return m


# =========================================================================== GPTQ et AWQ
def rtn_quantize(W, n_bits=4, group_size=None):
    """Arrondi au plus proche (*round-to-nearest*), symétrique, par ligne ou par groupe."""
    if group_size is None:
        return fake_quantize(W, n_bits, "symmetric", "channel")
    return fake_quantize(W, n_bits, "symmetric", "group", group_size)


def gptq_quantize(W, X, n_bits=4, damp=0.01):
    """GPTQ réduit à l'essentiel, pour une couche ``y = x W^T`` (``W`` : [sorties, entrées]).

    On quantifie les colonnes (dimensions d'entrée) une à une ; l'erreur commise sur une
    colonne est compensée en corrigeant les colonnes restantes, grâce à l'inverse de la
    hessienne ``H = 2 X^T X`` de l'erreur quadratique de sortie. Échelle symétrique par ligne
    fixée d'après les poids d'origine. ``X`` : [N, entrées] (données de calibration).
    """
    W = W.clone().double()
    Xd = X.double()
    H = 2 * Xd.T @ Xd
    d = H.shape[0]
    H += damp * torch.diag(H).mean() * torch.eye(d, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    s = symmetric_scale(W, n_bits, True, dim=1)
    hi = 2 ** (n_bits - 1) - 1
    Q = torch.zeros_like(W)
    for i in range(d):
        w = W[:, i]
        q = torch.clamp(torch.round(w / s[:, 0]), -hi, hi) * s[:, 0]
        Q[:, i] = q
        err = (w - q) / Hinv[i, i]
        W[:, i + 1:] -= err[:, None] * Hinv[i, i + 1:][None, :]
    return Q.float()


def awq_quantize(W, X, n_bits=4, group_size=64, n_grid=21):
    """AWQ réduit à l'essentiel : mise à l'échelle des canaux d'entrée saillants.

    On multiplie chaque colonne ``j`` de ``W`` par ``s_j = mean|x_j|^alpha`` (et l'on divise
    l'entrée correspondante par ``s_j``, opération fusionnable dans la couche précédente) avant
    de quantifier par groupe ; ``alpha`` est cherché sur une grille pour minimiser l'erreur de
    sortie sur ``X``. ``alpha = 0`` redonne l'arrondi au plus proche.
    Renvoie ``(W équivalent déquantifié, meilleur alpha, alphas, erreurs)``.
    """
    x_mean = X.abs().mean(dim=0).clamp_min(1e-8)
    ref = X @ W.T
    alphas = torch.linspace(0, 1, n_grid)
    errs, best = [], None
    for a in alphas:
        s = x_mean ** a
        s = s / torch.sqrt(s.max() * s.min())
        Wq = fake_quantize(W * s, n_bits, "symmetric", "group", group_size) / s
        e = float(((X @ Wq.T - ref) ** 2).mean())
        errs.append(e)
        if best is None or e < best[0]:
            best = (e, Wq, float(a))
    return best[1], best[2], alphas.numpy(), np.array(errs)


# =========================================================================== facteur d'échelle de la perte
class DynamicLossScaler:
    """Facteur d'échelle dynamique de la perte, écrit à la main (logique de ``GradScaler``).

    - si un gradient est infini ou NaN : on saute le pas et l'on multiplie l'échelle par
      ``backoff_factor`` ;
    - sinon : on fait le pas et, après ``growth_interval`` pas réussis d'affilée, on multiplie
      l'échelle par ``growth_factor``.
    """

    def __init__(self, init_scale=2.0 ** 16, growth_factor=2.0, backoff_factor=0.5,
                 growth_interval=2000):
        self.scale = float(init_scale)
        self.growth_factor, self.backoff_factor = growth_factor, backoff_factor
        self.growth_interval = growth_interval
        self._good_steps = 0

    def scale_loss(self, loss):
        return loss * self.scale

    def unscale_(self, params):
        """Divise les gradients par l'échelle ; renvoie ``True`` si un gradient est non fini."""
        found_inf = False
        for p in params:
            if p.grad is not None:
                p.grad.div_(self.scale)
                if not torch.isfinite(p.grad).all():
                    found_inf = True
        return found_inf

    def update(self, found_inf):
        if found_inf:
            self.scale *= self.backoff_factor
            self._good_steps = 0
        else:
            self._good_steps += 1
            if self._good_steps == self.growth_interval:
                self.scale *= self.growth_factor
                self._good_steps = 0
        return self.scale


# =========================================================================== autres compressions
def low_rank_linear(linear, rank):
    """Remplace ``Linear(n, m)`` par ``Linear(n, r) -> Linear(r, m)`` via une SVD tronquée."""
    W = linear.weight.data.float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    first = nn.Linear(W.shape[1], rank, bias=False)
    second = nn.Linear(rank, W.shape[0], bias=linear.bias is not None)
    sq = S[:rank].sqrt()
    first.weight.data = (sq[:, None] * Vh[:rank]).to(linear.weight.dtype)
    second.weight.data = (U[:, :rank] * sq[None, :]).to(linear.weight.dtype)
    if linear.bias is not None:
        second.bias.data = linear.bias.data.clone()
    return nn.Sequential(first, second)


def fuse_linear_bn(linear, bn):
    """Fusionne ``Linear`` suivi de ``BatchNorm1d`` (en mode évaluation) en une seule ``Linear``."""
    fused = nn.Linear(linear.in_features, linear.out_features, bias=True)
    g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    b = linear.bias if linear.bias is not None else torch.zeros_like(bn.running_mean)
    fused.weight.data = linear.weight.data * g[:, None]
    fused.bias.data = (b - bn.running_mean) * g + bn.bias
    return fused.eval()


def fuse_conv_bn(conv, bn):
    """Fusionne ``Conv2d`` suivi de ``BatchNorm2d`` (mode évaluation) en une seule ``Conv2d``."""
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                      conv.padding, conv.dilation, conv.groups, bias=True)
    g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    fused.weight.data = conv.weight.data * g[:, None, None, None]
    fused.bias.data = (b - bn.running_mean) * g + bn.bias
    return fused.eval()


# =========================================================================== utilitaires
def model_bytes(model):
    """Octets occupés par les paramètres et tampons d'un modèle (stockage réel des tenseurs)."""
    n = 0
    for t in list(model.parameters()) + list(model.buffers()):
        n += t.numel() * t.element_size()
    return n


@torch.no_grad()
def perplexity(model, input_ids, seq_len=512, max_windows=None, device="cpu"):
    """Perplexité d'un modèle de langage causal sur une longue suite de jetons.

    Le texte est découpé en fenêtres disjointes de ``seq_len`` jetons ; la perplexité est
    l'exponentielle de l'entropie croisée moyenne de prédiction du jeton suivant.
    """
    ids = torch.as_tensor(input_ids).flatten()
    n_win = (ids.numel() - 1) // seq_len
    if max_windows is not None:
        n_win = min(n_win, max_windows)
    nll, count = 0.0, 0
    for k in range(n_win):
        x = ids[k * seq_len:(k + 1) * seq_len + 1].unsqueeze(0).to(device)
        out = model(x[:, :-1])
        logits = out.logits if hasattr(out, "logits") else out
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                               reduction="sum")
        nll += float(loss)
        count += seq_len
    return math.exp(nll / count)


def make_mlp(n_in=784, n_hidden=(256, 128), n_out=10, linear=nn.Linear, **kw):
    """Petit perceptron multicouche (``linear`` permet d'utiliser ``QATLinear``)."""
    layers, d = [], n_in
    for h in n_hidden:
        layers += [linear(d, h, **kw), nn.ReLU()]
        d = h
    layers.append(linear(d, n_out, **kw))
    return nn.Sequential(*layers)


def train_classifier(model, X, y, n_epochs=3, lr=1e-3, batch_size=128, seed=42, device="cpu"):
    """Entraîne un classifieur avec Adam et l'entropie croisée ; renvoie la perte par époque."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device).train()
    hist = []
    for _ in range(n_epochs):
        perm = torch.randperm(len(X), generator=g)
        tot = 0.0
        for i in range(0, len(X), batch_size):
            b = perm[i:i + batch_size]
            loss = F.cross_entropy(model(X[b].to(device)), y[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        hist.append(tot / len(X))
    return hist


@torch.no_grad()
def accuracy(model, X, y, batch_size=2048, device="cpu"):
    """Exactitude d'un classifieur (mode évaluation)."""
    model.eval()
    correct = 0
    for i in range(0, len(X), batch_size):
        correct += int((model(X[i:i + batch_size].to(device)).argmax(1).cpu() == y[i:i + batch_size]).sum())
    return correct / len(X)
