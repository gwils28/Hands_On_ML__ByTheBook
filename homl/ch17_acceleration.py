"""Chapitre 17 : accélérer les transformers, implémentations « à la main ».

Tout est écrit en PyTorch pur, sur de petits tenseurs, pour être lu et testé :

- **décodage** : un mini-décodeur avec cache clé/valeur (et têtes K/V partagées, GQA/MQA),
  le décodage spéculatif (glouton et par échantillonnage) et ses formules d'accélération ;
- **attention** : masques creux (fenêtre glissante, dilatée, à pas, globale + locale, BigBird,
  puits d'attention), attention linéaire (noyau ELU + 1 et caractéristiques aléatoires
  positives de Performer), attention par tuiles avec softmax en ligne (le principe de
  FlashAttention), taille du cache KV ;
- **mélange d'experts** : routeur top-k (bruité ou non), perte d'équilibrage de charge,
  perte z du routeur, couche MoE en boucle (lisible) et par tampons de capacité (rapide) ;
- **entraînement efficace** : LoRA (injection, fusion, comptage), empaquetage de séquences
  (*sequence packing*) et masque bloc-diagonal, mémoire de ZeRO/FSDP, calendrier d'un
  pipeline (bulle), mesure du temps et de la mémoire.

Conventions : les masques booléens valent ``True`` là où l'attention est **autorisée** ;
les tenseurs d'attention ont la forme ``[..., L, d]`` (lot et têtes en tête).
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------
# Mesures
# ----------------------------------------------------------------------------------------

def _sync(device):
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def benchmark(fn, repeat=5, warmup=1, device=None):
    """Temps médian (en secondes) de ``fn()`` sur ``repeat`` appels, après ``warmup`` appels.

    Sur GPU, les appels sont asynchrones : on synchronise avant et après chaque mesure.
    """
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeat):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def peak_memory(fn, device="cuda"):
    """Pic de mémoire GPU (octets) atteint **au-dessus** de la mémoire déjà occupée pendant ``fn()``."""
    if torch.device(device).type != "cuda":
        fn()
        return float("nan")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated(device) - base


# ----------------------------------------------------------------------------------------
# Attention de référence et masques creux
# ----------------------------------------------------------------------------------------

def causal_mask(L, device=None):
    """Masque causal booléen [L, L] : la position i voit les positions j <= i."""
    return torch.ones(L, L, dtype=torch.bool, device=device).tril()


def softmax_attention(Q, K, V, mask=None, causal=False):
    """Attention par produit scalaire mis à l'échelle, version de référence (matrice L x L).

    ``mask`` booléen diffusable sur [..., Lq, Lk] (``True`` = autorisé).
    """
    d = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d)
    if causal:
        Lq, Lk = scores.shape[-2:]
        cm = torch.ones(Lq, Lk, dtype=torch.bool, device=Q.device).tril(Lk - Lq)
        scores = scores.masked_fill(~cm, float("-inf"))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ V


def sliding_window_mask(L, window, causal=True, device=None):
    """Fenêtre glissante : i voit j si ``0 <= i - j < window`` (causal) ou ``|i - j| <= window // 2``."""
    i = torch.arange(L, device=device)[:, None]
    j = torch.arange(L, device=device)[None, :]
    if causal:
        return (i - j >= 0) & (i - j < window)
    return (i - j).abs() <= window // 2


def dilated_window_mask(L, window, dilation, causal=True, device=None):
    """Fenêtre dilatée : ``window`` positions espacées de ``dilation`` (champ plus large, même coût)."""
    i = torch.arange(L, device=device)[:, None]
    j = torch.arange(L, device=device)[None, :]
    delta = i - j
    if causal:
        return (delta >= 0) & (delta < window * dilation) & (delta % dilation == 0)
    return (delta.abs() <= (window // 2) * dilation) & (delta % dilation == 0)


def strided_mask(L, stride, causal=True, device=None):
    """Motif « à pas » du Sparse Transformer : fenêtre locale de largeur ``stride`` + colonnes
    « résumés » (les positions ``j`` telles que ``j % stride == stride - 1``)."""
    i = torch.arange(L, device=device)[:, None]
    j = torch.arange(L, device=device)[None, :]
    m = ((i - j).abs() < stride) | (j % stride == stride - 1)
    if causal:
        m &= j <= i
    return m


def global_local_mask(L, window, global_tokens=(0,), causal=False, device=None):
    """Motif Longformer : fenêtre locale + quelques jetons globaux qui voient et sont vus de tous."""
    m = sliding_window_mask(L, window, causal=causal, device=device)
    g = torch.zeros(L, dtype=torch.bool, device=device)
    g[list(global_tokens)] = True
    m = m | g[None, :] | g[:, None]
    if causal:
        m &= causal_mask(L, device=device)
    return m


def attention_sink_mask(L, window, n_sink=4, device=None):
    """Fenêtre glissante causale + ``n_sink`` premiers jetons toujours visibles (« puits d'attention »)."""
    m = sliding_window_mask(L, window, causal=True, device=device)
    m[:, :n_sink] = True
    return m & causal_mask(L, device=device)


def bigbird_mask(L, window, n_global=1, n_random=2, seed=0, device=None):
    """Motif BigBird (non causal) : fenêtre + ``n_global`` jetons globaux + ``n_random`` clés
    tirées au hasard pour chaque requête."""
    g = torch.Generator().manual_seed(seed)
    m = global_local_mask(L, window, range(n_global), causal=False)
    for i in range(L):
        m[i, torch.randperm(L, generator=g)[:n_random]] = True
    return m.to(device) if device is not None else m


def mask_density(mask):
    """Fraction des paires (requête, clé) autorisées."""
    return mask.float().mean().item()


def receptive_field(mask, n_layers):
    """Matrice booléenne des positions atteignables après ``n_layers`` couches de même masque.

    L'information remonte de j vers i en une couche si ``mask[i, j]`` ; en plusieurs couches,
    c'est la puissance booléenne de la matrice.
    """
    m = mask.float()
    reach = torch.eye(mask.shape[0])
    for _ in range(n_layers):
        reach = ((m @ reach) > 0).float()
    return reach.bool()


# ----------------------------------------------------------------------------------------
# Attention linéaire (noyaux)
# ----------------------------------------------------------------------------------------

def elu_feature_map(x):
    """Carte de caractéristiques positive ``phi(x) = elu(x) + 1`` (Katharopoulos et al., 2020)."""
    return F.elu(x) + 1


def make_random_features(d, m, orthogonal=True, generator=None):
    """Matrice [m, d] de directions gaussiennes pour Performer (orthogonalisées par blocs)."""
    if not orthogonal:
        return torch.randn(m, d, generator=generator)
    blocks = []
    for _ in range(math.ceil(m / d)):
        G = torch.randn(d, d, generator=generator)
        Qm, _ = torch.linalg.qr(G)
        blocks.append(Qm.T)
    W = torch.cat(blocks)[:m]
    norms = torch.randn(m, d, generator=generator).norm(dim=1, keepdim=True)
    return W * norms  # mêmes normes que des vecteurs gaussiens


def performer_feature_map(W, stabilize=True):
    """Renvoie ``phi`` telle que ``E[phi(q) . phi(k)] = exp(q . k / sqrt(d))`` (FAVOR+ positif).

    ``phi(x) = exp(W x' - |x'|^2 / 2) / sqrt(m)`` avec ``x' = x / d^(1/4)``.
    """
    m, d = W.shape

    def phi(x):
        x = x / d ** 0.25
        proj = x @ W.T - (x ** 2).sum(-1, keepdim=True) / 2
        if stabilize:  # on retire un maximum commun (il se simplifie dans le rapport)
            proj = proj - proj.amax(dim=(-2, -1), keepdim=True).detach()
        return torch.exp(proj) / math.sqrt(m)

    return phi


def linear_attention(Q, K, V, feature_map=elu_feature_map, causal=False, eps=1e-6):
    """Attention linéaire : ``phi(Q) (phi(K)^T V) / (phi(Q) phi(K)^T 1)``, coût O(L d^2).

    En mode causal, les sommes deviennent des sommes cumulées (un état récurrent de taille d x d).
    """
    phi_q, phi_k = feature_map(Q), feature_map(K)
    if not causal:
        KV = phi_k.transpose(-2, -1) @ V                      # [..., m, dv]
        z = phi_k.sum(dim=-2)                                  # [..., m]
        num = phi_q @ KV
        den = (phi_q * z.unsqueeze(-2)).sum(-1, keepdim=True)
        return num / (den + eps)
    S = torch.cumsum(phi_k.unsqueeze(-1) * V.unsqueeze(-2), dim=-3)  # [..., L, m, dv]
    z = torch.cumsum(phi_k, dim=-2)                                   # [..., L, m]
    num = (phi_q.unsqueeze(-2) @ S).squeeze(-2)
    den = (phi_q * z).sum(-1, keepdim=True)
    return num / (den + eps)


def kernel_attention_quadratic(Q, K, V, feature_map, causal=False, eps=1e-6):
    """Même attention à noyau, mais calculée dans l'ordre « quadratique » (pour vérification)."""
    A = feature_map(Q) @ feature_map(K).transpose(-2, -1)
    if causal:
        A = A * causal_mask(A.shape[-1], device=A.device)
    return (A @ V) / (A.sum(-1, keepdim=True) + eps)


# ----------------------------------------------------------------------------------------
# FlashAttention : tuiles + softmax en ligne
# ----------------------------------------------------------------------------------------

def online_softmax(x, block_size):
    """Softmax d'un vecteur calculée bloc par bloc, en une passe (maximum et somme glissants)."""
    m, s = float("-inf"), 0.0
    for b in range(0, len(x), block_size):
        blk = x[b:b + block_size]
        m_new = max(m, blk.max().item())
        s = s * math.exp(m - m_new) + torch.exp(blk - m_new).sum().item()
        m = m_new
    return torch.exp(x - m) / s


def tiled_attention(Q, K, V, block_q=32, block_k=32, causal=False, return_stats=False):
    """Attention exacte calculée par tuiles, sans jamais former la matrice L x L.

    Pour chaque bloc de requêtes, on parcourt les blocs de clés/valeurs en tenant à jour le
    maximum ``m``, la somme ``l`` des exponentielles et l'accumulateur ``O`` (softmax en
    ligne) : c'est l'algorithme de FlashAttention (sans le noyau CUDA). En mode causal, les
    tuiles entièrement au-dessus de la diagonale sont sautées.

    ``return_stats`` : renvoie aussi la liste des tuiles (i_bloc, j_bloc) calculées.
    """
    *batch, Lq, d = Q.shape
    Lk = K.shape[-2]
    scale = 1 / math.sqrt(d)
    O = torch.zeros(*batch, Lq, V.shape[-1], dtype=Q.dtype, device=Q.device)
    visited = []
    offset = Lk - Lq
    for qs in range(0, Lq, block_q):
        q = Q[..., qs:qs + block_q, :]
        nq = q.shape[-2]
        m = torch.full((*batch, nq, 1), float("-inf"), dtype=Q.dtype, device=Q.device)
        l = torch.zeros((*batch, nq, 1), dtype=Q.dtype, device=Q.device)
        acc = torch.zeros((*batch, nq, V.shape[-1]), dtype=Q.dtype, device=Q.device)
        for ks in range(0, Lk, block_k):
            if causal and ks > qs + nq - 1 + offset:
                break  # tuile entièrement masquée : on ne la calcule pas
            k = K[..., ks:ks + block_k, :]
            v = V[..., ks:ks + block_k, :]
            s = q @ k.transpose(-2, -1) * scale
            if causal:
                qi = torch.arange(qs, qs + nq, device=Q.device)[:, None] + offset
                kj = torch.arange(ks, ks + k.shape[-2], device=Q.device)[None, :]
                s = s.masked_fill(kj > qi, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            p = torch.exp(s - m_new)
            corr = torch.exp(m - m_new)
            l = l * corr + p.sum(-1, keepdim=True)
            acc = acc * corr + p @ v
            m = m_new
            visited.append((qs // block_q, ks // block_k))
        O[..., qs:qs + nq, :] = acc / l
    return (O, visited) if return_stats else O


def attention_hbm_traffic(L, d, block=64, bytes_per=2, n_heads=1, batch=1):
    """Ordre de grandeur des octets lus/écrits en mémoire HBM par une passe avant.

    - standard : on écrit puis relit la matrice des scores S et celle des poids P (L x L) ;
    - par tuiles : Q, K, V sont relus ``L / block`` fois au plus, O écrit une fois, rien en L x L.
    """
    bh = n_heads * batch
    qkv_o = 4 * L * d * bytes_per * bh
    standard = qkv_o + 4 * L * L * bytes_per * bh   # écrire S, lire S, écrire P, lire P
    n_blocks = math.ceil(L / block)
    tiled = (L * d + 2 * L * d * n_blocks + L * d) * bytes_per * bh
    return standard, tiled


# ----------------------------------------------------------------------------------------
# Attention multi-tête avec cache KV et têtes K/V partagées (MHA / GQA / MQA)
# ----------------------------------------------------------------------------------------

def kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, batch_size=1, bytes_per_value=2):
    """Taille du cache KV : 2 (K et V) x couches x têtes K/V x dim. de tête x longueur x lot."""
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size * bytes_per_value


class GroupedQueryAttention(nn.Module):
    """Auto-attention causale à ``n_heads`` têtes de requête et ``n_kv_heads`` têtes clé/valeur.

    ``n_kv_heads == n_heads`` : MHA classique ; ``n_kv_heads == 1`` : MQA ; entre les deux : GQA
    (chaque groupe de ``n_heads // n_kv_heads`` têtes de requête partage une clé et une valeur).
    ``forward(x, cache)`` renvoie la sortie et le nouveau cache ``(K, V)`` de forme
    [B, n_kv_heads, T, head_dim].
    """

    def __init__(self, d_model, n_heads, n_kv_heads=None, bias=False):
        super().__init__()
        n_kv_heads = n_kv_heads or n_heads
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.d_model, self.n_heads, self.n_kv_heads = d_model, n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=bias)

    def _split(self, x, n):
        B, T, _ = x.shape
        return x.view(B, T, n, self.head_dim).transpose(1, 2)

    def forward(self, x, cache=None, use_sdpa=False):
        q = self._split(self.q_proj(x), self.n_heads)
        k = self._split(self.k_proj(x), self.n_kv_heads)
        v = self._split(self.v_proj(x), self.n_kv_heads)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)
        group = self.n_heads // self.n_kv_heads
        T, S = q.shape[2], k.shape[2]
        if use_sdpa:  # noyau optimisé de PyTorch, qui sait partager les têtes K/V sans copie
            mask = None if T == 1 else torch.ones(T, S, dtype=torch.bool,
                                                    device=x.device).tril(S - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=group > 1)
        else:
            if group > 1:  # chaque tête K/V sert à tout son groupe de requêtes
                k = k.repeat_interleave(group, dim=1)
                v = v.repeat_interleave(group, dim=1)
            y = softmax_attention(q, k, v, causal=True)
        y = y.transpose(1, 2).reshape(x.shape[0], T, -1)
        return self.o_proj(y), new_cache


class DecoderBlock(nn.Module):
    """Bloc de décodeur pré-LN : x + attn(LN(x)), puis x + FFN(LN(x))."""

    def __init__(self, d_model, n_heads, n_kv_heads=None, ff_mult=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = GroupedQueryAttention(d_model, n_heads, n_kv_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_mult * d_model), nn.GELU(),
                                nn.Linear(ff_mult * d_model, d_model))

    def forward(self, x, cache=None):
        a, cache = self.attn(self.ln1(x), cache)
        x = x + a
        return x + self.ff(self.ln2(x)), cache


class TinyDecoder(nn.Module):
    """Mini-GPT (positions apprises) qui accepte un cache KV par couche.

    ``forward(ids, caches=None)`` : si ``caches`` est fourni, ``ids`` ne contient que les
    nouveaux jetons et les positions reprennent là où le cache s'arrête.
    """

    def __init__(self, vocab_size, d_model=64, n_heads=4, n_kv_heads=None, n_layers=2,
                 max_len=512):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_heads, n_kv_heads)
                                     for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids, caches=None):
        start = 0 if caches is None else caches[0][0].shape[2]
        pos = torch.arange(start, start + ids.shape[1], device=ids.device)
        x = self.tok(ids) + self.pos(pos)
        new = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, None if caches is None else caches[i])
            new.append(c)
        return self.head(self.ln(x)), new


@torch.no_grad()
def greedy_generate(model, ids, max_new_tokens, use_cache=True):
    """Génération gloutonne avec ``TinyDecoder``, avec ou sans cache KV."""
    caches, x = None, ids
    out = ids
    for _ in range(max_new_tokens):
        if use_cache:
            logits, caches = model(x, caches)
        else:
            logits, _ = model(out)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], dim=1)
        x = nxt
    return out


def decoding_flops(n_new, prompt_len, d_model, n_layers, use_cache=True):
    """Ordre de grandeur des FLOP (multiplications-additions x 2) des couches linéaires et de
    l'attention pour générer ``n_new`` jetons : par jeton et par couche, ~24 d^2 pour les
    projections et le FFN, plus ~4 d x (longueur vue) pour l'attention."""
    total = 0
    for t in range(n_new):
        L = prompt_len + t + 1
        if use_cache:
            total += n_layers * (24 * d_model ** 2 + 4 * d_model * L)
        else:
            total += n_layers * L * (24 * d_model ** 2 + 4 * d_model * L)
    return total


# ----------------------------------------------------------------------------------------
# Décodage spéculatif
# ----------------------------------------------------------------------------------------

def _probs(logits, temperature):
    if temperature == 0:
        p = torch.zeros_like(logits, dtype=torch.float)
        p.scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        return p
    return torch.softmax(logits.float() / temperature, dim=-1)


def residual_distribution(p, q):
    """Loi de repli après un rejet : ``max(p - q, 0)`` renormalisée."""
    r = (p - q).clamp(min=0)
    s = r.sum(-1, keepdim=True)
    return torch.where(s > 0, r / s.clamp(min=1e-12), p)


def acceptance_rate(p, q):
    """Probabilité d'accepter un jeton brouillon : ``sum_x min(p(x), q(x)) = 1 - TV(p, q)``."""
    return torch.minimum(p, q).sum(-1)


@torch.no_grad()
def speculative_generate(target_fn, draft_fn, prompt_ids, max_new_tokens=32, gamma=4,
                         temperature=0.0, eos_id=None, generator=None):
    """Décodage spéculatif (Leviathan et al., 2023 ; Chen et al., 2023), sans cache, lot de 1.

    ``target_fn`` et ``draft_fn`` : ``ids [1, L] -> logits [1, L, V]``. À chaque tour, le
    brouillon propose ``gamma`` jetons ; la cible les évalue **en une passe** ; on accepte le
    jeton i avec probabilité ``min(1, p_i(x) / q_i(x))`` (en glouton : s'il coïncide avec
    l'argmax de la cible), et au premier rejet on tire dans la loi résiduelle. Si tout est
    accepté, la cible offre un jeton bonus. Renvoie ``(ids, stats)`` avec ``stats["accepted"]``
    = nombre de jetons brouillons acceptés à chaque tour.
    """
    ids = prompt_ids
    n0 = ids.shape[1]
    stats = {"accepted": [], "target_calls": 0, "draft_calls": 0}

    def draw(p):
        return torch.multinomial(p, 1, generator=generator)

    while ids.shape[1] - n0 < max_new_tokens:
        g = min(gamma, max_new_tokens - (ids.shape[1] - n0))
        draft, qs = ids, []
        for _ in range(g):
            q = _probs(draft_fn(draft)[0, -1], temperature)
            stats["draft_calls"] += 1
            tok = q.argmax().view(1, 1) if temperature == 0 else draw(q).view(1, 1)
            qs.append(q)
            draft = torch.cat([draft, tok], dim=1)
        L = ids.shape[1]
        p_all = _probs(target_fn(draft)[0, L - 1:], temperature)  # g + 1 lois
        stats["target_calls"] += 1
        n_acc = 0
        new_tok = None
        for i in range(g):
            x = draft[0, L + i]
            p, q = p_all[i], qs[i]
            if temperature == 0:
                ok = bool(p[x] > 0)
            else:
                u = torch.rand((), generator=generator)
                ok = bool(u < torch.clamp(p[x] / q[x].clamp(min=1e-12), max=1.0))
            if ok:
                n_acc += 1
            else:
                r = residual_distribution(p, q)
                new_tok = r.argmax().view(1, 1) if temperature == 0 else draw(r).view(1, 1)
                break
        if new_tok is None:  # tout accepté : jeton bonus tiré de la cible
            p = p_all[g]
            new_tok = p.argmax().view(1, 1) if temperature == 0 else draw(p).view(1, 1)
        ids = torch.cat([draft[:, :L + n_acc], new_tok], dim=1)
        stats["accepted"].append(n_acc)
        if eos_id is not None and (ids[0, L:] == eos_id).any():
            first = (ids[0, L:] == eos_id).nonzero()[0, 0].item()
            ids = ids[:, :L + first + 1]
            break
    return ids[:, :n0 + max_new_tokens], stats


def expected_tokens_per_round(alpha, gamma):
    """Espérance du nombre de jetons produits par tour : ``(1 - alpha^(gamma+1)) / (1 - alpha)``."""
    alpha = np.asarray(alpha, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (1 - alpha ** (gamma + 1)) / (1 - alpha)
    return np.where(np.isclose(alpha, 1.0), gamma + 1, out)


def speculative_speedup(alpha, gamma, cost_ratio):
    """Accélération théorique : jetons par tour divisés par le coût d'un tour
    (``gamma`` appels au brouillon de coût relatif ``cost_ratio`` + 1 appel à la cible)."""
    return expected_tokens_per_round(alpha, gamma) / (gamma * cost_ratio + 1)


# ----------------------------------------------------------------------------------------
# Mélange d'experts
# ----------------------------------------------------------------------------------------

class Expert(nn.Module):
    """Un expert = un petit FFN ``d -> h -> d``."""

    def __init__(self, d_model, d_hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_hidden), nn.GELU(),
                                 nn.Linear(d_hidden, d_model))

    def forward(self, x):
        return self.net(x)


class TopKRouter(nn.Module):
    """Routeur top-k : un score par expert, on garde les k meilleurs et l'on renormalise.

    ``noise_std > 0`` ajoute un bruit gaussien aux scores pendant l'entraînement (*noisy top-k
    gating*, Shazeer et al., 2017) pour explorer. Renvoie ``(idx [N, k], weights [N, k],
    probs [N, E], logits [N, E])``.
    """

    def __init__(self, d_model, n_experts, k=2, noise_std=0.0):
        super().__init__()
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.n_experts, self.k, self.noise_std = n_experts, k, noise_std

    def forward(self, x):
        logits = self.gate(x)
        noisy = logits
        if self.training and self.noise_std > 0:
            noisy = logits + self.noise_std * torch.randn_like(logits)
        top_logits, idx = noisy.topk(self.k, dim=-1)
        weights = torch.softmax(top_logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        return idx, weights, probs, logits


def load_balancing_loss(probs, idx, n_experts):
    """Perte d'équilibrage (Switch Transformer) : ``E * sum_i f_i P_i``.

    ``f_i`` = fraction des affectations envoyées à l'expert i, ``P_i`` = probabilité moyenne
    que le routeur lui donne. Vaut 1 pour une répartition uniforme, jusqu'à E si tout va au
    même expert.
    """
    counts = F.one_hot(idx.reshape(-1), n_experts).sum(0).float()  # pas de synchronisation GPU
    f = counts / counts.sum()
    P = probs.mean(0)
    return n_experts * (f * P).sum()


def router_z_loss(logits):
    """Perte z du routeur (ST-MoE) : pénalise les scores trop grands, ``mean(logsumexp^2)``."""
    return torch.logsumexp(logits, dim=-1).pow(2).mean()


class MoELayer(nn.Module):
    """Couche de mélange d'experts : chaque jeton est traité par ses k experts choisis.

    ``y = sum_{e in topk(x)} w_e(x) * expert_e(x)``. ``capacity_factor`` (optionnel) limite le
    nombre de jetons par expert à ``capacity_factor * N * k / E`` ; les jetons en trop sont
    abandonnés (ils ne passent que par la connexion résiduelle). ``forward`` renvoie la sortie
    et un dictionnaire ``aux`` (pertes auxiliaires, comptages, indices de routage).
    """

    def __init__(self, d_model, d_hidden, n_experts=4, k=2, noise_std=0.0, capacity_factor=None):
        super().__init__()
        self.router = TopKRouter(d_model, n_experts, k, noise_std)
        self.experts = nn.ModuleList([Expert(d_model, d_hidden) for _ in range(n_experts)])
        self.n_experts, self.k, self.capacity_factor = n_experts, k, capacity_factor

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        N = x.shape[0]
        idx, w, probs, logits = self.router(x)
        y = torch.zeros_like(x)
        capacity = None
        if self.capacity_factor is not None:
            capacity = max(1, int(math.ceil(self.capacity_factor * N * self.k / self.n_experts)))
        dropped = 0
        for e, expert in enumerate(self.experts):
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if capacity is not None and len(tok) > capacity:
                dropped += len(tok) - capacity
                tok, slot = tok[:capacity], slot[:capacity]
            if len(tok) == 0:
                continue
            y.index_add_(0, tok, w[tok, slot, None] * expert(x[tok]))
        aux = {
            "load_loss": load_balancing_loss(probs, idx, self.n_experts),
            "z_loss": router_z_loss(logits),
            "counts": torch.bincount(idx.reshape(-1), minlength=self.n_experts),
            "idx": idx,
            "dropped": dropped,
        }
        return y.reshape(shape), aux


class BatchedMoELayer(nn.Module):
    """Couche MoE « par tampons de capacité » (style GShard / Switch Transformer), sans boucle.

    Chaque expert reçoit un tampon de ``C = ceil(capacity_factor * N * k / E)`` places ; les
    jetons sont rangés dans le tampon de leur expert (dans l'ordre d'arrivée), les jetons en
    surnombre sont abandonnés. Les poids des E experts sont empilés ([E, d, h] et [E, h, d]) et
    tous les tampons sont traités par deux produits matriciels par lots (``torch.bmm``) : le
    calcul vaut ``capacity_factor`` fois le calcul « actif », sans aucune synchronisation GPU.
    ``forward`` renvoie la sortie et le même dictionnaire ``aux`` que ``MoELayer``.
    """

    def __init__(self, d_model, d_hidden, n_experts=4, k=1, capacity_factor=1.25, noise_std=0.0):
        super().__init__()
        self.router = TopKRouter(d_model, n_experts, k, noise_std)
        self.n_experts, self.k, self.capacity_factor = n_experts, k, capacity_factor
        b1, b2 = 1 / math.sqrt(d_model), 1 / math.sqrt(d_hidden)
        self.w1 = nn.Parameter(torch.empty(n_experts, d_model, d_hidden).uniform_(-b1, b1))
        self.b1 = nn.Parameter(torch.empty(n_experts, 1, d_hidden).uniform_(-b1, b1))
        self.w2 = nn.Parameter(torch.empty(n_experts, d_hidden, d_model).uniform_(-b2, b2))
        self.b2 = nn.Parameter(torch.empty(n_experts, 1, d_model).uniform_(-b2, b2))

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        N, E, k = x.shape[0], self.n_experts, self.k
        idx, w, probs, logits = self.router(x)
        C = max(1, int(math.ceil(self.capacity_factor * N * k / E)))
        flat_e = idx.reshape(-1)                                    # [N k]
        flat_tok = torch.arange(N, device=x.device).repeat_interleave(k)
        onehot = F.one_hot(flat_e, E)                               # [N k, E]
        pos = ((onehot.cumsum(0) - 1) * onehot).sum(-1)             # rang dans son expert
        keep = pos < C
        slot = pos.clamp(max=C)                                     # place C = poubelle
        buf = x.new_zeros(E, C + 1, x.shape[-1])
        buf[flat_e, slot] = x[flat_tok]
        h = F.gelu(torch.baddbmm(self.b1, buf[:, :C], self.w1))
        out = torch.baddbmm(self.b2, h, self.w2)                    # [E, C, d]
        out = torch.cat([out, out.new_zeros(E, 1, out.shape[-1])], dim=1)
        contrib = out[flat_e, slot] * (w.reshape(-1) * keep)[:, None]
        y = torch.zeros_like(x).index_add_(0, flat_tok, contrib)
        aux = {
            "load_loss": load_balancing_loss(probs, idx, E),
            "z_loss": router_z_loss(logits),
            "counts": onehot.sum(0),
            "idx": idx,
            "dropped": (~keep).sum(),
        }
        return y.reshape(shape), aux


def moe_param_counts(d_model, d_hidden, n_experts, k, n_shared=0):
    """(paramètres totaux, paramètres actifs par jeton) d'une couche MoE (biais compris)."""
    per_expert = 2 * d_model * d_hidden + d_hidden + d_model
    router = d_model * n_experts
    total = (n_experts + n_shared) * per_expert + router
    active = (k + n_shared) * per_expert + router
    return total, active


# ----------------------------------------------------------------------------------------
# LoRA
# ----------------------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """``y = W0 x + b + (alpha / r) B A x`` : W0 gelée, A [r, in] et B [out, r] entraînables.

    B est initialisée à zéro : au départ, le modèle adapté est exactement le modèle d'origine.
    """

    def __init__(self, base, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.r, self.scaling = r, alpha / r
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dt))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + self.scaling * (self.dropout(x) @ self.lora_A.T @ self.lora_B.T)

    @torch.no_grad()
    def merge(self):
        """Renvoie un ``nn.Linear`` ordinaire de poids ``W0 + (alpha / r) B A``."""
        lin = nn.Linear(self.base.in_features, self.base.out_features,
                        bias=self.base.bias is not None, device=self.base.weight.device,
                        dtype=self.base.weight.dtype)
        lin.weight.copy_(self.base.weight + self.scaling * self.lora_B @ self.lora_A)
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias)
        return lin


def inject_lora(model, target_modules=("q_proj", "v_proj"), r=8, alpha=16, dropout=0.0):
    """Gèle tout le modèle puis remplace chaque ``nn.Linear`` dont le nom finit par l'un des
    ``target_modules`` par un ``LoRALinear``. Renvoie la liste des noms remplacés."""
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_modules:
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout))
                replaced.append(f"{name}.{child_name}" if name else child_name)
    return replaced


def merge_lora(model):
    """Remplace chaque ``LoRALinear`` par sa version fusionnée (aucun surcoût à l'inférence)."""
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge())
    return model


def lora_param_count(d_in, d_out, r):
    """Paramètres ajoutés par LoRA sur une matrice d_in x d_out : ``r (d_in + d_out)``."""
    return r * (d_in + d_out)


# ----------------------------------------------------------------------------------------
# Empaquetage de séquences
# ----------------------------------------------------------------------------------------

def pad_batch(seqs, pad_id=0):
    """Complète des listes d'identifiants à la longueur du plus long : (ids, masque d'attention)."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.as_tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def pack_sequences(seqs, block_size, pad_id=0):
    """Empaquette des séquences (chacune de longueur <= block_size) dans des blocs de taille fixe.

    Algorithme *first-fit decreasing* : on trie par longueur décroissante et l'on place chaque
    séquence dans le premier bloc où elle tient, sans la couper. Renvoie un dictionnaire avec
    ``input_ids``, ``doc_ids`` (-1 pour le remplissage), ``position_ids`` (qui repartent de 0 à
    chaque document) ; tous de forme [n_blocs, block_size].
    """
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    bins, space = [], []
    for i in order:
        n = len(seqs[i])
        if n > block_size:
            raise ValueError("séquence plus longue que block_size")
        for b, free in enumerate(space):
            if free >= n:
                bins[b].append(i)
                space[b] -= n
                break
        else:
            bins.append([i])
            space.append(block_size - n)
    n_blocks = len(bins)
    ids = torch.full((n_blocks, block_size), pad_id, dtype=torch.long)
    doc = torch.full((n_blocks, block_size), -1, dtype=torch.long)
    pos = torch.zeros((n_blocks, block_size), dtype=torch.long)
    for b, members in enumerate(bins):
        c = 0
        for i in members:
            n = len(seqs[i])
            ids[b, c:c + n] = torch.as_tensor(seqs[i])
            doc[b, c:c + n] = i
            pos[b, c:c + n] = torch.arange(n)
            c += n
    return {"input_ids": ids, "doc_ids": doc, "position_ids": pos}


def packed_causal_mask(doc_ids):
    """Masque [n, L, L] : causal **et** à l'intérieur d'un même document (bloc-diagonal).

    Les positions de remplissage ne voient qu'elles-mêmes (pour éviter des lignes vides).
    """
    L = doc_ids.shape[-1]
    same = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
    valid = (doc_ids >= 0).unsqueeze(-1) & (doc_ids >= 0).unsqueeze(-2)
    m = same & valid & causal_mask(L, device=doc_ids.device)
    eye = torch.eye(L, dtype=torch.bool, device=doc_ids.device)
    return m | (eye & (doc_ids < 0).unsqueeze(-1))


def token_efficiency(mask_or_doc_ids):
    """Fraction de vraies positions (non remplissage) dans un lot."""
    t = mask_or_doc_ids
    if t.dtype == torch.bool:
        return t.float().mean().item()
    if t.min() < 0:   # doc_ids
        return (t >= 0).float().mean().item()
    return (t > 0).float().mean().item()  # masque d'attention 0/1


# ----------------------------------------------------------------------------------------
# Parallélisme : mémoire et pipeline
# ----------------------------------------------------------------------------------------

def zero_memory_per_gpu(n_params, n_gpus, stage=0, bytes_param=2, bytes_grad=2, bytes_optim=12):
    """Octets par GPU pour les états du modèle (entraînement en précision mixte avec Adam).

    Par paramètre : poids 16 bits (2), gradient 16 bits (2), états d'Adam en 32 bits (copie
    maîtresse, m, v : 12). ``stage`` 0 = DDP (tout est répliqué), 1 = états de l'optimiseur
    répartis, 2 = + gradients, 3 = + poids (FSDP « full shard »).
    """
    p, g, o = bytes_param * n_params, bytes_grad * n_params, bytes_optim * n_params
    if stage >= 1:
        o /= n_gpus
    if stage >= 2:
        g /= n_gpus
    if stage >= 3:
        p /= n_gpus
    return p + g + o


def pipeline_schedule(n_stages, n_micro, schedule="gpipe"):
    """Calendrier d'un parallélisme de pipeline, unités de temps égales (arrière = 2 x avant).

    Renvoie une liste de ``(étage, début, durée, type, micro-lot)`` avec type "F" ou "B".
    ``gpipe`` : toutes les passes avant puis toutes les passes arrière ; ``1f1b`` : après la
    phase de remplissage, chaque étage alterne une passe avant et une passe arrière.
    """
    tf, tb = 1, 2
    events = []
    free = [0] * n_stages
    done_f = {}   # (étage, micro) -> fin de F
    done_b = {}
    if schedule == "gpipe":
        for mb in range(n_micro):
            for s in range(n_stages):
                start = max(free[s], done_f.get((s - 1, mb), 0))
                events.append((s, start, tf, "F", mb))
                free[s] = done_f[(s, mb)] = start + tf
        for mb in range(n_micro):
            for s in reversed(range(n_stages)):
                start = max(free[s], done_b.get((s + 1, mb), done_f[(n_stages - 1, mb)]))
                events.append((s, start, tb, "B", mb))
                free[s] = done_b[(s, mb)] = start + tb
        return events
    # 1F1B : ordre des opérations par étage, puis simulation des dépendances
    orders = []
    for s in range(n_stages):
        warm = min(n_stages - s, n_micro)
        ops = [("F", m) for m in range(warm)]
        f_next, b_next = warm, 0
        while b_next < n_micro:
            ops.append(("B", b_next))
            b_next += 1
            if f_next < n_micro:
                ops.append(("F", f_next))
                f_next += 1
        orders.append(ops)
    ptr = [0] * n_stages
    remaining = sum(len(o) for o in orders)
    while remaining:
        progressed = False
        for s in range(n_stages):
            if ptr[s] >= len(orders[s]):
                continue
            kind, mb = orders[s][ptr[s]]
            if kind == "F":
                dep = 0 if s == 0 else done_f.get((s - 1, mb))
            else:
                dep = done_f.get((s, mb)) if s == n_stages - 1 else done_b.get((s + 1, mb))
                if s == n_stages - 1 and dep is not None:
                    dep = max(dep, 0)
            if dep is None:
                continue
            start = max(free[s], dep)
            dur = tf if kind == "F" else tb
            events.append((s, start, dur, kind, mb))
            free[s] = start + dur
            (done_f if kind == "F" else done_b)[(s, mb)] = start + dur
            ptr[s] += 1
            remaining -= 1
            progressed = True
        if not progressed:  # pragma: no cover
            raise RuntimeError("calendrier bloqué")
    return events


def pipeline_bubble_fraction(n_stages, n_micro):
    """Fraction de temps perdue dans la bulle d'un pipeline : ``(p - 1) / (m + p - 1)``."""
    return (n_stages - 1) / (n_micro + n_stages - 1)


# ----------------------------------------------------------------------------------------
# Tracé
# ----------------------------------------------------------------------------------------

def plot_mask(ax, mask, cmap=None, title_=None, sub=None):
    """Affiche un masque booléen [L, L] (lignes = requêtes, colonnes = clés)."""
    from .plotting import SEQ, title
    m = mask.float().cpu().numpy() if hasattr(mask, "cpu") else np.asarray(mask, float)
    ax.imshow(m, cmap=cmap or SEQ, vmin=0, vmax=1.25, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if title_:
        title(ax, title_, sub)
    return ax


def plot_pipeline(ax, events, n_stages, colors=("#418523", "#C57D11")):
    """Diagramme de Gantt d'un calendrier de pipeline (vert = avant, ambre = arrière)."""
    from .plotting import INK2
    for s, start, dur, kind, mb in events:
        c = colors[0] if kind == "F" else colors[1]
        ax.barh(s, dur, left=start, color=c, edgecolor="white", height=0.8, alpha=0.9)
        ax.text(start + dur / 2, s, str(mb + 1), ha="center", va="center", fontsize=7,
                color="white")
    ax.set_yticks(range(n_stages))
    ax.set_yticklabels([f"GPU {s}" for s in range(n_stages)], color=INK2)
    ax.invert_yaxis()
    ax.set_xlabel("temps (unités d'une passe avant)")
    ax.grid(axis="y", visible=False)
    return ax
