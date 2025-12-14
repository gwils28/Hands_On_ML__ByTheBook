"""Outils du chapitre 15 : les transformers pour le traitement du langage et les chatbots.

Ce module regroupe les implémentations « à la main » utilisées dans les notebooks :

- attention par produit scalaire mis à l'échelle (avec masques), masques causal et de
  remplissage (*padding*), attention multi-tête écrite comme dans le livre ;
- encodages positionnels : appris (``PositionalEmbedding``) et sinusoïdaux ;
- blocs encodeur et décodeur (post-LN ou pré-LN), piles de blocs, petit transformer
  encodeur-décodeur complet (``Seq2SeqTransformer``) et petit modèle décodeur seul (``MiniGPT``) ;
- une tâche jouet (inverser une séquence de chiffres) et un décodage glouton ;
- stratégies de décodage : température, top-k, top-p (noyau), échantillonnage, recherche en
  faisceau générique ;
- masquage BERT (MLM 80 / 10 / 10), distillation avec température, regroupement moyen
  (*mean pooling*) et similarité cosinus ;
- log-probabilités de séquences et perte DPO ; une couche LoRA écrite à la main ;
- un helper de tracé pour les cartes d'attention.

Toutes les fonctions sont documentées en français et testées dans ``tests/test_ch15.py``.
"""

import copy
import math

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = nn = F = None


# ----------------------------------------------------------------------------------------
# Attention
# ----------------------------------------------------------------------------------------

def scaled_dot_product_attention(Q, K, V, mask=None, scale=True, dropout=None):
    """Attention par produit scalaire : ``softmax(Q K^T / sqrt(d_k)) V``.

    ``Q`` : [..., Lq, d_k], ``K`` : [..., Lk, d_k], ``V`` : [..., Lk, d_v].
    ``mask`` (booléen, diffusable vers [..., Lq, Lk]) vaut ``True`` pour les paires à ignorer.
    Renvoie ``(sorties [..., Lq, d_v], poids [..., Lq, Lk])``.
    """
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1)
    if scale:
        scores = scores / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    w = dropout(weights) if dropout is not None else weights
    return w @ V, weights


def causal_mask(length, device=None):
    """Masque causal [L, L] : ``True`` au-dessus de la diagonale (le futur est interdit)."""
    full = torch.ones(length, length, dtype=torch.bool, device=device)
    return torch.triu(full, diagonal=1)


def padding_mask(token_ids, pad_id=0):
    """Masque de remplissage [B, L] : ``True`` là où se trouve un jeton de remplissage."""
    return token_ids == pad_id


class MultiheadAttention(nn.Module):
    """Attention multi-tête écrite à la main (même interface que dans le livre).

    ``forward(query, key, value, attn_mask=None, key_padding_mask=None)`` renvoie
    ``(sorties [B, Lq, embed_dim], poids [B, h, Lq, Lk])``. Les masques sont booléens,
    ``True`` signifiant « ignorer » (comme ``nn.MultiheadAttention``).
    """

    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim doit être divisible par num_heads"
        self.h = num_heads
        self.d = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, X):
        """[B, L, h*d] -> [B, h, L, d]."""
        return X.view(X.size(0), X.size(1), self.h, self.d).transpose(1, 2)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        q = self.split_heads(self.q_proj(query))
        k = self.split_heads(self.k_proj(key))
        v = self.split_heads(self.v_proj(value))
        scores = q @ k.transpose(2, 3) / self.d ** 0.5            # [B, h, Lq, Lk]
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, float("-inf"))
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        weights = scores.softmax(dim=-1)
        Z = self.dropout(weights) @ v                               # [B, h, Lq, d]
        Z = Z.transpose(1, 2).reshape(Z.size(0), Z.size(2), self.h * self.d)
        return self.out_proj(Z), weights

    @torch.no_grad()
    def load_from_torch(self, mha):
        """Copie les poids d'un ``nn.MultiheadAttention`` (projections fusionnées)."""
        E = self.q_proj.in_features
        W, b = mha.in_proj_weight, mha.in_proj_bias
        for i, lin in enumerate([self.q_proj, self.k_proj, self.v_proj]):
            lin.weight.copy_(W[i * E:(i + 1) * E])
            lin.bias.copy_(b[i * E:(i + 1) * E])
        self.out_proj.weight.copy_(mha.out_proj.weight)
        self.out_proj.bias.copy_(mha.out_proj.bias)
        return self


# ----------------------------------------------------------------------------------------
# Encodages positionnels
# ----------------------------------------------------------------------------------------

def sinusoidal_encoding(max_length, embed_dim, base=10_000):
    """Encodages positionnels sinusoïdaux du papier original, tableau NumPy [L, d].

    ``PE[p, 2i] = sin(p / base^(2i/d))`` et ``PE[p, 2i+1] = cos(p / base^(2i/d))``.
    """
    p = np.arange(max_length)[:, None]
    i = np.arange(embed_dim // 2)[None, :]
    angles = p / base ** (2 * i / embed_dim)
    pe = np.zeros((max_length, embed_dim))
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe


class PositionalEmbedding(nn.Module):
    """Plongements de position appris (comme dans le livre), ajoutés aux entrées [B, L, d]."""

    def __init__(self, max_length, embed_dim, dropout=0.1):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(max_length, embed_dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X):
        return self.dropout(X + self.pos_embed[:X.size(1)])


class SinusoidalPositionalEncoding(nn.Module):
    """Encodage positionnel fixe (sinusoïdal), non entraînable."""

    def __init__(self, max_length, embed_dim, dropout=0.1):
        super().__init__()
        pe = torch.tensor(sinusoidal_encoding(max_length, embed_dim), dtype=torch.float32)
        self.register_buffer("pe", pe)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X):
        return self.dropout(X + self.pe[:X.size(1)])


# ----------------------------------------------------------------------------------------
# Blocs et piles
# ----------------------------------------------------------------------------------------

class TransformerEncoderLayer(nn.Module):
    """Bloc encodeur : auto-attention puis réseau à propagation avant, chacun avec un
    raccourci et une normalisation de couche (post-LN par défaut, pré-LN si ``norm_first``)."""

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, norm_first=False):
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm_first = norm_first
        self.last_attn = None

    def _ff(self, Z):
        return self.dropout(self.linear2(self.dropout(self.linear1(Z).relu())))

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        if self.norm_first:
            Zn = self.norm1(src)
            attn, self.last_attn = self.self_attn(Zn, Zn, Zn, attn_mask=src_mask,
                                                  key_padding_mask=src_key_padding_mask)
            Z = src + self.dropout(attn)
            return Z + self._ff(self.norm2(Z))
        attn, self.last_attn = self.self_attn(src, src, src, attn_mask=src_mask,
                                              key_padding_mask=src_key_padding_mask)
        Z = self.norm1(src + self.dropout(attn))
        return self.norm2(Z + self._ff(Z))

    @torch.no_grad()
    def load_from_torch(self, layer):
        """Copie les poids d'un ``nn.TransformerEncoderLayer`` équivalent."""
        self.self_attn.load_from_torch(layer.self_attn)
        for name in ["linear1", "linear2", "norm1", "norm2"]:
            getattr(self, name).load_state_dict(getattr(layer, name).state_dict())
        return self


class TransformerDecoderLayer(nn.Module):
    """Bloc décodeur : auto-attention masquée, attention croisée vers la mémoire (sortie de
    l'encodeur), puis réseau à propagation avant ; post-LN."""

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.last_self_attn = self.last_cross_attn = None

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        attn1, self.last_self_attn = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask,
                                                    key_padding_mask=tgt_key_padding_mask)
        Z = self.norm1(tgt + self.dropout(attn1))
        attn2, self.last_cross_attn = self.multihead_attn(
            Z, memory, memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask)
        Z = self.norm2(Z + self.dropout(attn2))
        ff = self.dropout(self.linear2(self.dropout(self.linear1(Z).relu())))
        return self.norm3(Z + ff)

    @torch.no_grad()
    def load_from_torch(self, layer):
        """Copie les poids d'un ``nn.TransformerDecoderLayer`` équivalent."""
        self.self_attn.load_from_torch(layer.self_attn)
        self.multihead_attn.load_from_torch(layer.multihead_attn)
        for name in ["linear1", "linear2", "norm1", "norm2", "norm3"]:
            getattr(self, name).load_state_dict(getattr(layer, name).state_dict())
        return self


class TransformerEncoder(nn.Module):
    """Pile de ``num_layers`` copies d'un bloc encodeur (+ normalisation finale optionnelle)."""

    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.norm = norm

    def forward(self, src, mask=None, src_key_padding_mask=None):
        Z = src
        for layer in self.layers:
            Z = layer(Z, mask, src_key_padding_mask)
        return self.norm(Z) if self.norm is not None else Z


class TransformerDecoder(nn.Module):
    """Pile de ``num_layers`` copies d'un bloc décodeur (+ normalisation finale optionnelle)."""

    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.norm = norm

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        Z = tgt
        for layer in self.layers:
            Z = layer(Z, memory, tgt_mask, memory_mask, tgt_key_padding_mask,
                      memory_key_padding_mask)
        return self.norm(Z) if self.norm is not None else Z


class Seq2SeqTransformer(nn.Module):
    """Petit transformer encodeur-décodeur complet (plongements partagés, positions apprises).

    ``forward(src_ids, tgt_ids)`` renvoie les logits [B, Lt, vocab]. Les jetons d'identifiant
    ``pad_id`` sont masqués. ``use_torch=True`` utilise ``nn.Transformer`` (plus rapide),
    sinon les blocs écrits à la main de ce module (qui mémorisent leurs poids d'attention).
    """

    def __init__(self, vocab_size, max_length, d_model=128, nhead=4, num_layers=2,
                 dim_feedforward=512, dropout=0.1, pad_id=0, use_torch=False):
        super().__init__()
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_embed = PositionalEmbedding(max_length, d_model, dropout)
        self.use_torch = use_torch
        if use_torch:
            self.transformer = nn.Transformer(d_model, nhead, num_layers, num_layers,
                                              dim_feedforward, dropout, batch_first=True)
        else:
            self.encoder = TransformerEncoder(
                TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout), num_layers)
            self.decoder = TransformerDecoder(
                TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout), num_layers)
        self.output = nn.Linear(d_model, vocab_size)

    def encode(self, src_ids):
        src_pad = padding_mask(src_ids, self.pad_id)
        src = self.pos_embed(self.embed(src_ids))
        if self.use_torch:
            return self.transformer.encoder(src, src_key_padding_mask=src_pad), src_pad
        return self.encoder(src, src_key_padding_mask=src_pad), src_pad

    def decode(self, tgt_ids, memory, src_pad):
        tgt_pad = padding_mask(tgt_ids, self.pad_id)
        tgt = self.pos_embed(self.embed(tgt_ids))
        mask = causal_mask(tgt_ids.size(1), tgt_ids.device)
        if self.use_torch:
            out = self.transformer.decoder(tgt, memory, tgt_mask=mask, tgt_is_causal=True,
                                           tgt_key_padding_mask=tgt_pad,
                                           memory_key_padding_mask=src_pad)
        else:
            out = self.decoder(tgt, memory, tgt_mask=mask, tgt_key_padding_mask=tgt_pad,
                               memory_key_padding_mask=src_pad)
        return self.output(out)

    def forward(self, src_ids, tgt_ids):
        memory, src_pad = self.encode(src_ids)
        return self.decode(tgt_ids, memory, src_pad)


class MiniGPT(nn.Module):
    """Petit modèle de langue décodeur seul : un encodeur pré-LN appelé avec un masque causal
    (c'est l'astuce du livre : ``nn.TransformerDecoder`` contient une attention croisée)."""

    def __init__(self, vocab_size, max_length, d_model=128, nhead=4, num_layers=2,
                 dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = PositionalEmbedding(max_length, d_model, dropout)
        self.blocks = TransformerEncoder(
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, norm_first=True),
            num_layers, norm=nn.LayerNorm(d_model))
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, ids):
        Z = self.pos_embed(self.embed(ids))
        Z = self.blocks(Z, mask=causal_mask(ids.size(1), ids.device))
        return self.output(Z)


# ----------------------------------------------------------------------------------------
# Tâche jouet : inverser une suite de chiffres
# ----------------------------------------------------------------------------------------

PAD, SOS, EOS = 0, 1, 2
TOY_OFFSET = 3  # les chiffres 0..9 sont codés 3..12


def make_reverse_batch(batch_size, min_len=3, max_len=10, n_symbols=10, generator=None,
                       device=None):
    """Lot pour la tâche jouet « inverser la séquence ».

    Renvoie ``(src, tgt_in, tgt_out)`` : ``src`` = chiffres + EOS (remplis de PAD),
    ``tgt_in`` = SOS + chiffres inversés, ``tgt_out`` = chiffres inversés + EOS.
    """
    lengths = torch.randint(min_len, max_len + 1, (batch_size,), generator=generator)
    L = max_len + 1
    src = torch.full((batch_size, L), PAD, dtype=torch.long)
    tgt_in = torch.full((batch_size, L), PAD, dtype=torch.long)
    tgt_out = torch.full((batch_size, L), PAD, dtype=torch.long)
    for b, n in enumerate(lengths.tolist()):
        seq = torch.randint(0, n_symbols, (n,), generator=generator) + TOY_OFFSET
        rev = seq.flip(0)
        src[b, :n] = seq
        src[b, n] = EOS
        tgt_in[b, 0] = SOS
        tgt_in[b, 1:n + 1] = rev
        tgt_out[b, :n] = rev
        tgt_out[b, n] = EOS
    if device is not None:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
    return src, tgt_in, tgt_out


@torch.no_grad()
def greedy_decode(model, src_ids, sos_id=SOS, eos_id=EOS, max_new_tokens=20):
    """Décodage glouton pour un ``Seq2SeqTransformer`` : l'encodeur tourne une seule fois,
    le décodeur est rappelé à chaque nouveau jeton. Renvoie [B, <= max_new_tokens + 1]."""
    model.eval()
    memory, src_pad = model.encode(src_ids)
    out = torch.full((src_ids.size(0), 1), sos_id, dtype=torch.long, device=src_ids.device)
    done = torch.zeros(src_ids.size(0), dtype=torch.bool, device=src_ids.device)
    for _ in range(max_new_tokens):
        logits = model.decode(out, memory, src_pad)[:, -1]
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, model.pad_id), nxt)
        out = torch.cat([out, nxt[:, None]], dim=1)
        done |= nxt == eos_id
        if done.all():
            break
    return out


# ----------------------------------------------------------------------------------------
# Stratégies de décodage
# ----------------------------------------------------------------------------------------

def apply_temperature(logits, temperature=1.0):
    """Divise les logits par la température (``> 0``) : < 1 accentue, > 1 aplatit."""
    return logits / temperature


def top_k_filter(logits, k):
    """Garde les ``k`` logits les plus grands (dernier axe), met les autres à ``-inf``."""
    if k is None or k <= 0 or k >= logits.size(-1):
        return logits
    idx = torch.topk(logits, k, dim=-1).indices          # exactement k jetons, même en cas d'égalité
    out = torch.full_like(logits, float("-inf"))
    return out.scatter(-1, idx, logits.gather(-1, idx))


def top_p_filter(logits, p):
    """Échantillonnage du noyau : garde le plus petit ensemble de jetons les plus probables dont
    la probabilité cumulée atteint ``p`` (le jeton le plus probable est toujours gardé)."""
    if p is None or p >= 1.0:
        return logits
    sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
    probs = sorted_logits.softmax(dim=-1)
    cum = probs.cumsum(dim=-1)
    remove = (cum - probs) >= p  # la masse déjà accumulée AVANT ce jeton suffit déjà
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)


def filtered_probas(logits, temperature=1.0, top_k=None, top_p=None):
    """Distribution de probabilités après température, top-k puis top-p."""
    logits = apply_temperature(logits, temperature)
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)
    return logits.softmax(dim=-1)


def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None, generator=None,
                      greedy=False):
    """Choisit le jeton suivant (dernier axe = vocabulaire) : glouton ou échantillonné."""
    if greedy:
        return logits.argmax(dim=-1)
    probs = filtered_probas(logits, temperature, top_k, top_p)
    flat = probs.reshape(-1, probs.size(-1))
    ids = torch.multinomial(flat, 1, generator=generator).squeeze(-1)
    return ids.reshape(probs.shape[:-1])


@torch.no_grad()
def generate_from_lm(next_logits_fn, prompt_ids, max_new_tokens=20, eos_id=None, **sampling):
    """Boucle de génération autorégressive générique.

    ``next_logits_fn(ids [1, L]) -> logits [V]`` du prochain jeton ; ``sampling`` est passé à
    :func:`sample_next_token`. Renvoie la liste des identifiants (prompt compris).
    """
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        logits = next_logits_fn(torch.tensor([ids]))
        nxt = int(sample_next_token(logits, **sampling))
        ids.append(nxt)
        if eos_id is not None and nxt == eos_id:
            break
    return ids


@torch.no_grad()
def beam_search(next_log_probs_fn, prompt_ids, beam_width=3, max_new_tokens=10, eos_id=None,
                length_penalty=0.0):
    """Recherche en faisceau générique.

    ``next_log_probs_fn(list_of_ids) -> log-probas [V]`` du jeton suivant. On garde à chaque
    pas les ``beam_width`` séquences de plus forte log-probabilité cumulée. Renvoie la liste des
    faisceaux finaux ``(ids, score)`` triés (score divisé par ``longueur ** length_penalty``).
    """
    beams = [(list(prompt_ids), 0.0, False)]
    n0 = len(prompt_ids)
    for _ in range(max_new_tokens):
        candidates = []
        for ids, score, done in beams:
            if done:
                candidates.append((ids, score, True))
                continue
            lp = next_log_probs_fn(ids)
            top = torch.topk(lp, beam_width)
            for v, i in zip(top.values.tolist(), top.indices.tolist()):
                candidates.append((ids + [i], score + v, eos_id is not None and i == eos_id))
        candidates.sort(key=lambda c: c[1], reverse=True)
        beams = candidates[:beam_width]
        if all(d for _, _, d in beams):
            break
    norm = lambda ids: max(1, len(ids) - n0) ** length_penalty
    return sorted([(ids, s / norm(ids)) for ids, s, _ in beams], key=lambda c: -c[1])


# ----------------------------------------------------------------------------------------
# BERT : masquage, distillation, plongements de phrases
# ----------------------------------------------------------------------------------------

def mlm_mask(input_ids, mask_token_id, vocab_size, mlm_probability=0.15, special_mask=None,
             generator=None):
    """Masquage façon BERT. Chaque jeton (non spécial) est sélectionné avec la probabilité
    ``mlm_probability`` ; parmi les sélectionnés, 80 % deviennent ``[MASK]``, 10 % un jeton
    aléatoire, 10 % restent intacts. Renvoie ``(entrées, étiquettes)`` où les étiquettes valent
    -100 (ignorées par la perte) hors des jetons sélectionnés."""
    inputs = input_ids.clone()
    labels = input_ids.clone()
    prob = torch.full(inputs.shape, mlm_probability)
    if special_mask is not None:
        prob = prob.masked_fill(special_mask, 0.0)
    selected = torch.bernoulli(prob, generator=generator).bool()
    labels[~selected] = -100
    to_mask = torch.bernoulli(torch.full(inputs.shape, 0.8), generator=generator).bool()
    to_mask &= selected
    inputs[to_mask] = mask_token_id
    to_random = torch.bernoulli(torch.full(inputs.shape, 0.5), generator=generator).bool()
    to_random &= selected & ~to_mask
    inputs[to_random] = torch.randint(vocab_size, inputs.shape, generator=generator)[to_random]
    return inputs, labels


def softmax_with_temperature(logits, temperature=1.0):
    """Softmax des logits divisés par la température (NumPy ou torch)."""
    if isinstance(logits, np.ndarray) or not hasattr(logits, "softmax"):
        z = np.asarray(logits, dtype=float) / temperature
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)
    return (logits / temperature).softmax(dim=-1)


def distillation_loss(student_logits, teacher_logits, temperature=2.0):
    """Perte de distillation de Hinton : KL(enseignant || élève) sur les distributions
    adoucies par la température, multipliée par ``T**2`` pour garder des gradients comparables."""
    log_p_s = F.log_softmax(student_logits / temperature, dim=-1)
    p_t = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * temperature ** 2


def mean_pooling(last_hidden_state, attention_mask):
    """Moyenne des plongements contextuels en ignorant le remplissage : [B, L, d] -> [B, d]."""
    m = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    return (last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)


def cosine_similarity_matrix(A, B=None):
    """Matrice des similarités cosinus entre les lignes de ``A`` et de ``B`` (torch)."""
    B = A if B is None else B
    return F.normalize(A, dim=-1) @ F.normalize(B, dim=-1).T


# ----------------------------------------------------------------------------------------
# Log-probabilités de séquences, DPO, LoRA
# ----------------------------------------------------------------------------------------

def next_token_log_probas(logits, input_ids):
    """Log-probabilité de chaque jeton réel sachant ceux qui le précèdent.

    ``logits`` : [B, L, V] (sortie d'un modèle causal), ``input_ids`` : [B, L].
    Renvoie [B, L-1] : l'élément ``t`` est ``log p(x_{t+1} | x_{<=t})``.
    """
    log_probas = F.log_softmax(logits[:, :-1].float(), dim=-1)
    return torch.gather(log_probas, 2, input_ids[:, 1:].unsqueeze(2)).squeeze(2)


def sequence_log_probas(logits, input_ids, attention_mask=None, loss_mask=None):
    """Somme des log-probabilités des jetons d'une séquence (remplissage ignoré).

    ``loss_mask`` (optionnel, [B, L]) permet de ne compter que certains jetons (par exemple
    ceux de la réponse) ; il est aligné sur les jetons prédits (positions 1..L-1).
    """
    lp = next_token_log_probas(logits, input_ids)
    m = torch.ones_like(lp)
    if attention_mask is not None:
        m = m * attention_mask[:, 1:].to(lp.dtype)
    if loss_mask is not None:
        m = m * loss_mask[:, 1:].to(lp.dtype)
    return (lp * m).sum(dim=1)


def dpo_loss(logp_chosen, logp_rejected, ref_logp_chosen, ref_logp_rejected, beta=0.1):
    """Perte DPO moyenne : ``-log sigma(beta * [(lp_c - ref_c) - (lp_r - ref_r)])``."""
    margin = (logp_chosen - ref_logp_chosen) - (logp_rejected - ref_logp_rejected)
    return -F.logsigmoid(beta * margin).mean()


class LoRALinear(nn.Module):
    """Couche linéaire gelée + correction de rang faible entraînable (LoRA).

    ``y = W x + b + (alpha / r) * B A x`` avec ``A`` [r, in] (aléatoire) et ``B`` [out, r]
    (initialisée à zéro, donc le modèle de départ est inchangé).
    """

    def __init__(self, base: "nn.Linear", r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scaling = r, alpha / r
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.scaling * (self.dropout(x) @ self.lora_A.T @ self.lora_B.T)

    @torch.no_grad()
    def merged_weight(self):
        """Poids équivalent après fusion : ``W + (alpha / r) B A`` (aucun surcoût à l'inférence)."""
        return self.base.weight + self.scaling * self.lora_B @ self.lora_A


# ----------------------------------------------------------------------------------------
# Tracé
# ----------------------------------------------------------------------------------------

def plot_attention(ax, weights, xlabels=None, ylabels=None, cmap=None, vmax=None, fontsize=8,
                   annotate=False, xrotation=90):
    """Carte d'attention : lignes = requêtes, colonnes = clés (poids [Lq, Lk])."""
    from .plotting import SEQ, INK2
    w = weights.detach().float().cpu().numpy() if hasattr(weights, "detach") else np.asarray(weights)
    im = ax.imshow(w, cmap=cmap or SEQ, vmin=0, vmax=vmax if vmax is not None else max(w.max(), 1e-9),
                   aspect="auto")
    if xlabels is not None:
        ax.set_xticks(range(len(xlabels)))
        ax.set_xticklabels(xlabels, rotation=xrotation, fontsize=fontsize)
    if ylabels is not None:
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels(ylabels, fontsize=fontsize)
    ax.grid(False)
    if annotate:
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                ax.text(j, i, f"{w[i, j]:.2f}".replace(".", ","), ha="center", va="center",
                        fontsize=fontsize - 1,
                        color="white" if w[i, j] > 0.6 * w.max() else INK2)
    return im
