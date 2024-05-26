"""Chapitre 14 : outils « à la main » pour le traitement du langage avec des RNN et l'attention.

Contenu
-------
- **tokenisation caractère** (``CharTokenizer``), jeux de fenêtres pour un char-RNN
  (``CharDataset`` fidèle au livre, ``WindowBatcher`` beaucoup plus rapide sur GPU) et
  découpage « stateful » (``stateful_windows``) ;
- **échantillonnage** : softmax avec température, filtres top-k et top-p (noyau), tirage du
  prochain jeton et extension d'un texte par un modèle de langage ;
- **tokenisation en sous-mots simplifiée** : BPE (et une variante à score WordPiece) apprise
  sur un petit corpus, segmentation Unigram LM (Viterbi, probabilité totale d'un mot,
  tirage de segmentations pour la *subword regularization*) ;
- **attention** : produit scalaire (Luong « dot »), Luong « general », Bahdanau (additive),
  avec masque optionnel des jetons de remplissage ;
- **décodage** : glouton et **beam search** génériques (à partir d'une fonction qui donne les
  log-probabilités du prochain jeton), arbre de recherche dessiné ;
- **évaluation** : score BLEU de corpus écrit à la main ;
- **softmax échantillonnée** (*sampled softmax*) ;
- **données des exercices** : grammaires de Reber (simple et imbriquée) et dates.
- une petite boucle d'entraînement ``fit`` (entrées quelconques munies d'une méthode
  ``.to(device)``, précision avec index ignoré, AMP et écrêtage optionnels).

Convention de forme : comme dans le livre, les modèles de séquence renvoient des logits de forme
``[lot, vocabulaire, temps]`` (dimension des classes en deuxième position), ce qu'attendent
``nn.CrossEntropyLoss`` et la précision.
"""

import datetime
import math
import re
import time
from collections import Counter, namedtuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

# =========================================================================== caractères


class CharTokenizer:
    """Tokeniseur au niveau du caractère : un identifiant par caractère distinct du corpus.

    Le vocabulaire est trié, donc reproductible ; ``lower=True`` ignore la casse (comme le
    livre), ce qui réduit le vocabulaire.
    """

    def __init__(self, text, lower=True):
        self.lower = lower
        text = text.lower() if lower else text
        self.vocab = sorted(set(text))
        self.char_to_id = {c: i for i, c in enumerate(self.vocab)}
        self.id_to_char = dict(enumerate(self.vocab))

    def __len__(self):
        return len(self.vocab)

    def encode(self, text):
        """Texte -> tenseur 1D d'identifiants (``torch.long``)."""
        text = text.lower() if self.lower else text
        return torch.tensor([self.char_to_id[c] for c in text], dtype=torch.long)

    def decode(self, ids):
        """Identifiants (tenseur ou liste) -> texte."""
        return "".join(self.id_to_char[int(i)] for i in ids)


class CharDataset(Dataset):
    """Fenêtres de ``window_length`` caractères et leurs cibles décalées d'un pas.

    ``stride`` permet de ne garder qu'une fenêtre sur ``stride`` (1 = toutes, comme le livre).
    """

    def __init__(self, encoded, window_length, stride=1):
        self.encoded = encoded
        self.window_length = window_length
        self.stride = stride

    def __len__(self):
        return (len(self.encoded) - self.window_length - 1) // self.stride + 1

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError("indice hors du jeu de données")
        start = idx * self.stride
        end = start + self.window_length
        return self.encoded[start:end], self.encoded[start + 1:end + 1]


class WindowBatcher:
    """Chargeur de fenêtres aléatoires calculées directement sur le device.

    Équivalent à ``DataLoader(CharDataset(...), shuffle=True)`` mais sans boucle Python par
    fenêtre : les indices de départ sont mélangés, puis chaque lot est extrait par indexation
    avancée ``encoded[starts[:, None] + arange(L + 1)]``. ``max_batches`` limite le nombre de
    lots par époque (pour des époques plus courtes).
    """

    def __init__(self, encoded, window_length, batch_size, shuffle=True, device="cpu",
                 max_batches=None, seed=None):
        self.encoded = encoded.to(device)
        self.window_length = window_length
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = device
        self.max_batches = max_batches
        self.n_windows = len(encoded) - window_length
        self.offsets = torch.arange(window_length + 1, device=device)
        self.gen = torch.Generator().manual_seed(seed) if seed is not None else None

    def __len__(self):
        n = math.ceil(self.n_windows / self.batch_size)
        return n if self.max_batches is None else min(n, self.max_batches)

    def __iter__(self):
        if self.shuffle:
            starts = torch.randperm(self.n_windows, generator=self.gen)
        else:
            starts = torch.arange(self.n_windows)
        for b in range(len(self)):
            st = starts[b * self.batch_size:(b + 1) * self.batch_size].to(self.device)
            win = self.encoded[st[:, None] + self.offsets]
            yield win[:, :-1], win[:, 1:]


def stateful_windows(encoded, batch_size, window_length):
    """Découpage pour un RNN *stateful* : renvoie ``(X, Y)`` de forme ``[n_lots, lot, L]``.

    Le texte est coupé en ``batch_size`` flux contigus de même longueur ; le lot ``k``
    contient la ``k``-ième fenêtre (sans chevauchement) de chaque flux. Ainsi la ligne ``i``
    du lot ``k + 1`` prolonge exactement la ligne ``i`` du lot ``k`` : on peut transmettre
    l'état caché final d'un lot comme état initial du suivant.
    """
    stream_len = (len(encoded) - 1) // batch_size
    n_batches = stream_len // window_length
    usable = n_batches * window_length
    X = encoded[:batch_size * stream_len].view(batch_size, stream_len)[:, :usable]
    Y = encoded[1:batch_size * stream_len + 1].view(batch_size, stream_len)[:, :usable]
    X = X.reshape(batch_size, n_batches, window_length).transpose(0, 1).contiguous()
    Y = Y.reshape(batch_size, n_batches, window_length).transpose(0, 1).contiguous()
    return X, Y


# =========================================================================== échantillonnage


def softmax_temperature(logits, temperature=1.0):
    """Probabilités ``softmax(logits / T)`` ; ``T = 0`` donne un vecteur one-hot sur l'argmax."""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    if temperature == 0:
        return F.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return torch.softmax(logits / temperature, dim=-1)


def top_k_filter(logits, k):
    """Met à ``-inf`` tous les logits sauf les ``k`` plus grands (dernière dimension)."""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    k = min(k, logits.shape[-1])
    kth = logits.topk(k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits, p):
    """Échantillonnage par noyau : garde le plus petit ensemble de jetons de probabilité
    cumulée >= ``p`` (le jeton le plus probable est toujours gardé)."""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    sorted_logits, order = logits.sort(dim=-1, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = probs.cumsum(dim=-1)
    remove = (cum - probs) >= p          # la masse *avant* ce jeton atteint déjà p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    return out.scatter(-1, order, sorted_logits)


def sample_next(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    """Tire l'identifiant du prochain jeton à partir de logits (1D ou 2D)."""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    if temperature == 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    squeeze = probs.dim() == 1
    ids = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator)
    return ids.squeeze() if squeeze else ids.squeeze(-1)


@torch.no_grad()
def next_token_logits(model, ids, device="cpu"):
    """Logits du prochain jeton pour une séquence ``ids`` (1D) ; modèle à sortie [B, V, L]."""
    model.eval()
    out = model(ids.unsqueeze(0).to(device))
    return out[0, :, -1].float().cpu()


def extend_text(model, tokenizer, text, n_chars=80, temperature=1.0, top_k=None, top_p=None,
                device="cpu", generator=None):
    """Prolonge ``text`` de ``n_chars`` caractères tirés un par un (cf. ``next_char`` du livre).

    À chaque pas, tout le texte courant est redonné au modèle : simple et suffisant pour
    quelques centaines de caractères.
    """
    ids = tokenizer.encode(text)
    for _ in range(n_chars):
        logits = next_token_logits(model, ids, device)
        nxt = sample_next(logits, temperature, top_k, top_p, generator)
        ids = torch.cat([ids, nxt.view(1)])
    return text + tokenizer.decode(ids[len(text):])


# =========================================================================== sous-mots

_PRETOK = re.compile(r"\w+|[^\w\s]+")


def pretokenize(text, lower=True):
    """Pré-découpage façon ``Whitespace`` : groupes de lettres/chiffres et groupes de
    ponctuation, les espaces étant supprimés."""
    return _PRETOK.findall(text.lower() if lower else text)


def word_counts(texts, lower=True):
    """Compte les « mots » pré-découpés d'une liste de textes."""
    counts = Counter()
    for t in texts:
        counts.update(pretokenize(t, lower))
    return counts


def _pair_stats(splits, counts):
    pairs = Counter()
    for w, toks in splits.items():
        f = counts[w]
        for a, b in zip(toks, toks[1:]):
            pairs[a, b] += f
    return pairs


def _merge(toks, a, b):
    out, i = [], 0
    while i < len(toks):
        if i < len(toks) - 1 and toks[i] == a and toks[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out


class SimpleBPE:
    """Byte Pair Encoding simplifié (au niveau des caractères), appris à la main.

    Entraînement : chaque mot est découpé en caractères ; à chaque itération on fusionne la
    paire de jetons adjacents de meilleur score et on l'ajoute au vocabulaire, jusqu'à
    atteindre ``vocab_size`` (ou ``n_merges`` fusions).

    - ``score="freq"`` : BPE classique, la paire la plus fréquente ;
    - ``score="wordpiece"`` : score ``freq(AB) / (freq(A) freq(B))`` (équation 14-1 du livre,
      au facteur constant ``len(vocab)`` près), qui favorise les paires dont les éléments sont
      rarement vus séparément.

    Encodage : on rejoue les fusions dans l'ordre où elles ont été apprises (BPE). Les
    caractères inconnus deviennent ``<unk>``. Les ex-aequo sont départagés par ordre
    lexicographique, pour un résultat déterministe.
    """

    def __init__(self, vocab_size=None, n_merges=None, score="freq",
                 special_tokens=("<pad>", "<unk>")):
        if vocab_size is None and n_merges is None:
            raise ValueError("préciser vocab_size ou n_merges")
        self.vocab_size, self.n_merges, self.score = vocab_size, n_merges, score
        self.special_tokens = list(special_tokens)

    def fit(self, texts=None, counts=None):
        counts = Counter(counts) if counts is not None else word_counts(texts)
        alphabet = sorted({c for w in counts for c in w})
        self.vocab = self.special_tokens + alphabet
        splits = {w: list(w) for w in counts}
        self.merges, self.history = [], []
        target = (self.n_merges if self.n_merges is not None
                  else max(0, self.vocab_size - len(self.vocab)))
        while len(self.merges) < target:
            pairs = _pair_stats(splits, counts)
            if not pairs:
                break
            if self.score == "wordpiece":
                tok_freq = Counter()
                for w, toks in splits.items():
                    for t in toks:
                        tok_freq[t] += counts[w]
                scored = {p: f / (tok_freq[p[0]] * tok_freq[p[1]]) for p, f in pairs.items()}
            else:
                scored = pairs
            best = min(scored, key=lambda p: (-scored[p], p))
            a, b = best
            for w in splits:
                if len(splits[w]) > 1:
                    splits[w] = _merge(splits[w], a, b)
            self.merges.append(best)
            self.history.append((a + b, pairs[best], scored[best]))
            if a + b not in self.vocab:
                self.vocab.append(a + b)
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.unk_id = self.token_to_id.get("<unk>")
        return self

    def tokenize_word(self, word):
        """Découpe un mot en rejouant les fusions par ordre d'apprentissage."""
        toks = [c if c in self.token_to_id else "<unk>" for c in word]
        while len(toks) > 1:
            cand = [(self.ranks.get((a, b), math.inf), i)
                    for i, (a, b) in enumerate(zip(toks, toks[1:]))]
            rank, i = min(cand)
            if rank == math.inf:
                break
            toks = toks[:i] + [toks[i] + toks[i + 1]] + toks[i + 2:]
        return toks

    def tokenize(self, text):
        return [t for w in pretokenize(text) for t in self.tokenize_word(w)]

    def encode(self, text):
        return [self.token_to_id.get(t, self.unk_id) for t in self.tokenize(text)]

    def decode(self, ids):
        """Comme le pré-découpage a perdu les espaces, on les remet entre tous les jetons."""
        return " ".join(self.vocab[i] for i in ids)


def unigram_segment(word, token_probs):
    """Meilleure segmentation d'un mot sous le modèle Unigram LM (algorithme de Viterbi).

    ``token_probs`` : dictionnaire ``jeton -> probabilité``. Renvoie ``(jetons, proba)`` où
    ``proba`` est le produit des probabilités des jetons ; ``([], 0.0)`` si impossible.
    """
    n = len(word)
    best = [0.0] + [-math.inf] * n
    back = [None] * (n + 1)
    for end in range(1, n + 1):
        for start in range(end):
            tok = word[start:end]
            if tok in token_probs and best[start] > -math.inf:
                s = best[start] + math.log(token_probs[tok])
                if s > best[end]:
                    best[end], back[end] = s, start
    if best[n] == -math.inf:
        return [], 0.0
    toks, end = [], n
    while end > 0:
        start = back[end]
        toks.append(word[start:end])
        end = start
    return toks[::-1], math.exp(best[n])


def unigram_word_prob(word, token_probs):
    """Probabilité totale d'un mot sous Unigram LM : somme sur **toutes** ses segmentations
    (algorithme « forward »). Ex. : P(them) = P(them) + P(the) P(m) + ..."""
    n = len(word)
    alpha = [1.0] + [0.0] * n
    for end in range(1, n + 1):
        alpha[end] = sum(alpha[s] * token_probs[word[s:end]]
                         for s in range(end) if word[s:end] in token_probs)
    return alpha[n]


def unigram_sample_segmentation(word, token_probs, rng=None, alpha=1.0):
    """Tire une segmentation au hasard, avec probabilité proportionnelle à
    ``P(segmentation) ** alpha`` (régularisation par sous-mots de Kudo, 2018).

    ``alpha`` grand -> presque toujours la meilleure segmentation ; ``alpha`` petit -> plus de
    diversité. Méthode : passe avant puis tirage arrière (*forward filtering, backward
    sampling*).
    """
    rng = np.random.default_rng(rng)
    n = len(word)
    fwd = [1.0] + [0.0] * n
    for end in range(1, n + 1):
        fwd[end] = sum(fwd[s] * token_probs[word[s:end]] ** alpha
                       for s in range(end) if word[s:end] in token_probs)
    if fwd[n] == 0:
        return []
    toks, end = [], n
    while end > 0:
        starts = [s for s in range(end) if word[s:end] in token_probs]
        w = np.array([fwd[s] * token_probs[word[s:end]] ** alpha for s in starts])
        s = starts[rng.choice(len(starts), p=w / w.sum())]
        toks.append(word[s:end])
        end = s
    return toks[::-1]


# =========================================================================== attention


def dot_product_attention(query, key, value, mask=None):
    """Attention par produit scalaire (Luong « dot »), pour tout un lot.

    Formes : ``query`` [B, Lq, d], ``key`` [B, Lk, d], ``value`` [B, Lk, dv],
    ``mask`` [B, Lk] (booléen ou 0/1, vrai = position à garder). Renvoie
    ``(sortie [B, Lq, dv], poids [B, Lq, Lk])`` ; chaque ligne de poids somme à 1.
    """
    scores = query @ key.transpose(1, 2)
    if mask is not None:
        scores = scores.masked_fill(~mask.bool()[:, None, :], float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ value, weights


class LuongAttention(nn.Module):
    """Attention multiplicative de Luong : score ``h^T y`` (« dot ») ou ``h^T W y``
    (« general », ``W`` sans biais appliqué aux sorties de l'encodeur)."""

    def __init__(self, dim=None, score="dot"):
        super().__init__()
        self.score = score
        if score == "general":
            self.W = nn.Linear(dim, dim, bias=False)
        elif score != "dot":
            raise ValueError("score doit valoir 'dot' ou 'general'")

    def forward(self, query, key, value=None, mask=None):
        value = key if value is None else value
        k = self.W(key) if self.score == "general" else key
        return dot_product_attention(query, k, value, mask)


class BahdanauAttention(nn.Module):
    """Attention additive (concaténative) de Bahdanau : ``e = v^T tanh(W_q h + W_k y)``.

    Équivalent à ``v^T tanh(W [h ; y])`` avec ``W = [W_q, W_k]``. ``query`` [B, Lq, dq],
    ``key`` [B, Lk, dk] ; renvoie ``(sortie, poids)`` comme ``dot_product_attention``.
    """

    def __init__(self, query_dim, key_dim, attn_dim=64):
        super().__init__()
        self.W_q = nn.Linear(query_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(key_dim, attn_dim, bias=True)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, query, key, value=None, mask=None):
        value = key if value is None else value
        e = self.v(torch.tanh(self.W_q(query)[:, :, None, :] + self.W_k(key)[:, None, :, :]))
        scores = e.squeeze(-1)                                    # [B, Lq, Lk]
        if mask is not None:
            scores = scores.masked_fill(~mask.bool()[:, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return weights @ value, weights


# =========================================================================== décodage


def greedy_decode(step_fn, sos_id, eos_id, max_length=20):
    """Décodage glouton : à chaque pas, le jeton le plus probable.

    ``step_fn(prefixes)`` reçoit une liste de préfixes (listes d'identifiants commençant par
    ``sos_id``) et renvoie un tenseur ``[n, V]`` de log-probabilités du prochain jeton.
    Renvoie ``(jetons sans <s>, log-probabilité totale)``.
    """
    seq, score = [sos_id], 0.0
    for _ in range(max_length):
        logp = step_fn([seq])[0]
        nxt = int(logp.argmax())
        score += float(logp[nxt])
        seq.append(nxt)
        if nxt == eos_id:
            break
    return seq[1:], score


def beam_search(step_fn, sos_id, eos_id, beam_width=3, max_length=20, length_penalty=0.0,
                record_tree=False, n_children=None):
    """Recherche en faisceau (*beam search*) générique.

    On garde les ``beam_width`` préfixes de plus grande log-probabilité ; à chaque pas, chacun
    est prolongé par tous les jetons possibles et l'on ne garde que les ``beam_width``
    meilleurs prolongements (sur l'ensemble des faisceaux). Une hypothèse qui produit
    ``eos_id`` est mise de côté comme terminée. Le classement final divise la log-probabilité
    par ``longueur ** length_penalty`` (0 = pas de normalisation).

    Renvoie la liste des hypothèses terminées ``(jetons sans <s>, log-proba, score)`` triée par
    score décroissant ; avec ``record_tree=True``, renvoie aussi l'arbre exploré : liste
    d'étapes, chaque étape étant une liste de candidats ``dict(parent, token, logp, kept)``
    (``parent`` = indice du faisceau de l'étape précédente ; ``n_children`` meilleurs enfants
    par faisceau enregistrés, ``beam_width`` par défaut).
    """
    n_children = n_children or beam_width
    beams = [([sos_id], 0.0)]
    finished, tree = [], []
    for _ in range(max_length):
        logp = step_fn([b[0] for b in beams]).float().cpu()          # [n, V]
        total = torch.tensor([b[1] for b in beams])[:, None] + logp
        flat = total.flatten()
        k = min(beam_width, flat.numel())
        top = flat.topk(k).indices.tolist()
        V = logp.shape[1]
        top = [i for i in top if math.isfinite(float(flat[i]))]   # jetons impossibles exclus
        kept = {(i // V, i % V) for i in top}
        if record_tree:
            step = []
            for bi in range(len(beams)):
                for tok in logp[bi].topk(min(n_children, V)).indices.tolist():
                    step.append(dict(parent=bi, token=tok, logp=float(total[bi, tok]),
                                     kept=(bi, tok) in kept))
            tree.append(step)
        new_beams = []
        for i in top:
            bi, tok = i // V, i % V
            seq, s = beams[bi][0] + [tok], float(flat[i])
            if tok == eos_id:
                finished.append((seq[1:], s))
            else:
                new_beams.append((seq, s))
        if record_tree:      # numéroter les faisceaux de l'étape suivante
            order = {(bi, tok): j for j, (bi, tok) in enumerate(
                (i // V, i % V) for i in top if i % V != eos_id)}
            for c in tree[-1]:
                c["next_index"] = order.get((c["parent"], c["token"]))
        beams = new_beams
        if not beams or len(finished) >= beam_width:
            break
    if not finished:                       # longueur maximale atteinte
        finished = [(b[0][1:], b[1]) for b in beams]
    res = [(seq, lp, lp / max(1, len(seq)) ** length_penalty) for seq, lp in finished]
    res.sort(key=lambda r: -r[2])
    return (res, tree) if record_tree else res


def draw_beam_tree(ax, tree, id_to_token, max_steps=None, final=None):
    """Dessine l'arbre exploré par ``beam_search(..., record_tree=True)``.

    Chaque colonne est un pas de décodage ; chaque nœud affiche le jeton et la probabilité
    cumulée du préfixe. Nœuds verts = gardés dans le faisceau, gris = élagués. ``final`` :
    liste de jetons de la meilleure hypothèse, surlignée en ambre.
    """
    from .plotting import GREEN, GRAY, AMBER, INK, INK2, NEUTRAL, PRIMARY, SECONDARY

    steps = tree[:max_steps] if max_steps else tree
    ax.axis("off")
    pos_prev = {0: (0.0, 0.0)}
    ax.text(0, 0, "<s>", ha="center", va="center", fontsize=9, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", fc=NEUTRAL[100], ec=GRAY))
    final_path = set()
    if final is not None:
        prefix = []
        for t in final:
            prefix.append(t)
            final_path.add(tuple(prefix))
    prefixes_prev = {0: ()}
    ymax = 1
    for s, step in enumerate(steps, start=1):
        # enfants regroupés par parent, groupes rangés comme les parents (de haut en bas)
        step = sorted(step, key=lambda c: (-pos_prev.get(c["parent"], (0, 0))[1],
                                           -c["logp"]))
        n = len(step)
        ys = np.linspace((n - 1) / 2, -(n - 1) / 2, n)
        ymax = max(ymax, (n - 1) / 2)
        pos_next, prefixes_next = {}, {}
        for c, y in zip(step, ys):
            px, py = pos_prev.get(c["parent"], (s - 1, 0))
            prefix = prefixes_prev.get(c["parent"], ()) + (c["token"],)
            on_final = prefix in final_path
            col = AMBER if on_final else (GREEN if c["kept"] else GRAY)
            ax.plot([px + 0.28, s * 1.0 - 0.32], [py, y], color=col,
                    lw=2.2 if on_final else (1.3 if c["kept"] else 0.7),
                    alpha=1 if c["kept"] else 0.6, zorder=1)
            fc = SECONDARY[100] if on_final else (PRIMARY[100] if c["kept"] else NEUTRAL[50])
            ax.text(s, y, f"{id_to_token(c['token'])}\n{math.exp(c['logp']):.1%}".replace(".", ","),
                    ha="center", va="center", fontsize=7.5, color=INK if c["kept"] else INK2,
                    bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec=col, lw=0.8), zorder=2)
            if c.get("next_index") is not None:
                pos_next[c["next_index"]] = (s, y)
                prefixes_next[c["next_index"]] = prefix
        pos_prev, prefixes_prev = pos_next, prefixes_next
    ax.set_xlim(-0.5, len(steps) + 0.5)
    ax.set_ylim(-ymax - 0.7, ymax + 0.7)
    return ax


# =========================================================================== BLEU


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu(candidates, references, max_n=4):
    """Score BLEU de corpus (Papineni et al., 2002), sans lissage.

    ``candidates`` : liste de traductions (chaînes, découpées sur les espaces) ;
    ``references`` : liste de listes de traductions de référence. On calcule, pour
    n = 1..max_n, la précision des n-grammes **écrêtée** (un n-gramme ne compte pas plus de
    fois qu'il n'apparaît dans la meilleure référence), puis la moyenne géométrique, multipliée
    par la pénalité de brièveté ``exp(1 - r / c)`` si la traduction est trop courte.
    """
    matches, totals = [0] * max_n, [0] * max_n
    c_len = r_len = 0
    for cand, refs in zip(candidates, references):
        c = cand.split()
        rs = [r.split() for r in refs]
        c_len += len(c)
        r_len += min((abs(len(r) - len(c)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            cn = _ngrams(c, n)
            max_ref = Counter()
            for r in rs:
                for g, k in _ngrams(r, n).items():
                    max_ref[g] = max(max_ref[g], k)
            matches[n - 1] += sum(min(k, max_ref[g]) for g, k in cn.items())
            totals[n - 1] += max(0, len(c) - n + 1)
    if min(matches) == 0:
        return 0.0
    log_p = sum(math.log(m / t) for m, t in zip(matches, totals)) / max_n
    bp = 1.0 if c_len > r_len else math.exp(1 - r_len / max(c_len, 1))
    return bp * math.exp(log_p)


# =========================================================================== softmax échantillonnée


def log_uniform_probs(vocab_size):
    """Loi « log-uniforme » (Zipf) sur des identifiants triés par fréquence décroissante :
    ``q(i) = (log(i + 2) - log(i + 1)) / log(V + 1)``."""
    i = torch.arange(vocab_size, dtype=torch.float64)
    return ((torch.log(i + 2) - torch.log(i + 1)) / math.log(vocab_size + 1)).float()


def sampled_softmax_loss(hidden, weight, bias, targets, n_sampled, sampling_probs=None,
                         generator=None):
    """Perte d'entropie croisée approchée par softmax échantillonnée (Jean et al., 2015).

    Au lieu de calculer les ``V`` logits, on ne calcule que celui de la cible et ceux de
    ``n_sampled`` classes tirées selon ``q`` (uniforme par défaut), partagées par tout le lot.
    Les logits des classes tirées sont corrigés par ``- log(n_sampled q)`` : la somme
    ``sum_s exp(z_s) / (n_sampled q_s)`` est alors un estimateur sans biais de
    ``sum_j exp(z_j)`` (échantillonnage préférentiel), si bien que la perte tend vers
    l'entropie croisée complète quand ``n_sampled`` grandit. Un tirage qui tombe sur la cible
    est ignoré (« accidental hit »).

    ``hidden`` [N, d], ``weight`` [V, d], ``bias`` [V], ``targets`` [N].
    """
    V = weight.shape[0]
    q = (torch.full((V,), 1.0 / V) if sampling_probs is None else sampling_probs).to(hidden.device)
    sampled = torch.multinomial(q.cpu(), n_sampled, replacement=True,
                                generator=generator).to(hidden.device)
    true_logits = (hidden * weight[targets]).sum(-1) + bias[targets]
    s_logits = hidden @ weight[sampled].T + bias[sampled]
    s_logits = s_logits - torch.log(n_sampled * q[sampled])
    s_logits = s_logits.masked_fill(sampled[None, :] == targets[:, None], float("-inf"))
    logits = torch.cat([true_logits[:, None], s_logits], dim=1)
    return F.cross_entropy(logits, torch.zeros(len(targets), dtype=torch.long,
                                               device=hidden.device))


# =========================================================================== Reber

#: Grammaire de Reber : état -> liste de (symbole, état suivant) ; ``None`` = fin.
REBER_GRAMMAR = [
    [("B", 1)],
    [("T", 2), ("P", 3)],
    [("S", 2), ("X", 4)],
    [("T", 3), ("V", 5)],
    [("X", 3), ("S", 6)],
    [("P", 4), ("V", 6)],
    [("E", None)],
]
#: Grammaire de Reber imbriquée : la grammaire simple apparaît comme sous-chaîne.
EMBEDDED_REBER_GRAMMAR = [
    [("B", 1)],
    [("T", 2), ("P", 3)],
    [(REBER_GRAMMAR, 4)],
    [(REBER_GRAMMAR, 5)],
    [("T", 6)],
    [("P", 6)],
    [("E", None)],
]
REBER_CHARS = "BEPSTVX"


def generate_string(grammar, rng=None):
    """Tire une chaîne qui respecte ``grammar`` (choix uniforme entre les transitions)."""
    rng = np.random.default_rng(rng)
    state, out = 0, []
    while state is not None:
        sym, state = grammar[state][rng.integers(len(grammar[state]))]
        out.append(sym if isinstance(sym, str) else generate_string(sym, rng))
    return "".join(out)


def is_reber(s):
    """Vrai si ``s`` est une chaîne de la grammaire de Reber simple (automate déterministe)."""
    state = 0
    for ch in s:
        if state is None:
            return False
        nxt = dict(REBER_GRAMMAR[state]).get(ch, "absent")
        if nxt == "absent":
            return False
        state = nxt
    return state is None


def is_embedded_reber(s):
    """Vrai si ``s`` respecte la grammaire de Reber imbriquée : ``B (T r T | P r P) E``."""
    return (len(s) >= 6 and s[0] == "B" and s[-1] == "E" and s[1] in "TP"
            and s[-2] == s[1] and is_reber(s[2:-2]))


def corrupt_string(s, rng=None, chars=REBER_CHARS):
    """Remplace un caractère au hasard par un autre caractère de l'alphabet."""
    rng = np.random.default_rng(rng)
    i = rng.integers(len(s))
    new = rng.choice([c for c in chars if c != s[i]])
    return s[:i] + new + s[i + 1:]


def reber_dataset(n, rng=None, embedded=True):
    """``n`` chaînes, environ 50 % valides (label 1) et 50 % corrompues (label 0).

    Une chaîne corrompue qui, par hasard, resterait valide est réétiquetée 1.
    """
    rng = np.random.default_rng(rng)
    grammar = EMBEDDED_REBER_GRAMMAR if embedded else REBER_GRAMMAR
    check = is_embedded_reber if embedded else is_reber
    strings, labels = [], []
    for k in range(n):
        s = generate_string(grammar, rng)
        if k % 2:
            s = corrupt_string(s, rng)
        strings.append(s)
        labels.append(int(check(s)))
    return strings, labels


# =========================================================================== dates

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def random_dates(n, rng=None, min_year=1000, max_year=9999):
    """``n`` dates au hasard sous deux formats : ``("April 22, 2019", "2019-04-22")``."""
    rng = np.random.default_rng(rng)
    lo = datetime.date(min_year, 1, 1).toordinal()
    hi = datetime.date(max_year, 12, 31).toordinal()
    src, tgt = [], []
    for o in rng.integers(lo, hi + 1, size=n):
        d = datetime.date.fromordinal(int(o))
        src.append(f"{MONTHS[d.month - 1]} {d.day:d}, {d.year:d}")
        tgt.append(d.isoformat())
    return src, tgt


# =========================================================================== entraînement

NmtPair = namedtuple("NmtPair", ["src_token_ids", "src_mask", "tgt_token_ids", "tgt_mask"])
NmtPair.to = lambda self, device: NmtPair(*(t.to(device) for t in self))


def to_device(x, device):
    """Déplace un objet muni de ``.to`` (tenseur, BatchEncoding, NmtPair) ou un dict."""
    if isinstance(x, dict) and not hasattr(x, "to"):
        return {k: to_device(v, device) for k, v in x.items()}
    return x.to(device) if hasattr(x, "to") else x


def accuracy(logits, y, ignore_index=None):
    """Précision : multiclasse (classes en dimension 1) ou binaire (un logit par instance)."""
    if logits.shape == y.shape:                       # binaire, BCEWithLogits
        correct = ((logits > 0).float() == y).float()
        return correct.sum().item(), correct.numel()
    pred = logits.argmax(dim=1)
    keep = torch.ones_like(y, dtype=torch.bool) if ignore_index is None else y != ignore_index
    return (pred[keep] == y[keep]).sum().item(), keep.sum().item()


def evaluate(model, loader, loss_fn, device="cpu", ignore_index=None, max_batches=None,
             amp=False):
    """Perte moyenne et précision sur un chargeur ``(entrées, cibles)``."""
    model.eval()
    tot_loss = n_loss = correct = count = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=amp and str(device).startswith("cuda")):
        for b, (X, y) in enumerate(loader):
            if max_batches is not None and b >= max_batches:
                break
            X, y = to_device(X, device), y.to(device)
            out = model(X)
            tot_loss += loss_fn(out.float(), y).item() * len(y)
            n_loss += len(y)
            c, k = accuracy(out, y, ignore_index)
            correct, count = correct + c, count + k
    return tot_loss / max(n_loss, 1), correct / max(count, 1)


def fit(model, train_loader, n_epochs, optimizer, loss_fn, valid_loader=None, device="cpu",
        ignore_index=None, clip_norm=None, amp=False, max_batches=None, max_valid_batches=None,
        verbose=True, scheduler=None):
    """Boucle d'entraînement minimaliste ; renvoie un historique (une valeur par époque).

    Clés : ``train_loss``, ``train_metric`` (précision), ``valid_loss``, ``valid_metric``,
    ``time`` (secondes cumulées) ; compatibles avec ``homl.ch10_pytorch.plot_learning_curves``.
    ``amp=True`` : précision mixte float16 sur GPU. ``clip_norm`` : écrêtage de la norme des
    gradients (utile pour les RNN).
    """
    hist = {k: [] for k in ("train_loss", "train_metric", "valid_loss", "valid_metric", "time")}
    use_amp = amp and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    t0 = time.perf_counter()
    for epoch in range(n_epochs):
        model.train()
        tot_loss = n_loss = correct = count = 0
        for b, (X, y) in enumerate(train_loader):
            if max_batches is not None and b >= max_batches:
                break
            X, y = to_device(X, device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(X)
                loss = loss_fn(out.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if clip_norm is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            tot_loss += loss.item() * len(y)
            n_loss += len(y)
            c, k = accuracy(out.detach(), y, ignore_index)
            correct, count = correct + c, count + k
        hist["train_loss"].append(tot_loss / max(n_loss, 1))
        hist["train_metric"].append(correct / max(count, 1))
        if valid_loader is not None:
            vl, va = evaluate(model, valid_loader, loss_fn, device, ignore_index,
                              max_valid_batches, amp)
            hist["valid_loss"].append(vl)
            hist["valid_metric"].append(va)
        hist["time"].append(time.perf_counter() - t0)
        if verbose:
            msg = (f"époque {epoch + 1:>2}/{n_epochs}  perte {hist['train_loss'][-1]:.4f}"
                   f"  préc. {hist['train_metric'][-1]:.2%}")
            if valid_loader is not None:
                msg += f"  | valid. perte {vl:.4f}  préc. {va:.2%}"
            print(msg + f"  ({hist['time'][-1]:.0f} s)")
    return hist


# =========================================================================== traduction


def make_nmt_collate(tokenizer, sos="<s>", eos="</s>"):
    """Fonction de collation du livre pour la traduction (``nmt_collate_fn``).

    Encode sources et cibles (cibles entourées de ``<s>`` ... ``</s>``) avec un tokeniseur de
    la bibliothèque Tokenizers (remplissage activé) ; l'entrée du décodeur est la cible privée
    de son dernier jeton, les étiquettes sont la cible privée de ``<s>`` (décalage d'un pas).
    """
    def collate(batch):
        src_texts = [pair["source_text"] for pair in batch]
        tgt_texts = [f"{sos} {pair['target_text']} {eos}" for pair in batch]
        src_enc = tokenizer.encode_batch(src_texts)
        tgt_enc = tokenizer.encode_batch(tgt_texts)
        src_ids = torch.tensor([e.ids for e in src_enc])
        tgt_ids = torch.tensor([e.ids for e in tgt_enc])
        src_mask = torch.tensor([e.attention_mask for e in src_enc])
        tgt_mask = torch.tensor([e.attention_mask for e in tgt_enc])
        inputs = NmtPair(src_ids, src_mask, tgt_ids[:, :-1], tgt_mask[:, :-1])
        return inputs, tgt_ids[:, 1:]
    return collate


def nmt_step_fn(model, tokenizer, src_text, device="cpu"):
    """Fonction ``step_fn`` (pour ``greedy_decode`` / ``beam_search``) d'un modèle de traduction
    ``model(NmtPair) -> logits [B, V, L]`` : log-probabilités du prochain jeton pour une liste
    de préfixes de même longueur, la source étant répétée pour chaque préfixe."""
    src = torch.tensor(tokenizer.encode(src_text).ids, device=device)

    @torch.no_grad()
    def step_fn(prefixes):
        n = len(prefixes)
        tgt = torch.tensor(prefixes, device=device)
        pair = NmtPair(src.repeat(n, 1), torch.ones(n, len(src), dtype=torch.long, device=device),
                       tgt, torch.ones_like(tgt))
        model.eval()
        return torch.log_softmax(model(pair)[:, :, -1].float(), dim=-1)
    return step_fn


@torch.no_grad()
def nmt_greedy_batch(model, tokenizer, src_texts, device="cpu", max_length=40, sos_id=2,
                     eos_id=3, pad_id=0):
    """Traduction gloutonne d'une liste de phrases, par lots (le décodeur relit le préfixe à
    chaque pas). Renvoie les listes d'identifiants produits (sans ``<s>`` ni ``</s>``)."""
    model.eval()
    enc = tokenizer.encode_batch(src_texts)
    src = torch.tensor([e.ids for e in enc], device=device)
    src_mask = torch.tensor([e.attention_mask for e in enc], device=device)
    tgt = torch.full((len(src_texts), 1), sos_id, device=device)
    done = torch.zeros(len(src_texts), dtype=torch.bool, device=device)
    for _ in range(max_length):
        logits = model(NmtPair(src, src_mask, tgt, torch.ones_like(tgt)))[:, :, -1]
        nxt = logits.argmax(-1).masked_fill(done, pad_id)
        tgt = torch.cat([tgt, nxt[:, None]], dim=1)
        done |= nxt == eos_id
        if done.all():
            break
    out = []
    for row in tgt[:, 1:].tolist():
        row = [t for t in row if t != pad_id]
        out.append(row[:row.index(eos_id)] if eos_id in row else row)
    return out


# =========================================================================== figures


def plot_text_heat(ax, text, values, ncols=70, cmap=None, vmax=None, fontsize=8):
    """Affiche ``text`` caractère par caractère sur une grille, chaque case étant colorée selon
    ``values`` (une valeur par caractère, carte divergente par défaut). Les retours à la ligne
    sont dessinés comme « ¶ » et forcent un passage à la ligne."""
    from matplotlib.patches import Rectangle

    from .plotting import DIV, INK, MONO_FONT

    cmap = cmap or DIV
    values = np.asarray(values, dtype=float)
    vmax = vmax or np.abs(values).max() + 1e-12
    row = col = 0
    for ch, v in zip(text, values):
        ax.add_patch(Rectangle((col, -row - 1), 1, 1, fc=cmap(0.5 + 0.5 * v / vmax), ec="none"))
        ax.text(col + 0.5, -row - 0.5, "¶" if ch == "\n" else ch, ha="center", va="center",
                fontsize=fontsize, color=INK, fontfamily=MONO_FONT)
        col += 1
        if ch == "\n" or col >= ncols:
            row, col = row + 1, 0
    ax.set_xlim(0, ncols)
    ax.set_ylim(-row - 1, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax
