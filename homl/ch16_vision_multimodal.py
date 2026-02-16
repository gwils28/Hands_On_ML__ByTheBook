"""Outils du chapitre 16 : transformers pour la vision et transformers multimodaux.

Ce module regroupe les implémentations « à la main » utilisées dans les notebooks :

- découpage d'une image en patchs (et opération inverse), plongement de patchs par une
  convolution ou par un découpage suivi d'une couche linéaire (les deux sont équivalents) ;
- un petit **ViT** écrit à la main (bloc pré-normalisé, jeton de classe, plongements
  positionnels appris), qui peut renvoyer ses poids d'attention, avec un **jeton de
  distillation** optionnel façon DeiT et la perte de distillation correspondante ;
- un petit CNN de comparaison ;
- coûts de l'attention pour ViT, PVT (attention à réduction spatiale) et Swin (fenêtres),
  découpage en fenêtres, décalage cyclique et masque des fenêtres décalées de Swin ;
- DINO : centrage, affûtage, perte d'auto-distillation et mise à jour EMA de l'enseignant ;
- CLIP : perte contrastive symétrique **InfoNCE**, similarités et classification zéro-shot ;
- Perceiver : encodage positionnel de Fourier et petit Perceiver (goulot latent) ;
- Flamingo : bloc d'attention croisée à porte ``tanh`` ;
- VideoBERT : k-moyennes hiérarchiques (vocabulaire visuel) ;
- aides à l'affichage : grille de patchs, cartes d'attention superposées à une image,
  propagation de l'attention (*attention rollout*).

Toutes les fonctions sont documentées en français et testées dans ``tests/test_ch16.py``.
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================================== patchs
def image_to_patches(images, patch_size):
    """Découpe des images ``[B, C, H, W]`` en patchs aplatis ``[B, L, C * P * P]``.

    Les patchs sont lus ligne par ligne (de gauche à droite puis de haut en bas), dans le
    même ordre que la sortie aplatie d'une convolution de pas ``P``. ``H`` et ``W`` doivent
    être des multiples de ``P``.
    """
    B, C, H, W = images.shape
    P = patch_size
    assert H % P == 0 and W % P == 0, "la taille de l'image doit être un multiple du patch"
    x = images.reshape(B, C, H // P, P, W // P, P)
    x = x.permute(0, 2, 4, 1, 3, 5)                  # [B, H/P, W/P, C, P, P]
    return x.reshape(B, (H // P) * (W // P), C * P * P)


def patches_to_image(patches, patch_size, image_size, channels=3):
    """Opération inverse de :func:`image_to_patches` : ``[B, L, C*P*P]`` -> ``[B, C, H, W]``."""
    B = patches.shape[0]
    P = patch_size
    H, W = (image_size, image_size) if np.isscalar(image_size) else image_size
    x = patches.reshape(B, H // P, W // P, channels, P, P)
    x = x.permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, channels, H, W)


class PatchEmbedding(nn.Module):
    """Plongement de patchs par une convolution de noyau et de pas ``patch_size``.

    Entrée ``[B, C, H, W]``, sortie ``[B, L, E]`` avec ``L = (H/P) * (W/P)``.
    """

    def __init__(self, in_channels, embed_dim, patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.conv2d = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size,
                                stride=patch_size)

    def forward(self, X):
        X = self.conv2d(X)                 # [B, E, H/P, W/P]
        X = X.flatten(start_dim=2)         # [B, E, L]
        return X.transpose(1, 2)           # [B, L, E]


def conv_to_linear(conv):
    """Couche linéaire équivalente au plongement convolutif (appliquée aux patchs aplatis)."""
    lin = nn.Linear(conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1],
                    conv.out_channels)
    with torch.no_grad():
        lin.weight.copy_(conv.weight.reshape(conv.out_channels, -1))
        lin.bias.copy_(conv.bias)
    return lin


# =========================================================================== ViT à la main
class ViTBlock(nn.Module):
    """Couche d'encodeur pré-normalisée (comme dans ViT) : ``x + MHA(LN(x))`` puis
    ``x + MLP(LN(x))``. ``forward(x, return_attn=True)`` renvoie aussi les poids
    d'attention ``[B, h, L, L]``."""

    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.h, self.d = num_heads, embed_dim // num_heads
        self.ln1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, ff_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ff_dim, embed_dim))
        self.drop = nn.Dropout(dropout)

    def attention(self, x, return_attn=False):
        B, L, E = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        if return_attn:
            w = (q @ k.transpose(-2, -1) / self.d ** 0.5).softmax(-1)
            z = w @ v
        else:  # chemin rapide (noyau optimisé de PyTorch), mêmes résultats
            w = None
            z = F.scaled_dot_product_attention(q, k, v)
        z = z.transpose(1, 2).reshape(B, L, E)
        return self.proj(z), w

    def forward(self, x, return_attn=False):
        a, w = self.attention(self.ln1(x), return_attn)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return (x, w) if return_attn else x


class ViT(nn.Module):
    """Vision transformer minimal (Dosovitskiy et al., 2020).

    Image -> patchs -> projection linéaire -> ``[CLS]`` (+ ``[DIST]`` si ``distill``) ->
    plongements positionnels appris -> ``depth`` couches d'encodeur -> LayerNorm -> tête
    linéaire sur la sortie du jeton de classe.

    Avec ``distill=True`` (DeiT), un jeton de distillation et une seconde tête sont ajoutés :
    en mode entraînement, ``forward`` renvoie ``(logits_cls, logits_dist)`` ; en mode
    évaluation, il renvoie la moyenne des deux (comme dans DeiT).
    """

    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, ff_dim=3072, dropout=0.1,
                 distill=False):
        super().__init__()
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.distill = distill
        self.n_special = 2 if distill else 1
        self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        if distill:
            self.dist_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        num_patches = self.grid ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + self.n_special,
                                                  embed_dim) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([ViTBlock(embed_dim, num_heads, ff_dim, dropout)
                                     for _ in range(depth)])
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.output = nn.Linear(embed_dim, num_classes)
        if distill:
            self.output_dist = nn.Linear(embed_dim, num_classes)

    def tokens(self, X):
        """Séquence d'entrée de l'encodeur ``[B, n_special + L, E]``."""
        Z = self.patch_embed(X)
        special = [self.cls_token.expand(Z.shape[0], -1, -1)]
        if self.distill:
            special.append(self.dist_token.expand(Z.shape[0], -1, -1))
        Z = torch.cat(special + [Z], dim=1)
        return self.dropout(Z + self.pos_embed)

    def forward_features(self, X, return_attn=False):
        """Sorties normalisées de tous les jetons (et la liste des poids d'attention)."""
        Z = self.tokens(X)
        attns = []
        for blk in self.blocks:
            if return_attn:
                Z, w = blk(Z, return_attn=True)
                attns.append(w)
            else:
                Z = blk(Z)
        Z = self.layer_norm(Z)
        return (Z, attns) if return_attn else Z

    def forward(self, X):
        Z = self.forward_features(X)
        logits = self.output(Z[:, 0])
        if not self.distill:
            return logits
        logits_dist = self.output_dist(Z[:, 1])
        if self.training:
            return logits, logits_dist
        return (logits + logits_dist) / 2

    @torch.no_grad()
    def attention_maps(self, X):
        """Liste (une entrée par couche) des poids d'attention ``[B, h, L, L]``."""
        was = self.training
        self.eval()
        _, attns = self.forward_features(X, return_attn=True)
        self.train(was)
        return attns


def vit_param_count(img_size=224, patch_size=16, in_channels=3, num_classes=1000,
                    embed_dim=768, depth=12, ff_dim=3072):
    """Nombre de paramètres d'un ViT, calculé à la main (formule détaillée)."""
    L = (img_size // patch_size) ** 2
    patch = in_channels * patch_size ** 2 * embed_dim + embed_dim
    special = embed_dim + (L + 1) * embed_dim
    per_block = (2 * 2 * embed_dim                       # deux LayerNorm
                 + 4 * embed_dim * embed_dim + 4 * embed_dim  # q, k, v, sortie
                 + 2 * embed_dim * ff_dim + ff_dim + embed_dim)  # MLP
    head = 2 * embed_dim + embed_dim * num_classes + num_classes
    return {"plongement des patchs": patch, "[CLS] + positions": special,
            "encodeur": depth * per_block, "tête": head,
            "total": patch + special + depth * per_block + head}


class SmallCNN(nn.Module):
    """Petit CNN de comparaison (style VGG) : ``widths`` canaux par étage, 2 convolutions
    3x3 + BatchNorm + ReLU par étage, max-pooling entre étages, pooling global, tête linéaire."""

    def __init__(self, in_channels=3, num_classes=10, widths=(64, 128, 256), dropout=0.1):
        super().__init__()
        layers, c = [], in_channels
        for i, w in enumerate(widths):
            for _ in range(2):
                layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w),
                           nn.ReLU(inplace=True)]
                c = w
            if i < len(widths) - 1:
                layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c, num_classes))

    def forward(self, X):
        return self.head(self.features(X))


# =========================================================================== DeiT
def deit_loss(logits_cls, logits_dist, targets, teacher_logits, alpha=0.5, hard=True,
              temperature=3.0):
    """Perte de DeiT : entropie croisée de la tête de classe sur les vraies étiquettes, plus
    une perte de distillation sur la tête de distillation.

    ``hard=True`` : la cible de distillation est l'étiquette prédite par l'enseignant
    (*hard distillation*, la plus efficace dans l'article) ; sinon, divergence KL entre
    distributions adoucies par ``temperature`` (multipliée par ``T**2``). Le total vaut
    ``(1 - alpha) * CE_cls + alpha * distillation``.
    """
    ce = F.cross_entropy(logits_cls, targets)
    if hard:
        dist = F.cross_entropy(logits_dist, teacher_logits.argmax(-1))
    else:
        T = temperature
        dist = F.kl_div(F.log_softmax(logits_dist / T, -1), F.softmax(teacher_logits / T, -1),
                        reduction="batchmean") * T * T
    return (1 - alpha) * ce + alpha * dist


# =========================================================================== coûts d'attention
def vit_attention_scores(height, width, patch_size):
    """Nombre de scores d'attention d'une couche de ViT (jeton de classe ignoré) : ``L**2``."""
    L = (height // patch_size) * (width // patch_size)
    return L * L


def sra_attention_scores(height, width, patch_size, reduction):
    """Attention à réduction spatiale (PVT) : ``L`` requêtes, ``L / R**2`` clés."""
    L = (height // patch_size) * (width // patch_size)
    return L * (L // reduction ** 2)


def window_attention_scores(height, width, patch_size, window=7):
    """Attention par fenêtres (Swin) : chaque jeton ne voit que les ``window**2`` jetons de
    sa fenêtre, d'où ``L * window**2`` scores (linéaire en la surface)."""
    L = (height // patch_size) * (width // patch_size)
    return L * window ** 2


def window_partition(x, window):
    """Découpe une grille ``[B, H, W, C]`` en fenêtres ``[B * nW, window * window, C]``."""
    B, H, W, C = x.shape
    x = x.view(B, H // window, window, W // window, window, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, window * window, C)


def window_reverse(windows, window, H, W):
    """Opération inverse de :func:`window_partition`."""
    B = windows.shape[0] // ((H // window) * (W // window))
    x = windows.view(B, H // window, W // window, window, window, -1).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, -1)


def swin_region_ids(H, W, window, shift):
    """Identifiant de région de chaque jeton **après** le décalage cyclique de Swin.

    Avant le décalage, on découpe la grille en 3 x 3 régions (bordures de largeur
    ``window - shift`` puis ``shift``) ; après ``torch.roll(-shift)``, les jetons d'une même
    fenêtre mais de régions différentes ne doivent pas se voir. Renvoie un tableau ``[H, W]``.
    """
    img = np.zeros((H, W), dtype=int)
    cnt = 0
    for hs in (slice(0, -window), slice(-window, -shift), slice(-shift, None)):
        for ws in (slice(0, -window), slice(-window, -shift), slice(-shift, None)):
            img[hs, ws] = cnt
            cnt += 1
    return img


def swin_attention_mask(H, W, window, shift):
    """Masque booléen ``[nW, window**2, window**2]`` (``True`` = interdit) des fenêtres
    décalées de Swin : deux jetons d'une même fenêtre ne peuvent se voir que s'ils viennent
    de la même région de l'image d'origine."""
    ids = torch.as_tensor(swin_region_ids(H, W, window, shift))[None, :, :, None]
    win = window_partition(ids, window).squeeze(-1)       # [nW, w*w]
    return win[:, :, None] != win[:, None, :]


# =========================================================================== DINO
def dino_loss(student_logits, teacher_logits, center, tau_student=0.1, tau_teacher=0.04):
    """Perte de DINO : entropie croisée entre la distribution de l'enseignant (centrée puis
    affûtée par une basse température) et celle de l'élève. L'enseignant ne reçoit pas de
    gradient. Les entrées ont la forme ``[B, K]``."""
    p_t = F.softmax((teacher_logits - center) / tau_teacher, dim=-1).detach()
    log_p_s = F.log_softmax(student_logits / tau_student, dim=-1)
    return -(p_t * log_p_s).sum(-1).mean()


@torch.no_grad()
def update_center(center, teacher_logits, momentum=0.9):
    """Moyenne mobile des logits de l'enseignant (le « centre » soustrait par DINO)."""
    return momentum * center + (1 - momentum) * teacher_logits.mean(0, keepdim=True)


@torch.no_grad()
def ema_update(teacher, student, momentum=0.996):
    """Enseignant « à momentum » : ``theta_t <- m theta_t + (1 - m) theta_s``."""
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(momentum).add_(ps.detach(), alpha=1 - momentum)
    return teacher


def make_teacher(student):
    """Copie gelée de l'élève (point de départ de l'enseignant de DINO)."""
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def entropy(probas, dim=-1):
    """Entropie (en nats) de distributions de probabilité."""
    return -(probas * probas.clamp_min(1e-12).log()).sum(dim)


# =========================================================================== CLIP
def info_nce_loss(image_emb, text_emb, temperature=0.07):
    """Perte contrastive symétrique de CLIP (InfoNCE).

    Les plongements ``[m, d]`` sont normalisés (norme l2), la matrice ``m x m`` des
    similarités cosinus est divisée par la ``temperature`` puis traitée comme des logits :
    pour la ligne (image) ``i`` comme pour la colonne (texte) ``i``, la bonne classe est
    ``i``. On renvoie la moyenne des deux entropies croisées.
    """
    img = F.normalize(image_emb, dim=-1)
    txt = F.normalize(text_emb, dim=-1)
    logits = img @ txt.T / temperature
    targets = torch.arange(len(img), device=img.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2


def similarity_matrix(A, B):
    """Similarités cosinus entre les lignes de ``A`` ``[n, d]`` et de ``B`` ``[m, d]``."""
    return F.normalize(A, dim=-1) @ F.normalize(B, dim=-1).T


def zero_shot_probas(image_emb, class_text_emb, logit_scale=100.0):
    """Probabilités zéro-shot façon CLIP : softmax des similarités cosinus multipliées par
    l'échelle apprise (l'inverse de la température)."""
    return (logit_scale * similarity_matrix(image_emb, class_text_emb)).softmax(-1)


def top_k_search(query_emb, database_emb, k=5):
    """Recherche des ``k`` plus proches voisins (similarité cosinus) : ``(scores, indices)``."""
    sims = similarity_matrix(query_emb, database_emb)
    return sims.topk(k, dim=-1)


# =========================================================================== Perceiver
def fourier_position_encoding(coords, num_bands=6, max_resolution=224):
    """Encodage positionnel de Fourier du Perceiver.

    ``coords`` : ``[N, d]`` coordonnées normalisées dans ``[-1, 1]``. Pour chaque dimension,
    on garde la coordonnée puis ``sin(pi f x)`` et ``cos(pi f x)`` pour ``num_bands``
    fréquences ``f`` espacées linéairement de 1 à ``max_resolution / 2`` (Nyquist). Sortie
    ``[N, d * (2 * num_bands + 1)]``.
    """
    coords = torch.as_tensor(coords, dtype=torch.float32)
    freqs = torch.linspace(1.0, max_resolution / 2, num_bands)
    x = coords[..., None] * freqs * math.pi                 # [N, d, K]
    enc = torch.cat([coords[..., None], torch.sin(x), torch.cos(x)], dim=-1)
    return enc.flatten(-2)


def pixel_grid(height, width):
    """Coordonnées normalisées ``[H * W, 2]`` (y, x) dans ``[-1, 1]``, ligne par ligne."""
    ys = torch.linspace(-1, 1, height)
    xs = torch.linspace(-1, 1, width)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy.ravel(), xx.ravel()], dim=-1)


class CrossAttentionBlock(nn.Module):
    """Attention croisée pré-normalisée : les ``queries`` interrogent ``context``, puis MLP."""

    def __init__(self, dim, context_dim, num_heads=1, ff_mult=2):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(context_dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, kdim=context_dim, vdim=context_dim,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, ff_mult * dim), nn.GELU(),
                                 nn.Linear(ff_mult * dim, dim))

    def forward(self, queries, context, return_attn=False):
        kv = self.ln_kv(context)
        a, w = self.attn(self.ln_q(queries), kv, kv, need_weights=return_attn)
        x = queries + a
        x = x + self.mlp(self.ln2(x))
        return (x, w) if return_attn else x


class TinyPerceiver(nn.Module):
    """Petit Perceiver : ``num_latents`` jetons latents appris lisent les jetons d'entrée
    (pixels + encodage de Fourier) par attention croisée, puis s'auto-attendent.

    ``n_blocks`` blocs (attention croisée + ``self_layers`` couches d'encodeur), poids
    partagés après le premier bloc si ``share=True`` (le Perceiver devient alors récurrent).
    Sortie : moyenne des latents -> tête linéaire.
    """

    def __init__(self, input_dim, num_latents=32, latent_dim=64, num_classes=10, n_blocks=2,
                 self_layers=2, num_heads=4, share=True):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, latent_dim) * 0.02)
        self.input_proj = nn.Linear(input_dim, latent_dim)
        n_distinct = min(n_blocks, 2) if share else n_blocks
        self.cross = nn.ModuleList([CrossAttentionBlock(latent_dim, latent_dim)
                                    for _ in range(n_distinct)])
        self.selfs = nn.ModuleList([
            nn.ModuleList([ViTBlock(latent_dim, num_heads, 2 * latent_dim)
                           for _ in range(self_layers)]) for _ in range(n_distinct)])
        self.n_blocks = n_blocks
        self.head = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, num_classes))

    def forward(self, inputs, return_attn=False):
        ctx = self.input_proj(inputs)
        z = self.latents.expand(inputs.shape[0], -1, -1)
        attns = []
        for b in range(self.n_blocks):
            i = min(b, len(self.cross) - 1)
            if return_attn:
                z, w = self.cross[i](z, ctx, return_attn=True)
                attns.append(w)
            else:
                z = self.cross[i](z, ctx)
            for blk in self.selfs[i]:
                z = blk(z)
        logits = self.head(z.mean(1))
        return (logits, attns) if return_attn else logits


def perceiver_attention_scores(n_inputs, n_latents, n_blocks=1, self_layers=6):
    """Scores d'attention d'un Perceiver : ``n_blocks`` attentions croisées (``N * M``) et
    ``n_blocks * self_layers`` auto-attentions latentes (``M**2``)."""
    return n_blocks * (n_inputs * n_latents + self_layers * n_latents ** 2)


def perceiver_io_attention_scores(n_inputs, n_outputs, n_latents, n_blocks=1, self_layers=6):
    """Perceiver IO : on ajoute une attention croisée de décodage ``n_outputs * M``."""
    return perceiver_attention_scores(n_inputs, n_latents, n_blocks, self_layers) + \
        n_outputs * n_latents


# =========================================================================== Flamingo
class GatedCrossAttention(nn.Module):
    """Bloc *gated xattn-dense* de Flamingo : attention croisée vers les jetons visuels puis
    MLP, chacun multiplié par ``tanh(alpha)`` avec ``alpha`` initialisé à 0 : au départ, le
    bloc est l'identité et ne perturbe pas le modèle de langage gelé."""

    def __init__(self, dim, visual_dim, num_heads=4):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, kdim=visual_dim, vdim=visual_dim,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.alpha_mlp = nn.Parameter(torch.zeros(1))

    def forward(self, text, visual, attn_mask=None):
        a, _ = self.attn(self.ln(text), visual, visual, attn_mask=attn_mask, need_weights=False)
        x = text + torch.tanh(self.alpha_attn) * a
        return x + torch.tanh(self.alpha_mlp) * self.mlp(self.ln2(x))


# =========================================================================== VideoBERT
def hierarchical_kmeans(X, k=4, depth=2, random_state=42):
    """k-moyennes hiérarchiques (VideoBERT) : on partitionne en ``k`` groupes, puis chaque
    groupe en ``k`` sous-groupes, etc. Renvoie les identifiants ``[n]`` (``k**depth`` valeurs
    possibles) et le dictionnaire ``{identifiant: centroïde}``."""
    from sklearn.cluster import KMeans

    X = np.asarray(X)
    ids = np.zeros(len(X), dtype=int)
    centroids = {}

    def split(idx, level, prefix):
        if level == depth:
            for j in idx:
                ids[j] = prefix
            centroids[prefix] = X[idx].mean(0)
            return
        n_clusters = min(k, len(idx))
        km = KMeans(n_clusters=n_clusters, n_init=3, random_state=random_state).fit(X[idx])
        for c in range(k):
            sub = idx[km.labels_ == c] if c < n_clusters else idx[:0]
            if len(sub):
                split(sub, level + 1, prefix * k + c)

    split(np.arange(len(X)), 0, 0)
    return ids, centroids


# =========================================================================== attention et tracé
def attention_rollout(attns, discard_ratio=0.0, head_fusion="mean"):
    """Propagation de l'attention (Abnar et Zuidema, 2020) à travers les couches.

    ``attns`` : liste de tenseurs ``[B, h, L, L]``. Pour chaque couche, on fusionne les têtes
    (moyenne ou max), on ajoute l'identité (connexion résiduelle), on renormalise les lignes,
    puis on multiplie les matrices de toutes les couches. Renvoie ``[B, L, L]``.
    """
    result = None
    for w in attns:
        a = w.mean(1) if head_fusion == "mean" else w.max(1).values
        if discard_ratio > 0:
            flat = a.flatten(1)
            k = int(flat.shape[1] * discard_ratio)
            low = flat.topk(k, dim=1, largest=False).indices
            flat = flat.scatter(1, low, 0.0)
            a = flat.view_as(a)
        a = a + torch.eye(a.shape[-1], device=a.device)
        a = a / a.sum(-1, keepdim=True)
        result = a if result is None else a @ result
    return result


def cls_attention_map(attn, grid, n_special=1, head=None):
    """Attention du jeton de classe vers les patchs, remise en grille ``[B, (h,) g, g]``.

    ``attn`` : ``[B, h, L, L]`` (une couche) ou ``[B, L, L]`` (rollout). ``head=None`` :
    toutes les têtes sont gardées (si la dimension existe).
    """
    if attn.dim() == 4:
        a = attn[:, :, 0, n_special:]
        if head is not None:
            a = a[:, head]
        return a.reshape(*a.shape[:-1], grid, grid)
    a = attn[:, 0, n_special:]
    return a.reshape(a.shape[0], grid, grid)


def to_display(img, mean=None, std=None):
    """Tenseur ``[C, H, W]`` (éventuellement normalisé) -> tableau ``[H, W, C]`` dans [0, 1]."""
    x = img.detach().float().cpu()
    if mean is not None:
        x = x * torch.as_tensor(std).view(-1, 1, 1) + torch.as_tensor(mean).view(-1, 1, 1)
    x = x.clamp(0, 1).permute(1, 2, 0).numpy()
    return x[..., 0] if x.shape[-1] == 1 else x


def upsample_map(amap, size):
    """Agrandit une carte ``[g, g]`` à ``size`` (interpolation bilinéaire), normalisée à [0, 1]."""
    a = torch.as_tensor(amap, dtype=torch.float32)[None, None]
    a = F.interpolate(a, size=size, mode="bilinear", align_corners=False)[0, 0]
    a = a - a.min()
    return (a / a.max().clamp_min(1e-12)).numpy()


def overlay_attention(ax, image, amap, alpha=0.85, cmap=None, title_text=None,
                      mode="spotlight"):
    """Superpose une carte d'attention (agrandie) à une image ``[H, W(, C)]`` dans [0, 1].

    ``mode="spotlight"`` (par défaut) : les zones peu regardées sont assombries, comme sous
    un projecteur, et les zones regardées gardent leurs couleurs ; ``mode="color"`` : la
    carte est peinte par-dessus avec la palette séquentielle (opacité croissante avec
    l'attention).
    """
    import matplotlib as mpl
    from .plotting import SEQ, INK2
    img = np.asarray(image, dtype=float)
    if img.max() > 1.5:
        img = img / 255.0
    base = img if img.ndim == 3 else np.repeat(img[..., None], 3, -1)
    m = upsample_map(amap, img.shape[:2])
    if mode == "spotlight":
        light = (0.12 + 0.88 * m ** 0.9)[..., None]
        ax.imshow(base * light + 0.04 * (1 - light))
    else:
        cm = mpl.colormaps[cmap] if isinstance(cmap, str) else (cmap or SEQ)
        rgba = cm(0.45 + 0.55 * m)
        rgba[..., 3] = alpha * m ** 1.2
        ax.imshow(0.45 * base + 0.4 * base.mean(-1, keepdims=True) + 0.1)
        ax.imshow(rgba)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if title_text:
        ax.set_title(title_text, fontsize=9, color=INK2, loc="center")
    return ax


def draw_patch_grid(ax, image, patch_size, color=None, lw=1.0, numbers=False, fontsize=6):
    """Affiche une image ``[H, W(, C)]`` avec la grille de ses patchs (et leurs numéros)."""
    from .plotting import BG, INK
    img = np.asarray(image)
    H, W = img.shape[:2]
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
    for k in range(0, H + 1, patch_size):
        ax.axhline(k - 0.5, color=color or BG, lw=lw)
    for k in range(0, W + 1, patch_size):
        ax.axvline(k - 0.5, color=color or BG, lw=lw)
    if numbers:
        n = 0
        for i in range(H // patch_size):
            for j in range(W // patch_size):
                ax.text(j * patch_size + 1, i * patch_size + 1, str(n), fontsize=fontsize,
                        color=INK, va="top", ha="left",
                        bbox=dict(fc=BG, ec="none", alpha=0.7, pad=0.5))
                n += 1
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    return ax


# =========================================================================== données
PETS_REPO = "timm/oxford-iiit-pet"


def load_pets(split="test"):
    """Oxford-IIIT Pet (37 races de chats et de chiens) depuis le Hub Hugging Face.

    On ne télécharge que le fichier parquet du split demandé (``test`` : 3 669 images,
    environ 400 Mo). Renvoie un ``datasets.Dataset`` (colonnes ``image``, ``label``,
    ``image_id``, ``label_cat_dog``).
    """
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import logging as hf_logging

    hf_logging.set_verbosity_error()

    path = hf_hub_download(PETS_REPO, f"data/{split}-00000-of-00001.parquet",
                           repo_type="dataset")
    return load_dataset("parquet", data_files=path, split="train")


def pet_class_names(dataset):
    """Noms lisibles des races (``english_cocker_spaniel`` -> ``english cocker spaniel``)."""
    return [n.replace("_", " ") for n in dataset.features["label"].names]


def load_flowers(split="test"):
    """Flowers102 de torchvision (102 espèces de fleurs, images couleur de taille variable)."""
    import torchvision
    from .utils import data_path

    return torchvision.datasets.Flowers102(root=data_path("torchvision"), split=split,
                                           download=True)


def center_square(img, size=224):
    """Redimensionne une image PIL (petit côté = ``size``) puis la recadre au centre en carré."""
    from PIL import Image

    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def finish_tall(fig, main, sub=None, top=0.955):
    """Variante de ``plotting.finish`` pour les figures très hautes : le sous-titre reste
    collé au titre (l'écart de ``finish`` est proportionnel à la hauteur de la figure)."""
    from .plotting import suptitle, INK2
    h = fig.get_size_inches()[1]
    gap = 0.42 / h                                     # environ 0,42 pouce quelle que soit h
    suptitle(fig, main, None, y=1.0)
    if sub:
        fig.text(0.01, 1.0 - gap, sub, ha="left", va="top", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 1.0 - gap - 0.25 / h))
    return fig
