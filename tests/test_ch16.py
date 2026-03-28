"""Tests rapides du module homl.ch16_vision_multimodal (chapitre 16), sur CPU."""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from homl import ch16_vision_multimodal as V

torch.set_num_threads(2)


def test_patches_roundtrip_and_order():
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    p = V.image_to_patches(x, 4)
    assert p.shape == (2, 4, 48)
    # premier patch = coin haut gauche, deuxième = haut droite
    assert torch.equal(p[0, 0].reshape(3, 4, 4), x[0, :, :4, :4])
    assert torch.equal(p[0, 1].reshape(3, 4, 4), x[0, :, :4, 4:])
    assert torch.equal(V.patches_to_image(p, 4, 8), x)


def test_conv_patch_embedding_equals_linear_on_patches():
    torch.manual_seed(0)
    emb = V.PatchEmbedding(3, 16, patch_size=4)
    x = torch.randn(2, 3, 12, 12)
    lin = V.conv_to_linear(emb.conv2d)
    assert torch.allclose(emb(x), lin(V.image_to_patches(x, 4)), atol=1e-5)


def test_vit_shapes_params_and_attention():
    torch.manual_seed(0)
    m = V.ViT(img_size=32, patch_size=8, num_classes=10, embed_dim=32, depth=2, num_heads=4,
              ff_dim=64, dropout=0.0)
    x = torch.randn(3, 3, 32, 32)
    assert m(x).shape == (3, 10)
    counts = V.vit_param_count(32, 8, 3, 10, 32, 2, 64)
    assert counts["total"] == sum(p.numel() for p in m.parameters())
    attns = m.attention_maps(x)
    assert len(attns) == 2 and attns[0].shape == (3, 4, 17, 17)
    assert torch.allclose(attns[0].sum(-1), torch.ones(3, 4, 17), atol=1e-5)
    # chemin rapide et chemin explicite donnent la même sortie
    m.eval()
    z1 = m.forward_features(x)
    z2, _ = m.forward_features(x, return_attn=True)
    assert torch.allclose(z1, z2, atol=1e-5)
    # ViT-B/16 : environ 86 millions de paramètres
    assert 86e6 < V.vit_param_count()["total"] < 87e6


def test_deit_distill_token_and_loss():
    torch.manual_seed(0)
    m = V.ViT(img_size=16, patch_size=4, num_classes=5, embed_dim=16, depth=1, num_heads=2,
              ff_dim=32, dropout=0.0, distill=True)
    x = torch.randn(4, 3, 16, 16)
    m.train()
    a, b = m(x)
    assert a.shape == b.shape == (4, 5)
    m.eval()
    assert torch.allclose(m(x), (a + b) / 2, atol=1e-5)
    y = torch.tensor([0, 1, 2, 3])
    t = F.one_hot(y, 5).float() * 10
    # un enseignant qui donne les vraies étiquettes : perte « dure » = moyenne des deux CE
    hard = V.deit_loss(a, b, y, t, alpha=0.5, hard=True)
    ref = 0.5 * F.cross_entropy(a, y) + 0.5 * F.cross_entropy(b, y)
    assert torch.allclose(hard, ref)
    soft = V.deit_loss(a, b, y, t, hard=False)
    assert soft > 0


def test_attention_costs():
    assert V.vit_attention_scores(224, 224, 16) == 196 ** 2
    assert V.sra_attention_scores(256, 192, 4, 8) == 3072 * 48
    assert V.window_attention_scores(112, 112, 4, 7) == 784 * 49
    # Swin : linéaire en la surface (x4 quand on double les côtés), ViT : x16
    assert V.window_attention_scores(224, 224, 4) == 4 * V.window_attention_scores(112, 112, 4)
    assert V.vit_attention_scores(448, 448, 16) == 16 * V.vit_attention_scores(224, 224, 16)


def test_window_partition_and_swin_mask():
    x = torch.arange(8 * 8, dtype=torch.float32).reshape(1, 8, 8, 1)
    w = V.window_partition(x, 4)
    assert w.shape == (4, 16, 1)
    assert torch.equal(V.window_reverse(w, 4, 8, 8), x)
    mask = V.swin_attention_mask(8, 8, 4, 2)
    assert mask.shape == (4, 16, 16)
    assert not mask[0].any()                 # la fenêtre haut gauche n'est pas coupée
    assert mask[-1].any()                    # le coin bas droit mélange 4 régions
    assert len(np.unique(V.swin_region_ids(8, 8, 4, 2))) == 9


def test_dino_loss_center_and_ema():
    torch.manual_seed(0)
    s = torch.randn(8, 6)
    center = torch.zeros(1, 6)
    loss = V.dino_loss(s, s.clone(), center)
    assert loss > 0
    c2 = V.update_center(center, torch.ones(8, 6), momentum=0.5)
    assert torch.allclose(c2, torch.full((1, 6), 0.5))
    stu, tea = nn.Linear(3, 2), nn.Linear(3, 2)
    with torch.no_grad():
        tea.weight.zero_()
        stu.weight.fill_(1.0)
    V.ema_update(tea, stu, momentum=0.9)
    assert torch.allclose(tea.weight, torch.full_like(tea.weight, 0.1))
    assert V.entropy(torch.full((4,), 0.25)).item() == pytest.approx(math.log(4), abs=1e-6)


def test_info_nce_matches_manual_and_prefers_aligned_pairs():
    torch.manual_seed(0)
    img = torch.randn(5, 8)
    txt = img + 0.01 * torch.randn(5, 8)
    loss_aligned = V.info_nce_loss(img, txt, temperature=0.1)
    loss_shuffled = V.info_nce_loss(img, txt[torch.tensor([1, 2, 3, 4, 0])], temperature=0.1)
    assert loss_aligned < 0.1 < loss_shuffled
    # calcul explicite d'une ligne
    S = F.normalize(img, dim=-1) @ F.normalize(txt, dim=-1).T / 0.1
    row = -(S.log_softmax(1).diag()).mean()
    col = -(S.log_softmax(0).diag()).mean()
    assert torch.allclose(loss_aligned, (row + col) / 2, atol=1e-6)
    p = V.zero_shot_probas(img[:2], txt)
    assert torch.allclose(p.sum(-1), torch.ones(2)) and p.argmax(-1).tolist() == [0, 1]
    scores, idx = V.top_k_search(img[:1], txt, k=2)
    assert idx[0, 0] == 0


def test_fourier_encoding_and_perceiver():
    coords = V.pixel_grid(4, 5)
    assert coords.shape == (20, 2) and coords.min() == -1 and coords.max() == 1
    enc = V.fourier_position_encoding(coords, num_bands=6, max_resolution=224)
    assert enc.shape == (20, 2 * 13)           # d (2K + 1)
    assert torch.allclose(enc[:, 0], coords[:, 0])
    torch.manual_seed(0)
    model = V.TinyPerceiver(input_dim=1 + 26, num_latents=8, latent_dim=16, num_classes=3,
                            n_blocks=3, self_layers=1, num_heads=2)
    x = torch.randn(2, 20, 27)
    logits, attns = model(x, return_attn=True)
    assert logits.shape == (2, 3) and attns[0].shape == (2, 8, 20)
    assert V.perceiver_attention_scores(50176, 512, 1, 0) == 50176 * 512
    assert V.perceiver_io_attention_scores(100, 10, 4, 1, 0) == 100 * 4 + 10 * 4


def test_gated_cross_attention_starts_as_identity():
    torch.manual_seed(0)
    g = V.GatedCrossAttention(16, 8, num_heads=2)
    text, vis = torch.randn(2, 5, 16), torch.randn(2, 3, 8)
    assert torch.allclose(g(text, vis), text)
    with torch.no_grad():
        g.alpha_attn.fill_(1.0)
    assert not torch.allclose(g(text, vis), text)


def test_hierarchical_kmeans():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(c, 0.05, (30, 2)) for c in [(0, 0), (0, 5), (5, 0), (5, 5)]])
    ids, cents = V.hierarchical_kmeans(X, k=2, depth=2)
    assert len(np.unique(ids)) == 4 and ids.max() < 4
    assert set(cents) == set(np.unique(ids))


def test_rollout_and_cls_map():
    torch.manual_seed(0)
    attns = [torch.rand(1, 2, 5, 5).softmax(-1) for _ in range(3)]
    r = V.attention_rollout(attns)
    assert r.shape == (1, 5, 5)
    assert torch.allclose(r.sum(-1), torch.ones(1, 5), atol=1e-5)
    m = V.cls_attention_map(attns[0], grid=2)
    assert m.shape == (1, 2, 2, 2)
    assert V.cls_attention_map(r, grid=2).shape == (1, 2, 2)
    up = V.upsample_map(torch.rand(2, 2), (8, 8))
    assert up.shape == (8, 8) and up.min() == 0 and abs(up.max() - 1) < 1e-6
