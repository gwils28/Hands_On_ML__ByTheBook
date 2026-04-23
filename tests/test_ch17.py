"""Tests rapides du module homl.ch17_acceleration (chapitre 17), sur CPU."""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from homl import ch17_acceleration as A

torch.set_num_threads(2)


def _qkv(B=2, H=2, L=24, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(B, H, L, d, generator=g) for _ in range(3))


# ------------------------------------------------------------------ attention et masques

def test_softmax_attention_matches_pytorch():
    Q, K, V = _qkv()
    assert torch.allclose(A.softmax_attention(Q, K, V), F.scaled_dot_product_attention(Q, K, V),
                          atol=1e-5)
    assert torch.allclose(A.softmax_attention(Q, K, V, causal=True),
                          F.scaled_dot_product_attention(Q, K, V, is_causal=True), atol=1e-5)
    m = A.sliding_window_mask(24, 5)
    assert torch.allclose(A.softmax_attention(Q, K, V, mask=m),
                          F.scaled_dot_product_attention(Q, K, V, attn_mask=m), atol=1e-5)


def test_sparse_masks_shapes_and_counts():
    L = 16
    w = A.sliding_window_mask(L, 4)
    assert w.diagonal().all() and not w.triu(1).any()
    assert w.sum(1).max() == 4
    d = A.dilated_window_mask(L, 4, 2)
    assert d[10].nonzero().ravel().tolist() == [4, 6, 8, 10]
    s = A.strided_mask(L, 4)
    assert not s.triu(1).any() and s[15, 3] and s[15, 7] and not s[15, 4]
    g = A.global_local_mask(L, 3, global_tokens=(0,))
    assert g[0].all() and g[:, 0].all()
    sink = A.attention_sink_mask(L, window=3, n_sink=2)
    assert sink[15, :2].all() and sink[15, 13:].all() and not sink[15, 5]
    bb = A.bigbird_mask(L, 3, n_global=1, n_random=2, seed=1)
    assert bb.shape == (L, L) and bb[0].all()
    assert 0 < A.mask_density(w) < A.mask_density(A.causal_mask(L)) <= 1


def test_receptive_field_grows_with_depth():
    m = A.sliding_window_mask(32, 4)
    r1 = A.receptive_field(m, 1)
    r3 = A.receptive_field(m, 3)
    assert r1[31].sum() == 4
    assert r3[31].sum() == 1 + 3 * 3  # chaque couche recule de window - 1 positions


# ------------------------------------------------------------------ attention linéaire

def test_linear_attention_matches_quadratic_form():
    Q, K, V = _qkv()
    for causal in (False, True):
        lin = A.linear_attention(Q, K, V, causal=causal)
        quad = A.kernel_attention_quadratic(Q, K, V, A.elu_feature_map, causal=causal)
        assert torch.allclose(lin, quad, atol=1e-4)


def test_performer_approximates_softmax_attention():
    g = torch.Generator().manual_seed(0)
    Q, K, V = (0.5 * torch.randn(1, 1, 64, 16, generator=g) for _ in range(3))
    exact = A.softmax_attention(Q, K, V)
    errs = []
    for m in (16, 512):
        W = A.make_random_features(16, m, generator=torch.Generator().manual_seed(1))
        approx = A.linear_attention(Q, K, V, A.performer_feature_map(W))
        errs.append((approx - exact).abs().mean().item())
    assert errs[1] < errs[0] and errs[1] < 0.05


# ------------------------------------------------------------------ FlashAttention

def test_online_softmax():
    x = torch.randn(37)
    assert torch.allclose(A.online_softmax(x, 8), torch.softmax(x, 0), atol=1e-6)


def test_tiled_attention_is_exact_and_skips_tiles():
    Q, K, V = _qkv(L=40)
    assert torch.allclose(A.tiled_attention(Q, K, V, 16, 16), A.softmax_attention(Q, K, V),
                          atol=1e-5)
    out, visited = A.tiled_attention(Q, K, V, 8, 8, causal=True, return_stats=True)
    assert torch.allclose(out, A.softmax_attention(Q, K, V, causal=True), atol=1e-5)
    assert len(visited) == 5 * 6 // 2  # tuiles sous la diagonale seulement
    std, tiled = A.attention_hbm_traffic(4096, 64)
    assert tiled < std


# ------------------------------------------------------------------ cache KV, GQA

def test_kv_cache_bytes():
    # GPT-2 small : 12 couches, 12 têtes de 64, 1024 jetons, fp16 -> 36 Mio
    assert A.kv_cache_bytes(12, 12, 64, 1024) == 2 * 12 * 12 * 64 * 1024 * 2


@pytest.mark.parametrize("n_kv", [4, 2, 1])
def test_tiny_decoder_cache_equivalence(n_kv):
    torch.manual_seed(0)
    model = A.TinyDecoder(50, d_model=32, n_heads=4, n_kv_heads=n_kv, n_layers=2).eval()
    ids = torch.randint(50, (1, 6))
    a = A.greedy_generate(model, ids, 10, use_cache=True)
    b = A.greedy_generate(model, ids, 10, use_cache=False)
    assert torch.equal(a, b)
    _, caches = model(ids)
    assert caches[0][0].shape == (1, n_kv, 6, 8)


def test_gqa_sdpa_path():
    torch.manual_seed(0)
    att = A.GroupedQueryAttention(32, 8, 2)
    x = torch.randn(2, 7, 32)
    y1, _ = att(x)
    y2, _ = att(x, use_sdpa=True)
    assert torch.allclose(y1, y2, atol=1e-5)
    n_mha = sum(p.numel() for p in A.GroupedQueryAttention(32, 8, 8).parameters())
    n_gqa = sum(p.numel() for p in att.parameters())
    assert n_gqa < n_mha


def test_decoding_flops_cache_is_cheaper():
    assert A.decoding_flops(100, 10, 64, 2, True) < A.decoding_flops(100, 10, 64, 2, False)


# ------------------------------------------------------------------ décodage spéculatif

def test_speculative_greedy_equals_target_greedy():
    torch.manual_seed(0)
    target = A.TinyDecoder(30, d_model=32, n_heads=4, n_layers=2).eval()
    draft = A.TinyDecoder(30, d_model=16, n_heads=2, n_layers=1).eval()
    tf = lambda ids: target(ids)[0]
    df = lambda ids: draft(ids)[0]
    ids = torch.randint(30, (1, 5))
    ref = A.greedy_generate(target, ids, 20, use_cache=False)
    out, stats = A.speculative_generate(tf, df, ids, max_new_tokens=20, gamma=3)
    assert torch.equal(out, ref)
    assert sum(a + 1 for a in stats["accepted"]) >= 20
    # brouillon = cible : tout est accepté
    out2, stats2 = A.speculative_generate(tf, tf, ids, max_new_tokens=20, gamma=3)
    assert torch.equal(out2, ref) and all(a == 3 for a in stats2["accepted"][:-1])


def test_speculative_sampling_preserves_target_distribution():
    p = torch.tensor([0.5, 0.3, 0.15, 0.05])
    q = torch.tensor([0.1, 0.2, 0.3, 0.4])
    tf = lambda ids: torch.log(p).expand(1, ids.shape[1], 4)
    df = lambda ids: torch.log(q).expand(1, ids.shape[1], 4)
    g = torch.Generator().manual_seed(0)
    firsts = []
    for _ in range(3000):
        out, _ = A.speculative_generate(tf, df, torch.zeros(1, 1, dtype=torch.long), 1, gamma=2,
                                        temperature=1.0, generator=g)
        firsts.append(out[0, 1].item())
    freq = np.bincount(firsts, minlength=4) / len(firsts)
    assert np.abs(freq - p.numpy()).max() < 0.03
    assert math.isclose(A.acceptance_rate(p, q).item(), 0.1 + 0.2 + 0.15 + 0.05, rel_tol=1e-5)
    r = A.residual_distribution(p, q)
    assert torch.allclose(r.sum(), torch.tensor(1.0)) and r[3] == 0


def test_speedup_formulas():
    assert A.expected_tokens_per_round(0.0, 4) == pytest.approx(1.0)
    assert A.expected_tokens_per_round(1.0, 4) == pytest.approx(5.0)
    assert A.expected_tokens_per_round(0.5, 1) == pytest.approx(1.5)
    assert A.speculative_speedup(0.8, 4, 0.0) > A.speculative_speedup(0.8, 4, 0.2)


# ------------------------------------------------------------------ mélange d'experts

def test_router_and_load_loss():
    torch.manual_seed(0)
    r = A.TopKRouter(8, 4, k=2)
    idx, w, probs, logits = r(torch.randn(10, 8))
    assert idx.shape == (10, 2) and torch.allclose(w.sum(-1), torch.ones(10))
    uniform = torch.full((8, 4), 0.25)
    idx_u = torch.tensor([[0], [1], [2], [3], [0], [1], [2], [3]])
    assert A.load_balancing_loss(uniform, idx_u, 4).item() == pytest.approx(1.0)
    collapsed = torch.zeros(8, 4)
    collapsed[:, 0] = 1
    assert A.load_balancing_loss(collapsed, torch.zeros(8, 1, dtype=torch.long), 4).item() == \
        pytest.approx(4.0)
    assert A.router_z_loss(logits) > 0


def test_moe_layer_single_expert_equals_ffn_and_capacity():
    torch.manual_seed(0)
    moe = A.MoELayer(8, 16, n_experts=1, k=1)
    x = torch.randn(3, 5, 8)
    y, aux = moe(x)
    assert torch.allclose(y, moe.experts[0](x), atol=1e-6)
    moe4 = A.MoELayer(8, 16, n_experts=4, k=2, capacity_factor=0.5)
    y4, aux4 = moe4(x)
    assert y4.shape == x.shape and aux4["counts"].sum() == 15 * 2 and aux4["dropped"] > 0
    y4.sum().backward()
    assert moe4.router.gate.weight.grad is not None
    total, active = A.moe_param_counts(8, 16, 4, 2)
    assert total > active


def test_batched_moe_matches_loop_moe():
    torch.manual_seed(0)
    loop = A.MoELayer(8, 16, n_experts=4, k=2)
    bat = A.BatchedMoELayer(8, 16, n_experts=4, k=2, capacity_factor=10.0)
    bat.router.load_state_dict(loop.router.state_dict())
    with torch.no_grad():
        for e, ex in enumerate(loop.experts):
            bat.w1[e] = ex.net[0].weight.T
            bat.b1[e, 0] = ex.net[0].bias
            bat.w2[e] = ex.net[2].weight.T
            bat.b2[e, 0] = ex.net[2].bias
    x = torch.randn(3, 7, 8)
    y1, a1 = loop(x)
    y2, a2 = bat(x)
    assert torch.allclose(y1, y2, atol=1e-5) and a2["dropped"] == 0
    assert torch.equal(a1["counts"], a2["counts"])
    small = A.BatchedMoELayer(8, 16, n_experts=4, k=1, capacity_factor=0.5)
    y3, a3 = small(x)
    assert a3["dropped"] > 0 and y3.shape == x.shape
    y3.sum().backward()
    assert small.w1.grad is not None and small.router.gate.weight.grad is not None


# ------------------------------------------------------------------ LoRA

def test_lora_inject_merge():
    torch.manual_seed(0)
    model = nn.Sequential()
    model.add_module("q_proj", nn.Linear(16, 16))
    model.add_module("act", nn.ReLU())
    model.add_module("v_proj", nn.Linear(16, 4))
    x = torch.randn(5, 16)
    y0 = model(x)
    names = A.inject_lora(model, ("q_proj", "v_proj"), r=2, alpha=4)
    assert names == ["q_proj", "v_proj"]
    assert torch.allclose(model(x), y0)  # B = 0 au départ
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_train == A.lora_param_count(16, 16, 2) + A.lora_param_count(16, 4, 2)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, A.LoRALinear):
                m.lora_B.normal_()
    y1 = model(x)
    A.merge_lora(model)
    assert isinstance(model.q_proj, nn.Linear)
    assert torch.allclose(model(x), y1, atol=1e-5)


# ------------------------------------------------------------------ empaquetage

def test_packing():
    seqs = [[1] * 5, [2] * 3, [3] * 7, [4] * 2, [5] * 1]
    pk = A.pack_sequences(seqs, block_size=8)
    assert pk["input_ids"].shape[1] == 8
    assert (pk["doc_ids"] >= 0).sum() == 18
    ids, mask = A.pad_batch(seqs)
    assert A.token_efficiency(mask) == pytest.approx(18 / 35)
    assert A.token_efficiency(pk["doc_ids"]) > A.token_efficiency(mask)
    m = A.packed_causal_mask(pk["doc_ids"])
    d = pk["doc_ids"]
    for b in range(d.shape[0]):
        for i in range(8):
            for j in range(8):
                if d[b, i] >= 0 and d[b, j] >= 0:
                    assert m[b, i, j] == (j <= i and d[b, i] == d[b, j])
    assert (pk["position_ids"][pk["doc_ids"] == 2] == torch.arange(7)).all()
    with pytest.raises(ValueError):
        A.pack_sequences([[1] * 9], 8)


# ------------------------------------------------------------------ parallélisme

def test_zero_memory_and_pipeline():
    n = 1e9
    assert A.zero_memory_per_gpu(n, 8, 0) == 16e9
    assert A.zero_memory_per_gpu(n, 8, 3) == pytest.approx(2e9)
    assert A.zero_memory_per_gpu(n, 8, 1) > A.zero_memory_per_gpu(n, 8, 2)
    for sched in ("gpipe", "1f1b"):
        ev = A.pipeline_schedule(4, 8, sched)
        assert len(ev) == 2 * 4 * 8
        # pas de chevauchement sur un même étage
        for s in range(4):
            spans = sorted((e[1], e[1] + e[2]) for e in ev if e[0] == s)
            assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    gp = max(e[1] + e[2] for e in A.pipeline_schedule(4, 8, "gpipe"))
    assert gp == (8 + 4 - 1) * 3  # (m + p - 1) x (tf + tb)
    assert A.pipeline_bubble_fraction(4, 8) == pytest.approx(3 / 11)


def test_benchmark_cpu():
    t = A.benchmark(lambda: torch.randn(50, 50) @ torch.randn(50, 50), repeat=3)
    assert t > 0
    assert math.isnan(A.peak_memory(lambda: None, "cpu"))
