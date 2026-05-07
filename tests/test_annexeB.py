"""Tests rapides du module homl.annexeB_quantification (annexe B), sur CPU."""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from homl import annexeB_quantification as Q

torch.set_num_threads(2)

SMALL = [Q.FP16, Q.BF16, Q.FP8_E4M3, Q.FP8_E5M2]


# ----------------------------------------------------------------- formats flottants
def test_decode_fp32_known_values():
    assert Q.decode(0x3F800000, Q.FP32) == (1.0, "normal")
    assert Q.decode(0xC0000000, Q.FP32) == (-2.0, "normal")
    assert Q.decode(0x00000001, Q.FP32)[0] == pytest.approx(2.0 ** -149)
    assert Q.decode(0x00000001, Q.FP32)[1] == "subnormal"
    assert Q.decode(0x7F800000, Q.FP32) == (math.inf, "inf")
    assert Q.decode(0x7FC00000, Q.FP32)[1] == "nan"
    assert Q.decode(0x80000000, Q.FP32)[1] == "zero"


@pytest.mark.parametrize("fmt", SMALL)
def test_decode_all_codes_matches_torch(fmt):
    codes = torch.arange(2 ** fmt.n_bits, dtype=torch.int64)
    view = torch.int16 if fmt.n_bits == 16 else torch.uint8
    raw = codes.to(torch.int32).to(view) if fmt.n_bits == 16 else codes.to(torch.uint8)
    ref = raw.view(fmt.torch_dtype).double().numpy()
    vals, _ = Q.decode(codes.numpy(), fmt)
    nan = np.isnan(ref)
    assert np.array_equal(nan, np.isnan(vals))
    assert np.array_equal(ref[~nan], vals[~nan])


@pytest.mark.parametrize("fmt", [Q.FP32] + SMALL)
def test_round_and_encode_match_torch(fmt):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(3000) * np.exp2(rng.uniform(-30, 20, 3000))
    x = np.concatenate([x, [0.0, -0.0, 1.0, fmt.min_subnormal, fmt.max_finite,
                            fmt.min_subnormal / 2, 3 * fmt.min_subnormal / 4]])
    ref = torch.as_tensor(x).to(fmt.torch_dtype).double().numpy()
    mine = Q.round_to_format(x, fmt)
    nan = np.isnan(ref)
    assert np.array_equal(nan, np.isnan(mine))
    assert np.array_equal(ref[~nan], mine[~nan])
    ok = ~nan
    assert np.array_equal(Q.encode(x[ok], fmt), Q.torch_bits(x[ok], fmt))


def test_format_constants():
    assert Q.FP16.max_finite == 65504
    assert Q.FP16.min_subnormal == pytest.approx(5.96e-8, rel=1e-3)
    assert Q.FP8_E4M3.max_finite == 448
    assert Q.FP8_E5M2.max_finite == 57344
    assert Q.BF16.max_finite == pytest.approx(3.39e38, rel=1e-2)
    assert Q.FP32.min_subnormal == pytest.approx(1.4e-45, rel=1e-2)
    assert Q.bits_string(0x3C00, Q.FP16) == "0 01111 0000000000"
    assert Q.ulp(1.0, Q.FP16) == 2 ** -10


def test_absorption_bf16_vs_fp16():
    # 123 + 0,045 : bf16 ignore la mise à jour, fp16 avance un peu
    assert Q.round_to_format(123 + 0.045, Q.BF16) == 123
    assert Q.round_to_format(123 + 0.045, Q.FP16) == 123.0625


# ----------------------------------------------------------------- empaquetage
def test_pack_int4_roundtrip():
    q = torch.randint(-8, 8, (101,))
    p = Q.pack_int4(q)
    assert p.dtype == torch.uint8 and p.numel() == 51
    assert torch.equal(Q.unpack_int4(p, 101).long(), q)


def test_pack_ternary_book_example():
    assert int(Q.pack_ternary([1, -1, 0, 1, 0])[0]) == 178
    t = torch.randint(-1, 2, (37,))
    assert torch.equal(Q.unpack_ternary(Q.pack_ternary(t), 37).long(), t)


# ----------------------------------------------------------------- quantification linéaire
def test_affine_matches_book_and_torch():
    w = torch.tensor([0.1, -0.1, 0.6, 0.0])
    s, z = Q.affine_qparams(w.min(), w.max(), 8)
    q = Q.quantize_affine(w, s, z)
    assert q.tolist() == [72, 0, 255, 36]
    ref = torch.quantize_per_tensor(w, float(s), int(z), torch.quint8)
    assert torch.equal(ref.int_repr().long(), q)
    assert Q.dequantize_affine(q, s, z)[3] == 0.0  # zéro exact


def test_symmetric_matches_torch():
    w = torch.tensor([0.0, -0.94, 0.92, 0.93])
    s = Q.symmetric_scale(w, 8)
    q = Q.quantize_symmetric(w, s)
    ref = torch.quantize_per_tensor(w, float(s), 0, torch.qint8)
    assert torch.equal(ref.int_repr().long(), q)
    assert q.abs().max() == 127


def test_granularity_error_ordering():
    torch.manual_seed(0)
    W = torch.randn(64, 256) * torch.logspace(-2, 0, 64)[:, None]  # lignes d'échelles variées
    e_t = Q.mse(W, Q.fake_quantize(W, 4, granularity="tensor"))
    e_c = Q.mse(W, Q.fake_quantize(W, 4, granularity="channel"))
    e_g = Q.mse(W, Q.fake_quantize(W, 4, granularity="group", group_size=32))
    assert e_g < e_c < e_t
    assert Q.fake_quantize(W, 8, "affine", "channel").shape == W.shape
    assert Q.bits_per_weight(4, "group", group_size=64) == 4.25


def test_sqnr_grows_about_6db_per_bit():
    torch.manual_seed(0)
    w = torch.rand(100_000) * 2 - 1
    s6, s8 = (Q.sqnr_db(w, Q.fake_quantize(w, b)) for b in (6, 8))
    assert (s8 - s6) / 2 == pytest.approx(6.02, abs=0.3)


# ----------------------------------------------------------------- NF4
def test_nf4_code_matches_bitsandbytes_table():
    code = Q.normal_float_code()
    ref = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                        0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])
    assert torch.allclose(code, ref, atol=2e-4)


def test_nf4_beats_linear_int4_on_gaussian_weights():
    torch.manual_seed(0)
    w = torch.randn(64 * 512)
    e_nf4 = Q.mse(w, Q.fake_quantize_codebook(w, Q.normal_float_code(), 64))
    e_lin = Q.mse(w, Q.fake_quantize_codebook(w, Q.linear_code(4), 64))
    assert e_nf4 < e_lin
    assert Q.nf4_bits_per_param(64) == 4.5
    assert Q.nf4_bits_per_param(64, True) == pytest.approx(4.127, abs=1e-3)


# ----------------------------------------------------------------- LLM.int8()
def test_llm_int8_handles_outliers():
    torch.manual_seed(0)
    X = torch.randn(32, 128)
    X[:, 7] *= 60  # une dimension aberrante
    W = torch.randn(128, 64) * 0.05
    ref = X @ W
    naive = Q.int8_matmul_vectorwise(X, W)
    mixed, idx = Q.llm_int8_matmul(X, W, threshold=6.0)
    assert 7 in idx.tolist()
    assert (mixed - ref).abs().mean() < 0.2 * (naive - ref).abs().mean()


# ----------------------------------------------------------------- STE et QAT
def test_ste_gradient_is_identity():
    w = torch.randn(5, 3, requires_grad=True)
    Q.fake_quant_ste(w, 4).sum().backward()
    assert torch.allclose(w.grad, torch.ones_like(w))
    layer = Q.QATLinear(3, 2, n_bits=2)
    assert len(torch.unique(layer(torch.eye(3)).detach() - layer.bias.detach(), dim=None)) <= 3 * 2


# ----------------------------------------------------------------- GPTQ et AWQ
def test_gptq_and_awq_beat_rtn():
    torch.manual_seed(0)
    d, k, n = 64, 32, 512
    A = torch.randn(d, d) / d ** 0.5
    X = torch.randn(n, d) @ A + 0.1 * torch.randn(n, d)  # entrées corrélées
    X[:, :4] *= 8  # quelques canaux saillants
    W = torch.randn(k, d) * 0.1
    ref = X @ W.T
    err = lambda Wq: float(((X @ Wq.T - ref) ** 2).mean())
    e_rtn = err(Q.rtn_quantize(W, 3))
    assert err(Q.gptq_quantize(W, X, 3)) < e_rtn
    Wa, alpha, alphas, errs = Q.awq_quantize(W, X, 3, group_size=32)
    assert err(Wa) <= errs[0] + 1e-9 and alpha >= 0


# ----------------------------------------------------------------- facteur d'échelle
def test_dynamic_loss_scaler_matches_gradscaler_logic():
    s = Q.DynamicLossScaler(init_scale=1024, growth_interval=3)
    traj = [s.update(f) for f in [False, False, False, True, False, False, False]]
    assert traj == [1024, 1024, 2048, 1024, 1024, 1024, 2048]
    p = nn.Parameter(torch.ones(3))
    p.grad = torch.tensor([2.0, float("inf"), 4.0])
    assert s.unscale_([p]) is True


# ----------------------------------------------------------------- compressions
def test_low_rank_and_fusions():
    torch.manual_seed(0)
    lin = nn.Linear(20, 30)
    lr = Q.low_rank_linear(lin, 20)  # rang plein : exact
    x = torch.randn(4, 20)
    assert torch.allclose(lr(x), lin(x), atol=1e-5)
    bn = nn.BatchNorm1d(30)
    bn.running_mean.uniform_(-1, 1); bn.running_var.uniform_(0.5, 2)
    bn.weight.data.uniform_(0.5, 1.5); bn.eval()
    assert torch.allclose(Q.fuse_linear_bn(lin, bn)(x), bn(lin(x)), atol=1e-5)
    conv, bn2 = nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8)
    bn2.running_var.uniform_(0.5, 2); bn2.eval()
    xi = torch.randn(2, 3, 9, 9)
    assert torch.allclose(Q.fuse_conv_bn(conv, bn2)(xi), bn2(conv(xi)), atol=1e-5)


def test_model_bytes_and_perplexity():
    m = nn.Linear(10, 10)
    assert Q.model_bytes(m) == 110 * 4
    assert Q.model_bytes(m.half()) == 110 * 2

    class Uniform(nn.Module):
        def forward(self, x):
            return torch.zeros(*x.shape, 50)

    assert Q.perplexity(Uniform(), torch.randint(0, 50, (300,)), seq_len=64) == pytest.approx(50)


def test_mlp_training_smoke():
    torch.manual_seed(0)
    X = torch.randn(256, 8)
    y = (X[:, 0] > 0).long()
    m = Q.make_mlp(8, (16,), 2, linear=Q.QATLinear, n_bits=4)
    Q.train_classifier(m, X, y, n_epochs=20, lr=1e-2)
    assert Q.accuracy(m, X, y) > 0.9
    qm = Q.quantize_model_weights(Q.make_mlp(8, (16,), 2), 4)
    assert len(torch.unique(qm[0].weight[0])) <= 15
