"""Tests rapides du module homl.ch15_transformers (chapitre 15), sur CPU."""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from homl import ch15_transformers as T

torch.set_num_threads(2)


def test_sdpa_matches_pytorch_and_rows_sum_to_one():
    g = torch.Generator().manual_seed(0)
    Q, K, V = (torch.randn(2, 3, 5, 8, generator=g) for _ in range(3))
    out, w = T.scaled_dot_product_attention(Q, K, V)
    ref = F.scaled_dot_product_attention(Q, K, V)
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.allclose(w.sum(-1), torch.ones(2, 3, 5), atol=1e-6)
    # masque causal : équivalent à is_causal=True, et poids nuls dans le futur
    out_c, w_c = T.scaled_dot_product_attention(Q, K, V, mask=T.causal_mask(5))
    ref_c = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    assert torch.allclose(out_c, ref_c, atol=1e-5)
    assert torch.all(w_c[..., 0, 1:] == 0)


def test_masks():
    m = T.causal_mask(4)
    assert m.dtype == torch.bool and m.sum() == 6 and not m.diagonal().any()
    ids = torch.tensor([[5, 6, 0, 0], [7, 0, 0, 0]])
    assert T.padding_mask(ids).tolist() == [[False, False, True, True], [False, True, True, True]]


def test_mha_matches_torch_with_masks():
    torch.manual_seed(0)
    ref = nn.MultiheadAttention(16, 4, dropout=0.0, batch_first=True)
    mine = T.MultiheadAttention(16, 4, dropout=0.0).load_from_torch(ref)
    q, kv = torch.randn(2, 5, 16), torch.randn(2, 7, 16)
    kpm = torch.zeros(2, 7, dtype=torch.bool)
    kpm[1, 5:] = True
    out, w = mine(q, kv, kv, key_padding_mask=kpm)
    out_ref, w_ref = ref(q, kv, kv, key_padding_mask=kpm, average_attn_weights=False)
    assert out.shape == (2, 5, 16) and w.shape == (2, 4, 5, 7)
    assert torch.allclose(out, out_ref, atol=1e-5)
    assert torch.allclose(w, w_ref, atol=1e-5)
    assert torch.all(w[1, :, :, 5:] == 0)
    x = torch.randn(2, 6, 16)
    cm = T.causal_mask(6)
    o1, _ = mine(x, x, x, attn_mask=cm)
    o2, _ = ref(x, x, x, attn_mask=cm)
    assert torch.allclose(o1, o2, atol=1e-5)


def test_encoder_and_decoder_layers_match_torch():
    torch.manual_seed(1)
    ref_e = nn.TransformerEncoderLayer(16, 4, 32, dropout=0.0, batch_first=True).eval()
    mine_e = T.TransformerEncoderLayer(16, 4, 32, dropout=0.0).load_from_torch(ref_e).eval()
    x = torch.randn(3, 6, 16)
    assert torch.allclose(mine_e(x), ref_e(x), atol=1e-5)
    ref_d = nn.TransformerDecoderLayer(16, 4, 32, dropout=0.0, batch_first=True).eval()
    mine_d = T.TransformerDecoderLayer(16, 4, 32, dropout=0.0).load_from_torch(ref_d).eval()
    tgt, mem = torch.randn(3, 4, 16), torch.randn(3, 6, 16)
    cm = T.causal_mask(4)
    assert torch.allclose(mine_d(tgt, mem, tgt_mask=cm), ref_d(tgt, mem, tgt_mask=cm), atol=1e-5)
    assert mine_d.last_cross_attn.shape == (3, 4, 4, 6)


def test_prenorm_and_stack_shapes():
    layer = T.TransformerEncoderLayer(8, 2, 16, dropout=0.0, norm_first=True)
    enc = T.TransformerEncoder(layer, 3, norm=nn.LayerNorm(8))
    assert len(enc.layers) == 3 and enc.layers[0] is not enc.layers[1]
    assert enc(torch.randn(2, 5, 8)).shape == (2, 5, 8)


def test_sinusoidal_encoding_properties():
    pe = T.sinusoidal_encoding(50, 16)
    assert pe.shape == (50, 16)
    assert np.allclose(pe[0, 0::2], 0) and np.allclose(pe[0, 1::2], 1)
    assert np.all(np.abs(pe) <= 1)
    # le produit scalaire ne dépend que de l'écart entre positions
    assert pe[3] @ pe[7] == pytest.approx(pe[20] @ pe[24])
    mod = T.SinusoidalPositionalEncoding(50, 16, dropout=0.0)
    x = torch.zeros(2, 10, 16)
    assert torch.allclose(mod(x)[0], torch.tensor(pe[:10], dtype=torch.float32))
    pos = T.PositionalEmbedding(50, 16, dropout=0.0)
    assert pos(x).shape == (2, 10, 16)


def test_attention_without_positions_is_permutation_equivariant():
    torch.manual_seed(0)
    layer = T.TransformerEncoderLayer(8, 2, 16, dropout=0.0).eval()
    x = torch.randn(1, 5, 8)
    perm = torch.tensor([3, 0, 4, 1, 2])
    assert torch.allclose(layer(x)[:, perm], layer(x[:, perm]), atol=1e-5)


def test_seq2seq_and_minigpt_forward_and_causality():
    torch.manual_seed(0)
    src, tgt_in, tgt_out = T.make_reverse_batch(4, max_len=6)
    assert src.shape == tgt_in.shape == tgt_out.shape == (4, 7)
    b = 0
    n = int((src[b] == T.EOS).nonzero())
    assert tgt_out[b, :n].tolist() == src[b, :n].flip(0).tolist()
    assert tgt_in[b, 0] == T.SOS and tgt_in[b, 1:n + 1].tolist() == tgt_out[b, :n].tolist()
    for use_torch in (False, True):
        model = T.Seq2SeqTransformer(13, 20, d_model=16, nhead=2, num_layers=1,
                                     dim_feedforward=32, use_torch=use_torch)
        assert model(src, tgt_in).shape == (4, 7, 13)
        out = T.greedy_decode(model, src, max_new_tokens=5)
        assert out.shape[0] == 4 and out[:, 0].eq(T.SOS).all()
    gpt = T.MiniGPT(20, 16, d_model=16, nhead=2, num_layers=1, dim_feedforward=32).eval()
    ids = torch.randint(20, (1, 8))
    ids2 = ids.clone()
    ids2[0, 5:] = (ids2[0, 5:] + 1) % 20
    # modifier le futur ne change pas les sorties du passé
    assert torch.allclose(gpt(ids)[0, :5], gpt(ids2)[0, :5], atol=1e-5)


def test_toy_training_learns_quickly():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    model = T.Seq2SeqTransformer(13, 12, d_model=32, nhead=2, num_layers=1,
                                 dim_feedforward=64, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        src, tgt_in, tgt_out = T.make_reverse_batch(64, max_len=5, generator=g)
        loss = F.cross_entropy(model(src, tgt_in).transpose(1, 2), tgt_out, ignore_index=T.PAD)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-10:]) < 0.6 * np.mean(losses[:5])


def test_top_k_top_p_and_sampling():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    k2 = T.top_k_filter(logits, 2)
    assert torch.isinf(k2[2:]).all() and torch.isfinite(k2[:2]).all()
    ties = torch.tensor([3.0, 1.0, 1.0, 1.0, 1.0])
    assert (T.top_k_filter(ties, 2) > float("-inf")).sum() == 2   # égalités : exactement k
    p = T.filtered_probas(logits, top_p=0.75)
    assert torch.allclose(p, torch.tensor([0.625, 0.375, 0.0, 0.0]), atol=1e-6)
    p = T.filtered_probas(logits, top_p=0.8)  # 0,5 + 0,3 = 0,8 suffit exactement
    assert (p > 0).sum() == 2
    p = T.filtered_probas(logits, top_p=0.1)  # le plus probable est toujours gardé
    assert p.argmax() == 0 and p[0] == 1
    # la température aplatit ou accentue
    assert T.filtered_probas(logits, temperature=5.0).max() < 0.5 < \
        T.filtered_probas(logits, temperature=0.3).max()
    g = torch.Generator().manual_seed(0)
    draws = torch.stack([T.sample_next_token(logits, top_k=2, generator=g) for _ in range(300)])
    assert set(draws.tolist()) <= {0, 1}
    assert T.sample_next_token(logits, greedy=True) == 0
    # lots : forme conservée
    batch = torch.randn(3, 7)
    assert T.sample_next_token(batch, top_p=0.9, generator=g).shape == (3,)


def test_generate_and_beam_search_on_toy_markov_chain():
    # chaîne de Markov : 0 -> 1 (0,6) ou 2 (0,4) ; 1 -> 3 (0,5) ou 4 (0,5) ; 2 -> 3 (1,0)
    P = torch.full((5, 5), 1e-9)
    P[0, 1], P[0, 2] = 0.6, 0.4
    P[1, 3], P[1, 4] = 0.5, 0.5
    P[2, 3] = 1.0
    P[3, 3] = P[4, 4] = 1.0
    lp = lambda ids: torch.log(P[ids[-1]])
    beams = T.beam_search(lp, [0], beam_width=2, max_new_tokens=2)
    assert beams[0][0] == [0, 2, 3]  # 0,4 > 0,6 x 0,5 : le glouton se serait trompé
    greedy = T.generate_from_lm(lambda ids: torch.log(P[ids[0, -1]]), [0], max_new_tokens=2,
                                greedy=True)
    assert greedy[:2] == [0, 1]


def test_mlm_mask_proportions():
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(5, 1000, (200, 100), generator=g)
    special = torch.zeros_like(ids, dtype=torch.bool)
    special[:, 0] = True
    inputs, labels = T.mlm_mask(ids, mask_token_id=3, vocab_size=1000, special_mask=special,
                                generator=g)
    sel = labels != -100
    assert not sel[:, 0].any()
    assert sel.float().mean().item() == pytest.approx(0.15 * 0.99, abs=0.01)
    masked = (inputs == 3) & sel
    kept = (inputs == ids) & sel
    assert masked.sum() / sel.sum() == pytest.approx(0.8, abs=0.03)
    assert kept.sum() / sel.sum() == pytest.approx(0.1, abs=0.03)
    assert torch.equal(labels[sel], ids[sel])


def test_temperature_and_distillation():
    # exemple du livre : 72 % / 27 % / 0,5 % -> environ 60 / 36 / 5 % à T = 2
    p = np.array([0.72, 0.27, 0.005])
    q = T.softmax_with_temperature(np.log(p), 2.0)
    assert np.allclose(q, np.sqrt(p) / np.sqrt(p).sum())
    assert q[2] > 0.04
    t = torch.randn(4, 10)
    assert T.distillation_loss(t, t).item() == pytest.approx(0.0, abs=1e-6)
    assert T.distillation_loss(torch.randn(4, 10), t).item() > 0


def test_mean_pooling_and_cosine():
    h = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [100.0, 100.0]]])
    m = torch.tensor([[1, 1, 0]])
    assert torch.allclose(T.mean_pooling(h, m), torch.tensor([[2.0, 1.0]]))
    A = torch.tensor([[1.0, 0.0], [0.0, 2.0], [-3.0, 0.0]])
    S = T.cosine_similarity_matrix(A)
    assert torch.allclose(S, torch.tensor([[1.0, 0, -1], [0, 1, 0], [-1, 0, 1]]), atol=1e-6)


def test_sequence_log_probas_and_dpo():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7)
    ids = torch.randint(7, (2, 5))
    lp = T.next_token_log_probas(logits, ids)
    ce = -F.cross_entropy(logits[:, :-1].permute(0, 2, 1), ids[:, 1:], reduction="none")
    assert torch.allclose(lp, ce, atol=1e-5)
    am = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    s = T.sequence_log_probas(logits, ids, am)
    assert torch.allclose(s, torch.stack([lp[0].sum(), lp[1, :2].sum()]), atol=1e-5)
    z = torch.zeros(3)
    assert T.dpo_loss(z, z, z, z).item() == pytest.approx(math.log(2))
    assert T.dpo_loss(z + 5, z, z, z, beta=0.5) < T.dpo_loss(z, z + 5, z, z, beta=0.5)


def test_lora_linear():
    torch.manual_seed(0)
    base = nn.Linear(10, 6)
    lora = T.LoRALinear(base, r=2, alpha=4)
    x = torch.randn(3, 10)
    assert torch.allclose(lora(x), base(x))  # B = 0 au départ
    trainable = [n for n, p in lora.named_parameters() if p.requires_grad]
    assert sorted(trainable) == ["lora_A", "lora_B"]
    with torch.no_grad():
        lora.lora_B.normal_()
    merged = x @ lora.merged_weight().T + base.bias
    assert torch.allclose(lora(x), merged, atol=1e-5)
