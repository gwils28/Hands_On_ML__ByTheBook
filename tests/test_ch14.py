"""Tests rapides du module homl.ch14_nlp (chapitre 14), sur CPU."""

import math

import numpy as np
import pytest
import torch

from homl import ch14_nlp as N

torch.set_num_threads(2)


def test_char_tokenizer_roundtrip_and_datasets():
    text = "To be, or not to be: that is the question.\n" * 3
    tok = N.CharTokenizer(text)
    assert tok.vocab == sorted(set(text.lower()))
    ids = tok.encode("Hello"[:0] + "to be")
    assert tok.decode(ids) == "to be"
    enc = tok.encode(text)
    ds = N.CharDataset(enc, 10)
    assert len(ds) == len(enc) - 10
    x, y = ds[3]
    assert torch.equal(x[1:], y[:-1]) and torch.equal(y, enc[4:14])
    ds2 = N.CharDataset(enc, 10, stride=7)
    x, y = ds2[len(ds2) - 1]
    assert len(y) == 10
    loader = N.WindowBatcher(enc, 10, batch_size=16, seed=0)
    X, Y = next(iter(loader))
    assert X.shape == Y.shape == (16, 10)
    assert torch.equal(X[:, 1:], Y[:, :-1])


def test_stateful_windows_are_contiguous():
    enc = torch.arange(1000)
    X, Y = N.stateful_windows(enc, batch_size=4, window_length=10)
    assert X.shape[1:] == (4, 10)
    assert torch.equal(Y, X + 1)
    # la ligne i du lot k+1 prolonge la ligne i du lot k
    assert torch.equal(X[1][:, 0], X[0][:, -1] + 1)


def test_temperature_and_filters():
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    p1 = N.softmax_temperature(logits, 1.0)
    assert torch.allclose(p1, torch.softmax(logits, 0))
    assert torch.equal(N.softmax_temperature(logits, 0), torch.tensor([1.0, 0, 0, 0]))
    hot = N.softmax_temperature(logits, 1000.0)
    assert torch.allclose(hot, torch.full((4,), 0.25), atol=1e-3)
    k2 = N.top_k_filter(logits, 2)
    assert torch.isinf(k2[2:]).all() and torch.equal(k2[:2], logits[:2])
    # softmax = [0.644, 0.237, 0.087, 0.032] : noyau p=0,8 -> 2 jetons, p=0,5 -> 1 jeton
    assert torch.isfinite(N.top_p_filter(logits, 0.8)).sum() == 2
    assert torch.isfinite(N.top_p_filter(logits, 0.5)).sum() == 1
    g = torch.Generator().manual_seed(0)
    draws = torch.stack([N.sample_next(logits, top_k=2, generator=g) for _ in range(300)])
    assert set(draws.tolist()) <= {0, 1}
    assert int(N.sample_next(logits, temperature=0)) == 0


def test_simple_bpe_merges_most_frequent_pairs():
    counts = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
    bpe = N.SimpleBPE(n_merges=4).fit(counts=counts)
    # paire la plus fréquente : ('e','s') et ('s','t') à 9 ; départage lexicographique
    assert bpe.merges[0] == ("e", "s")
    assert bpe.merges[1] == ("es", "t")
    assert bpe.tokenize_word("newest")[-1] == "est"
    assert "".join(bpe.tokenize_word("lowest")) == "lowest"
    ids = bpe.encode("low !")
    assert ids[-1] == bpe.unk_id               # '!' absent du corpus
    wp = N.SimpleBPE(n_merges=3, score="wordpiece").fit(counts=counts)
    assert len(wp.merges) == 3


def test_unigram_lm_example_from_book():
    probs = {"them": 0.01, "the": 0.05, "m": 0.02, "t": 0.001, "h": 0.001, "e": 0.001}
    total = N.unigram_word_prob("them", probs)
    # them seul (1 %) + the+m (0,1 %) + segmentations minuscules
    assert total == pytest.approx(0.01 + 0.05 * 0.02, rel=1e-2)
    toks, p = N.unigram_segment("them", probs)
    assert toks == ["them"] and p == pytest.approx(0.01)
    rng = np.random.default_rng(0)
    segs = [tuple(N.unigram_sample_segmentation("them", probs, rng)) for _ in range(2000)]
    frac = segs.count(("the", "m")) / len(segs)
    assert 0.05 < frac < 0.14                  # ~ 0,1 / 1,1 = 9 %


def test_attention_shapes_masks_and_equivalence():
    torch.manual_seed(0)
    B, Lq, Lk, d = 2, 3, 5, 4
    q, k = torch.randn(B, Lq, d), torch.randn(B, Lk, d)
    v = torch.randn(B, Lk, 6)
    out, w = N.dot_product_attention(q, k, v)
    assert out.shape == (B, Lq, 6) and w.shape == (B, Lq, Lk)
    assert torch.allclose(w.sum(-1), torch.ones(B, Lq))
    ref = torch.softmax(q @ k.transpose(1, 2), -1) @ v
    assert torch.allclose(out, ref, atol=1e-6)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    _, wm = N.dot_product_attention(q, k, v, mask)
    assert torch.all(wm[0, :, 3:] == 0)
    lu = N.LuongAttention(d, "general")
    o2, w2 = lu(q, k, mask=mask)
    assert o2.shape == (B, Lq, d)
    ba = N.BahdanauAttention(d, d, attn_dim=8)
    o3, w3 = ba(q, k, v, mask)
    assert o3.shape == (B, Lq, 6) and torch.all(w3[0, :, 3:] == 0)
    assert torch.allclose(w3.sum(-1), torch.ones(B, Lq), atol=1e-6)


def _toy_step_fn():
    """Modèle jouet où le glouton se trompe : 'a' est plus probable au départ mais mène à
    des suites peu probables ; 'b' puis 'c' donne la meilleure phrase."""
    V, SOS, EOS = 5, 0, 1          # jetons : 0 <s>, 1 </s>, 2 a, 3 b, 4 c
    table = {
        (0,): [0, 0, 0.5, 0.4, 0.1],
        (0, 2): [0, 0.3, 0.35, 0.35, 0.0],
        (0, 3): [0, 0.05, 0, 0, 0.95],
        (0, 4): [0, 1.0, 0, 0, 0],
    }

    def step_fn(prefixes):
        rows = []
        for p in prefixes:
            probs = table.get(tuple(p), [0, 1.0, 0, 0, 0])
            rows.append(torch.log(torch.tensor(probs) + 1e-12))
        return torch.stack(rows)

    return step_fn, SOS, EOS


def test_beam_search_beats_greedy():
    step_fn, SOS, EOS = _toy_step_fn()
    g, g_score = N.greedy_decode(step_fn, SOS, EOS, max_length=5)
    assert g[0] == 2
    res, tree = N.beam_search(step_fn, SOS, EOS, beam_width=2, max_length=5, record_tree=True)
    best, lp, _ = res[0]
    assert best == [3, 4, 1]
    assert lp == pytest.approx(math.log(0.4 * 0.95), rel=1e-4)
    assert lp > g_score
    assert len(tree) >= 2 and sum(c["kept"] for c in tree[0]) == 2


def test_bleu_matches_torchmetrics():
    from torchmetrics.text import BLEUScore

    cands = ["the cat is on the mat", "there is a big dog here"]
    refs = [["the cat is on the mat", "a cat is on the mat"],
            ["there is a dog here", "a big dog is here"]]
    ours = N.bleu(cands, refs)
    theirs = BLEUScore(n_gram=4)(cands, refs).item()
    assert ours == pytest.approx(theirs, abs=1e-5)
    assert N.bleu(["a b c d"], [["a b c d"]]) == pytest.approx(1.0)


def test_sampled_softmax_close_to_full_when_many_samples():
    torch.manual_seed(0)
    V, d, n = 50, 8, 64
    W, b = torch.randn(V, d) * 0.3, torch.zeros(V)
    h, y = torch.randn(n, d), torch.randint(0, V, (n,))
    full = torch.nn.functional.cross_entropy(h @ W.T + b, y).item()
    g = torch.Generator().manual_seed(0)
    approx = np.mean([N.sampled_softmax_loss(h, W, b, y, 2000, generator=g).item()
                      for _ in range(5)])
    assert approx == pytest.approx(full, rel=0.05)
    q = N.log_uniform_probs(V)
    assert q.sum().item() == pytest.approx(1.0, abs=1e-5) and q[0] > q[-1]


def test_reber_grammars():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert N.is_reber(N.generate_string(N.REBER_GRAMMAR, rng))
        assert N.is_embedded_reber(N.generate_string(N.EMBEDDED_REBER_GRAMMAR, rng))
    assert N.is_reber("BTXSE") and not N.is_reber("BTXXE")
    strings, labels = N.reber_dataset(400, rng=1)
    assert 0.4 < np.mean(labels) < 0.6
    assert all(N.is_embedded_reber(s) == bool(l) for s, l in zip(strings, labels))


def test_random_dates_format():
    src, tgt = N.random_dates(20, rng=0)
    import datetime
    for s, t in zip(src, tgt):
        d = datetime.datetime.strptime(s, "%B %d, %Y").date()
        assert d.isoformat() == t


def test_fit_runs_on_tiny_problem():
    torch.manual_seed(0)
    X = torch.randn(64, 3)
    y = (X[:, :1] > 0).float()
    model = torch.nn.Linear(3, 1)
    loader = [(X[i:i + 16], y[i:i + 16]) for i in range(0, 64, 16)]
    hist = N.fit(model, loader, 30, torch.optim.Adam(model.parameters(), 0.05),
                 torch.nn.BCEWithLogitsLoss(), valid_loader=loader, verbose=False)
    assert hist["valid_metric"][-1] > 0.9
    pair = N.NmtPair(*(torch.zeros(2, 3) for _ in range(4)))
    assert isinstance(pair.to("cpu"), N.NmtPair)
