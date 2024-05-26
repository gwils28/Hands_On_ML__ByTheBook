"""Tests rapides du module homl.ch13_sequences (chapitre 13), sur CPU."""

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from homl import ch13_sequences as S

torch.set_num_threads(2)


def test_metrics_and_naive():
    s = pd.Series([10.0, 12.0, 11.0, 13.0])
    assert S.naive_forecast(s, 1).tolist()[1:] == [10.0, 12.0, 11.0]
    assert S.mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert S.mape([10, 20], [11, 18]) == pytest.approx(0.1)
    assert S.mae(s, S.naive_forecast(s, 1)) == pytest.approx(5 / 3)  # NaN ignoré
    assert S.difference([3, 5, 7, 9, 11]).tolist() == [2, 2, 2, 2]
    assert S.difference([1, 4, 9, 16, 25, 36], order=2).tolist() == [2, 2, 2, 2]


def test_timeseries_dataset_like_book():
    series = torch.arange(6).reshape(-1, 1)
    ds = S.TimeSeriesDataset(series, 3)
    pairs = [(w.ravel().tolist(), t.tolist()) for w, t in ds]
    assert pairs == [([0, 1, 2], [3]), ([1, 2, 3], [4]), ([2, 3, 4], [5])]


@pytest.mark.parametrize("horizon,seq2seq", [(1, False), (4, False), (4, True)])
def test_make_windows_matches_datasets(horizon, seq2seq):
    torch.manual_seed(0)
    series = torch.randn(30, 3)
    X, Y = S.make_windows(series, 7, horizon=horizon, seq2seq=seq2seq)
    if seq2seq:
        ds = S.Seq2SeqDataset(series, 7, horizon=horizon)
    elif horizon == 1:
        ds = S.MulvarTimeSeriesDataset(series, 7, n_targets=1)
    else:
        ds = S.ForecastAheadDataset(series, 7, horizon=horizon)
    assert len(ds) == len(X)
    for i in [0, 5, len(ds) - 1]:
        w, t = ds[i]
        assert torch.equal(X[i], w)
        assert torch.allclose(Y[i], t.reshape(Y[i].shape))


def test_make_windows_two_targets():
    series = torch.arange(20.0).reshape(10, 2)  # col 0 pair, col 1 impair
    X, Y = S.make_windows(series, 3, horizon=2, target_cols=(0, 1))
    assert Y[0].tolist() == [6.0, 8.0, 7.0, 9.0]  # 2 pas de col 0, puis 2 pas de col 1
    X, Y = S.make_windows(series, 3, horizon=2, target_cols=(0, 1), seq2seq=True)
    assert Y.shape == (6, 3, 4)
    assert Y[0, 0].tolist() == [2.0, 4.0, 3.0, 5.0]


def test_cells_match_pytorch():
    torch.manual_seed(1)
    X = torch.randn(4, 9, 3)
    for TorchCell, Manual, Seq in [(nn.RNNCell, S.SimpleRNNCell, nn.RNN),
                                   (nn.LSTMCell, S.LSTMCellManual, nn.LSTM),
                                   (nn.GRUCell, S.GRUCellManual, nn.GRU)]:
        tc = TorchCell(3, 5)
        mine = S.ManualRNN(Manual.from_torch(tc))
        out, _ = mine(X)
        seq = Seq(3, 5, batch_first=True)
        with torch.no_grad():
            seq.weight_ih_l0.copy_(tc.weight_ih)
            seq.weight_hh_l0.copy_(tc.weight_hh)
            seq.bias_ih_l0.copy_(tc.bias_ih)
            seq.bias_hh_l0.copy_(tc.bias_hh)
        ref, _ = seq(X)
        assert torch.allclose(out, ref, atol=1e-5), Manual.__name__


def test_gates_shapes_and_ranges():
    cell = S.LSTMCellManual(2, 4)
    out, (h, c), gates = S.ManualRNN(cell)(torch.randn(3, 6, 2), return_gates=True)
    assert out.shape == (3, 6, 4) and torch.allclose(out[:, -1], h)
    for k in "ifo":
        assert gates[k].shape == (3, 6, 4)
        assert gates[k].min() >= 0 and gates[k].max() <= 1
    gru = S.GRUCellManual(2, 4, reset_after=False)
    _, _, g = S.ManualRNN(gru)(torch.randn(3, 6, 2), return_gates=True)
    assert set(g) == {"r", "z", "g"}


def test_models_shapes():
    X = torch.randn(5, 12, 3)
    for cell in ["rnn", "lstm", "gru", "manual", "manual_ln", "manual_lstm", "manual_gru"]:
        assert S.RecurrentRegressor(3, 8, 2, cell=cell)(X).shape == (5, 2)
    assert S.RecurrentRegressor(3, 8, 14, num_layers=2, seq2seq=True)(X).shape == (5, 12, 14)
    assert S.WavenetModel(3, 8, 14)(X).shape == (5, 12, 14)
    assert S.DownsamplingModel(3, 8, 14)(X).shape == (5, 5, 14)  # (12 - 4) // 2 + 1


def test_causal_conv_does_not_peek():
    torch.manual_seed(0)
    model = S.WavenetModel(1, 4, 1, dilations=(1, 2, 4))
    X = torch.randn(1, 20, 1)
    X2 = X.clone()
    X2[0, 10:] += 5.0  # on modifie le futur à partir de t = 10
    y1, y2 = model(X), model(X2)
    assert torch.allclose(y1[0, :10], y2[0, :10])
    assert not torch.allclose(y1[0, 10:], y2[0, 10:])


def test_receptive_field():
    assert S.receptive_field(2, (1, 2, 4, 8)) == 16
    assert S.receptive_field(2, (1, 2, 4, 8) * 2) == 31
    assert S.receptive_field(2, [2 ** k for k in range(10)]) == 1024
    lv = S.conv_dependencies(15, (1, 2, 4, 8))
    assert lv[-1] == set(range(16))


def test_fit_learns_linear_series():
    torch.manual_seed(0)
    t = torch.arange(300.0)
    series = (torch.sin(t * 2 * np.pi / 7) * 0.3 + 0.5)[:, None]
    X, Y = S.make_windows(series, 14)
    model = nn.Sequential(nn.Flatten(), nn.Linear(14, 1))
    hist = S.fit(model, (X[:200], Y[:200]), (X[200:], Y[200:]), n_epochs=60, lr=0.01,
                 patience=20)
    assert hist["best"] < 0.02


def test_autoregressive_forecast_shape():
    model = S.RecurrentRegressor(1, 4, 1)
    y = S.autoregressive_forecast(model, torch.randn(10, 1), 5)
    assert y.shape == (5,)


def test_drawing_to_sequence():
    drawing = [[[0, 255], [0, 51]], [[10, 20, 30], [5, 5, 5]]]
    seq = S.drawing_to_sequence(drawing)
    assert seq.shape == (5, 3)
    assert np.allclose(seq[:2, 2], [0, 1]) and np.allclose(seq[2:, 2], [0, 0.5, 1])
    assert seq[1, 0] == pytest.approx(1.0) and seq[1, 1] == pytest.approx(0.2)
