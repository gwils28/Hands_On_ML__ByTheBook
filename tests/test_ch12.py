"""Tests rapides du module homl.ch12_cnn (chapitre 12), sur CPU."""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from homl import ch12_cnn as C

torch.set_num_threads(2)  # machine partagée : petits tenseurs, peu de threads suffisent


def test_conv_output_size():
    assert C.conv_output_size(70, 7) == 64
    assert C.conv_output_size(70, 7, stride=2, padding=3) == 35
    assert C.conv_output_size(120, 7, stride=2, padding=3) == 60
    assert C.conv_output_size(28, 3, dilation=2) == 24
    assert C.same_padding(7) == 3


@pytest.mark.parametrize("stride,padding", [(1, 0), (2, 1), (2, 3), (1, "same")])
def test_conv2d_matches_pytorch(stride, padding):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2, 3, 11, 13))
    W = rng.standard_normal((4, 3, 3, 3))
    b = rng.standard_normal(4)
    ref = F.conv2d(torch.tensor(X), torch.tensor(W), torch.tensor(b), stride=stride,
                   padding=1 if padding == "same" else padding).numpy()
    assert np.allclose(C.conv2d_naive(X, W, b, stride, padding), ref, atol=1e-10)
    assert np.allclose(C.conv2d_im2col(X, W, b, stride, padding), ref, atol=1e-10)


def test_conv2d_2d_input_and_dilation():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((9, 9))
    W = rng.standard_normal((3, 3))
    Z = C.conv2d_naive(X, W)
    assert Z.shape == (7, 7)
    ref = F.conv2d(torch.tensor(X)[None, None], torch.tensor(W)[None, None], dilation=2)
    assert np.allclose(C.conv2d_naive(X, W, dilation=2), ref.numpy()[0, 0])
    assert C.dilate_kernel(np.array([[1, 2, 3]]), 4).tolist() == [[1, 0, 0, 0, 2, 0, 0, 0, 3]]


@pytest.mark.parametrize("stride,padding", [(2, 0), (2, 1), (3, 1)])
def test_conv_transpose_matches_pytorch(stride, padding):
    rng = np.random.default_rng(2)
    X = rng.standard_normal((1, 2, 4, 5))
    W = rng.standard_normal((2, 3, 3, 3))
    ref = F.conv_transpose2d(torch.tensor(X), torch.tensor(W), stride=stride,
                             padding=padding).numpy()
    out = C.conv_transpose2d_naive(X, W, stride=stride, padding=padding)
    assert out.shape == ref.shape
    assert np.allclose(out, ref)


def test_pooling_matches_pytorch():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((2, 3, 9, 8))
    Xt = torch.tensor(X)
    assert np.allclose(C.pool2d(X, 2), F.max_pool2d(Xt, 2).numpy())
    assert np.allclose(C.pool2d(X, 3, 2, 1), F.max_pool2d(Xt, 3, 2, 1).numpy())
    assert np.allclose(C.pool2d(X, 2, mode="avg"), F.avg_pool2d(Xt, 2).numpy())
    assert np.allclose(C.global_avg_pool(X), nn.AdaptiveAvgPool2d(1)(Xt).numpy()[..., 0, 0])
    X32 = torch.randn(2, 32, 7, 5)
    out = C.DepthPool(4)(X32)
    assert out.shape == (2, 8, 7, 5)
    assert np.allclose(out.numpy(), C.depth_pool(X32.numpy(), 4))


def test_max_pool_translation_invariance():
    img = np.zeros((4, 4))
    img[0, 0] = img[2, 2] = 1.0
    shifted = np.roll(img, 1, axis=1)  # décalage d'un pixel, dans la même case 2x2
    assert np.array_equal(C.pool2d(img, 2), C.pool2d(shifted, 2))
    shifted2 = np.roll(img, 2, axis=1)  # deux pixels : on change de case
    assert not np.array_equal(C.pool2d(img, 2), C.pool2d(shifted2, 2))


def test_conv_layer_cost_book_example():
    c = C.conv_layer_cost(150, 100, 3, 200, 5)
    assert c["params"] == 15_200
    assert c["mults"] == 225_000_000
    assert c["out_bytes"] == 12_000_000
    assert C.dense_equivalent_params(150, 100, 3, 200) == pytest.approx(1.35e11, rel=0.01)
    assert C.receptive_field([(3, 1), (3, 1)]) == [3, 5]
    assert C.receptive_field([(3, 2), (3, 2), (3, 2)]) == [3, 7, 15]


def test_modules_shapes_and_params():
    x = torch.randn(2, 3, 64, 64)
    inc = C.InceptionModule(3, 8, 4, 16, 2, 4, 4)
    assert inc(x).shape == (2, 32, 64, 64)
    sep = C.SeparableConv2d(16, 32, 3, padding=1)
    n_sep = sum(p.numel() for p in sep.parameters())
    assert n_sep == 16 * 9 + 16 + 16 * 32 + 32
    se = C.SEBlock(32, ratio=8)
    y = se(torch.randn(2, 32, 5, 5))
    assert y.shape == (2, 32, 5, 5) and se.last_scale.shape == (2, 32)
    ru = C.ResidualUnit(8, 16, stride=2)
    assert ru(torch.randn(2, 8, 10, 10)).shape == (2, 16, 5, 5)
    assert C.LeNet5()(torch.randn(3, 1, 28, 28)).shape == (3, 10)
    assert C.fashion_cnn()(torch.randn(2, 1, 28, 28)).shape == (2, 10)


def test_resnet34_matches_torchvision_size():
    mine = C.ResNet34(n_classes=1000)
    ref = torchvision.models.resnet34()
    n_mine = sum(p.numel() for p in mine.parameters())
    n_ref = sum(p.numel() for p in ref.parameters())
    assert n_mine == n_ref  # même architecture, même nombre de paramètres (21,8 M)
    small = C.ResNet34(10, widths=(16, 32, 64, 128), blocks=(1, 1, 1, 1), small_input=True)
    assert small(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_box_iou_giou_ciou_match_torchvision():
    rng = np.random.default_rng(4)
    xy = rng.uniform(0, 50, (6, 2))
    wh = rng.uniform(5, 30, (6, 2))
    A = np.c_[xy, xy + wh]
    B = A[::-1] + rng.uniform(-5, 5, (6, 4)).clip(-2, 2)
    tA, tB = torch.tensor(A), torch.tensor(B)
    assert np.allclose(C.box_iou(A, B), torchvision.ops.box_iou(tA, tB).numpy())
    assert np.allclose(C.generalized_iou(A, B),
                       torchvision.ops.generalized_box_iou(tA, tB).numpy())
    ciou_loss = torchvision.ops.complete_box_iou_loss(tA, tB, reduction="none").numpy()
    assert np.allclose(1 - C.complete_iou(A, B), ciou_loss, atol=1e-6)
    cx = C.box_convert(A, "xyxy", "cxcywh")
    assert np.allclose(C.box_convert(cx, "cxcywh", "xyxy"), A)
    assert np.allclose(C.box_convert(C.box_convert(A, "xyxy", "xywh"), "xywh", "xyxy"), A)


def test_nms_matches_torchvision():
    rng = np.random.default_rng(5)
    xy = rng.uniform(0, 80, (40, 2))
    boxes = np.c_[xy, xy + rng.uniform(10, 40, (40, 2))]
    scores = rng.uniform(0, 1, 40)
    for thr in (0.3, 0.5, 0.7):
        ref = torchvision.ops.nms(torch.tensor(boxes), torch.tensor(scores), thr).numpy()
        assert np.array_equal(C.nms(boxes, scores, thr), ref)


def test_average_precision():
    # détecteur parfait
    p, r = C.precision_recall([0.9, 0.8], [1, 1], 2)
    assert C.average_precision(p, r, "all") == pytest.approx(1.0)
    # exemple : TP, FP, TP sur 2 vérités terrain
    p, r = C.precision_recall([0.9, 0.8, 0.7], [1, 0, 1], 2)
    assert C.average_precision(p, r, "all") == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert C.average_precision(p, r, "11") == pytest.approx((6 * 1 + 5 * 2 / 3) / 11)
    preds = [{"boxes": [[0, 0, 10, 10], [50, 50, 60, 60]], "scores": [0.9, 0.3],
              "labels": [1, 1]}]
    targets = [{"boxes": [[0, 0, 10, 10]], "labels": [1]}]
    m, per = C.mean_average_precision(preds, targets, iou_thresholds=(0.5,))
    assert m == pytest.approx(1.0)
