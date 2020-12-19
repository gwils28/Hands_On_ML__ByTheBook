"""Tests rapides du module homl.annexeA_autodiff (annexe A), comparés à torch.autograd."""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from homl import annexeA_autodiff as A  # noqa: E402


def f_book(x, y):
    return x * x * y + y + 2


# ----------------------------------------------------------------- différences finies

def test_finite_difference_orders():
    f, x0, true = math.exp, 1.0, math.e
    e_fwd = abs(A.finite_difference(f, x0, 1e-3) - true)
    e_cen = abs(A.finite_difference(f, x0, 1e-3, "central") - true)
    assert e_fwd < 2e-3 and e_cen < 1e-6 and e_cen < e_fwd / 100
    with pytest.raises(ValueError):
        A.finite_difference(f, x0, scheme="autre")


def test_numerical_gradient_book_example():
    g = A.numerical_gradient(lambda v: f_book(v[0], v[1]), [3.0, 4.0])
    assert np.allclose(g, [24, 10], atol=1e-5)
    g2 = A.numerical_gradient(lambda v: f_book(v[0], v[1]), [3.0, 4.0], 1e-6, "forward")
    assert np.allclose(g2, [24, 10], atol=1e-3)


# ----------------------------------------------------------------- symbolique

def test_symbolic_derivatives_and_simplify():
    x, y = A.Var("x"), A.Var("y")
    f = x ** 2 * y + y + 2
    dfx, dfy = f.diff("x"), f.diff("y")
    assert dfx.evaluate(x=3, y=4) == 24 and dfy.evaluate(x=3, y=4) == 10
    s = dfx.simplify()
    assert s.tree_size() < dfx.tree_size() and s.evaluate(x=3, y=4) == 24
    g = 5 + x * y
    assert isinstance(g.diff("x").simplify(), A.Var)  # dg/dx se réduit à y


def test_symbolic_transcendental():
    x = A.Var("x")
    e = A.Sin(x) * A.Exp(x) - A.Cos(x)
    d = e.diff("x").simplify()
    x0 = 0.7
    true = math.cos(x0) * math.exp(x0) + math.sin(x0) * math.exp(x0) + math.sin(x0)
    assert math.isclose(d.evaluate(x=x0), true, rel_tol=1e-12)


def test_expression_swell():
    e5, e6 = A.logistic_map_expr(5), A.logistic_map_expr(6)
    assert e6.tree_size() > 2 * e5.tree_size() - 5   # croissance exponentielle
    assert e6.dag_size() - e5.dag_size() == 7   # croissance linéaire si on partage
    assert e6.diff("x").tree_size() > e6.tree_size()


# ----------------------------------------------------------------- nombres duaux

def test_dual_arithmetic():
    a, b = A.Dual(3.0, 1.0), A.Dual(2.0, 5.0)
    p = a * b
    assert (p.a, p.b) == (6.0, 3 * 5 + 1 * 2)
    q = a / b
    assert math.isclose(q.b, (1 * 2 - 3 * 5) / 4)
    assert (2 * a - 1).a == 5.0


def test_dual_derivative_and_gradient():
    val, der = A.dual_derivative(lambda t: f_book(t, 4.0), 3.0)
    assert (val, der) == (42.0, 24.0)
    assert A.dual_gradient(f_book, 3.0, 4.0) == [24.0, 10.0]
    _, d = A.dual_derivative(lambda t: A.tanh(A.exp(t) * A.sin(t)) / (1 + t ** 2), 0.4)
    num = A.finite_difference(lambda t: math.tanh(math.exp(t) * math.sin(t)) / (1 + t * t),
                              0.4, 1e-6, "central")
    assert math.isclose(d, num, rel_tol=1e-7)


def test_dual_power_of_dual_and_second_derivative():
    _, d = A.dual_derivative(lambda t: t ** t, 2.0)   # d/dx x^x = x^x (ln x + 1)
    assert math.isclose(d, 4 * (math.log(2) + 1))
    d2 = A.dual_second_derivative(lambda t: A.sin(t) * t ** 3, 1.3)
    x = 1.3
    true = -math.sin(x) * x ** 3 + 6 * x ** 2 * math.cos(x) + 6 * x * math.sin(x)
    assert math.isclose(d2, true, rel_tol=1e-12)


# ----------------------------------------------------------------- mode inverse vs torch

def test_value_book_example_matches_torch():
    x, y = A.Value(3.0), A.Value(4.0)
    out = f_book(x, y)
    out.backward()
    xt = torch.tensor(3.0, requires_grad=True)
    yt = torch.tensor(4.0, requires_grad=True)
    f_book(xt, yt).backward()
    assert out.data == 42.0
    assert (x.grad, y.grad) == (xt.grad.item(), yt.grad.item()) == (24.0, 10.0)


def test_value_all_ops_match_torch():
    def h(a, b, c):
        return ((a * b - c) ** 2 / (1 + b)).log() + (a - 3 * b).relu() - 2 / c

    vals = (1.5, -0.3, 0.8)
    vs = [A.Value(v) for v in vals]
    out = h(*vs)
    out.backward()
    ts = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in vals]
    ot = h(*ts)
    ot.backward()
    assert math.isclose(out.data, ot.item(), rel_tol=1e-12)
    for v, t in zip(vs, ts):
        assert math.isclose(v.grad, t.grad.item(), rel_tol=1e-10, abs_tol=1e-12)


def test_value_gradients_accumulate_like_torch():
    x = A.Value(2.0)
    y = x * x
    y.backward()
    y.backward()   # deuxième appel : les gradients s'additionnent
    xt = torch.tensor(2.0, requires_grad=True)
    yt = xt * xt
    yt.backward(retain_graph=True)
    yt.backward()
    assert x.grad == xt.grad.item() == 8.0
    y.zero_grad()
    assert x.grad == 0.0


def test_value_gradient_helper_and_mlp():
    assert A.value_gradient(f_book, 3.0, 4.0) == [24.0, 10.0]
    net = A.MLP(2, [4, 1], seed=0)
    assert len(net.parameters()) == 4 * 3 + 5
    out = net([A.Value(0.5), A.Value(-1.0)])
    out.backward()
    assert any(p.grad != 0 for p in net.parameters())


# ----------------------------------------------------------------- dessins

def test_drawings_run():
    x, y = A.Value(3.0, label="x"), A.Value(4.0, label="y")
    out = f_book(x, y)
    out.backward()
    A.draw_value_graph(out, show_grad=True, show_local=True, names={x: "n1"})
    A.draw_expr((5 + A.Var("x") * A.Var("y")).diff("x"))
    xt = torch.tensor(3.0, requires_grad=True)
    nodes, edges = A.torch_graph(xt * xt + 1)
    assert len(nodes) == 3 and len(edges) == 3   # Add <- Mul <- (x, x)
    A.draw_torch_graph(xt * xt + 1, names={"x": xt})
    plt.close("all")
