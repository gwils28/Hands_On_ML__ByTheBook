"""Tests rapides du module homl.ch18_generatifs (chapitre 18), sur CPU."""

import math

import numpy as np
import torch
import torch.nn as nn

from homl import ch18_generatifs as G
from homl.ch07_dimension import principal_angles_cos

torch.set_num_threads(2)  # machine partagée


def test_shapes_autoencoders():
    X = torch.rand(5, 1, 28, 28)
    for model in [G.StackedAutoencoder(), G.TiedAutoencoder(), G.ConvAutoencoder()]:
        assert model(X).shape == X.shape
    out = G.SparseAutoencoder()(X)
    assert out.output.shape == X.shape and out.codings.shape == (5, 256)
    assert G.conv_encoder(32)(X).shape == (5, 32)
    v = G.VAE(n_codings=8)(X)
    assert v.output.shape == X.shape and v.codings_mean.shape == (5, 8)
    v = G.ConvVAE(n_codings=4)(X)
    assert v.output.shape == X.shape and v.codings_logvar.shape == (5, 4)
    dv = G.DiscreteVAE(coding_length=6, n_codes=5)(X)
    assert dv.codings_prob.shape == (5, 6, 5)
    assert torch.allclose(dv.codings_prob.sum(-1), torch.ones(5, 6))  # one-hot


def test_tied_autoencoder_has_about_half_the_weights():
    n_tied = sum(p.numel() for p in G.TiedAutoencoder().parameters())
    n_full = sum(p.numel() for p in G.StackedAutoencoder().parameters())
    assert n_tied < 0.55 * n_full


def test_linear_autoencoder_finds_pca_plane():
    torch.manual_seed(0)
    X = G.make_3d_dataset(m=200)
    enc, dec, ae = G.linear_autoencoder(3, 2)
    G.fit_autoencoder(ae, X, n_epochs=60, batch_size=32, lr=0.02, verbose=False)
    # sous-espace engendré par les colonnes du décodeur contre les 2 premiers axes de la PCA
    Xc = (X - X.mean(0)).numpy()
    Vt = np.linalg.svd(Xc, full_matrices=False)[2][:2]
    Q = np.linalg.qr(dec.weight.detach().numpy())[0].T
    assert principal_angles_cos(Vt, Q).min() > 0.995


def test_kl_terms():
    # KL de Bernoulli : nulle si p = q, positive sinon
    assert abs(G.kl_bernoulli(0.1, torch.tensor(0.1)).item()) < 1e-7
    assert G.kl_bernoulli(0.1, torch.tensor(0.3)).item() > 0
    # KL gaussienne : formule fermée contre estimation de Monte-Carlo
    mean, logvar = torch.tensor([[0.5, -1.0]]), torch.tensor([[0.2, -0.7]])
    kl = G.gaussian_kl(mean, logvar).item()
    q = torch.distributions.Normal(mean, (0.5 * logvar).exp())
    p = torch.distributions.Normal(0.0, 1.0)
    ref = torch.distributions.kl_divergence(q, p).sum().item()
    assert math.isclose(kl, ref, rel_tol=1e-5)
    assert G.gaussian_kl(torch.zeros(1, 3), torch.zeros(1, 3)).item() == 0


def test_reparameterization_lets_gradient_flow():
    mean = torch.tensor([1.0, -2.0], requires_grad=True)
    logvar = torch.tensor([0.0, 0.5], requires_grad=True)
    noise = torch.tensor([0.3, -1.2])
    z = G.reparameterize(mean, logvar, noise)
    z.sum().backward()
    assert torch.allclose(mean.grad, torch.ones(2))
    assert torch.allclose(logvar.grad, 0.5 * noise * (0.5 * logvar.detach()).exp())
    # échantillons : bonne moyenne et bon écart type
    torch.manual_seed(0)
    zs = G.reparameterize(torch.full((20000,), 3.0), torch.full((20000,), math.log(4.0)))
    assert abs(zs.mean().item() - 3) < 0.05 and abs(zs.std().item() - 2) < 0.05


def test_gan_step_updates_each_player_in_its_phase():
    torch.manual_seed(0)
    g, d = G.mlp_generator(4, (2,), hidden=(16,), out_act=None), G.mlp_discriminator(2, (16,))
    g_opt = torch.optim.Adam(g.parameters(), 1e-2)
    d_opt = torch.optim.Adam(d.parameters(), 1e-2)
    real, _ = G.make_ring(64)
    g0 = [p.clone() for p in g.parameters()]
    d0 = [p.clone() for p in d.parameters()]
    stats = G.gan_step(g, d, real, g_opt, d_opt, 4, replay=G.ReplayBuffer(256))
    assert set(stats) == {"d_loss", "g_loss", "d_real", "d_fake"}
    assert any(not torch.equal(a, b) for a, b in zip(g0, g.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(d0, d.parameters()))
    assert all(p.requires_grad for p in d.parameters())  # dégelé après la phase 2


def test_dcgan_shapes_and_minibatch_std():
    gen = G.DCGANGenerator(codings_dim=16, width=8)
    img = gen(torch.randn(4, 16))
    assert img.shape == (4, 1, 28, 28) and img.abs().max() <= 1
    for mbs in (False, True):
        assert G.DCGANDiscriminator(width=8, minibatch_std=mbs)(img).shape == (4, 1)
    out = G.MinibatchStd()(torch.ones(3, 2, 5, 5))
    assert out.shape == (3, 3, 5, 5) and out[:, -1].abs().max() == 0


def test_replay_buffer_is_circular():
    buf = G.ReplayBuffer(5)
    buf.add(torch.arange(4.0).reshape(4, 1))
    buf.add(torch.arange(4.0, 8.0).reshape(4, 1))
    assert len(buf) == 5
    assert set(buf.data.ravel().tolist()) == {3.0, 4.0, 5.0, 6.0, 7.0}
    assert buf.sample(10).shape == (10, 1)


def test_schedules():
    for alphas, betas, ab in [G.cosine_schedule(1000), G.linear_schedule(1000)]:
        assert len(ab) == 1001 and ab[0] == 1 and betas[0] == 0
        assert torch.all(ab[1:] <= ab[:-1]) and ab[-1] < 1e-3
        assert betas.max() <= 0.999
        assert torch.allclose(torch.cumprod(alphas, 0), ab, atol=1e-6)


def test_forward_shortcut_matches_step_by_step():
    _, betas, ab = G.cosine_schedule(200)
    x0 = torch.full((20000,), 0.8)
    xs = G.forward_diffusion_steps(x0, betas, 60, torch.Generator().manual_seed(0))
    xt, _ = G.forward_diffusion(x0, 60, ab)
    assert abs(xs[-1].mean() - xt.mean()) < 0.03 and abs(xs[-1].std() - xt.std()) < 0.03
    assert abs(xt.mean().item() - 0.8 * ab[60].sqrt().item()) < 0.02


def _oracle(x_star, alpha_bars):
    """Débruiteur parfait quand les données sont toutes égales à ``x_star``."""

    class Oracle(nn.Module):
        def forward(self, xt, t, y=None):
            a = alpha_bars[t].reshape(-1, *([1] * (xt.dim() - 1)))
            return (xt - a.sqrt() * x_star) / (1 - a).sqrt()

    return Oracle()


def test_samplers_recover_a_single_point_distribution():
    T = 100
    alphas, betas, ab = G.cosine_schedule(T)
    x_star = torch.tensor([0.5, -0.3])
    oracle = _oracle(x_star, ab)
    x, saved = G.ddpm_sample(oracle, (8, 2), alphas, betas, ab, T, seed=0, keep=(T, 50))
    assert torch.allclose(x, x_star.expand(8, 2), atol=1e-3) and set(saved) == {T, 50}
    for eta in (0.0, 1.0):
        x = G.ddim_sample(oracle, (8, 2), ab, betas, T, num_steps=10, eta=eta, seed=0)
        assert torch.allclose(x, x_star.expand(8, 2), atol=1e-3)


def test_unet_and_denoisers():
    unet = G.TinyUNet(channels=(8, 16, 16), emb_dim=16, n_classes=10)
    x = torch.randn(3, 1, 28, 28)
    t = torch.tensor([1, 50, 999])
    assert unet(x, t).shape == x.shape
    assert unet(x, t, torch.tensor([0, 3, 10])).shape == x.shape
    mlp = G.MLPDenoiser(dim=5, hidden=32, emb_dim=8)
    assert mlp(torch.randn(4, 5), torch.arange(4)).shape == (4, 5)
    assert G.sinusoidal_embedding(torch.arange(3), 6).shape == (3, 6)
    _, _, ab = G.cosine_schedule(50)
    loss = G.diffusion_loss(mlp, torch.randn(16, 5), ab, 50)
    loss.backward()
    assert loss.item() > 0


def test_image_grid_and_entropy():
    grid = G.image_grid(torch.zeros(6, 1, 4, 4), nrow=3, pad=1)
    assert grid.shape == (2 * 5 + 1, 3 * 5 + 1)
    assert math.isclose(G.class_entropy([1] * 10), math.log2(10))
    assert G.class_entropy([5, 0, 0]) == 0


def test_minibatch_discrimination_detects_identical_batches():
    torch.manual_seed(0)
    layer = G.MinibatchDiscrimination(4, n_kernels=3, kernel_dim=2)
    same = layer(torch.ones(5, 4))[:, -3:]
    diverse = layer(10 * torch.randn(5, 4))[:, -3:]
    assert torch.allclose(same, torch.ones_like(same))   # voisins tous identiques
    assert diverse.mean() < same.mean()
    assert G.mbd_discriminator(2, (8,), 3, 2)(torch.randn(6, 2)).shape == (6, 1)


def test_image_grid_keeps_float_values_with_integer_padding():
    grid = G.image_grid(torch.full((2, 1, 3, 3), 0.4), nrow=2, pad=1, pad_value=0)
    assert np.isclose(grid.max(), 0.4) and grid.dtype == np.float32
