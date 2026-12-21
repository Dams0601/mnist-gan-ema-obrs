"""Tests sans GPU ni MNIST : règles de rejet, calibration, échantillonnage, EMA, chargement, métriques."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import evaluate  # noqa: E402
from model import Discriminator, Generator  # noqa: E402
from obrs import accept_prob, calibrate, d_logit, load_D, sample  # noqa: E402
from utils import ema_update, load_model, save_models  # noqa: E402

DEVICE = torch.device('cpu')


@pytest.fixture
def models():
    torch.manual_seed(0)
    return Generator(784).eval(), Discriminator(784).eval()


# --- Règles de rejet ----------------------------------------------------------

def test_obrs_rule_is_min_one_c_ratio():
    logit = torch.linspace(-8, 8, 101, dtype=torch.float64)
    log_c = -1.3
    a = accept_prob(logit, dict(method='obrs', log_c=log_c))
    expected = torch.minimum(torch.ones_like(logit), np.exp(log_c) * torch.exp(logit))
    torch.testing.assert_close(a, expected)


def test_no_rejection_keeps_everything():
    logit = torch.randn(50)
    assert torch.equal(accept_prob(logit, dict(method='none')), torch.ones(50))


@pytest.mark.parametrize('method', ['obrs', 'drs'])
@pytest.mark.parametrize('K', [2.0, 5.0, 10.0])
def test_calibration_hits_the_budget(method, K):
    logits = torch.randn(20_000, generator=torch.Generator().manual_seed(1)) * 2.0
    params = calibrate(logits, K, method)
    a = accept_prob(logits.double(), params)
    assert ((a >= 0) & (a <= 1)).all()
    assert a.mean().item() == pytest.approx(1 / K, abs=1e-6)
    assert params['pool_acceptance'] == pytest.approx(1 / K, abs=1e-6)


def test_budget_one_means_no_rejection():
    assert calibrate(torch.randn(100), 1)['method'] == 'none'


def test_obrs_acceptance_grows_with_logit():
    params = calibrate(torch.randn(5000), 5)
    a = accept_prob(torch.linspace(-5, 5, 50, dtype=torch.float64), params)
    assert (a[1:] >= a[:-1]).all()


# --- Échantillonnage ------------------------------------------------------------

def test_d_logit_matches_discriminator(models):
    _, D = models
    x = torch.randn(16, 784)
    with torch.no_grad():
        torch.testing.assert_close(d_logit(D, x), D.logit(x).squeeze(1))
        torch.testing.assert_close(torch.sigmoid(d_logit(D, x)), D(x).squeeze(1))


def test_sample_returns_exactly_n_images(models):
    G, D = models
    torch.manual_seed(0)
    x, acc = sample(G, None, 1000, dict(method='none'), 256, DEVICE)
    assert x.shape == (1000, 784) and acc == 1.0
    assert x.min() >= -1 and x.max() <= 1           # sortie tanh


def test_sample_acceptance_matches_budget(models):
    G, D = models
    torch.manual_seed(0)
    pool = torch.cat([d_logit(D, G(torch.randn(2048, 100))) for _ in range(5)])
    params = calibrate(pool, 4)
    torch.manual_seed(1)                              # autres z que ceux de la calibration
    x, acc = sample(G, D, 2000, params, 512, DEVICE)
    assert x.shape == (2000, 784)
    assert acc == pytest.approx(0.25, abs=0.03)


def test_sample_is_reproducible(models):
    G, D = models
    params = dict(method='obrs', log_c=-1.0)
    torch.manual_seed(7)
    a, _ = sample(G, D, 300, params, 128, DEVICE)
    torch.manual_seed(7)
    b, _ = sample(G, D, 300, params, 128, DEVICE)
    assert torch.equal(a, b)


# --- EMA ------------------------------------------------------------------------

def test_ema_update_formula(models):
    G, _ = models
    torch.manual_seed(1)
    G_ema = Generator(784)
    before = [p.clone() for p in G_ema.parameters()]
    ema_update(G_ema, G, decay=0.9)
    for p_ema, p_old, p in zip(G_ema.parameters(), before, G.parameters()):
        torch.testing.assert_close(p_ema, 0.9 * p_old + 0.1 * p)


def test_ema_extreme_decays(models):
    G, _ = models
    G_ema = Generator(784)
    before = [p.clone() for p in G_ema.parameters()]
    ema_update(G_ema, G, decay=1.0)                   # décroissance 1 : rien ne bouge
    assert all(torch.equal(a, b) for a, b in zip(G_ema.parameters(), before))
    ema_update(G_ema, G, decay=0.0)                   # décroissance 0 : copie de G
    assert all(torch.equal(a, b) for a, b in zip(G_ema.parameters(), G.parameters()))


# --- Chargement des checkpoints ------------------------------------------------

def test_save_and_load_roundtrip_with_dataparallel_prefix(models, tmp_path):
    G, D = models
    save_models(G, D, tmp_path)
    # un fichier issu de DataParallel a des clés préfixées par 'module.'
    torch.save({f'module.{k}': v for k, v in G.state_dict().items()}, tmp_path / 'G_dp.pth')
    for name in ('G.pth', 'G_dp.pth'):
        G2 = load_model(Generator(784), tmp_path, DEVICE, name)
        assert all(torch.equal(a, b) for a, b in zip(G2.state_dict().values(), G.state_dict().values()))


@pytest.mark.parametrize('sn', [False, True])
def test_load_D_detects_spectral_norm(tmp_path, sn):
    torch.manual_seed(0)
    D = Discriminator(784, spectral_norm=sn)
    torch.save(D.state_dict(), tmp_path / 'D.pth')
    D2 = load_D(tmp_path, 'D.pth', DEVICE)
    assert any(k.endswith('weight_orig') for k in D2.state_dict()) == sn


# --- Métriques ------------------------------------------------------------------

def test_fid_is_zero_on_identical_sets_and_sees_a_shift():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(2000, 5))
    assert evaluate.fid(f, f) == pytest.approx(0.0, abs=1e-6)
    # même covariance, moyenne décalée de 2 sur une coordonnée : FID = 4 (au bruit d'estimation près)
    g = f + np.array([2.0, 0, 0, 0, 0])
    assert evaluate.fid(f, g) == pytest.approx(4.0, abs=1e-6)


def test_precision_recall_on_disjoint_and_identical_sets():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(500, 3)).astype(np.float32)
    assert evaluate.precision_recall(real, real.copy()) == pytest.approx((1.0, 1.0))
    far = real + 100.0
    assert evaluate.precision_recall(real, far) == pytest.approx((0.0, 0.0))


def test_class_balance():
    hist, kl = evaluate.class_balance(np.repeat(np.arange(10), 7))
    np.testing.assert_allclose(hist, 0.1)
    assert kl == pytest.approx(0.0, abs=1e-12)
    hist, kl = evaluate.class_balance(np.zeros(50, dtype=int))   # un seul chiffre : KL = log 10
    assert kl == pytest.approx(np.log(10))


# --- generate.py avec les checkpoints rendus ---------------------------------------

@pytest.mark.skipif(not (ROOT / 'checkpoints' / 'G.pth').exists(), reason='checkpoints absents')
def test_generate_with_submitted_checkpoints(tmp_path):
    out = tmp_path / 'samples'
    subprocess.run([sys.executable, 'generate.py', '--batch_size', '2048', '--out_dir', str(out)],
                   cwd=ROOT, check=True, capture_output=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    files = list(out.glob('*.png'))
    assert len(files) == 10_000
    with open(ROOT / 'checkpoints' / 'obrs.json') as f:
        assert json.load(f)['K'] == 10
