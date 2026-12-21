"""Optimal Budgeted Rejection Sampling (OBRS, Verine et al., AISTATS 2024) on top of the trained GAN.

G is not changed: G proposes images, and the discriminator D decides which ones are kept.
  r(x) = p(x) / p_hat(x)    how much more likely x is under the data than under G
  r_hat(x) = exp(logit D(x))  its estimate (exact only for the optimal D = p / (p + p_hat))
  budget K                  mean number of G draws per kept image (K = 1: plain G)
  OBRS                      keep x with probability a(x) = min(1, c * r_hat(x)), c set so that a is 1/K on average
  DRS (Azadi et al. 2019)   other rejection rule, used for comparison at the same budget

  python obrs.py --run_dir runs/ema9999_seed1 --epoch 100 --seed 1 --K 10 --export checkpoints
  -> checkpoints/G.pth, D.pth (copies of the run files) and obrs.json, read by generate.py
D may have been trained with spectral normalisation (train.py --spectral_norm): load_D detects it.
"""
import argparse
import json
import os
import shutil

import torch
import torch.nn.functional as F

from model import Generator, Discriminator
from utils import load_model

MNIST_DIM, Z_DIM = 784, 100   # image size (28 x 28 pixels) and size of the noise vector z
DRS_EPS = 1e-6                # epsilon of the DRS formula (Azadi et al.)


def load_D(folder, filename, device):
    """Discriminator of a checkpoint, with spectral normalisation if it was trained with it."""
    # a spectrally normalised layer stores its weight as `weight_orig` (plus the vectors u, v of the power
    # iteration) instead of `weight`: the key names of the file tell how D was built
    sn = any(k.endswith('weight_orig') for k in torch.load(os.path.join(folder, filename), map_location='cpu'))
    return load_model(Discriminator(MNIST_DIM, sn).to(device), folder, device, filename).eval()


@torch.no_grad()
def d_logit(D, x):
    """D's output before its final sigmoid, i.e. log r_hat(x). Same layers as model.Discriminator."""
    # Why not D(x) / (1 - D(x))? For an image D is very sure about, D rounds to exactly 0 or 1 in float32
    # and the ratio becomes 0 or infinite. The logit l gives the same quantity exactly: D / (1 - D) = exp(l).
    h = F.leaky_relu(D.fc1(x), 0.2)
    h = F.leaky_relu(D.fc2(h), 0.2)
    h = F.leaky_relu(D.fc3(h), 0.2)
    return D.fc4(h).squeeze(1)


def accept_prob(logit, params):
    """Probability of keeping each image, given its D logit."""
    if params['method'] == 'none':  # plain G: keep everything
        return torch.ones_like(logit)
    if params['method'] == 'obrs':
        # min(1, c r_hat) computed with logarithms: c r_hat = exp(log c + logit), and min(1, exp(t)) = exp(min(0, t)).
        # Images with c r_hat >= 1 are always kept; the others with a probability proportional to r_hat.
        return torch.exp(torch.clamp(logit + params['log_c'], max=0.))
    if params['method'] == 'drs':
        # a = sigmoid(logit - log(1 - exp(logit - logit_max - eps)) - gamma); gap <= 0 keeps the log defined
        # for an image whose logit is above the largest logit of the calibration pool
        gap = torch.clamp(logit - params['logit_max'], max=0.)
        return torch.sigmoid(logit - torch.log1p(-torch.exp(gap - DRS_EPS)) - params['gamma'])
    raise ValueError(params['method'])


def calibrate(logits, K, method='obrs'):
    """Parameters of the rule whose mean acceptance on a pool of G samples is 1/K, found by bisection
    (Algorithm B.1 of Verine et al.): the acceptance grows with log c (OBRS) or with -gamma (DRS)."""
    if K <= 1:
        return dict(method='none', K=1.)
    logits = logits.double().cpu()
    lmin, lmax = logits.min().item(), logits.max().item()
    # t is the parameter searched for (log c for OBRS, -gamma for DRS); make(t) builds the rule.
    # Search interval: at lo almost nothing is kept (log c + logit <= -50 for every pool image),
    # at hi everything is kept (log c + logit >= 1 for every pool image).
    if method == 'obrs':
        make = lambda t: dict(method='obrs', K=float(K), log_c=t)
        lo, hi = -lmax - 50., -lmin + 1.
    else:
        make = lambda t: dict(method='drs', K=float(K), logit_max=lmax, gamma=-t)
        lo, hi = -lmax - 100., -lmin + 100.
    # Bisection: the acceptance rate grows with t. If the middle keeps fewer than 1/K of the pool, the answer
    # is in the upper half, otherwise in the lower half. 100 halvings: far below float64 precision.
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if accept_prob(logits, make(mid)).mean().item() < 1 / K else (lo, mid)
    params = make((lo + hi) / 2)
    params['pool_acceptance'] = accept_prob(logits, params).mean().item()  # check: should equal 1/K
    return params


@torch.no_grad()
def pool_logits(G, D, n, batch_size, device):
    """D logits of n fresh G samples: the pool on which c is calibrated."""
    out = []
    for i in range(0, n, batch_size):
        z = torch.randn(min(batch_size, n - i), Z_DIM).to(device)
        out.append(d_logit(D, G(z)).cpu())
    return torch.cat(out)


@torch.no_grad()
def sample(G, D, n, params, batch_size, device):
    """n kept images in [-1, 1], shape (n, 784), and the acceptance rate (kept / drawn, over whole batches).
    z and the uniform numbers of the accept test are drawn on CPU: the same seed gives the same images on
    CPU and GPU."""
    kept, n_kept, n_draws = [], 0, 0
    while n_kept < n:  # draw whole batches until n images are kept
        x = G(torch.randn(batch_size, Z_DIM).to(device))
        if params['method'] != 'none':
            # accept test: draw u uniform in [0, 1) for each image and keep it if u < a(x),
            # so that each image is kept with probability a(x)
            x = x[torch.rand(batch_size).to(device) < accept_prob(d_logit(D, x), params)]
        kept.append(x)
        n_kept += len(x)
        n_draws += batch_size
    return torch.cat(kept)[:n], n_kept / n_draws  # the extra images of the last batch are dropped


def main():
    p = argparse.ArgumentParser(description='Calibrate OBRS on a trained run and export it for generate.py.')
    p.add_argument('--run_dir', required=True, help='Folder with G_epochXXX.pth and D_epochXXX.pth.')
    p.add_argument('--epoch', type=int, default=100)
    p.add_argument('--seed', type=int, default=0, help='Seed of the run; the pool uses seed + 10000.')
    p.add_argument('--K', type=float, default=5., help='Budget: mean number of G draws per kept image.')
    p.add_argument('--n_pool', type=int, default=50000)
    p.add_argument('--batch_size', type=int, default=2048)
    p.add_argument('--export', default='checkpoints')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    G_file, D_file = f'G_epoch{args.epoch:03d}.pth', f'D_epoch{args.epoch:03d}.pth'
    G = load_model(Generator(MNIST_DIM).to(device), args.run_dir, device, G_file).eval()
    D = load_D(args.run_dir, D_file, device)

    # c is calibrated once, here, on 50 000 images drawn with another seed than the images generate.py
    # will produce: c is not tuned on the images that are evaluated afterwards
    torch.manual_seed(args.seed + 10_000)
    params = calibrate(pool_logits(G, D, args.n_pool, args.batch_size, device), args.K)
    params.update(discriminator='D.pth', source=dict(run_dir=args.run_dir, epoch=args.epoch))
    # byte-for-byte copies: checkpoints/ holds exactly the files of the run, nothing is re-saved
    os.makedirs(args.export, exist_ok=True)
    shutil.copyfile(os.path.join(args.run_dir, G_file), os.path.join(args.export, 'G.pth'))
    shutil.copyfile(os.path.join(args.run_dir, D_file), os.path.join(args.export, 'D.pth'))
    with open(os.path.join(args.export, 'obrs.json'), 'w') as f:
        json.dump(params, f, indent=2)
    print(f'Exported to {args.export}: {params}')


if __name__ == '__main__':
    main()
