"""Experiments of the report, on the checkpoints of one training run (nothing is retrained here).

  python experiments.py curve --run_dir runs/sn_seed0 --seed 0
      plain G at epochs 10, 20, ..., --epoch: does the training converge?
  python experiments.py rejection --run_dir runs/sn_seed0 --seed 0
      epoch 100: plain G, then OBRS and DRS at budgets K = 1.5, 2, 3, 5, 10 (same G, same D, same z)
Every evaluation: 10 000 images, both feature spaces, one line in results/results.csv, named
<variant>/<config> (e.g. sn/obrs_K5); a grid of the first 64 images goes to <run_dir>/grids/.
"""
import argparse
import os

import torch
import torchvision

import evaluate
import obrs
from model import Generator
from utils import load_model

BUDGETS = [1.5, 2, 3, 5, 10]  # K = mean number of G draws per kept image (K = 1 is plain G)


def images(x):
    """(n, 784) in [-1, 1] -> (n, 1, 28, 28) in [0, 1], rounded exactly like the PNG files of generate.py.
    The images are scored in memory: same numbers as writing 10 000 PNG files and reading them back."""
    return evaluate.as_png((x.reshape(-1, 1, 28, 28).cpu() + 1) / 2)


def score(judges, imgs, name, args, epoch, acceptance=1.):
    """Evaluate one set of images in every feature space and save one line per space in results/results.csv."""
    for space, judge in judges.items():
        m = judge(imgs)
        print(f"{name:22s} ep {epoch:3d} {space:9s} FID {m['fid']:7.2f}  P {m['precision']:.3f}  "
              f"R {m['recall']:.3f}  class KL {m['class_kl']:.3f}  acceptance {acceptance:.3f}")
        evaluate.save_row(dict(m, name=name, seed=args.seed, epoch=epoch, acceptance=acceptance,
                               samples_dir=args.run_dir))
    os.makedirs(os.path.join(args.run_dir, 'grids'), exist_ok=True)
    torchvision.utils.save_image(imgs[:64], os.path.join(args.run_dir, 'grids', f"{name.split('/')[1]}_ep{epoch:03d}.png"),
                                 nrow=8, padding=1)


def main():
    p = argparse.ArgumentParser(description='Training curve or rejection grid of one run.')
    p.add_argument('experiment', choices=['curve', 'rejection'])
    p.add_argument('--run_dir', required=True, help='runs/<variant>_seed<seed>')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--epoch', type=int, default=100, help='Last checkpoint of the curve, checkpoint of the rejection grid.')
    p.add_argument('--n', type=int, default=10000, help='Images per evaluation.')
    p.add_argument('--spaces', nargs='+', default=['cnn', 'inception'])
    p.add_argument('--batch_size', type=int, default=2048)
    args = p.parse_args()

    device = evaluate.DEVICE
    variant = os.path.basename(os.path.normpath(args.run_dir)).rsplit('_seed', 1)[0]  # baseline or sn
    judges = {space: evaluate.Judge(space) for space in args.spaces}  # loaded once, reused for every evaluation

    def load_G(epoch):
        return load_model(Generator(784).to(device), args.run_dir, device, f'G_epoch{epoch:03d}.pth').eval()

    if args.experiment == 'curve':
        for epoch in range(10, args.epoch + 1, 10):
            torch.manual_seed(args.seed)  # same z at every epoch: only the checkpoint changes
            x, _ = obrs.sample(load_G(epoch), None, args.n, dict(method='none'), args.batch_size, device)
            score(judges, images(x), f'{variant}/plain', args, epoch)
        return

    G = load_G(args.epoch)
    D = obrs.load_D(args.run_dir, f'D_epoch{args.epoch:03d}.pth', device)
    torch.manual_seed(args.seed + 10_000)  # calibration pool, independent of the evaluated images
    logits = obrs.pool_logits(G, D, 50000, args.batch_size, device)
    # c (OBRS) and gamma (DRS) are calibrated once per budget on the same pool, so that both rules keep 1/K
    configs = [('plain', dict(method='none'))]
    configs += [(f'{method}_K{K:g}', obrs.calibrate(logits, K, method)) for method in ('obrs', 'drs') for K in BUDGETS]
    for name, params in configs:
        torch.manual_seed(args.seed)  # same z for every configuration: paired comparison
        x, acceptance = obrs.sample(G, D, args.n, params, args.batch_size, device)
        score(judges, images(x), f'{variant}/{name}', args, args.epoch, acceptance)


if __name__ == '__main__':
    main()
