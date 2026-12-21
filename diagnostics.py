"""Targeted checks of the interpretation of the EMA, on the runs of each seed (results/diagnostics.md).

  python diagnostics.py     (through scripts/diagnostics.sh on Juliet)
1. Pixel noise: mean gap between an image and its 3 x 3 median filter, on MNIST and on the images of G.
2. Causal test: if the gain of the EMA comes from removing pixel noise, a median filter applied to the images of the
   baseline should bring its FID close to the EMA. MNIST train through the same filter measures what the filter itself costs.
3. Quality of r_hat: E[r_hat] (1 for the true ratio) and effective sample size of the same D on G and on its average.

  python diagnostics.py --logits runs/ema9999_seed1
  -> results/logits.npz: logits of D on G and on MNIST test, log c for K = 2, 5, 10, images of highest and lowest logit
  python diagnostics.py --cause   -> results/cause.md: mean of checkpoints of the baseline, motion of G between checkpoints
  python diagnostics.py --split   -> results/split.md: decay and K chosen on one half of MNIST test, reported on the other
  python diagnostics.py --estimator --seeds 0 1 2 3 4 -> results/estimator.md: does the k-NN estimator explain the recall lost by OBRS?
  python diagnostics.py --eval_noise -> results/eval_noise.md: scores of the submission for 3 seeds of generation
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import evaluate
import obrs
from experiments import images
from model import Generator
from utils import load_model


def median3(x):
    """3 x 3 median filter of (n, 1, 28, 28) images."""
    patches = F.unfold(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3)  # (n, 9, 784): the 9 neighbours of each pixel
    return patches.median(1).values.reshape(x.shape)


def noise(x):
    return (x - median3(x)).abs().mean().item()


def ratio_quality(G, D, n, batch_size, device):
    """E[r_hat] and effective sample size (share of images that really carry the weight) on n images of G."""
    w = obrs.pool_logits(G, D, n, batch_size, device).double().exp()
    return w.mean().item(), (w.sum() ** 2 / (n * (w ** 2).sum())).item()


@torch.no_grad()
def save_logits(run_dir, n, batch_size, device, out='results/logits.npz'):
    """What OBRS sees on one run: data of the report figure on the accept rule."""
    seed = int(run_dir.rsplit('_seed', 1)[1])
    G = load_model(Generator(784).to(device), run_dir, device, 'G_epoch100.pth').eval()
    D = obrs.load_D(run_dir, 'D_epoch100.pth', device)
    torch.manual_seed(seed + 10_000)  # the calibration pool of obrs.py
    x = torch.cat([G(torch.randn(min(batch_size, n - i), obrs.Z_DIM).to(device)) for i in range(0, n, batch_size)])
    logits = obrs.d_logit(D, x).cpu()
    real = obrs.d_logit(D, (evaluate.mnist(False)[0].reshape(-1, 784) * 2 - 1).to(device)).cpu()
    order = logits.argsort()
    extremes = lambda idx: ((x[idx].cpu() + 1) / 2).reshape(-1, 28, 28).numpy()
    np.savez_compressed(out, fake=logits.numpy(), real=real.numpy(), K=[2, 5, 10],
                        log_c=[obrs.calibrate(logits, K)['log_c'] for K in (2, 5, 10)],
                        lowest=extremes(order[:32]), highest=extremes(order[-32:]))
    print(f'Written: {out}')


def load_G(run_dir, epoch, device):
    return load_model(Generator(784).to(device), run_dir, device, f'G_epoch{epoch:03d}.pth').eval()


def plain_images(G, seed, args, device):
    torch.manual_seed(seed)
    return images(obrs.sample(G, None, args.n, dict(method='none'), args.batch_size, device)[0])


def averaged_G(run_dir, epochs, device):
    """G whose weights are the plain mean of several checkpoints: a coarse EMA, without any training."""
    states = [torch.load(f'{run_dir}/G_epoch{e:03d}.pth', map_location=device) for e in epochs]
    G = Generator(784).to(device)
    G.load_state_dict({k: sum(s[k] for s in states) / len(states) for k in states[0]})
    return G.eval()


@torch.no_grad()
def motion(run_dir, seed, device):
    """Mean change of the pixels of G between two checkpoints 10 epochs apart, with the same z."""
    torch.manual_seed(seed)
    z = torch.randn(2000, obrs.Z_DIM).to(device)
    return np.mean([(load_G(run_dir, e, device)(z) - load_G(run_dir, e + 10, device)(z)).abs().mean().item()
                    for e in range(60, 100, 10)])


def cause(args, judges, device):
    """Does averaging weights give the gain by itself? Does G really move less? (results/cause.md)"""
    names = ['baseline', 'baseline, mean of epochs 80, 90, 100', 'EMA 0.9999']
    scores = {(n, space, m): [] for n in names for space in judges for m in ('fid', 'precision', 'recall')}
    moves = {'baseline': [], 'EMA 0.9999': []}
    for seed in args.seeds:
        base, ema = f'runs/baseline_seed{seed}', f'runs/ema9999_seed{seed}'
        for name, G in zip(names, (load_G(base, 100, device), averaged_G(base, (80, 90, 100), device), load_G(ema, 100, device))):
            x = plain_images(G, seed, args, device)
            for space, judge in judges.items():
                m = judge(x)
                print(f"{name:38s} {space:9s} FID {m['fid']:7.2f}  P {m['precision']:.3f}  R {m['recall']:.3f}", flush=True)
                for key in ('fid', 'precision', 'recall'):
                    scores[(name, space, key)].append(m[key])
        moves['baseline'].append(motion(base, seed, device))
        moves['EMA 0.9999'].append(motion(ema, seed, device))
    lines = ['# Does averaging explain the gain of the EMA?', '', f'Written by `python diagnostics.py --cause`: plain G, epoch 100, seeds {args.seeds}.', '',
             '| | ' + ' | '.join(f'{m} {space}' for space in judges for m in ('FID', 'P', 'R')) + ' |', '|---|' + '---|' * (3 * len(judges))]
    lines += [row(n, [scores[(n, space, k)] for space in judges for k in ('fid', 'precision', 'recall')]) for n in names]
    lines += ['', '### Mean change of the pixels between checkpoints 10 epochs apart, same z (epochs 60 to 100)', '',
              '| | change |', '|---|---|'] + [row(n, [v], 4) for n, v in moves.items()]
    lines += ['', 'The EMA moves less by construction: this table measures how much, it is not a proof of the cause.']
    with open('results/cause.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('Written: results/cause.md')


def split(args, judges, device):
    """Is the choice of the decay and of K stable? Choose on one half of MNIST test, report on the other (results/split.md)."""
    half = torch.randperm(10000, generator=torch.Generator().manual_seed(0)).numpy()
    halves = {'A': half[:5000], 'B': half[5000:]}
    decays = [('0', 'baseline'), ('0.99', 'ema99'), ('0.999', 'ema'), ('0.9999', 'ema9999')]
    table = {}
    for seed in args.seeds:
        for decay, run in decays:
            run_dir = f'runs/{run}_seed{seed}'
            G, D = load_G(run_dir, 100, device), obrs.load_D(run_dir, 'D_epoch100.pth', device)
            torch.manual_seed(seed + 10_000)
            logits = obrs.pool_logits(G, D, args.n_pool, args.batch_size, device)
            for K in (1, 2, 3, 5, 10):
                torch.manual_seed(seed)
                x = images(obrs.sample(G, D, args.n, obrs.calibrate(logits, K), args.batch_size, device)[0])
                for space, judge in judges.items():
                    fake, _ = judge.features(x)
                    for h, idx in halves.items():
                        real = judge.real[idx]
                        recall = evaluate.precision_recall(real, fake, 3)[1]
                        cell = table.setdefault((decay, K), {})
                        cell.setdefault((space, h, 'fid'), []).append(evaluate.fid(real, fake))
                        cell.setdefault((space, h, 'recall'), []).append(recall)
                print(f'decay {decay} K {K} seed {seed} done', flush=True)
    key = lambda c: np.mean(table[c][(args.spaces[-1], 'A', 'fid')])
    best = min(table, key=key)
    lines = ['# Choice of the decay and of K on half A of MNIST test, report on half B', '',
             f'Written by `python diagnostics.py --split`: seeds {args.seeds}, 5 000 images per half. Best on half A: decay {best[0]}, K = {best[1]}.', '',
             '| decay | K | ' + ' | '.join(f'{m} {space} {h}' for space in judges for m, h in (('FID', 'A'), ('FID', 'B'), ('R', 'B'))) + ' |',
             '|---|---|' + '---|' * (3 * len(judges))]
    for c in sorted(table, key=key):
        cells = []
        for space in judges:
            cells += [f"{np.mean(table[c][(space, 'A', 'fid')]):.1f}", f"{np.mean(table[c][(space, 'B', 'fid')]):.1f}",
                      f"{np.mean(table[c][(space, 'B', 'recall')]):.3f}"]
        lines.append(f'| {c[0]} | {c[1]} | ' + ' | '.join(cells) + ' |')
    with open('results/split.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('Written: results/split.md')


def estimator(args, judges, device):
    """OBRS keeps images of dense regions, so the k-NN balls of the kept images shrink, which alone lowers the estimated
    recall. Same kept images, with the radius each one had among plain images of G: is the recall back? (results/estimator.md)"""
    K, k = 10, 3
    table = {}
    for seed in args.seeds:
        run_dir = f'runs/ema9999_seed{seed}'
        G, D = load_G(run_dir, 100, device), obrs.load_D(run_dir, 'D_epoch100.pth', device)
        torch.manual_seed(seed + 10_000)
        params = obrs.calibrate(obrs.pool_logits(G, D, args.n_pool, args.batch_size, device), K)
        plain = plain_images(G, seed, args, device)
        torch.manual_seed(seed)
        kept = images(obrs.sample(G, D, args.n, params, args.batch_size, device)[0])
        for space, judge in judges.items():
            f0, f1 = [torch.from_numpy(judge.features(x)[0]).float().to(device) for x in (plain, kept)]
            real = torch.from_numpy(judge.real).float().to(device)
            r0, r1 = evaluate.knn_radius(f0, k), evaluate.knn_radius(f1, k)
            before = torch.cat([torch.cdist(f1[i:i + 1000], f0).kthvalue(k, dim=1).values for i in range(0, len(f1), 1000)])
            inside = [(torch.cdist(real[i:i + 1000], f1) <= before[None]).any(1) for i in range(0, len(real), 1000)]
            values = dict(recall_G=evaluate.share_inside(real, f0, k), recall_OBRS=evaluate.share_inside(real, f1, k),
                          recall_OBRS_radii_G=torch.cat(inside).float().mean().item(),
                          radius_G=r0.median().item(), radius_OBRS=r1.median().item())
            for name, v in values.items():
                table.setdefault((space, name), []).append(v)
            print(seed, space, values, flush=True)
    names = ['recall_G', 'recall_OBRS', 'recall_OBRS_radii_G', 'radius_G', 'radius_OBRS']
    lines = ['# Does the k-NN estimator explain the recall lost by OBRS?', '', f'Written by `python diagnostics.py --estimator`: EMA 0.9999, OBRS K = {K}, '
             f'seeds {args.seeds}, {args.n} images, k = {k}. `radii_G`: same kept images, each with its distance to the k-th neighbour among plain images of G.', '',
             '| space | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for space in judges:
        lines.append(f'| {space} | ' + ' | '.join(f'{np.mean(table[(space, n)]):.3f} ± {np.std(table[(space, n)], ddof=1):.3f}' for n in names) + ' |')
    lines += ['', 'By seed:', '', '| space | value | ' + ' | '.join(str(s) for s in args.seeds) + ' |', '|---|---|' + '---|' * len(args.seeds)]
    lines += [f'| {space} | {n} | ' + ' | '.join(f'{v:.3f}' for v in table[(space, n)]) + ' |' for space in judges for n in names]
    with open('results/estimator.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('Written: results/estimator.md')


def eval_noise(args, judges, device):
    """Variance of the evaluation alone: the submitted model, 3 seeds of generation (results/eval_noise.md)."""
    G = load_model(Generator(784).to(device), 'checkpoints', device, 'G.pth').eval()
    D = obrs.load_D('checkpoints', 'D.pth', device)
    with open('checkpoints/obrs.json') as f:
        params = json.load(f)
    table = {}
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        x = images(obrs.sample(G, D, args.n, params, args.batch_size, device)[0])
        for space, judge in judges.items():
            m = judge(x)
            for name in ('fid', 'precision', 'recall', 'class_kl'):
                table.setdefault((space, name), []).append(m[name])
            print(seed, space, {n: round(m[n], 3) for n in ('fid', 'precision', 'recall', 'class_kl')}, flush=True)
    lines = ['# Variance of the evaluation', '', f"Written by `python diagnostics.py --eval_noise`: checkpoints/ (K = {params['K']:g}), seeds of generation 0, 1, 2.", '',
             '| space | FID | precision | recall | class KL |', '|---|---|---|---|---|']
    for space in judges:
        lines.append(f'| {space} | ' + ' | '.join(f'{np.mean(table[(space, n)]):.3f} ± {np.std(table[(space, n)], ddof=1):.3f}'
                                                  for n in ('fid', 'precision', 'recall', 'class_kl')) + ' |')
    with open('results/eval_noise.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('Written: results/eval_noise.md')


def row(label, values, digits=3):
    return f'| {label} | ' + ' | '.join(f'{np.mean(v):.{digits}f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.{digits}f}'
                                        for v in values) + ' |'


def main():
    p = argparse.ArgumentParser(description='Targeted checks of the EMA.')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--spaces', nargs='+', default=['cnn', 'inception'])
    p.add_argument('--n', type=int, default=10000)
    p.add_argument('--n_pool', type=int, default=50000)
    p.add_argument('--batch_size', type=int, default=2048)
    p.add_argument('--out', default='results/diagnostics.md')
    p.add_argument('--logits', help='Run folder: save the data of the figure on OBRS instead.')
    p.add_argument('--ema', default='ema', help='Variant compared to the baseline (ema or ema9999).')
    p.add_argument('--cause', action='store_true', help='Mean of checkpoints and motion of G instead.')
    p.add_argument('--estimator', action='store_true', help='Recall of OBRS with the k-NN radii of plain G instead.')
    p.add_argument('--eval_noise', action='store_true', help='Scores of the submission for 3 seeds of generation instead.')
    p.add_argument('--split', action='store_true', help='Choice of the decay and of K on half of MNIST test instead.')
    args = p.parse_args()

    device = evaluate.DEVICE
    if args.logits:
        save_logits(args.logits, args.n_pool, args.batch_size, device)
        return
    judges = {space: evaluate.Judge(space) for space in args.spaces}
    if args.cause or args.split or args.estimator or args.eval_noise:
        task = cause if args.cause else split if args.split else estimator if args.estimator else eval_noise
        task(args, judges, device)
        return
    train = evaluate.as_png(evaluate.mnist(True)[0][:args.n])
    test = evaluate.as_png(evaluate.mnist(False)[0][:args.n])

    sets = ['MNIST train', 'MNIST train + median', 'baseline', 'baseline + median', 'EMA', 'EMA + median']
    scores = {(s, space, m): [] for s in sets for space in args.spaces for m in ('fid', 'precision', 'recall')}
    pixel = {s: [] for s in sets}
    ratio = {(v, m): [] for v in ('baseline', 'EMA') for m in ('mean', 'ess')}

    def add(name, x):
        pixel[name].append(noise(x))
        for space, judge in judges.items():
            m = judge(x)
            print(f"{name:22s} {space:9s} FID {m['fid']:7.2f}  P {m['precision']:.3f}  R {m['recall']:.3f}", flush=True)
            for key in ('fid', 'precision', 'recall'):
                scores[(name, space, key)].append(m[key])

    add('MNIST train', train)
    add('MNIST train + median', median3(train))
    for seed in args.seeds:
        # the baseline and the EMA of a seed have the same D: the training is the same, only the saved G differs
        D = obrs.load_D(f'runs/baseline_seed{seed}', 'D_epoch100.pth', device)
        for name, run in (('baseline', 'baseline'), ('EMA', args.ema)):
            G = load_model(Generator(784).to(device), f'runs/{run}_seed{seed}', device, 'G_epoch100.pth').eval()
            torch.manual_seed(seed)
            x = images(obrs.sample(G, None, args.n, dict(method='none'), args.batch_size, device)[0])
            add(name, x)
            add(f'{name} + median', median3(x))
            torch.manual_seed(seed + 10_000)
            mean, ess = ratio_quality(G, D, args.n_pool, args.batch_size, device)
            ratio[(name, 'mean')].append(mean)
            ratio[(name, 'ess')].append(ess)

    lines = ['# Targeted checks of the EMA', '', f'Written by `python diagnostics.py`: mean ± std over seeds {args.seeds}, '
             f'{args.n} images against MNIST test, k = 3. MNIST train is one set, so its ± is 0.', '',
             '### Pixel noise and FID, with and without a 3 x 3 median filter', '',
             '| | pixel noise | ' + ' | '.join(f'{m} {space}' for space in args.spaces for m in ('FID', 'P', 'R')) + ' |',
             '|---|' + '---|' * (1 + 3 * len(args.spaces)),
             row('MNIST test', [[noise(test)]], 4)]
    for s in sets:
        cells = [f'{np.mean(pixel[s]):.4f} ± {np.std(pixel[s], ddof=1) if len(pixel[s]) > 1 else 0:.4f}']
        for space in args.spaces:
            for key, digits in (('fid', 1), ('precision', 3), ('recall', 3)):
                v = scores[(s, space, key)]
                cells.append(f'{np.mean(v):.{digits}f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.{digits}f}')
        lines.append(f'| {s} | ' + ' | '.join(cells) + ' |')
    lines += ['', '### Quality of r_hat: the same D on G and on its average', '',
              '| | E[r_hat] (1 for the true ratio) | ESS |', '|---|---|---|']
    lines += [row(v, [ratio[(v, 'mean')], ratio[(v, 'ess')]]) for v in ('baseline', 'EMA')]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Written: {args.out}')


if __name__ == '__main__':
    main()
