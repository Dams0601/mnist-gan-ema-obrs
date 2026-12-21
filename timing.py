"""Measured cost of the ablation (provided setup or EMA, without or with OBRS), all on the same node:
times taken on different nodes are not comparable (the same evaluation took 3 or 14 min on Juliet).

  python timing.py --seed 0     (through scripts/timing.sh on Juliet)
  -> results/timing.md
Training: time per epoch, from a 1-epoch and a 5-epoch run, so that loading the data does not count. These runs
save nothing (checkpoints are written every 10 epochs). Generation: generate.py on CPU, as in the contract.
"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

VARIANTS = {'baseline': [], 'ema9999': ['--ema', '0.9999']}  # same flags as scripts/run.sh
BUDGETS = [2, 5, 10]
WORK = os.path.join('outputs', 'timing')


def run(cmd, env=None):
    """Seconds taken by a python command, and what it printed."""
    start = time.time()
    out = subprocess.run([sys.executable] + cmd, env=env, check=True, capture_output=True, text=True).stdout
    return time.time() - start, out


def epoch_time(flags, seed):
    t = [run(['train.py', '--epochs', str(n), '--seed', str(seed), '--gpus', '1', '--name', 'timing'] + flags)[0]
         for n in (1, 5)]
    return (t[1] - t[0]) / 4


def generation(folder, seed, repeats, rejection):
    """Median time of generate.py on CPU, and the number of draws of G per 10 000 images."""
    cmd = ['generate.py', '--batch_size', '256', '--seed', str(seed), '--checkpoint_dir', folder,
           '--out_dir', os.path.join(WORK, 'samples')] + ([] if rejection else ['--no_rejection'])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    results = [run(cmd, env) for _ in range(repeats)]
    shutil.rmtree(os.path.join(WORK, 'samples'))
    acceptance = float(re.search(r'acceptance rate ([0-9.]+)', results[-1][1]).group(1))
    return statistics.median(r[0] for r in results), 10000 / acceptance


def main():
    p = argparse.ArgumentParser(description='Training and generation cost of the ablation, on this node.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--repeats', type=int, default=3, help='Runs of generate.py per configuration.')
    args = p.parse_args()

    lines = ['# Cost of the ablation', '', f'Measured on one node (`{os.uname().nodename}`), seed {args.seed}; generation '
             f'on CPU, median of {args.repeats} runs. The constant c is calibrated once, not at each generation.', '',
             '| | training (s / epoch) | calibration of c, once (s) | generation of 10 000 images (s) | draws of G |',
             '|---|---|---|---|---|']
    for variant, flags in VARIANTS.items():
        per_epoch = epoch_time(flags, args.seed)
        for K in [1] + BUDGETS:
            folder = os.path.join(WORK, f'{variant}_K{K}')
            # the export goes to outputs/timing: checkpoints/ is not touched
            export, _ = run(['obrs.py', '--run_dir', f'runs/{variant}_seed{args.seed}', '--seed', str(args.seed),
                             '--K', str(max(K, 2)), '--export', folder])
            seconds, draws = generation(folder, args.seed, args.repeats, K > 1)
            label = variant if K == 1 else f'{variant} + OBRS K = {K}'
            lines.append(f"| {label} | {per_epoch:.2f} | {f'{export:.1f}' if K > 1 else '-'} | {seconds:.1f} | {draws:,.0f} |")
    shutil.rmtree(WORK)
    os.makedirs('results', exist_ok=True)
    with open('results/timing.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
