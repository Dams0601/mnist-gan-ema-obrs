"""Tables and figures of the report, from results/results.csv only (mean ± std over seeds).

  python make_figures.py
  -> results/summary.md   training curve, rejection grid, the 2 x 2 table (D x OBRS), OBRS vs DRS by seed
     figures/curve.pdf    plain G against the epoch, for each variant of D
     figures/budget.pdf   OBRS and DRS against the budget K, for each variant of D
     figures/ema_decay.pdf  plain G and OBRS K = 5 against the decay of the EMA
Names in results/results.csv are <variant>/<config>: variant = baseline (provided D) or sn (spectral normalisation),
config = plain, obrs_K<K> or drs_K<K>.
"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

METRICS = ['fid', 'precision', 'recall', 'class_kl', 'acceptance']
# color = variant of training; None: tables only, a FID of 500 or a collapse would flatten the other curves
VARIANTS = {'baseline': ('D fourni', '#2a78d6'), 'ema9999': ('EMA 0,9999', '#eb6834'), 'ema': ('EMA 0,999', None),
            'sn': ('D normalisé', None), 'ttur': ('TTUR', None)}
METHODS = {'obrs': ('OBRS', '-'), 'drs': ('DRS', '--')}                             # line style = method
BUDGETS = [1, 1.5, 2, 3, 5, 10]
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


COLLAPSED = '5'  # the training of seed 5 collapses before epoch 10, with or without EMA: reported apart, not in the means
COMMON = '012'  # the seeds of all the decays of the EMA


def load(path='results/results.csv', seeds=None):
    """{(name, epoch, space): {seed: row}}; a re-run of the same evaluation replaces the older line."""
    runs = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r['seed'] != COLLAPSED and (seeds is None or r['seed'] in seeds):
            runs[(r['name'], int(r['epoch']), r['space'])][r['seed']] = {m: float(r[m]) for m in METRICS}
    return runs


def stat(runs, name, epoch, space, metric):
    """Mean, std over seeds and number of seeds (None if the evaluation is missing)."""
    rows = runs.get((name, epoch, space))
    if not rows:
        return None
    v = np.array([r[metric] for r in rows.values()])
    return v.mean(), v.std(ddof=1) if len(v) > 1 else 0., len(v)  # sample std (divides by n - 1)


def cell(s, digits):
    return '-' if s is None else f'{s[0]:.{digits}f} ± {s[1]:.{digits}f}'


def config(method, K):
    return 'plain' if K == 1 else f'{method}_K{K:g}'


def table(runs, title, rows, columns):
    """Markdown table: rows = [(label, name, epoch)], columns = [(label, space, metric, digits)]."""
    out = [f'### {title}', '', '| | ' + ' | '.join(c[0] for c in columns) + ' |',
           '|---|' + '---|' * len(columns)]
    for label, name, epoch in rows:
        out.append(f'| {label} | ' + ' | '.join(cell(stat(runs, name, epoch, sp, m), d) for _, sp, m, d in columns) + ' |')
    return out + ['']


COLUMNS = [('FID CNN', 'cnn', 'fid', 1), ('P CNN', 'cnn', 'precision', 3), ('R CNN', 'cnn', 'recall', 3),
           ('KL classes', 'cnn', 'class_kl', 3), ('FID Inception', 'inception', 'fid', 1),
           ('P Inception', 'inception', 'precision', 3), ('R Inception', 'inception', 'recall', 3)]


def paired(runs, variant, K):
    """OBRS - DRS seed by seed at budget K: mean difference and number of seeds where OBRS is better."""
    # For a given seed, OBRS and DRS use the same G, the same D and the same z: only the rule differs.
    # The difference seed by seed removes the variation between trainings (about ±5 FID CNN), so a
    # small but systematic gap shows up as 3/3 wins even when it is smaller than the std over seeds.
    cells = []
    for space, metric, lower_is_better in [('cnn', 'fid', True), ('inception', 'fid', True),
                                           ('inception', 'precision', False), ('cnn', 'recall', False)]:
        a = runs.get((f'{variant}/obrs_K{K:g}', 100, space), {})
        b = runs.get((f'{variant}/drs_K{K:g}', 100, space), {})
        d = [a[s][metric] - b[s][metric] for s in sorted(set(a) & set(b))]
        wins = sum((x < 0) if lower_is_better else (x > 0) for x in d)
        cells.append(f'{np.mean(d):+.3f} ({wins}/{len(d)})' if d else '-')
    return cells


# Candidates for the second method: plain G and OBRS K = 5 at their last epoch. Same seed as the reference.
CANDIDATES = [('référence', 'baseline', 100), ('TTUR', 'ttur', 100), ('R1', 'r1', 100),
              ('feature matching', 'fm', 100), ('200 epochs', 'long', 200)]


def screening(runs):
    """Seed 0 only, so the ± is meaningless: it discards candidates (noise between seeds: about ±5 FID CNN)."""
    seed0 = {k: {'0': v['0']} for k, v in runs.items() if '0' in v}
    rows = [(f'{label}, {lab}', f'{v}/{c}', e) for label, v, e in CANDIDATES
            for lab, c in [('G seul', 'plain'), ('OBRS K = 5', 'obrs_K5')]]
    return table(seed0, 'Screening of the training methods (seed 0 only)', rows, COLUMNS)


# Ablation at 100 epochs, same batch and same number of steps: each line adds one component.
# The cost of each line is measured by timing.py (results/timing.md).
ABLATION = [('Baseline', 'baseline/plain'), ('TTUR seul', 'ttur/plain'),
            ('OBRS K = 2 seul', 'baseline/obrs_K2'), ('OBRS K = 5 seul', 'baseline/obrs_K5'),
            ('TTUR + OBRS K = 2', 'ttur/obrs_K2'), ('TTUR + OBRS K = 5', 'ttur/obrs_K5'),
            ('EMA seul', 'ema9999/plain'), ('EMA + OBRS K = 2', 'ema9999/obrs_K2'), ('EMA + OBRS K = 5', 'ema9999/obrs_K5')]


# Trend in the decay of the EMA: 0 is the baseline; 0.999 averages about one epoch (938 steps), 0.9999 about ten.
DECAYS = [('0', 'baseline'), ('0,99', 'ema99'), ('0,999', 'ema'), ('0,9999', 'ema9999')]


def summary(runs):
    lines = ['# Results', '', 'Written by `python make_figures.py` from `results/results.csv`: mean ± std over seeds, '
             '10 000 images per evaluation, k = 3.', '']
    variants = [v for v in VARIANTS if any(k[0].startswith(v + '/') for k in runs)]
    # main table of the report: each line changes one thing (D, or the budget of OBRS)
    core = [(f'{VARIANTS[v][0]}, {lab}', f'{v}/{c}', 100) for v in variants
            for lab, c in [('G seul', 'plain'), ('OBRS K = 2', 'obrs_K2'), ('OBRS K = 5', 'obrs_K5')]]
    lines += table(runs, 'The 2 x 2 design: variant of D x OBRS (epoch 100)', core, COLUMNS)
    lines += screening(runs)
    lines += table(load(seeds=COMMON), 'Trend in the decay of the EMA (epoch 100, seeds 0, 1, 2)',
                   [(f'{d}, {lab}', f'{v}/{c}', 100) for d, v in DECAYS
                    for lab, c in [('G seul', 'plain'), ('OBRS K = 5', 'obrs_K5')]], COLUMNS)
    lines += table(runs, 'Ablation: training method x OBRS (epoch 100)', [(lab, n, 100) for lab, n in ABLATION],
                   COLUMNS + [('acceptance', 'cnn', 'acceptance', 3)])
    for v in variants:
        rows = [(f'{METHODS[m][0] if K > 1 else "G seul"} K = {K:g}', f'{v}/{config(m, K)}', 100)
                for m in METHODS for K in BUDGETS if K > 1 or m == 'obrs']
        lines += table(runs, f'Rejection grid - {VARIANTS[v][0]} (epoch 100)', rows,
                       COLUMNS + [('acceptance', 'cnn', 'acceptance', 3)])
        lines += table(runs, f'Training curve - {VARIANTS[v][0]} (plain G)',
                       [(f'epoch {e}', f'{v}/plain', e) for e in range(10, 101, 10)], COLUMNS)
        lines += [f'### OBRS - DRS by seed - {VARIANTS[v][0]} (seeds where OBRS is better)', '',
                  '| K | FID CNN | FID Inception | P Inception | R CNN |', '|---|---|---|---|---|']
        lines += [f'| {K:g} | ' + ' | '.join(paired(runs, v, K)) + ' |' for K in BUDGETS[1:]] + ['']
    lines += ['### Do the curves of G move more than those of the EMA? (plain G, FID)', '',
              '| | FID steps upwards, epochs 50 to 100 | mean abs. second difference, epochs 70 to 100 |', '|---|---|---|']
    for space in ('inception', 'cnn'):
        for v in ('baseline', 'ema9999'):
            curve = lambda s, epochs: [runs[(f'{v}/plain', e, space)][s]['fid'] for e in epochs]
            seeds = sorted(runs[(f'{v}/plain', 100, space)])
            up = sum((np.diff(curve(s, range(50, 101, 10))) > 0).sum() for s in seeds)
            rough = np.mean([np.abs(np.diff(curve(s, range(70, 101, 10)), 2)).mean() for s in seeds])
            lines.append(f'| {v}, {space} | {up} / {5 * len(seeds)} | {rough:.2f} |')
    lines.append('')
    os.makedirs('results', exist_ok=True)
    with open('results/summary.md', 'w') as f:
        f.write('\n'.join(lines))


def style(ax, title, xlabel):
    ax.set_title(title, color=INK, loc='left', fontsize=9)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def line(ax, xs, stats, color, ls, label):
    """Mean line with markers and a ±1 std band; missing points are skipped."""
    pts = [(x, s) for x, s in zip(xs, stats) if s is not None]
    if not pts:
        return
    x = np.array([p[0] for p in pts])
    m, sd = np.array([p[1][0] for p in pts]), np.array([p[1][1] for p in pts])
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, m, ls, color=color, lw=2, marker='o', ms=4, label=label)


PANELS = [('FID (espace CNN)', 'cnn', 'fid'), ('Rappel (espace CNN)', 'cnn', 'recall'),
          ('KL des classes', 'cnn', 'class_kl'), ('FID (espace Inception)', 'inception', 'fid')]


def figures(runs):
    os.makedirs('figures', exist_ok=True)
    epochs = list(range(10, 101, 10))
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    for ax, (title, space, metric) in zip(axes, PANELS):
        for v, (label, color) in VARIANTS.items():
            if color is None:
                continue
            line(ax, epochs, [stat(runs, f'{v}/plain', e, space, metric) for e in epochs], color, '-', label)
        if metric == 'fid':  # from ~1000 at epoch 10 to ~50: log scale keeps the end readable
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        style(ax, title, 'epoch')
    axes[0].legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.18, top=0.88, wspace=0.28)
    fig.savefig('figures/curve.pdf')
    plt.close(fig)

    panels = [('FID (espace CNN)', 'cnn', 'fid'), ('Précision (espace Inception)', 'inception', 'precision'),
              ('Rappel (espace CNN)', 'cnn', 'recall'), ('KL des classes', 'cnn', 'class_kl')]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    for ax, (title, space, metric) in zip(axes, panels):
        for v, (vlabel, color) in VARIANTS.items():
            if color is None:
                continue
            for m, (mlabel, ls) in METHODS.items():
                line(ax, BUDGETS, [stat(runs, f'{v}/{config(m, K)}', 100, space, metric) for K in BUDGETS],
                     color, ls, f'{mlabel}, {vlabel}')
        ax.set_xscale('log')
        ax.set_xticks(BUDGETS, [f'{K:g}' for K in BUDGETS])
        ax.minorticks_off()
        style(ax, title, 'budget K (K = 1 : G seul)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False, fontsize=7,
               labelcolor=INK)
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.18, top=0.80, wspace=0.28)
    fig.savefig('figures/budget.pdf')
    plt.close(fig)

    panels = [('FID (espace Inception)', 'inception', 'fid'), ('Précision (espace Inception)', 'inception', 'precision'),
              ('Rappel (espace Inception)', 'inception', 'recall'), ('FID (espace CNN)', 'cnn', 'fid')]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.4))
    xs = range(len(DECAYS))
    common = load(seeds=COMMON)
    for ax, (title, space, metric) in zip(axes, panels):
        for c, label, color in [('plain', 'G seul', VARIANTS['baseline'][1]), ('obrs_K5', 'OBRS K = 5', VARIANTS['ema9999'][1])]:
            line(ax, xs, [stat(common, f'{v}/{c}', 100, space, metric) for _, v in DECAYS], color, '-', label)
        ax.set_xticks(list(xs), [d for d, _ in DECAYS])
        style(ax, title, "décroissance de l'EMA (0 : sans EMA)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, fontsize=7, labelcolor=INK)
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.2, top=0.8, wspace=0.28)
    fig.savefig('figures/ema_decay.pdf')
    plt.close(fig)


if __name__ == '__main__':
    runs = load()
    summary(runs)
    figures(runs)
    print('Written: results/summary.md, figures/curve.pdf, figures/budget.pdf, figures/ema_decay.pdf')
