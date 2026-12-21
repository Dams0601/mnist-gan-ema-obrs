"""Figures of the report, at their printed size, from results/ only.

  python report_figures.py        (python report_figures.py --en: English labels, files *_en.pdf for report/main_en.tex)
  -> figures/report_trends.pdf  trends in the decay of the EMA and in the budget K
     figures/report_obrs.pdf    what OBRS sees: logits of D, accept rule, images of highest and lowest logit
     figures/report_classes.pdf digits of each configuration, and precision-recall plane in both spaces
     figures/report_images.pdf, docs/images/comparaison.png  first 64 images of each configuration, seed 1
                                (docs/images/grids/, copied from runs/*/grids/)
One code everywhere: color = training (blue baseline, orange EMA), filling = generation (hollow G alone, filled OBRS).
"""
import csv
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FuncFormatter, ScalarFormatter

from make_figures import BUDGETS, COLLAPSED, COMMON, DECAYS, GRID, INK, MUTED, config, load, stat

BLUE, ORANGE, GRAY = '#2a78d6', '#eb6834', '#8a8984'
WIDTH = 6.7  # inches: text width of the report
ENGLISH = '--en' in sys.argv
LABELS = {'G seul': 'G alone', 'Précision Inception': 'Inception precision', 'Rappel Inception': 'Inception recall', 'Rappel CNN': 'CNN recall',
          'FID Inception': 'Inception FID', 'FID CNN': 'CNN FID', 'KL des classes': 'Class KL', 'Rappel, EMA + OBRS': 'Recall, EMA + OBRS',
          'décroissance λ (0 : baseline)': 'decay λ (0: baseline)', 'budget K (1 : G seul)': 'budget K (1: G alone)',
          'Règle OBRS et logits de D (EMA 0,9999, seed 1)': 'OBRS rule and logits of D (EMA 0.9999, seed 1)', 'images de G': 'images of G',
          'densité': 'density', 'Les 32 logits les plus hauts : toujours gardées': 'The 32 highest logits: always kept',
          'Les 32 logits les plus bas : presque toujours rejetées': 'The 32 lowest logits: almost always rejected',
          'Part de chaque chiffre (%, référence 10 %)': 'Share of each digit (%, reference 10 %)', 'chiffre prédit par le CNN du juge': 'digit predicted by the judge CNN',
          'Plan PR, Inception': 'PR plane, Inception', 'Plan PR, CNN': 'PR plane, CNN', 'rappel': 'recall', 'précision': 'precision'}
plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 7, 'pdf.fonttype': 42, 'axes.axisbelow': True})
CONFIGS = [('Baseline', 'baseline/plain', BLUE, False), ('OBRS K = 10', 'baseline/obrs_K10', BLUE, True),
           ('EMA', 'ema9999/plain', ORANGE, False), ('EMA + OBRS K = 10', 'ema9999/obrs_K10', ORANGE, True)]


def clean(ax, title=None, xlabel=None, ylabel=None, grid='y'):
    if title:
        ax.set_title(title, color=INK, loc='left')
    ax.set_xlabel(xlabel or '', color=MUTED)
    ax.set_ylabel(ylabel or '', color=MUTED)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=2.5)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    for axis in (ax.xaxis, ax.yaxis):  # decimal comma on every numeric axis
        if isinstance(axis.get_major_formatter(), ScalarFormatter):
            axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('-', '−') if ENGLISH else f'{v:g}'.replace('.', ',').replace('-', '−')))


def english(text):
    text = LABELS.get(text, text)
    text = re.sub(r'^(OBRS|DRS), EMA 0,9999', r'\1, EMA 0.9999', text)
    return re.sub(r'(\d),(\d)', r'\1.\2', text)


def save(fig, path, **options):
    if ENGLISH:
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                formatter = axis.get_major_formatter()
                if isinstance(formatter, FixedFormatter):
                    formatter.seq = [english(s) for s in formatter.seq]
        for text in fig.findobj(Text):
            text.set_text(english(text.get_text()))
        path = path.replace('.pdf', '_en.pdf')
    fig.savefig(path, **options)


def mnist_train(space):
    """Precision and recall of MNIST train against MNIST test: the ceiling of the estimator (results/diagnostics.md)."""
    head, row = [next(l for l in open('results/diagnostics.md') if l.startswith(s)) for s in ('| | pixel', '| MNIST train |')]
    cells = dict(zip([c.strip() for c in head.split('|')], [c.strip() for c in row.split('|')]))
    return [float(cells[f'{m} {space}'].split()[0]) for m in 'RP']


def plane(ax, runs, space, title, limits):
    """Precision-recall plane of the four configurations, with MNIST train against test as the ceiling."""
    point = lambda n: [stat(runs, n, 100, space, m) for m in ('recall', 'precision')]
    for label, name, color, filled in CONFIGS:
        r, p = point(name)
        ax.errorbar(r[0], p[0], xerr=r[1], yerr=p[1], fmt='o', ms=4.5, mfc=color if filled else 'white', mec=color,
                    mew=1.1, ecolor=color, elinewidth=.8, capsize=0, label=label, zorder=3)
    r, p = mnist_train(space)
    ax.plot(r, p, marker='*', ms=8, color=GRAY, ls='none', label='MNIST train', zorder=3)
    ax.set(xlim=limits[0], ylim=limits[1])
    clean(ax, title, 'rappel', 'précision', grid='both')


def band(ax, xs, stats, color, ls='-', label=None, filled=True, log=False):
    pts = [(x, s) for x, s in zip(xs, stats) if s is not None]
    x = np.array([p[0] for p in pts])
    m, sd = np.array([p[1][0] for p in pts]), np.array([p[1][1] for p in pts])
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=.13, linewidth=0)
    ax.plot(x, m, ls, color=color, lw=1.5, marker='o', ms=3.5, mfc=color if filled else 'white', mec=color, mew=.9, label=label)


def trends(runs):
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 2.9))
    xs = range(len(DECAYS))
    common = load(seeds=COMMON)
    for ax, (title, space, metric) in zip(axes[0], [('FID Inception', 'inception', 'fid'), ('Précision Inception', 'inception', 'precision'),
                                                    ('Rappel Inception', 'inception', 'recall'), ('Rappel CNN', 'cnn', 'recall')]):
        band(ax, xs, [stat(common, f'{v}/plain', 100, space, metric) for _, v in DECAYS], ORANGE, ':', 'G seul', filled=False)
        band(ax, xs, [stat(common, f'{v}/obrs_K10', 100, space, metric) for _, v in DECAYS], ORANGE, '-', 'OBRS K = 10')
        ax.set_xticks(list(xs), [english(d) if ENGLISH else d for d, _ in DECAYS])
        clean(ax, title, 'décroissance λ (0 : baseline)')
    axes[0][0].legend(frameon=False, labelcolor=INK, loc='upper right')
    for ax, (title, space, metric) in zip(axes[1], [('FID Inception', 'inception', 'fid'), ('FID CNN', 'cnn', 'fid'), ('KL des classes', 'cnn', 'class_kl')]):
        for v, color, name in (('baseline', BLUE, 'baseline'), ('ema9999', ORANGE, 'EMA 0,9999')):
            for m, ls, mname in (('obrs', '-', 'OBRS'), ('drs', '--', 'DRS')):
                band(ax, BUDGETS, [stat(runs, f'{v}/{config(m, K)}', 100, space, metric) for K in BUDGETS], color, ls, f'{mname}, {name}')
    ax = axes[1][3]
    for space, ls, label in (('inception', '-', 'Inception'), ('cnn', ':', 'CNN')):
        band(ax, BUDGETS, [stat(runs, f"ema9999/{config('obrs', K)}", 100, space, 'recall') for K in BUDGETS], ORANGE, ls, label)
    ax.legend(frameon=False, labelcolor=INK, loc='center right')
    for ax, title in zip(axes[1], ('FID Inception', 'FID CNN', 'KL des classes', 'Rappel, EMA + OBRS')):
        ax.set_xscale('log')
        ax.set_xticks(BUDGETS, [f'{K:g}' if ENGLISH else f'{K:g}'.replace('.', ',') for K in BUDGETS])
        ax.minorticks_off()
        clean(ax, title, 'budget K (1 : G seul)')
    fig.legend(*axes[1][0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, labelcolor=INK, handlelength=3.2)
    fig.subplots_adjust(left=.05, right=.972, bottom=.185, top=.93, wspace=.3, hspace=.72)
    save(fig, 'figures/report_trends.pdf')
    plt.close(fig)


def mosaic(images, cols):
    rows = len(images) // cols
    pad = np.ones((rows * 29 + 1, cols * 29 + 1)) * .5
    for i, im in enumerate(images):
        y, x = 1 + (i // cols) * 29, 1 + (i % cols) * 29
        pad[y:y + 28, x:x + 28] = im
    return pad


def obrs_figure():
    d = np.load('results/logits.npz')
    fig = plt.figure(figsize=(WIDTH, 1.95))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 1.15], left=.07, right=.995, bottom=.2, top=.89,
                          hspace=.22, wspace=.06)
    top, bottom = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    x = np.linspace(-6, 8, 400)
    for K, log_c, ls in zip(d['K'], d['log_c'], ('-', '--', ':')):
        top.plot(x, np.exp(np.minimum(0, x + log_c)), ls, color=ORANGE, lw=1.5, label=f'K = {K}')
    clean(top, 'Règle OBRS et logits de D (EMA 0,9999, seed 1)', None, 'a(x)')
    top.legend(frameon=False, labelcolor=INK, loc='lower right')
    top.set(xlim=(-6, 8), ylim=(0, 1.05))
    top.tick_params(labelbottom=False)
    bins = np.linspace(-6, 8, 57)
    bottom.hist(d['fake'], bins=bins, density=True, color=ORANGE, alpha=.55, label='images de G')
    bottom.hist(d['real'], bins=bins, density=True, histtype='step', color=INK, lw=1, label='MNIST test')
    clean(bottom, None, 'logit D(x) = log r̂(x)', 'densité')
    bottom.set_xlim(-6, 8)
    bottom.legend(frameon=False, labelcolor=INK, loc='upper right')
    for row, key, title in ((0, 'highest', 'Les 32 logits les plus hauts : toujours gardées'),
                                (1, 'lowest', 'Les 32 logits les plus bas : presque toujours rejetées')):
        ax = fig.add_subplot(gs[row, 1])
        ax.imshow(mosaic(d[key][:32], 16)[:, :], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(title, color=INK, loc='left', fontsize=7.5, pad=2)
        ax.axis('off')
    save(fig, 'figures/report_obrs.pdf')
    plt.close(fig)


def class_shares():
    """{name: (mean, std) of the share of each digit over the seeds}, at epoch 100, last row of each seed."""
    rows = defaultdict(dict)
    for r in csv.DictReader(open('results/results.csv')):
        if r['epoch'] == '100' and r['space'] == 'cnn' and r['seed'] != COLLAPSED:
            rows[r['name']][r['seed']] = [float(v) for v in r['class_hist'].split(';')]
    return {n: (np.mean(list(v.values()), 0), np.std(list(v.values()), 0, ddof=1)) for n, v in rows.items() if len(v) > 1}


def classes(runs):
    fig = plt.figure(figsize=(WIDTH, 1.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 1, 1], left=.05, right=.99, bottom=.21, top=.78, wspace=.27)
    ax = fig.add_subplot(gs[0])
    shares = class_shares()
    w = .2
    for i, (label, name, color, filled) in enumerate(CONFIGS):
        m, sd = shares[name]
        ax.bar(np.arange(10) + (i - 1.5) * w, 100 * m, w * .9, yerr=100 * sd, color=color if filled else 'white', edgecolor=color,
               linewidth=.8, error_kw=dict(elinewidth=.5, ecolor=MUTED))
    ax.axhline(10, color=INK, lw=.8, ls='--')
    ax.set_xticks(range(10))
    clean(ax, 'Part de chaque chiffre (%, référence 10 %)', 'chiffre prédit par le CNN du juge')
    ax.set_ylim(0, 22)
    inception, cnn = fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    plane(inception, runs, 'inception', 'Plan PR, Inception', ((.35, .85), (.3, .85)))
    plane(cnn, runs, 'cnn', 'Plan PR, CNN', ((.64, .9), (.8, .9)))
    fig.legend(*inception.get_legend_handles_labels(), loc='upper center', ncol=5, frameon=False, labelcolor=INK, handletextpad=.2, columnspacing=1.3)
    save(fig, 'figures/report_classes.pdf')
    plt.close(fig)


def images():
    panels = [('Baseline', 'baseline'), ('OBRS K = 10', 'obrs_K10'), ('EMA 0,9999', 'ema'), ('EMA + OBRS K = 10', 'ema_obrs_K10')]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.83))
    for ax, (title, name) in zip(axes, panels):
        ax.imshow(plt.imread(f'docs/images/grids/{name}.png'), interpolation='nearest')
        ax.set_title(title, color=INK, fontsize=11.5, pad=3)
        ax.axis('off')
    fig.subplots_adjust(left=.002, right=.998, bottom=.005, top=.86, wspace=.03)
    save(fig, 'figures/report_images.pdf', dpi=300)
    if not ENGLISH:
        fig.savefig('docs/images/comparaison.png', dpi=250)
    plt.close(fig)


if __name__ == '__main__':
    runs = load()
    trends(runs)
    obrs_figure()
    classes(runs)
    images()
    print('Written: figures/report_trends.pdf, report_obrs.pdf, report_classes.pdf, report_images.pdf')
