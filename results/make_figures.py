#!/usr/bin/env python3
"""Wykresy podsumowania N=2 z results/data/*.csv -> results/figures/*.png.

  python results/make_figures.py
Dane zebrane z przebiegów na Rysach (runs/*/metrics.json, ocena train w trybie eval,
train.py --eval-only --refine-steps 100); opis w results/README.md.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE / 'data', HERE / 'figures'

# Kolory: kategorie = alpha (stała kolejność), tekst i siatka w odcieniach szarości.
ALPHA_COLOR = {0.0: '#257de0', 0.5: '#f47230', 1.0: '#00b894'}
ALPHA_LABEL = {0.0: 'α = 0 (nadzorowany)', 0.5: 'α = 0.5', 1.0: 'α = 1 (physics-informed)'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e5e5e5'
plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
    'ytick.color': TEXT2, 'text.color': TEXT, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2, 'lines.markersize': 6,
    'legend.frameon': False, 'figure.dpi': 130, 'savefig.bbox': 'tight',
})


def load_runs():
    rows = list(csv.DictReader(open(DATA / 'runs.csv')))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def agg(rows, key, **filt):
    """{(alpha, n_train): (średnia, min, max)} po seedach."""
    g = defaultdict(list)
    for r in rows:
        if all(r[k] == v for k, v in filt.items()) and isinstance(r.get(key), float):
            g[(r['alpha'], int(r['n_train']))].append(r[key])
    return {k: (np.mean(v), np.min(v), np.max(v)) for k, v in g.items()}


def series(ax, data, alpha, **kw):
    pts = sorted((n, m, lo, hi) for (a, n), (m, lo, hi) in data.items() if a == alpha)
    if not pts:
        return
    n, m, lo, hi = map(np.array, zip(*pts))
    ax.errorbar(n, m, yerr=[m - lo, hi - m], color=ALPHA_COLOR[alpha], capsize=3, elinewidth=1, **kw)


def log_axes(ax, ylabel):
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks([100, 300, 1000], ['100', '300', '1000'])
    ax.minorticks_off()
    ax.set_xlabel('liczba map treningowych n')
    ax.set_ylabel(ylabel)


def fig1(rows):
    """Krzywa uczenia: błąd theta enkodera vs n, przed i po dopasowaniu, test i OOD."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, split, title in ((axes[0], 'test', 'a) test (zakres treningowy)'),
                             (axes[1], 'ood', 'b) OOD (zakres θ 1.5× szerszy)')):
        before = agg(rows, f'{split}_theta_mse', encoder='cnn_m')
        after = agg(rows, f'{split}_ref_theta_mse', encoder='cnn_m')
        for a in ALPHA_COLOR:
            series(ax, before, a, marker='o', ls='-')
            series(ax, after, a, marker='s', ls='--', mfc='white')
        log_axes(ax, 'błąd θ (MSE, znorm. do zakresu)')
        ax.set_title(title, loc='left')
    handles = [Line2D([], [], color=c, marker='o', label=ALPHA_LABEL[a]) for a, c in ALPHA_COLOR.items()]
    handles += [Line2D([], [], color=TEXT2, marker='o', label='sam enkoder'),
                Line2D([], [], color=TEXT2, marker='s', mfc='white', ls='--', label='+ dopasowanie (100 kroków)')]
    fig.legend(handles=handles, loc='outside lower center', ncol=5)
    fig.suptitle('N=2, cnn_m: błąd θ w funkcji liczby danych (średnia i rozrzut 3 seedów)', x=0.01, ha='left')
    fig.savefig(FIG / 'fig1_skalowanie.png')


def fig2(rows):
    """Przeuczenie: theta MSE train (eval) vs test i luka test/train."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    tr, te = agg(rows, 'train_theta_mse', encoder='cnn_m'), agg(rows, 'test_theta_mse', encoder='cnn_m')
    for a in (0.0, 1.0):
        series(axes[0], te, a, marker='o', ls='-')
        series(axes[0], tr, a, marker='o', ls=':', mfc='white')
    log_axes(axes[0], 'błąd θ (MSE, znorm.)')
    axes[0].set_title('a) train (tryb eval) i test', loc='left')
    g = defaultdict(list)
    for r in rows:
        if r['encoder'] == 'cnn_m':
            g[(r['alpha'], int(r['n_train']))].append(r['test_theta_mse'] / r['train_theta_mse'])
    gap = {k: (np.mean(v), np.min(v), np.max(v)) for k, v in g.items()}
    for a in ALPHA_COLOR:
        series(axes[1], gap, a, marker='o', ls='-')
    axes[1].set_xscale('log')
    axes[1].set_xticks([100, 300, 1000], ['100', '300', '1000'])
    axes[1].minorticks_off()
    axes[1].axhline(1, color=TEXT2, lw=1, ls='--')
    axes[1].set_xlabel('liczba map treningowych n')
    axes[1].set_ylabel('luka: błąd θ test / train')
    axes[1].set_ylim(bottom=0)
    axes[1].set_title('b) luka uogólniania (1 = brak przeuczenia)', loc='left')
    handles = [Line2D([], [], color=c, marker='o', label=ALPHA_LABEL[a]) for a, c in ALPHA_COLOR.items()]
    handles += [Line2D([], [], color=TEXT2, marker='o', label='test'),
                Line2D([], [], color=TEXT2, marker='o', mfc='white', ls=':', label='train')]
    fig.legend(handles=handles, loc='outside lower center', ncol=5)
    fig.suptitle('N=2, cnn_m: przeuczenie enkodera (bez dopasowania)', x=0.01, ha='left')
    fig.savefig(FIG / 'fig2_przeuczenie.png')


def fig3(rows):
    """Dopasowanie: trajektoria zbieżności i odsetek zbieżnych map OOD."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    traj = defaultdict(list)
    for r in csv.DictReader(open(DATA / 'refine_trajectory.csv')):
        traj[r['start']].append((int(r['step']), float(r['theta_mse'])))
    styles = {'alpha=1, n=1000': (1.0, '-'), 'alpha=1, n=100': (1.0, '--'), 'alpha=0, n=100': (0.0, '--')}
    for start, pts in traj.items():
        a, ls = styles[start]
        s, v = zip(*sorted(pts))
        v = np.maximum(v, 1e-16)
        axes[0].plot(s, v, color=ALPHA_COLOR[a], ls=ls, marker='o', label=start.replace('alpha', 'start: α'))
    axes[0].set_yscale('log')
    axes[0].set_xlabel('krok dopasowania (Adam na θ, lr 1e-3)')
    axes[0].set_ylabel('błąd θ (MSE, znorm.)')
    axes[0].set_title('a) zbieżność do prawdziwego θ (60 map testowych)', loc='left')
    axes[0].legend(loc='lower left')

    conv = agg(rows, 'ood_ref_converged', encoder='cnn_m')
    conv = {k: (100 * m, 100 * lo, 100 * hi) for k, (m, lo, hi) in conv.items()}
    small = agg(rows, 'ood_ref_converged', encoder='cnn_s')
    for a in ALPHA_COLOR:
        series(axes[1], conv, a, marker='o', ls='-')
        if (a, 1000) in small:
            axes[1].plot([1000 * (0.94 + 0.06 * a)], [100 * small[(a, 1000)][0]], marker='D', ls='none',
                         color=ALPHA_COLOR[a], mfc='white', mew=2)
    axes[1].set_xscale('log')
    axes[1].set_xticks([100, 300, 1000], ['100', '300', '1000'])
    axes[1].minorticks_off()
    axes[1].set_ylim(50, 100)
    axes[1].set_xlabel('liczba map treningowych n')
    axes[1].set_ylabel('mapy OOD zbieżne do θ (%)')
    axes[1].set_title('b) OOD po 100 krokach (lr 1e-2)', loc='left')
    axes[1].text(880, 67.5, 'cnn_s (18 tys. wag) ◇', color=TEXT2, ha='right', va='center')
    axes[1].text(950, 95, 'cnn_m (295 tys. wag) ●', color=TEXT2, ha='right', va='center')
    handles = [Line2D([], [], color=c, marker='o', label=ALPHA_LABEL[a]) for a, c in ALPHA_COLOR.items()]
    axes[1].legend(handles=handles, loc='lower left')
    fig.suptitle('N=2: dopasowanie θ do mapy przez dekoder, start z predykcji enkodera', x=0.01, ha='left')
    fig.savefig(FIG / 'fig3_dopasowanie.png')


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    rows = load_runs()
    fig1(rows)
    fig2(rows)
    fig3(rows)
    print('zapisano', *sorted(p.name for p in FIG.glob('*.png')))
