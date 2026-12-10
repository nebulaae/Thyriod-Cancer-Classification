"""
make_figures.py — regenerate every results figure of the paper from the raw telemetry (vector PDF).

Inputs (results/ and graphs/) → outputs paper/figures/*.pdf. Missing inputs are skipped.
Usage: python benchmarks/make_figures.py
"""

import os, json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
FIG = R('paper', 'figures')
NAVY, CORAL, STAIN, SLATE, GREEN = '#1B2A4A', '#E86B4C', '#9C3D7E', '#56657F', '#2E8B6E'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})
W1, W2 = 3.45, 7.1   # IEEE single / double column width (in)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight')
    os.makedirs(os.path.join(FIG, 'png'), exist_ok=True)      # raster copies for the slides only
    fig.savefig(os.path.join(FIG, 'png', name.replace('.pdf', '.png')), bbox_inches='tight', dpi=220)
    plt.close(fig)
    print('wrote', name)


def have(*paths):
    return all(os.path.exists(p) for p in paths)


def fig_stress():
    p = R('results', 'telemetry', 'stress_levels.csv')
    if not have(p):
        return
    lv = pd.read_csv(p)
    ramp = lv[lv.phase == 'ramp']
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    ax.plot(ramp.level, ramp.p50_ms / 1000, 'o-', color=NAVY, label='p50 latency')
    ax.plot(ramp.level, ramp.p95_ms / 1000, 's--', color=CORAL, label='p95 latency')
    ax.set_xscale('log', base=2)
    ax.set_xticks(ramp.level, [str(int(v)) for v in ramp.level])
    ax.set_xlabel('Concurrent clients')
    ax.set_ylabel('End-to-end latency (s)')
    ax2 = ax.twinx()
    ax2.spines['right'].set_visible(True)
    ax2.bar(ramp.level, ramp.throughput_rps, width=ramp.level * 0.35, color=GREEN, alpha=0.25, label='throughput')
    ax2.set_ylabel('Successful requests/s')
    bp = int(lv.breaking_point.iloc[0]) if 'breaking_point' in lv else -1
    if bp > 0:
        ax.axvline(bp, color=STAIN, lw=0.8, ls=':')
        ax.text(bp, ax.get_ylim()[1] * 0.55, 'breaking point ', color=STAIN, va='top', ha='right', fontsize=6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper left', frameon=False)
    save(fig, 'stress_ramp.pdf')


def fig_bench():
    p = R('results', 'telemetry', 'bench_runs.csv')
    if not have(p):
        return
    b = pd.read_csv(p)
    devs = [d for d in ('cpu', 'cuda') if d in set(b.device)]
    fig, axes = plt.subplots(1, 2, figsize=(W1, 1.8))
    axes[0].boxplot([b[b.device == d].latency_mean_ms for d in devs], tick_labels=[d.upper() for d in devs],
                    widths=0.5, medianprops=dict(color=CORAL))
    axes[0].set_ylabel('Mean latency per run (ms)')
    axes[0].set_yscale('log')
    m = b.groupby('device').throughput_rps.agg(['mean', 'std']).loc[devs]
    axes[1].bar([d.upper() for d in devs], m['mean'], yerr=m['std'], color=[SLATE, NAVY][:len(devs)], capsize=3)
    axes[1].set_ylabel('Throughput (patients/s)')
    fig.tight_layout()
    save(fig, 'bench_cpu_gpu.pdf')


def fig_ablation():
    runs_p = R('results', 'ablation_runs.csv')
    if not have(runs_p):
        return
    r = pd.read_csv(runs_p)
    order = [c for c in ('A0_baseline', 'A1_freeze', 'A2_regularise', 'A3_full') if c in set(r.config)]
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    for i, c in enumerate(order):
        v = r[(r.config == c) & (r.tag.fillna('') == '')].test_AUROC
        ax.bar(i, v.mean(), yerr=v.std(ddof=1), color=[SLATE, STAIN, NAVY, CORAL][i], capsize=3, alpha=0.85)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=6, color='k', zorder=3)
    ax.set_xticks(range(len(order)), [c.split('_')[0] for c in order])
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel('Test AUROC (5 folds)')
    save(fig, 'ablation_auroc.pdf')


def fig_sensitivity():
    p = R('results', 'diagnostics', 'sensitivity.csv')
    if not have(p):
        return
    s = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(W1, 1.8), sharey=True)
    for ax, factor, xlabel in [(axes[0], 'patches', 'Cytology patches kept'),
                               (axes[1], 'noise_sigma', 'Gaussian noise $\\sigma$')]:
        d = s[s.factor == factor]
        g = d.groupby('value', sort=False).auroc.agg(['mean', 'std'])
        ax.errorbar(range(len(g)), g['mean'], yerr=g['std'], fmt='o-', color=NAVY, capsize=3)
        ax.set_xticks(range(len(g)), g.index)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel('Test AUROC (mean $\\pm$ SD)')
    fig.tight_layout()
    save(fig, 'sensitivity.pdf')


def fig_calibration_roc():
    m_p, o_p = R('graphs', 'metrics_all_folds.csv'), R('results', 'oof_predictions.csv')
    if not have(m_p, o_p):
        return
    m, o = pd.read_csv(m_p), pd.read_csv(o_p)
    fig, axes = plt.subplots(1, 2, figsize=(W1, 1.8))
    fpr, tpr, _ = roc_curve(o.label, o.p_cal)
    axes[0].plot(fpr, tpr, color=NAVY, label=f'AUROC {roc_auc_score(o.label, o.p_cal):.3f}')
    axes[0].plot([0, 1], [0, 1], ls=':', color='grey', lw=0.8)
    axes[0].set_xlabel('False-positive rate')
    axes[0].set_ylabel('True-positive rate')
    axes[0].legend(frameon=False, loc='lower right', fontsize=6)
    x = np.arange(len(m))
    axes[1].bar(x - 0.18, m['ECE'], 0.36, color=SLATE, label='raw')
    axes[1].bar(x + 0.18, m['ECE (cal)'], 0.36, color=CORAL, label='temperature-scaled')
    axes[1].axhline(0.05, color='k', ls='--', lw=0.7)
    axes[1].set_xticks(x, [f'F{int(f)}' for f in m.fold])
    axes[1].set_ylabel('ECE')
    axes[1].set_ylim(0, max(m['ECE'].max(), 0.05) * 1.6)
    axes[1].legend(frameon=False, fontsize=6, loc='upper left', ncol=2)
    fig.tight_layout()
    save(fig, 'roc_calibration.pdf')


if __name__ == '__main__':
    for f in (fig_stress, fig_bench, fig_ablation, fig_sensitivity, fig_calibration_roc):
        f()
