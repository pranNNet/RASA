'''
ablations/plot_ablations.py

Figures for the ablation sub-suite, from ordinary evaluate.py results files (training ablations, seed runs and the
test-time variants of run_variants.py). Config: configs/ablations.yaml.
  figures:  one figure per entry, <name>.png: L1 (mean over samples and variables) vs snapshot. A seed group is drawn
            as its mean with a band from the lowest to the highest seed; single runs as lines beside it.
  sweeps:   one figure per entry, <name>.png: L1 at chosen snapshots vs time per snapshot, one point per run, labelled
            with its value (e.g. the refinement tolerance): the accuracy vs cost curve.

Run from rasa/:  python -m evaluation.ablations.plot_ablations [--config evaluation/configs/ablations.yaml]
'''
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from preprocess.data import load_config


def l1_curve(path):
    '''results file -> L1 per snapshot [T] (mean over samples and variables; NaN where not scored)'''
    with np.load(path) as r:
        l1 = r['l1']
    with warnings.catch_warnings():                                     # snapshots not scored (k > 1): NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.where(np.isfinite(l1), l1, np.nan), axis=(0, 2))


def step_time(path):
    with np.load(path) as r:
        return np.nanmean(r['step_time'])


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=150, bbox_inches='tight')
    plt.close(fig)


def curve_figure(fig_cfg, out):
    fig, ax = plt.subplots(figsize=(5.6, 4))
    q = 0
    for label, files in (fig_cfg.get('seed_groups') or {}).items():
        files = [f for f in files if os.path.exists(f)]
        if not files:
            continue
        v = np.array([l1_curve(f) for f in files])                    # [seeds, T]
        t = np.flatnonzero(np.isfinite(v).all(0))
        ax.plot(t + 1, v[:, t].mean(0), color=f'C{q}', label=f'{label} (mean of {len(files)} seeds)')
        ax.fill_between(t + 1, v[:, t].min(0), v[:, t].max(0), color=f'C{q}', alpha=0.2, lw=0)
        q += 1
    for f in fig_cfg.get('runs') or []:
        if os.path.exists(f):
            v = l1_curve(f)
            t = np.flatnonzero(np.isfinite(v))
            with np.load(f) as r:
                ax.plot(t + 1, v[t], '--', color=f'C{q}', label=str(r['label']))
            q += 1
    ax.set(xlabel='snapshot', ylabel='L1 (mean over samples and variables)', title=fig_cfg.get('title', ''))
    ax.legend(fontsize=8)
    _save(fig, out, f"{fig_cfg['name']}.png")


def sweep_figure(sw, out):
    runs = [r for r in sw['runs'] if os.path.exists(r['file'])]
    if not runs:
        return
    x = np.array([step_time(r['file']) for r in runs])
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for j, s in enumerate(sw['steps']):
        y = np.array([l1_curve(r['file'])[s - 1] for r in runs])
        o = np.argsort(x)
        ax.plot(x[o], y[o], 'o-', color=f'C{j}', label=f'snapshot {s}')
        for r, x_, y_ in zip(runs, x, y):
            ax.annotate(f"{r['value']}", (x_, y_), xytext=(3, 3), textcoords='offset points', fontsize=7)
    ax.set(xlabel='time per snapshot (s)', ylabel='L1 (mean over samples and variables)',
           title=sw.get('title', ''))
    ax.legend(title=sw.get('value_label'), fontsize=8)
    _save(fig, out, f"{sw['name']}.png")


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/ablations.yaml')
    cfg = load_config(p.parse_args().config)
    out = cfg['figure_dir']
    os.makedirs(out, exist_ok=True)
    for f in cfg.get('figures') or []:
        curve_figure(f, out)
    for sw in cfg.get('sweeps') or []:
        sweep_figure(sw, out)
    print('saved to', out)
