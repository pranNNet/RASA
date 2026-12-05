'''
compare_diagnostics.py

Cross-model figures from saved layer-2 and layer-3 results (no model is run). One line or marker per model; an entry
with several result folders is a seed group, drawn as its mean with a band (or bars) from the lowest to the highest
run.
    physics_by_level.png       physics error per level (jacobian_diagnostics.physics_error: transport speed, pressure
                               coefficient and sound speed vs Euler; 0 = exact Euler), smooth cells
    damping_by_level.png       real damping of sound and of entropy + vorticity waves per level (upwind units; 0 = Euler)
    direct_check_by_level.png  slope of predicted vs true one-step change per level, mean of the 4 variables (1 = right)
    physics_tests_summary.png  from physics_tests.py: shock speed error, RH residual, symmetry error, odd-even growth

Reads <jacobian_dir>/<folder>/jacobian.npz and <physics_dir>/<folder>/physics.npz; models without a file are left out
of that figure.

Run from rasa/:  python -m evaluation.compare_diagnostics [--config evaluation/configs/compare_diagnostics.yaml]
'''
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from preprocess.data import load_config


def _physics_error(d):
    '''as jacobian_diagnostics.physics_error (that module needs torch to import)'''
    return (np.mean(np.abs(d['speed_rho'] - d['u']) / (d['u'] + d['c']))
            + np.mean(np.abs(d['force'] - d['force_true']) / d['force_true'])
            + np.abs(np.nanmedian(d['sound_ratio']) - 1)) / 3


def _slope(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return (x[ok] * y[ok]).sum() / (x[ok] * x[ok]).sum()


def level_numbers(path):
    '''jacobian.npz -> dict of per-level arrays [L]: physics, damp_sound, damp_slow, direct'''
    with np.load(path) as r:
        L = len(r['cell_size'])
        lev = r['cell_level']
        c = {k[5:]: r[k] for k in r.files if k.startswith('cell_') and k != 'cell_size'}
        D = r['direct']
    out = {k: np.full(L, np.nan) for k in ['physics', 'damp_sound', 'damp_slow', 'direct']}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for l in range(L):
            m = lev == l
            if m.any():
                d = {k: v[m] for k, v in c.items()}
                out['physics'][l] = _physics_error(d)
                out['damp_sound'][l] = np.nanmean(d['nu_sound'] / d['damp_up'])
                out['damp_slow'][l] = np.nanmean(d['nu_slow'] / d['damp_up'])
            m = D[:, 0] == l
            if m.any():
                out['direct'][l] = np.nanmean([_slope(D[m, 5 + a], D[m, 1 + a]) for a in range(4)])
    return out


def physics_summary(path):
    '''physics.npz -> shock speed error (median |.| over cases), RH residual (median), symmetry error (mean over frames,
    symmetries and levels, one step), odd-even growth per step (largest of aligned and 45 degrees)'''
    with np.load(path) as r, warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        g = lambda k, f: f(r[k]) if k in r.files else np.nan
        return {'speed': g('shock_speed_err', lambda v: np.nanmedian(np.abs(v))),
                'rh': g('shock_rh', np.nanmedian),
                'sym': g('sym_step', np.nanmean),
                'oe': g('oe_growth', np.nanmax)}


def collect(entries, folder, name, fn):
    '''-> [(label, [per-run results])] for entries with at least one file'''
    out = []
    for e in entries:
        runs = [fn(os.path.join(folder, d, name)) for d in e['dirs'] if os.path.exists(os.path.join(folder, d, name))]
        if runs:
            out.append((e['label'], runs))
    return out


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=150, bbox_inches='tight')
    plt.close(fig)


def by_level(ax, models, key, ylabel, ref):
    for q, (label, runs) in enumerate(models):
        v = np.array([r[key] for r in runs])                           # [runs, L]
        x = np.arange(v.shape[1])
        ax.plot(x, v.mean(0), 'o-', color=f'C{q}', label=label + (f' ({len(runs)} runs)' if len(runs) > 1 else ''))
        if len(runs) > 1:
            ax.fill_between(x, v.min(0), v.max(0), color=f'C{q}', alpha=0.2, lw=0)
        ax.set_xticks(x, [f'L{l}' for l in x])
    ax.axhline(ref, color='grey', lw=1, ls=':')
    ax.set(xlabel='level', ylabel=ylabel)


def make_figures(cfg):
    out = cfg['out_dir']
    os.makedirs(out, exist_ok=True)
    jac = collect(cfg['models'], cfg['jacobian_dir'], 'jacobian.npz', level_numbers)
    if jac:
        fig, ax = plt.subplots(figsize=(5, 3.8))
        by_level(ax, jac, 'physics', 'physics error (0 = exact Euler)', 0)
        ax.legend()
        fig.suptitle('How close to Euler is each model at each level?')
        _save(fig, out, 'physics_by_level.png')

        fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
        by_level(axs[0], jac, 'damp_sound', 'real damping (upwind units)', 0)
        by_level(axs[1], jac, 'damp_slow', '', 0)
        axs[0].set_title('sound waves')
        axs[1].set_title('entropy + vorticity waves')
        axs[0].legend()
        fig.suptitle('How much does each model damp waves at each level?')
        fig.tight_layout()
        _save(fig, out, 'damping_by_level.png')

        fig, ax = plt.subplots(figsize=(5, 3.8))
        by_level(ax, jac, 'direct', 'slope of predicted vs true one-step change', 1)
        ax.legend()
        fig.suptitle('Does each level change its cells by the right amount?')
        _save(fig, out, 'direct_check_by_level.png')

    phys = collect(cfg['models'], cfg['physics_dir'], 'physics.npz', physics_summary)
    if phys:
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
        for ax, key, lab, ref in [(axs[0], 'speed', '|shock speed / RH − 1| (median)', 0),
                                  (axs[1], 'rh', 'RH residual (median)', 0),
                                  (axs[2], 'sym', 'symmetry error, one step (mean)', 0),
                                  (axs[3], 'oe', 'odd–even growth per step (largest)', 1)]:
            for q, (label, runs) in enumerate(phys):
                v = np.array([r[key] for r in runs])
                ax.errorbar(q, np.nanmean(v), yerr=[[np.nanmean(v) - np.nanmin(v)], [np.nanmax(v) - np.nanmean(v)]],
                            fmt='o', color=f'C{q}', capsize=3)
            ax.axhline(ref, color='grey', lw=1, ls=':')
            ax.set_xticks(range(len(phys)), [lab_ for lab_, _ in phys], rotation=30, ha='right')
            ax.set_ylabel(lab)
        fig.suptitle('Physics tests on hand-made states (bars: lowest to highest run of a seed group)')
        fig.tight_layout()
        _save(fig, out, 'physics_tests_summary.png')
    print('saved to', out)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/compare_diagnostics.yaml')
    make_figures(load_config(p.parse_args().config))
