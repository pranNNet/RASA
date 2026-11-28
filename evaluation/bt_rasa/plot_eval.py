'''
plot_eval.py

Plot any number of evaluate.py results files: one curve per model (mean over samples) per metric
vs step, and a summary table. Never loads a model.
Means skip NaN, so samples that blew up drop out after their blowup step (see the blowups column).

Run from rasa/:  python -m evaluation.bt_rasa.plot_eval results/*.npz --out results/plots/
'''
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

VARS = ['log rho', 'u', 'v', 'log P']
TOTALS = ['mass', 'x momentum', 'y momentum', 'energy']
# metric -> (subplot titles or None for one panel, y label)
PLOTS = {'l1': (VARS, 'L1 error'),
         'l1_shock_band': (VARS, 'L1 error in shock band'),
         'totals_err': (TOTALS, 'relative total error'),
         'shock_overlap': (None, 'shock IoU'),
         'queries': (None, 'query cells'),
         'step_time': (None, 'seconds per step'),
         'peak_mem': (None, 'peak GPU memory (GB)'),
         'computed': (None, 'computed cells'),
         'pad_cells': (None, 'padding cells'),
         'block_waste': (None, 'block waste w')}


def curve(r, key):
    '''results dict, metric -> mean over samples [T] or [T, C]'''
    a = r[key]
    if key in ('queries', 'computed', 'pad_cells'):
        a = a.sum(axis=-1)          # [S, T], all levels
    return a if key == 'step_time' else np.nanmean(a, axis=0)


def plot_queries(results, out):
    '''One colour per model, one line style per level (L0 solid, L1 dashed, ...). Any level count.'''
    styles = ['-', '--', ':', '-.']
    fig, ax = plt.subplots(figsize=(5, 3.5))
    n_lev = 0
    for n, (label, r) in enumerate(results.items()):
        q = np.nanmean(r['queries'], axis=0)       # [T, levels]
        steps = np.arange(1, len(q) + 1)
        n_lev = max(n_lev, q.shape[1])
        for l in range(q.shape[1]):
            ax.plot(steps, q[:, l], color=f'C{n}', ls=styles[l % len(styles)])
    ax.set_xlabel('step')
    ax.set_ylabel('query cells')
    # legend: colour = model, line style = level
    models = [Line2D([], [], color=f'C{n}', label=label) for n, label in enumerate(results)]
    levels = [Line2D([], [], color='grey', ls=styles[l % len(styles)], label=f'L{l}') for l in range(n_lev)]
    ax.legend(handles=models + levels)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'queries.png'), dpi=120)
    plt.close(fig)


def plot_metric(results, key, out):
    if key == 'queries':
        return plot_queries(results, out)
    titles, ylabel = PLOTS[key]
    n = len(titles) if titles else 1
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5), squeeze=False)
    for label, r in results.items():
        if key not in r:            # e.g. results from before a metric existed
            continue
        c = curve(r, key)
        steps = np.arange(1, len(c) + 1)
        for k, ax in enumerate(axes[0]):
            ax.plot(steps, c[:, k] if titles else c, label=label)
    for k, ax in enumerate(axes[0]):
        ax.set_xlabel('step')
        ax.set_ylabel(ylabel)
        if titles:
            ax.set_title(titles[k])
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'{key}.png'), dpi=120)
    plt.close(fig)


def plot_spectrum(results, out):
    '''Kinetic energy spectrum (mean over samples) at each saved step: one line per model, truth dashed.
    Assumes all models used the same spectrum steps, region and test samples.'''
    results = {label: r for label, r in results.items() if 'spectrum_pred' in r}
    if not results:
        return
    first = next(iter(results.values()))
    steps = first['spectrum_steps']
    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 3.5), squeeze=False)
    for j, (s, ax) in enumerate(zip(steps, axes[0])):
        for label, r in results.items():
            E = np.nanmean(r['spectrum_pred'][:, j], axis=0)
            ax.loglog(np.arange(1, len(E)), E[1:], label=label)   # k = 0 (the mean) left out
        E = np.nanmean(first['spectrum_true'][:, j], axis=0)
        ax.loglog(np.arange(1, len(E)), E[1:], 'k--', label='true')
        ax.set(title=f'step {s}', xlabel='wavenumber k (cycles per region)', ylabel='E(k)')
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'spectrum.png'), dpi=120)
    plt.close(fig)


def summary_table(results, steps):
    '''Markdown table: mean L1 (all vars), shock IoU, energy error at the given steps, plus blowups,
    mean queries, mean computed cells, mean step time, peak memory (max over the run), mean w, mean padding cells.'''
    head = ['model'] + [f'{m} @{s}' for m in ('L1', 'IoU', 'E err') for s in steps] + \
           ['blowups', 'queries', 'computed', 's/step', 'peak GB', 'w', 'pad cells']
    rows = []
    for label, r in results.items():
        l1 = curve(r, 'l1').mean(axis=1)
        iou, e = curve(r, 'shock_overlap'), curve(r, 'totals_err')[:, 3]
        at = lambda a: [f'{a[s - 1]:.3g}' if s <= len(a) else '-' for s in steps]
        b = r['blowup_step']
        rows.append([label] + at(l1) + at(iou) + at(e) +
                    [f'{(b > 0).sum()}/{len(b)}', f'{np.nanmean(curve(r, "queries")):.0f}',
                     f'{np.nanmean(curve(r, "computed")):.0f}', f'{np.nanmean(r["step_time"]):.3g}',
                     f'{np.nanmax(r["peak_mem"]):.3g}', f'{np.nanmean(r["block_waste"]):.3g}',
                     f'{np.nanmean(curve(r, "pad_cells")):.0f}'])
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    return '\n'.join(lines + ['| ' + ' | '.join(row) + ' |' for row in rows])


def main(files, out, steps=(1, 10, 30, 60, 120)):
    os.makedirs(out, exist_ok=True)
    results = {}
    for f in files:
        with np.load(f) as d:
            results[str(d['label'])] = {k: d[k] for k in d.files}
    with np.errstate(invalid='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore', RuntimeWarning)   # all-NaN steps after blowups
        for key in PLOTS:
            plot_metric(results, key, out)
        plot_spectrum(results, out)
        table = summary_table(results, steps)
    with open(os.path.join(out, 'summary.md'), 'w') as f:
        f.write(table + '\n')
    print(table)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--out', default='results/plots/')
    p.add_argument('--steps', type=int, nargs='+', default=[1, 10, 30, 60, 120])
    args = p.parse_args()
    main(args.files, args.out, args.steps)
