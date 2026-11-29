'''
plot_eval.py

Plot any number of evaluate.py results files: one curve per model (mean over samples) per metric
vs step, with a band over the middle 50% of samples (25th-75th percentile), and a summary table.
Never loads a model.
Means skip NaN, so samples that blew up drop out after their blowup step (see the blowups column).
Metrics only some models have (conservative: shock_dist, budget_err, floor; blocks: computed, ...) are drawn for
the models that have them; a metric no model has is skipped.

Run from rasa/:  python -m evaluation.plot_eval results/*.npz --out results/plots/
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
         'block_waste': (None, 'block waste w'),
         'shock_dist': (['pred -> true', 'true -> pred'], 'shock distance (cells)'),
         'budget_err': (TOTALS, 'edge-budget error (log)'),
         'floor': (None, 'floored cells')}
PER_LEVEL = ('queries', 'computed', 'pad_cells', 'floor')     # [S, T, L]: summed over levels for curves
LOG = ('budget_err',)


def has(r, key):
    return key in r and np.isfinite(r[key]).any()


def curve(r, key):
    '''results dict, metric -> mean over samples [T] or [T, C]'''
    a = r[key]
    if key in PER_LEVEL:
        a = a.sum(axis=-1)          # [S, T], all levels (NaN where a model has no data)
    return a if key == 'step_time' else np.nanmean(a, axis=0)


def band(r, key):
    '''results dict, metric -> 25th and 75th percentile over samples, each [T] or [T, C]; None for step_time'''
    if key == 'step_time':
        return None
    a = r[key]
    if key in PER_LEVEL:
        a = a.sum(axis=-1)
    return np.nanpercentile(a, 25, axis=0), np.nanpercentile(a, 75, axis=0)


def plot_levels(results, key, out):
    '''Per-level metric (queries, floor). One colour per model, one line style per level (L0 solid, L1 dashed, ...).
    Any level count. Models without the metric are left out.'''
    styles = ['-', '--', ':', '-.']
    fig, ax = plt.subplots(figsize=(5, 3.5))
    n_lev = 0
    for n, (label, r) in enumerate(results.items()):
        if not has(r, key):
            continue
        q = np.nanmean(r[key], axis=0)             # [T, levels]
        steps = np.arange(1, len(q) + 1)
        n_lev = max(n_lev, q.shape[1])
        for l in range(q.shape[1]):
            ax.plot(steps, q[:, l], color=f'C{n}', ls=styles[l % len(styles)])
    ax.set_xlabel('step')
    ax.set_ylabel(PLOTS[key][1])
    # legend: colour = model, line style = level
    models = [Line2D([], [], color=f'C{n}', label=label) for n, (label, r) in enumerate(results.items()) if has(r, key)]
    levels = [Line2D([], [], color='grey', ls=styles[l % len(styles)], label=f'L{l}') for l in range(n_lev)]
    ax.legend(handles=models + levels)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'{key}.png'), dpi=120)
    plt.close(fig)


def plot_metric(results, key, out):
    if not any(has(r, key) for r in results.values()):
        return
    if key in ('queries', 'floor'):
        return plot_levels(results, key, out)
    titles, ylabel = PLOTS[key]
    n = len(titles) if titles else 1
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5), squeeze=False)
    for n, (label, r) in enumerate(results.items()):
        if not has(r, key):         # e.g. a metric this model cannot have, or results from before it existed
            continue
        c, b = curve(r, key), band(r, key)
        steps = np.arange(1, len(c) + 1)
        for k, ax in enumerate(axes[0]):
            line, = ax.plot(steps, c[:, k] if titles else c, color=f'C{n}', label=label)
            if b is not None:
                lo, hi = (v[:, k] if titles else v for v in b)
                ax.fill_between(steps, lo, hi, color=line.get_color(), alpha=0.2, lw=0)
    for k, ax in enumerate(axes[0]):
        if key in LOG:
            ax.set_yscale('log')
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
    '''Markdown table: mean L1 (all vars), shock IoU, energy error at the given steps, plus blowups, mean queries,
    computed cells, step time, peak memory, w and padding cells. Columns only some models have (shock distance,
    worst energy budget error, floored cells per step) are added when any model has them; others show '-'.'''
    any_ = lambda key: any(has(r, key) for r in results.values())
    dist, budget, floor = any_('shock_dist'), any_('budget_err'), any_('floor')
    head = ['model'] + [f'{m} @{s}' for m in ('L1', 'IoU') + (('dist',) if dist else ()) + ('E err',) for s in steps] + \
           ['blowups'] + (['max E budget'] if budget else []) + (['floored/step'] if floor else []) + \
           ['queries', 'computed', 's/step', 'peak GB', 'w', 'pad cells']
    fmt = lambda x, f='.3g': '-' if not np.isfinite(x) else format(x, f)
    rows = []
    for label, r in results.items():
        at = lambda a: [fmt(a[s - 1]) if s <= len(a) else '-' for s in steps]
        nan = np.full(len(r['l1'][0]), np.nan)
        get = lambda key, f: f(curve(r, key)) if has(r, key) else np.nan
        l1 = curve(r, 'l1').mean(axis=1)
        iou, e = curve(r, 'shock_overlap'), curve(r, 'totals_err')[:, 3]
        d = curve(r, 'shock_dist').mean(axis=1) if has(r, 'shock_dist') else nan
        b = r['blowup_step']
        row = [label] + at(l1) + at(iou) + (at(d) if dist else []) + at(e) + [f'{(b > 0).sum()}/{len(b)}']
        if budget:
            row.append(fmt(np.nanmax(r['budget_err'][..., 3]) if has(r, 'budget_err') else np.nan))
        if floor:
            row.append(fmt(get('floor', np.nanmean)))
        row += [fmt(get('queries', np.nanmean), '.0f'), fmt(get('computed', np.nanmean), '.0f'),
                fmt(np.nanmean(r['step_time']) if has(r, 'step_time') else np.nan),
                fmt(np.nanmax(r['peak_mem']) if has(r, 'peak_mem') else np.nan),
                fmt(np.nanmean(r['block_waste']) if has(r, 'block_waste') else np.nan),
                fmt(get('pad_cells', np.nanmean), '.0f')]
        rows.append(row)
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
