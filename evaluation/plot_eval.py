'''
plot_eval.py

Plot any number of evaluate.py results files: one curve per model (mean over samples) per metric
vs snapshot (k > 1 runs: only the snapshots they reach), with a band over the middle 50% of samples (25th-75th percentile), and a summary table.
Never loads a model.
Means skip NaN, so samples that blew up drop out after their blowup step (see the blowups column).
Metrics only some models have (conservative: shock_dist, budget_err, floor; blocks: computed, ...) are drawn for
the models that have them; a metric no model has is skipped.

Run from rasa/:  python -m evaluation.plot_eval results/*.npz --out results/plots/
                 python -m evaluation.plot_eval results/BT-RASA.npz results/*/BT-RASA.npz --test-sets --out results/plots/
--test-sets: only vrmse_by_test_set.png, from results on several test sets. Test sets along x (title of the dataset config), one
colour per model, one dot per sample: VRMSE at the last scored snapshot, mean over the 4 variables (1 = as wrong as predicting the
true field's mean everywhere). Above the axes: how many samples failed (evaluate.py's failed_step; blowups if a file lacks it).
Samples that blew up have no dot.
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
         'vrmse': (VARS, 'VRMSE (RMSE / std of true field)'),
         'corr': (VARS, 'correlation with true field'),
         'band_energy': (None, 'predicted / true kinetic energy'),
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


def outside_legend(ax, **kw):
    '''Legend to the right of ax, outside every panel. Call after fig.tight_layout(); savefig with bbox_inches='tight'
    then widens the image to fit it.'''
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False, **kw)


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
    ax.set_xlabel('snapshot')
    ax.set_ylabel(PLOTS[key][1])
    # legend: colour = model, line style = level
    models = [Line2D([], [], color=f'C{n}', label=label) for n, (label, r) in enumerate(results.items()) if has(r, key)]
    levels = [Line2D([], [], color='grey', ls=styles[l % len(styles)], label=f'L{l}') for l in range(n_lev)]
    fig.tight_layout()           # lay out the panels first, so the legend widens the image instead of squeezing them
    outside_legend(ax, handles=models + levels)
    fig.savefig(os.path.join(out, f'{key}.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)


def plot_metric(results, key, out):
    if not any(has(r, key) for r in results.values()):
        return
    if key in ('queries', 'floor'):
        return plot_levels(results, key, out)
    titles, ylabel = PLOTS[key]
    if key == 'band_energy':       # one panel per wavenumber band, edges from the results file
        e = next(r['band_edges'] for r in results.values() if has(r, key))
        names = ['large', 'medium', 'small', 'finest'][:len(e) - 1] if len(e) in (4, 5) else [''] * (len(e) - 1)
        titles = [f'{n} scales (k = {a}-{b - 1})'.strip() for n, a, b in zip(names, e[:-1], e[1:])]
    n = len(titles) if titles else 1
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5), squeeze=False)
    for n, (label, r) in enumerate(results.items()):
        if not has(r, key):         # e.g. a metric this model cannot have, or results from before it existed
            continue
        c, b = curve(r, key), band(r, key)
        steps = np.arange(1, len(c) + 1)
        for k, ax in enumerate(axes[0]):
            y = c[:, k] if titles else c
            ok = np.isfinite(y)                 # k > 1: only the snapshots the model reaches are scored
            line, = ax.plot(steps[ok], y[ok], color=f'C{n}', label=label)
            if b is not None:
                lo, hi = (v[:, k] if titles else v for v in b)
                ax.fill_between(steps[ok], lo[ok], hi[ok], color=line.get_color(), alpha=0.2, lw=0)
    for k, ax in enumerate(axes[0]):
        if key in LOG:
            ax.set_yscale('log')
        ax.set_xlabel('snapshot')
        ax.set_ylabel(ylabel)
        if key == 'band_energy':
            ax.axhline(1, color='k', lw=0.8, ls=':')
            ax.set_yscale('log')
        if titles:
            ax.set_title(titles[k])
    fig.tight_layout()           # lay out the panels first, so the legend widens the image instead of squeezing them
    outside_legend(axes[0, -1])
    fig.savefig(os.path.join(out, f'{key}.png'), dpi=120, bbox_inches='tight')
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
    fig.tight_layout()           # lay out the panels first, so the legend widens the image instead of squeezing them
    outside_legend(axes[0, -1])
    fig.savefig(os.path.join(out, 'spectrum.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)


def summary_table(results, steps):
    '''Markdown table: mean L1 (all vars), shock IoU, energy error at the given steps, plus blowups, mean correlation
    time (snapshots, mean over samples and variables), failed rollouts (blowups included), mean queries,
    computed cells, step time, peak memory, w and padding cells. Columns only some models have (shock distance,
    worst energy budget error, floored cells per step) are added when any model has them; others show '-'.'''
    any_ = lambda key: any(has(r, key) for r in results.values())
    dist, budget, floor = any_('shock_dist'), any_('budget_err'), any_('floor')
    failed = any('failed_step' in r for r in results.values())
    head = ['model'] + [f'{m} @{s}' for m in ('L1', 'IoU') + (('dist',) if dist else ()) + ('E err',) for s in steps] + \
           ['blowups'] + (['failed'] if failed else []) + ['corr time'] + (['max E budget'] if budget else []) + (['floored/step'] if floor else []) + \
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
        ct = fmt(np.nanmean(r['corr_time']), '.0f') if 'corr_time' in r else '-'
        row = [label] + at(l1) + at(iou) + (at(d) if dist else []) + at(e) + [f'{(b > 0).sum()}/{len(b)}']
        if failed:
            row.append(f"{(r['failed_step'] > 0).sum()}/{len(b)}" if 'failed_step' in r else '-')
        row.append(ct)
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


def plot_test_sets(files, out):
    '''results files of up to about 5 models on any test sets -> vrmse_by_test_set.png'''
    sets = {}                                   # title -> {label: results}
    for f in files:
        (label, r), = load_results([f]).items()
        models = sets.setdefault(str(r.get('title', 'Test set')), {})
        assert label not in models, f'{f}: a second result of {label} on this test set'
        models[label] = r
    sets = dict(sorted(sets.items(), key=lambda s: s[0] != 'Test set'))      # the original test set first: the yardstick
    labels = list(dict.fromkeys(m for models in sets.values() for m in models))
    width = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(1 + 1.7 * len(sets), 4))
    count = 'failed_step' if all('failed_step' in r for models in sets.values() for r in models.values()) else 'blowup_step'
    lost, ticks = [], []
    for x, (title, models) in enumerate(sets.items()):
        last = 0                                # last scored snapshot
        for q, label in enumerate(labels):
            if label not in models:
                continue
            r, at = models[label], x + (q - (len(labels) - 1) / 2) * width
            blew = r['blowup_step'] > 0
            v = r['vrmse'].mean(axis=2)         # [S, T], mean over the 4 variables
            reached = np.flatnonzero(np.isfinite(v).any(axis=0))
            if len(reached):
                last = max(last, reached[-1] + 1)
                end = np.where(blew, np.nan, v[:, reached[-1]])
                ax.plot(at + np.linspace(-0.3, 0.3, len(end)) * width, end, 'o', ms=3.5, mew=0, alpha=0.6, color=f'C{q}')
                if np.isfinite(end).any():
                    ax.hlines(np.nanmedian(end), at - 0.38 * width, at + 0.38 * width, color='k', lw=1.5, zorder=3)
            n_lost = (r[count] > 0).sum()
            if n_lost:
                lost.append((at, f'{n_lost}/{len(blew)}', f'C{q}'))
        ticks.append(f'{title}\nsnapshot {last}')
    ax.set_yscale('log')
    ax.axhline(1, color='grey', lw=1, ls=':')
    ax.annotate('no better than predicting the mean', (0, 1), xycoords=('axes fraction', 'data'), xytext=(4, -3), textcoords='offset points',
                va='top', fontsize=8, color='grey')
    if lost:                                    # strip above the axes: failed rollouts
        for at, n, c in lost:
            ax.text(at, 1.03, n, transform=ax.get_xaxis_transform(), ha='center', color=c, fontsize=8)
        ax.text(-0.01, 1.03, 'failed' if count == 'failed_step' else 'blew up', transform=ax.transAxes, ha='right', fontsize=8)
    for x in range(1, len(sets)):
        ax.axvline(x - 0.5, color='0.9', lw=1, zorder=0)
    ax.set_xticks(range(len(sets)), ticks, fontsize=8)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.5, len(sets) - 0.5)
    ax.set_ylabel('error at the end of the rollout (VRMSE)')
    fig.suptitle('How accurate is each model on flows it was not trained on?')
    fig.tight_layout()
    handles = [Line2D([], [], marker='o', ls='', color=f'C{q}', label=m) for q, m in enumerate(labels)]
    outside_legend(ax, handles=handles + [Line2D([], [], color='k', lw=1.5, label='median sample')], title='one dot per sample')
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, 'vrmse_by_test_set.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)


def load_results(files):
    '''evaluate.py results files -> {label: dict of arrays}'''
    results = {}
    for f in files:
        with np.load(f) as d:
            results[str(d['label'])] = {k: d[k] for k in d.files}
    return results


def main(files, out, steps=(1, 10, 30, 60, 120)):
    os.makedirs(out, exist_ok=True)
    results = load_results(files)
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
    p.add_argument('--test-sets', action='store_true', help='only the figure over several test sets')
    args = p.parse_args()
    if args.test_sets:
        plot_test_sets(args.files, args.out)
    else:
        main(args.files, args.out, args.steps)
