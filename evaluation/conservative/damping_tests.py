'''
damping_tests.py

Damping tests for roll-ups (conservative v1.1: RPA-C, RFA, RPA as the baseline). For every variant in the config (a weights file and/or smoothing heads off):
  rollout:   roll out from frame 0; sharpness of prediction and truth at every step     (tests 1, 3, 4)
  one step:  start from the TRUE frame f, predict one step, compare with true frame f+1  (test 2)
Sharpness = peak vorticity, kinetic energy at small scales (see sharpness.py), inside cfg['region'].
Prints a table, saves out_dir/<model>/<label>.npz and damping.png.

Run from rasa/:  python -m evaluation.conservative.damping_tests --config evaluation/conservative/configs/damping_tests.yaml [--model experiments/RPAC/config.yaml]
'''
import argparse
import os
from contextlib import ExitStack

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from preprocess.data import load_config, load_window, sample_path, split_indices
from evaluation.conservative.evaluate import box_average, load_model
from evaluation.conservative.attn_diagnostics import head_off   # uses Heads.N_val: right for RPA-C (12) and RFA (24)
from evaluation.conservative.sharpness import crop, sharpness

KEYS = ['peak_vort', 'ke_high']


def measure(W, cfg, dx):
    return sharpness(crop(W, cfg['region']), dx, cfg['k_high'])


def step(model, W, device):
    '''raw [4, n, n] -> next raw [4, n, n] (None if non-finite or rho, P <= 0)'''
    X = torch.from_numpy(W.astype(np.float32))[None].to(device)
    with torch.no_grad():
        Y = (X + model(X))[0].double().cpu().numpy()
    return Y if np.isfinite(Y).all() and (Y[[0, 3]] > 0).all() else None


def run_variant(model, truth, cfg, dx, device):
    '''
    truth: list over samples of raw [T+1, 4, n, n] at model resolution
    -> dict: pred_/true_<key> [S, T+1], pred_/true_spectrum [S, T+1, n_k], one_step_<key> [S, F] (pred / true)
    '''
    T, F, S = cfg['steps'], cfg['one_step_frames'], len(truth)
    r = {}
    for s, tr in enumerate(truth):
        W = tr[0]
        for k in range(T + 1):
            if k > 0:
                W = step(model, W, device)
                if W is None:
                    print(f'  sample {s}: blew up at step {k}')
                    break
            for who, A in (('pred', W), ('true', tr[k])):
                m = measure(A, cfg, dx)
                for key in KEYS + ['spectrum']:
                    shape = (S, T + 1) + np.shape(m[key])
                    r.setdefault(f'{who}_{key}', np.full(shape, np.nan))[s, k] = m[key]

        for j, f in enumerate(F):
            P = step(model, tr[f], device)
            t = measure(tr[f + 1], cfg, dx)
            p = measure(P, cfg, dx) if P is not None else {key: np.nan for key in KEYS}
            for key in KEYS:
                r.setdefault(f'one_step_{key}', np.full((S, len(F)), np.nan))[s, j] = p[key] / t[key]
    return r


def report(label, r, cfg):
    '''Prints pred/true ratios (mean over samples) at print_steps, and one step vs the rollout's average per step.'''
    T = cfg['steps']
    print(f'\n== {label} ==   pred / true (1 = no damping)')
    print('step   ' + '  '.join(f'{k:>10}' for k in KEYS))
    for k in cfg['print_steps']:
        print(f'{k:>4}   ' + '  '.join(f"{np.nanmean(r[f'pred_{key}'][:, k] / r[f'true_{key}'][:, k]):10.4f}" for key in KEYS))
    print('one step from truth (frames ' + ', '.join(map(str, cfg['one_step_frames'])) + ')')
    print('       ' + '  '.join(f"{np.nanmean(r[f'one_step_{key}']):10.4f}" for key in KEYS))
    print(f'rollout average per step: (ratio at step {T})^(1/{T})')
    print('       ' + '  '.join(f"{np.nanmean(r[f'pred_{key}'][:, T] / r[f'true_{key}'][:, T]) ** (1 / T):10.4f}" for key in KEYS))


def plot(results, cfg, out):
    T = cfg['steps']
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for label, r in results.items():
        ax[0].plot(np.nanmean(r['pred_peak_vort'] / r['true_peak_vort'], 0), label=label)
        ax[1].loglog(np.nanmean(r['pred_spectrum'][:, T], 0), label=label)
    ax[1].loglog(np.nanmean(r['true_spectrum'][:, T], 0), 'k--', label='true')
    ax[1].axvline(cfg['k_high'], color='grey', lw=0.8)
    ax[0].set(xlabel='step', ylabel='peak vorticity pred / true', title='peak vorticity over the rollout')
    ax[1].set(xlabel='wavenumber (cycles per region)', ylabel='kinetic energy', title=f'spectrum at step {T}')
    ax[0].legend(), ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'damping.png'), dpi=130)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/conservative/configs/damping_tests.yaml')
    p.add_argument('--model', default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    model_cfg = load_config(args.model or cfg['model'])
    data_cfg = load_config(cfg['data'])
    name, gamma = model_cfg['name'], data_cfg['gamma']
    Nx, dx = model_cfg['physics']['domain']['Nx'], model_cfg['physics']['domain']['Lx'] / model_cfg['physics']['domain']['Nx']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = os.path.join(cfg['out_dir'], name)
    os.makedirs(out, exist_ok=True)

    idx = split_indices(data_cfg)[cfg['split']]
    truth = [box_average(load_window(sample_path(data_cfg, idx[s]), 0, cfg['steps'], data_cfg['step_stride'],
                                     gamma).astype(np.float64), Nx, gamma) for s in cfg['samples']]
    assert all(len(t) == cfg['steps'] + 1 for t in truth), 'a sample is shorter than steps'

    results = {}
    for v in cfg['variants']:
        model = load_model(model_cfg, device)
        if v.get('weights'):
            path = v['weights'].format(name=name)
            if not os.path.exists(path):
                print('skipping', v['label'], '(no file', path + ')')
                continue
            model.load_state_dict(torch.load(path, map_location=device))
        with ExitStack() as stack:
            for h in (cfg['smoothing_heads'].get(name, []) if v.get('heads_off') else []):
                stack.enter_context(head_off(model, h))
            r = run_variant(model, truth, cfg, dx, device)
        results[v['label']] = r
        np.savez(os.path.join(out, f"{v['label']}.npz"), **r)
        report(v['label'], r, cfg)

    plot(results, cfg, out)
    print('\nsaved to', out)
