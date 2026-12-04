'''
damping_tests.py

Damping tests for roll-ups. For every variant in the config (a weights file and/or smoothing heads off):
  rollout:   roll out from frame 0; sharpness of prediction and truth at every step     (tests 1, 3, 4)
  one step:  start from the TRUE frame f, predict one step, compare with true frame f+1  (test 2)
Sharpness = peak vorticity, kinetic energy at small scales (see sharpness.py), inside cfg['region'].
Prints a table, saves out_dir/<model>/<label>.npz and damping.png.
  jump probe (optional, cfg['jump_probe']): wiggle growth at a clean jump, on hand-made states (no data).
             A flat jump across x (same in y) is stepped twice, clean and with tiny white noise. g = growth per step
             of the checkerboard part of the difference, in a band around the jump, over steps measure_from..steps
             (g < 1 damps, g > 1 amplifies; nan = the run blew up). Swept over
               jump type  contact (rho ratio, same P, at rest), moving (same, both sides at Mach 0.5 of the left),
                          pressure (P ratio, same rho, at rest: shock + contact + rarefaction)
               ratio      jump ratio
               Courant    C = dt N / L (|u| + |v| + 2c), max over both sides, set by scaling P
             Saved as jump_g [jumps, ratios, courants] in <label>.npz, plotted in jump_probe.png.

Run from rasa/:  python -m evaluation.damping_tests --config evaluation/configs/damping_tests.yaml [--model experiments/rpa/config.yaml]
'''
import argparse
import os
from contextlib import ExitStack

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from preprocess.data import load_config, load_window, sample_path, split_indices
from evaluation.evaluate import box_average, load_model
from evaluation.attn_diagnostics import head_off   # any model: uses Heads.N_val
from evaluation.sharpness import crop, sharpness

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


def checkerboard_part(E):
    '''E [1, 4, N, N] -> its checkerboard part (3 modes, local amplitude by a 5 x 5 binomial)'''
    N = E.shape[-1]
    i = torch.arange(N, device=E.device)
    pi, pj = (-1.0) ** i[:, None], (-1.0) ** i[None, :]
    w = torch.tensor([1., 4., 6., 4., 1.], device=E.device) / 16
    K = (w[:, None] * w[None, :]).expand(4, 1, 5, 5).contiguous()
    C = torch.zeros_like(E)
    for cb in (pi * pj, pi.expand(N, N), pj.expand(N, N)):
        C += F.conv2d(F.pad(E * cb, (2, 2, 2, 2), mode='replicate'), K, groups=4) * cb
    return C


def jump_band(X, band, edge):
    '''X [1, 4, N, N] raw -> [N, N] bool: cells within band of a log rho or log P jump > 0.01, domain edges left out'''
    L = torch.stack([X[0, 0].log(), X[0, 3].log()])
    j = torch.zeros_like(L[0])
    for d in (0, 1):
        dl = (L.diff(dim=d + 1).abs() > 0.01).any(0).float()
        j = j + F.pad(dl, (0, 1) if d else (0, 0, 0, 1))
    m = F.max_pool2d(j[None, None], 2 * band + 1, 1, band)[0, 0] > 0
    m[:edge], m[-edge:], m[:, :edge], m[:, -edge:] = False, False, False, False
    return m


def jump_state(kind, r, C, N, gamma, cf):
    '''raw [1, 4, N, N]: left (x < N/2) and right of a jump, P scaled so the max Courant is C (cf = dt N / L)'''
    rhoL, rhoR, PL, PR = 1.0, 1.0, 1.0, 1.0
    if kind in ('contact', 'moving'):
        rhoR = r
    else:
        PL = r
    cL, cR = (gamma * PL / rhoL) ** 0.5, (gamma * PR / rhoR) ** 0.5
    u = (0.5 if kind == 'moving' else 0.0) * cL
    s = (C / (cf * max(u + 2 * cL, u + 2 * cR))) ** 2     # c and u scale by sqrt(s)
    X = torch.zeros(1, 4, N, N)
    X[0, 0, :N // 2], X[0, 0, N // 2:] = rhoL, rhoR
    X[0, 3, :N // 2], X[0, 3, N // 2:] = PL * s, PR * s
    X[0, 1] = u * s ** 0.5
    return X


def jump_probe(model, jp, N, cf, gamma, device):
    '''-> g [jumps, ratios, courants] (nan where the run blew up)'''
    def rms_on(E, m):
        return E[..., m].pow(2).mean().sqrt().item()

    g = np.full((len(jp['jumps']), len(jp['ratios']), len(jp['courants'])), np.nan)
    for a, kind in enumerate(jp['jumps']):
        for b, r in enumerate(jp['ratios']):
            for c, C in enumerate(jp['courants']):
                X = jump_state(kind, r, C, N, gamma, cf).to(device)
                S = torch.stack([X[0, 0].mean(), *[(gamma * X[0, 3] / X[0, 0]).sqrt().mean()] * 2,
                                 X[0, 3].mean()]).view(1, 4, 1, 1)     # size per variable
                torch.manual_seed(0)
                d = torch.randn(X.shape, device=device)
                d = d / d.abs().amax()
                A, B = X, X + jp['eps'] * S * d
                c0 = rms_on(checkerboard_part(d), jump_band(X, jp['band'], jp['edge']))
                size = {}
                with torch.no_grad():
                    for n in range(1, jp['steps'] + 1):
                        A, B = A + model(A), B + model(B)
                        if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
                            break
                        if n in (jp['measure_from'], jp['steps']):
                            m = jump_band(A, jp['band'], jp['edge'])
                            size[n] = rms_on(checkerboard_part((B - A) / (jp['eps'] * S)), m) / c0
                if len(size) == 2:
                    g[a, b, c] = (size[jp['steps']] / size[jp['measure_from']]) ** (1 / (jp['steps'] - jp['measure_from']))
    return g


def report_jump(label, g, jp):
    print(f'\n== {label}: jump probe ==   g = wiggle growth per step at the jump (< 1 damps, nan = blew up)')
    print('jump      ratio' + ''.join(f'   C={C:<5}' for C in jp['courants']))
    for a, kind in enumerate(jp['jumps']):
        for b, r in enumerate(jp['ratios']):
            print(f'{kind:9s} {r:5.1f}' + ''.join(f'   {g[a, b, c]:7.3f}' for c in range(len(jp['courants']))))


def plot_jump(results, jp, out):
    J = jp['jumps']
    fig, ax = plt.subplots(1, len(J), figsize=(4.5 * len(J), 4), sharey=True, squeeze=False)
    styles = ['-', '--', ':', '-.']
    for i, (label, r) in enumerate(results.items()):
        if 'jump_g' not in r:
            continue
        for a in range(len(J)):
            for c, C in enumerate(jp['courants']):
                ax[0, a].semilogx(jp['ratios'], r['jump_g'][a, :, c], styles[c % 4], marker='o', color=f'C{i}',
                                  label=f'{label}, C={C}' if a == 0 else None)
    for a, kind in enumerate(J):
        ax[0, a].axhline(1, color='grey', lw=0.8, ls='--')
        ax[0, a].set(xlabel='jump ratio', title=kind)
    ax[0, 0].set_ylabel('wiggle growth per step g')
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'jump_probe.png'), dpi=130)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/damping_tests.yaml')
    p.add_argument('--model', default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    model_cfg = load_config(args.model or cfg['model'])
    data_cfg = load_config(cfg['data'])
    name, gamma = model_cfg['name'], data_cfg['gamma']
    dom = model_cfg['physics']['domain']
    Nx, dx = dom['Nx'], dom['Lx'] / dom['Nx']
    jp = cfg.get('jump_probe')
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
            if jp:
                r['jump_g'] = jump_probe(model, jp, Nx, dom['dt'] * Nx / dom['Lx'], gamma, device)
        results[v['label']] = r
        np.savez(os.path.join(out, f"{v['label']}.npz"), **r)
        report(v['label'], r, cfg)
        if jp:
            report_jump(v['label'], r['jump_g'], jp)

    plot(results, cfg, out)
    if jp:
        plot_jump(results, jp, out)
    print('\nsaved to', out)
