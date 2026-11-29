'''
evaluate.py

Evaluation for every model family (RASA v1.1, BT-RASA, conservative). Roll every model of the chosen families
in the eval config out from frame 0 of each sample in the split and score each step. Writes one <label>.npz per
model to out_dir. T = steps, index k = after step k+1. Metrics a model cannot have stay NaN (e.g. budget_err and
floor for models without out['edge'] / out['floor']), so any mix of models can be compared.
  l1            [S, T, 4]  mean |pred - true| in model vars (log rho, u, v, log P)
  l1_shock_band [S, T, 4]  same, only over the band around true shock cells
  shock_overlap [S, T]     IoU of predicted and true shock cells
  totals_err    [S, T, 4]  |total pred - total true| / reference (mass, x mom, y mom, energy)
  shock_dist    [S, T, 2]  mean distance in cells (score_res) from pred shock cells to the nearest true one,
                           and from true to pred (NaN if either set is empty)
  budget_err    [S, T, 4]  |change of pred total - what came through the domain edges| / reference
                           (conservative models only: 0 up to rounding if the step conserves)
  floor         [S, T, L]  floored cells per level (conservative models only)
  blowup_step   [S]        first step with NaN/inf or rho, P <= 0 (-1 if none). The conservative models' floor
                           keeps rho, P > 0, so for them this only catches NaN/inf: watch floor instead
  queries       [S, T, L]  query cells per level (sums of out['masks'])
  step_time     [T]        seconds per model step, mean over samples (one untimed warm-up step first)
  peak_mem      [S, T]     peak GPU memory of the model step, GB (inference, no_grad; NaN on CPU)
  computed      [S, T, L]  cells the network computes per level (whole active blocks; = queries without blocks)
  pad_cells     [S, T, L]  extra cells from padding blocks (execution.block_pad), computed and thrown away
  block_waste   [S, T]     w = computed / cells computed with per-cell masks (padding not counted; 1 without blocks)
  spectrum_pred, spectrum_true [S, P, n_k]  kinetic energy spectrum at the P steps in ev['spectrum']['steps']
                                            (only if ev has a 'spectrum' block), spectrum_steps [P]
Scoring stops at blowup (later values stay NaN).

Run from rasa/:  python -m evaluation.evaluate [--config evaluation/configs/eval_config.yaml] [--families bt_rasa cons_rasa]
Needs scipy (shock_dist).
'''
import os
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # before CUDA starts: query counts change every step, and without this freed memory piles up into an OOM in long rollouts

import numpy as np

from preprocess.data import load_config, load_window, sample_path, split_indices, to_primitive


def to_conserved(W, gamma):
    '''raw (rho, u, v, P) [..., 4, n, n] -> (rho, rho u, rho v, E)'''
    rho, u, v, P = (W[..., c, :, :] for c in range(4))
    return np.stack([rho, rho * u, rho * v, P / (gamma - 1) + 0.5 * rho * (u**2 + v**2)], axis=-3)


def box_average(W, n, gamma):
    '''raw primitives [..., 4, N, N] -> [..., 4, n, n]: average the conserved values over c x c boxes, c = N/n'''
    N = W.shape[-1]
    if N == n:
        return W
    assert N % n == 0, f'{N} is not a multiple of {n}'
    c = N // n
    U = to_conserved(W, gamma)
    U = U.reshape(U.shape[:-2] + (n, c, n, c)).mean(axis=(-3, -1))
    return to_primitive(U, gamma)


def model_vars(W, sc, gamma):
    '''raw primitives -> (log rho/rho_inf, u/a_inf, v/a_inf, log P/P_inf), as RASA.to_model_vars'''
    a_inf = (gamma * sc['P_inf'] / sc['rho_inf']) ** 0.5
    return np.stack([np.log(W[..., 0, :, :] / sc['rho_inf']), W[..., 1, :, :] / a_inf,
                     W[..., 2, :, :] / a_inf, np.log(W[..., 3, :, :] / sc['P_inf'])], axis=-3)


def dilate(M, w):
    '''bool [n, n] -> True within w cells (8 neighbours) of any True cell'''
    P = np.pad(M, w)
    n, m = M.shape
    return np.any([P[i:i + n, j:j + m] for i in range(2 * w + 1) for j in range(2 * w + 1)], axis=0)


def shock_cells(W, threshold):
    '''raw primitives [4, n, n] -> bool [n, n]: |grad log P| per cell (central differences) > threshold'''
    gx, gy = np.gradient(np.log(W[3]))
    return np.hypot(gx, gy) > threshold


def ke_spectrum(W, region=None):
    '''
    raw primitives [4, N, N] -> E [n//2]: density-weighted kinetic energy spectrum of w = sqrt(rho) (u, v)
    (Kida & Orszag), summed over rings of integer |k| (cycles per region), k = 0..n/2-1.
    region [x0, x1, y0, y1] as fractions of the domain (None = whole domain); must be square.
    The domain is not periodic, so w minus its mean is tapered to zero at the edges (Hann window) before the FFT.
    '''
    if region is not None:
        N = W.shape[-1]
        x0, x1, y0, y1 = (int(round(f * N)) for f in region)
        W = W[:, x0:x1, y0:y1]
    n = W.shape[-1]
    assert W.shape[-2] == n, 'spectrum region must be square'
    win = np.outer(np.hanning(n), np.hanning(n))
    k = np.fft.fftfreq(n, 1 / n)
    K = np.rint(np.hypot(*np.meshgrid(k, k, indexing='ij'))).astype(int)
    keep = K < n // 2
    E = np.zeros(n // 2)
    for c in (1, 2):
        w = np.sqrt(W[0]) * W[c]
        p = 0.5 * np.abs(np.fft.fft2((w - w.mean()) * win)) ** 2 / n ** 4
        E += np.bincount(K[keep], p[keep], minlength=n // 2)
    return E


def shock_distance(Sp, St):
    '''bool [n, n] pred and true shock cells -> [2]: mean distance (cells) pred -> nearest true, true -> nearest pred'''
    from scipy.ndimage import distance_transform_edt
    if not Sp.any() or not St.any():
        return np.full(2, np.nan)
    return np.array([distance_transform_edt(~St)[Sp].mean(), distance_transform_edt(~Sp)[St].mean()])


def edge_to_raw(edge, gamma, sc):
    '''out['edge'] [4] (scaled conserved) -> raw units: rho_inf, rho_inf a_inf (twice), P_inf'''
    a_inf = (gamma * sc['P_inf'] / sc['rho_inf']) ** 0.5
    r = sc['rho_inf']
    return edge * np.array([r, r * a_inf, r * a_inf, sc['P_inf']])


def reference_totals(W0, gamma, sc):
    '''true frame 0 -> scale per conserved variable: mean mass, mean mass * a_inf (twice), mean energy'''
    a_inf = (gamma * sc['P_inf'] / sc['rho_inf']) ** 0.5
    U = to_conserved(W0, gamma)
    m, E = U[0].mean(), U[3].mean()
    return np.array([m, m * a_inf, m * a_inf, E])


def score_step(pred, true, ref, gamma, sc, threshold, band):
    '''
    pred, true [4, n, n] raw primitives at score_res, ref [4] from reference_totals
    -> l1 [4], l1_band [4], overlap (float), totals_err [4], shock_dist [2]
    '''
    e = np.abs(model_vars(pred, sc, gamma) - model_vars(true, sc, gamma))   # [4, n, n]
    l1 = e.mean(axis=(1, 2))

    Sp, St = shock_cells(pred, threshold), shock_cells(true, threshold)
    union = (Sp | St).sum()
    overlap = (Sp & St).sum() / union if union else np.nan
    B = dilate(St, band)
    l1_band = e[:, B].mean(axis=1) if B.any() else np.full(4, np.nan)

    tot = lambda W: to_conserved(W, gamma).mean(axis=(1, 2))
    totals_err = np.abs(tot(pred) - tot(true)) / ref
    return l1, l1_band, overlap, totals_err, shock_distance(Sp, St)


def block_cost(model, X, masks):
    '''
    raw X [1, 4, N, N], masks: the model's masks (out['masks']) for that step
    -> computed [L], pad_cells [L], w (float)
    Without refine.block_size: computed = mask sums, no padding, w = 1.
    With blocks: every B x B block holding a masked cell is computed whole (as gather_tiles),
    padding blocks round each level's block count up to a multiple of execution.block_pad,
    w = blocks / per-cell masks of the same state (refinement_masks with B = None).
    '''
    import torch
    import torch.nn.functional as F
    from model.consistency import build_levels
    from model.refinement import refinement_masks, block_waste
    cells = np.array([int(M.sum()) for M in masks])
    B = model.cfg['refine'].get('block_size')
    if not B:
        return cells, np.zeros_like(cells), 1.0
    pad = model.cfg.get('execution', {}).get('block_pad', 1)
    nb = np.array([int(F.max_pool2d(M.float()[:, None], B).sum()) for M in masks])
    n_pad = -(-nb // pad) * pad - nb
    with torch.no_grad():
        Xs = build_levels(model.to_model_vars(X), model.cfg['refine']['n_levels'], model.gamma)
        cell_masks = refinement_masks(Xs, model.cfg['refine']['tol'], model.cfg['refine']['dilation'])
    return nb * B * B, n_pad * B * B, block_waste(cell_masks, masks, B)


def evaluate_model(model, model_cfg, data_cfg, ev, device='cpu'):
    '''Rolls out every sample of ev['split'] and returns the dict of arrays described at the top.'''
    import torch
    gamma, sc = data_cfg['gamma'], model_cfg['physics']['scale']
    Nx, n_lev = model_cfg['physics']['domain']['Nx'], model_cfg['refine']['n_levels']
    T, R = ev['steps'], ev['score_res']
    thr, band = ev['shock']['threshold'], ev['shock']['band']
    idx = split_indices(data_cfg)[ev['split']]
    S = len(idx)

    r = {'l1': np.full((S, T, 4), np.nan), 'l1_shock_band': np.full((S, T, 4), np.nan),
         'shock_overlap': np.full((S, T), np.nan), 'totals_err': np.full((S, T, 4), np.nan),
         'blowup_step': np.full(S, -1), 'queries': np.full((S, T, n_lev), np.nan),
         'peak_mem': np.full((S, T), np.nan), 'computed': np.full((S, T, n_lev), np.nan),
         'pad_cells': np.full((S, T, n_lev), np.nan), 'block_waste': np.full((S, T), np.nan),
         'budget_err': np.full((S, T, 4), np.nan), 'shock_dist': np.full((S, T, 2), np.nan),
         'floor': np.full((S, T, n_lev), np.nan)}
    times = np.full((S, T), np.nan)
    cuda = device != 'cpu'
    sp = ev.get('spectrum')   # optional
    if sp:
        r['spectrum_steps'] = np.array(sp['steps'])

    for s, i in enumerate(idx):
        raw = load_window(sample_path(data_cfg, i), 0, T, data_cfg['step_stride'], gamma)   # [<=T+1, 4, N, N]
        true = box_average(raw.astype(np.float64), R, gamma)
        ref = reference_totals(true[0], gamma, sc)
        X = torch.from_numpy(box_average(raw[0], Nx, gamma).astype(np.float32))[None].to(device)
        if s == 0:
            with torch.no_grad():
                model(X)   # warm-up (CUDA setup, allocator), not timed
        tot = lambda W: to_conserved(W, gamma).mean(axis=(-2, -1))   # [4] mean conserved on the model grid
        tot_old = tot(X[0].double().cpu().numpy())

        for k in range(min(T, len(true) - 1)):   # stop where the truth ends
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            with torch.no_grad():
                dX, out = model(X, return_levels=True)
            if cuda:
                torch.cuda.synchronize()
                r['peak_mem'][s, k] = torch.cuda.max_memory_allocated() / 2**30
            times[s, k] = time.perf_counter() - t0
            r['computed'][s, k], r['pad_cells'][s, k], r['block_waste'][s, k] = block_cost(model, X, out['masks'])
            X = X + dX
            r['queries'][s, k] = [m.sum().item() for m in out['masks']]
            if 'floor' in out:
                r['floor'][s, k] = out['floor']

            p = X[0].double().cpu().numpy()
            if not np.isfinite(p).all() or (p[[0, 3]] <= 0).any():
                r['blowup_step'][s] = k + 1
                break
            if 'edge' in out:   # change of the total vs what the edge faces let through
                tot_new = tot(p)
                edge = edge_to_raw(out['edge'][0].double().cpu().numpy(), gamma, sc)
                r['budget_err'][s, k] = np.abs(tot_new - tot_old - edge) / ref
                tot_old = tot_new
            r['l1'][s, k], r['l1_shock_band'][s, k], r['shock_overlap'][s, k], r['totals_err'][s, k], \
                r['shock_dist'][s, k] = score_step(box_average(p, R, gamma), true[k + 1], ref, gamma, sc, thr, band)

            if sp and k + 1 in sp['steps']:   # spectra on the model grid: box-averaging to R would hide grid noise
                j = sp['steps'].index(k + 1)
                for who, A in (('pred', p), ('true', box_average(raw[k + 1].astype(np.float64), Nx, gamma))):
                    E = ke_spectrum(A, sp['region'])
                    r.setdefault(f'spectrum_{who}', np.full((S, len(sp['steps']), len(E)), np.nan))[s, j] = E

    done = np.isfinite(times).sum(axis=0)   # samples that reached each step
    r['step_time'] = np.where(done > 0, np.nansum(times, axis=0) / np.maximum(done, 1), np.nan)
    return r


def models_of(ev, families=None):
    '''eval config -> list of {label, config} of the chosen families (None = all), in config order'''
    fams = ev['models']
    unknown = set(families or []) - set(fams)
    assert not unknown, f'unknown families {sorted(unknown)}; the config has {list(fams)}'
    return [m for f, ms in fams.items() if families is None or f in families for m in ms]


def load_model(model_cfg, device='cpu', weights=None):
    '''Class from model_cfg['type'] (train.trainloop.MODELS),
    weights from the given file (default <model_save_dir>/model.pt)'''
    import torch
    from train.trainloop import MODELS
    model = MODELS[model_cfg['type']](model_cfg).to(device)
    path = weights or os.path.join(model_cfg['model_save_dir'], 'model.pt')
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


if __name__ == '__main__':
    import argparse
    import torch
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/eval_config.yaml')
    p.add_argument('--families', nargs='+', default=None, help='model families to run (default: all in the config)')
    args = p.parse_args()

    ev = load_config(args.config)
    data_cfg = load_config(ev['data'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(ev['out_dir'], exist_ok=True)
    for m in models_of(ev, args.families):
        model_cfg = load_config(m['config'])
        r = evaluate_model(load_model(model_cfg, device), model_cfg, data_cfg, ev, device)
        out = os.path.join(ev['out_dir'], f"{m['label']}.npz")
        np.savez(out, label=m['label'], **r)
        print('saved', out, '| blowups:', int((r['blowup_step'] > 0).sum()))
