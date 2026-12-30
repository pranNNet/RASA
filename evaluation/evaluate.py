'''
evaluate.py

Layer 1 of the evaluation suite: rollout metrics for every model family (RASA v1.1, BT-RASA, LS-RASA, conservative)
and for saved solver runs (precomputed). Roll every model of the chosen families in the eval config out from frame 0 of
each sample in the split and score each step. Writes one <label>.npz per model (and per step size k) to out_dir.
Arrays are per snapshot: T = steps (snapshots), index t = after snapshot t+1. A model that covers several snapshots
per call (k > 1, or LS-RASA subcycling) is scored only at the snapshots it reaches; the others stay NaN.
Metrics a model cannot have stay NaN (e.g. budget_err and floor for models without out['edge'] / out['floor']),
so any mix of models can be compared.
  l1            [S, T, 4]  mean |pred - true| in model vars (log rho, u, v, log P)
  l1_shock_band [S, T, 4]  same, only over the band around true shock cells
  vrmse         [S, T, 4]  RMSE / standard deviation of the true field, per model variable (The Well's VRMSE:
                           predicting the true field's mean scores 1)
  corr          [S, T, 4]  Pearson correlation of predicted and true field, per model variable
  corr_time     [S, 4]     first snapshot at which corr drops below ev['corr_threshold'] (default 0.8); = steps if it
                           never does (a lower bound), = the blowup snapshot if the run blew up first
  shock_overlap [S, T]     IoU of predicted and true shock cells
  totals_err    [S, T, 4]  |total pred - total true| / reference (mass, x mom, y mom, energy)
  shock_dist    [S, T, 2]  mean distance in cells (score_res) from pred shock cells to the nearest true one,
                           and from true to pred (NaN if either set is empty)
  budget_err    [S, T, 4]  |change of pred total - what came through the domain edges| / reference
                           (conservative models only: 0 up to rounding if the step conserves)
  floor         [S, T, L]  floored cells per level (conservative models only)
  blowup_step   [S]        first snapshot with NaN/inf or rho, P <= 0 (-1 if none). The conservative models' floor
                           keeps rho, P > 0, so for them this only catches NaN/inf: watch failed_step instead
  worst_block_error [S, T] the scored frame is cut into square blocks, ev['failure']['blocks'] along y: RMSE of the worst
                           block / standard deviation of the whole true field, largest of the model variables (u and v are
                           divided by the spread of the velocity vector, so a component at rest cannot blow it up).
                           Failures start in a small patch, which vrmse averages away
  failed_step   [S]        first snapshot with worst_block_error above ev['failure']['limit'], or the blowup (-1 if neither).
                           Both only if ev has a 'failure' block; the limit is saved as failure_limit
  queries       [S, T, L]  query cells per level (sums of out['masks'])
  step_time     [T]        seconds per snapshot (call time / snapshots per call), mean over samples (one untimed
                           warm-up step first). Calls ask for the masks too, which turns part of the speed-ups off: compare
                           models with profile_models.py's fast_ms instead
  peak_mem      [S, T]     peak GPU memory of the model call, GB (inference, no_grad; NaN on CPU)
  computed      [S, T, L]  cells the network computes per level (whole active blocks; = queries without blocks)
  pad_cells     [S, T, L]  extra cells from padding blocks (execution.block_pad), computed and thrown away
  block_waste   [S, T]     w = computed / cells computed with per-cell masks (padding not counted; 1 without blocks)
  band_energy   [S, T, B]  density-weighted kinetic energy in each wavenumber band (ev['spectrum']['bands'] edges,
                           cycles per region), predicted / true, on the model grid in the spectrum region.
                           1 = right; above 1 at small scales = grid noise building up; below 1 = blurring
  spectrum_pred, spectrum_true [S, P, n_k]  kinetic energy spectrum at the P steps in ev['spectrum']['steps']
                                            (only if ev has a 'spectrum' block), spectrum_steps [P]
  k, snapshots_per_call    step size and snapshots covered by one call
Scoring stops at blowup (later values stay NaN). Precomputed runs (saved solver trajectories) get no cost metrics.

Eval config model entries: {label, config} plus optional
  k: [1, 2]        step sizes (models whose forward takes k, e.g. LS-RASA and the ring ablations); k > 1 is saved as
                   <label>_k<k>.npz, labelled '<label> (k = <k>)'
  score_res: 64    overrides the config's score_res for this entry (coarse-solver comparison)
  precomputed: dir saved solver run instead of a model: dir/sample_<i:03d>.npy, raw (rho, u, v, P) [T+1, 4, n, n]
                   from frame 0 of dataset sample i, one entry per snapshot; config gives physics.scale (and gamma)
  substeps: 2      the model is built with dt / substeps and called substeps times per snapshot (smaller Courant
                   number, same snapshots). Cost metrics stay per snapshot: queries, computed and pad_cells are summed
                   over the calls, block_waste is their mean, step_time and peak_mem cover all of them
  boundary_condition: periodic   overrides the dataset config's and the model config's boundary_condition for this
                   entry, so one trained model can be scored both ways
  damping: {sensor_least: ..., sensor_window: ..., sensor_peaks: ...}   the filter of model/damping.py, on for this entry
                   (give it its own label). Without it the model config decides

A dataset config can describe its flow with (all optional):
  steps: 240       rollout length in snapshots, instead of the eval config's
  boundary_condition: periodic   the edges the data was made with, set for every model: outflow | periodic | a mapping with
                   walls and solid blocks (model/walls.py)
  title: ...       name of the set in plot_eval.py's figure over test sets
Solid blocks are left out of every error, total and shock measure, and shock cells are not looked for right beside them
(the gradient there would use the solid's frozen values). The spectrum region must not contain solid cells.
Periodic edges: shock cells and shock_dist do not wrap across them, so shock_dist can come out too large there.

Run from rasa/:  python -m evaluation.evaluate [--config evaluation/configs/eval_config.yaml] [--families bt_rasa cons_rasa]
                 [--data experiments/<name>/dataset_config.yaml]   (another test set: results go to out_dir/<name>/)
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
    '''raw primitives [..., 4, Nx, N] -> [..., 4, Nx/c, n]: average the conserved values over c x c boxes, c = N/n'''
    N = W.shape[-1]
    if N == n:
        return W
    assert N % n == 0, f'{N} is not a multiple of {n}'
    c = N // n
    U = to_conserved(W, gamma)
    U = U.reshape(U.shape[:-2] + (W.shape[-2] // c, c, n, c)).mean(axis=(-3, -1))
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


def band_energy(Ep, Et, edges):
    '''spectra [n_k] pred and true, band edges [B + 1] (cycles per region) -> [B] predicted / true energy per band'''
    e = np.asarray(edges)
    sums = lambda E: np.array([E[a:min(b, len(E))].sum() for a, b in zip(e[:-1], e[1:])])
    with np.errstate(invalid='ignore', divide='ignore'):
        return sums(Ep) / sums(Et)


def field_stats(pred_mv, true_mv):
    '''model variables [4, n, n] pred and true -> vrmse [4], Pearson correlation [4]'''
    d, t = pred_mv - pred_mv.mean(axis=(1, 2), keepdims=True), true_mv - true_mv.mean(axis=(1, 2), keepdims=True)
    sd_t, sd_p = t.std(axis=(1, 2)), d.std(axis=(1, 2))
    with np.errstate(invalid='ignore', divide='ignore'):
        vrmse = np.sqrt(((pred_mv - true_mv) ** 2).mean(axis=(1, 2))) / sd_t
        corr = (d * t).mean(axis=(1, 2)) / (sd_p * sd_t)
    return vrmse, corr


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


def gas_cells(model_cfg, shape):
    '''model config, shape (n, m) of the scored frames -> bool [n, m]: False in the solid blocks of
    physics.boundary_condition ([x0, x1, y0, y1] in units of Lx)'''
    gas, bc = np.ones(shape, bool), model_cfg['physics'].get('boundary_condition')
    for b in (bc.get('solid_blocks') or []) if isinstance(bc, dict) else []:
        cells = np.array(b) * shape[1] / model_cfg['physics']['domain']['Lx']     # the domain is Lx long in y
        i0, i1, j0, j1 = np.rint(cells).astype(int)
        assert np.allclose(cells, [i0, i1, j0, j1]), f'solid block {b} does not lie on cell faces at score_res'
        gas[i0:i1, j0:j1] = False
    return gas


def reference_totals(W0, gamma, sc, gas=None):
    '''true frame 0 -> scale per conserved variable: mean mass, mean mass * a_inf (twice), mean energy (gas: as score_step)'''
    a_inf = (gamma * sc['P_inf'] / sc['rho_inf']) ** 0.5
    U = to_conserved(W0, gamma)
    gas = np.ones(W0.shape[1:], bool) if gas is None else gas
    m, E = U[0][gas].mean(), U[3][gas].mean()
    return np.array([m, m * a_inf, m * a_inf, E])


def score_step(pred, true, ref, gamma, sc, threshold, band, gas=None):
    '''
    pred, true [4, n, n] raw primitives at score_res, ref [4] from reference_totals, gas [n, n] bool: cells that count
    (None = all)
    -> l1 [4], l1_band [4], overlap (float), totals_err [4], shock_dist [2], vrmse [4], corr [4]
    '''
    mp, mt = model_vars(pred, sc, gamma), model_vars(true, sc, gamma)
    gas = np.ones(true.shape[1:], bool) if gas is None else gas
    clear = ~dilate(~gas, 1)   # not beside a solid cell
    e = np.abs(mp - mt)   # [4, n, n]
    l1 = e[:, gas].mean(axis=1)

    Sp, St = shock_cells(pred, threshold) & clear, shock_cells(true, threshold) & clear
    union = (Sp | St).sum()
    overlap = (Sp & St).sum() / union if union else np.nan
    B = dilate(St, band) & gas
    l1_band = e[:, B].mean(axis=1) if B.any() else np.full(4, np.nan)

    tot = lambda W: to_conserved(W, gamma)[:, gas].mean(axis=1)
    totals_err = np.abs(tot(pred) - tot(true)) / ref
    return (l1, l1_band, overlap, totals_err, shock_distance(Sp, St)) + field_stats(mp[:, None, gas], mt[:, None, gas])


def worst_block_error(pred_mv, true_mv, blocks, gas=None):
    '''
    model variables [4, n, m] pred and true, blocks: square blocks along the last axis, gas [n, m] bool: cells that count
    (None = all) -> RMSE of the worst block / standard deviation of the whole true field, largest of the 4 variables
    '''
    n, m = true_mv.shape[1:]
    b = m // blocks
    assert m % blocks == 0 and n % b == 0, f'{n} x {m} cells do not split into blocks of {m} / {blocks} cells'
    gas = np.ones((n, m), bool) if gas is None else gas
    var = true_mv[:, gas].var(axis=1)
    var[1:3] = var[1:3].sum()                       # u, v: spread of the velocity vector
    total = lambda A: A.reshape(A.shape[:-2] + (n // b, b, m // b, b)).sum(axis=(-3, -1))
    cells = total(gas.astype(float))
    mse = total((pred_mv - true_mv) ** 2 * gas)[:, cells > 0] / cells[cells > 0]
    known = var > 1e-10                             # a uniform true variable has no scale to compare with
    return np.sqrt((mse[known] / var[known, None]).max()) if known.any() else np.nan


def failed_step(worst, blowup, limit):
    '''worst_block_error [S, T], blowup_step [S] -> [S]: first snapshot (1-based) above limit, or the blowup; -1 if neither'''
    over = worst > limit                            # NaN (not scored) is not above
    first = np.where(over.any(axis=1), over.argmax(axis=1) + 1, -1)
    return np.where(first > 0, first, blowup)       # scoring stops at the blowup, so first is before it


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
        cell_masks = refinement_masks(Xs, model.cfg['refine']['tol'], model.cfg['refine']['dilation'],
                                      bc=getattr(model, 'bc', 'outflow'))
    return nb * B * B, n_pad * B * B, block_waste(cell_masks, masks, B)


def takes_k(model):
    '''True if the model's forward takes a step size k (LS-RASA and the ring ablations)'''
    import inspect
    return 'k' in inspect.signature(model.forward).parameters


def evaluate_model(model, model_cfg, data_cfg, ev, device='cpu', k=1, precomputed=None, substeps=1):
    '''Rolls out every sample of ev['split'] and returns the dict of arrays described at the top.
    k: step size (snapshots per call, models with takes_k). precomputed: folder of saved solver runs (model is then
    ignored, pass None). substeps: calls per scored step (the model must already be built with dt / substeps).'''
    import torch
    gamma, sc = data_cfg['gamma'], model_cfg['physics']['scale']
    if precomputed is None:
        Nx, n_lev = model_cfg['physics']['domain']['Nx'], model_cfg['refine']['n_levels']
        sub = (getattr(model, 'cfg', None) or {}).get('step', {}).get('subcycle', False)
        per = k * (2 ** (n_lev - 1) if sub else 1)   # snapshots per call (as train.trainloop.span)
        assert k == 1 or takes_k(model), 'this model only takes k = 1'
    else:
        n_lev, per = 1, 1
    T, R = ev['steps'], ev['score_res']
    thr, band = ev['shock']['threshold'], ev['shock']['band']
    idx = split_indices(data_cfg)[ev['split']][:ev.get('samples')]   # samples: first n only (diagnostics); missing = all
    S = len(idx)

    nan = lambda *shape: np.full(shape, np.nan)
    r = {'l1': nan(S, T, 4), 'l1_shock_band': nan(S, T, 4), 'vrmse': nan(S, T, 4), 'corr': nan(S, T, 4),
         'shock_overlap': nan(S, T), 'totals_err': nan(S, T, 4),
         'blowup_step': np.full(S, -1), 'queries': nan(S, T, n_lev),
         'peak_mem': nan(S, T), 'computed': nan(S, T, n_lev),
         'pad_cells': nan(S, T, n_lev), 'block_waste': nan(S, T),
         'budget_err': nan(S, T, 4), 'shock_dist': nan(S, T, 2),
         'floor': nan(S, T, n_lev), 'k': np.array(k), 'snapshots_per_call': np.array(per)}
    times = nan(S, T)
    cuda = device != 'cpu'
    sp = ev.get('spectrum')   # optional
    if sp:
        r['spectrum_steps'] = np.array(sp['steps'])
        if sp.get('bands'):
            r['band_edges'] = np.array(sp['bands'])
            r['band_energy'] = nan(S, T, len(sp['bands']) - 1)
    fail = ev.get('failure')  # optional
    if fail:
        r['worst_block_error'], r['failure_limit'] = nan(S, T), np.array(fail['limit'])
    kw = {'k': k} if k != 1 else {}

    for s, i in enumerate(idx):
        raw = load_window(sample_path(data_cfg, i), 0, T, data_cfg['step_stride'], gamma)   # [<=T+1, 4, N, N]
        true = box_average(raw.astype(np.float64), R, gamma)
        gas = gas_cells(model_cfg, true.shape[-2:])
        ref = reference_totals(true[0], gamma, sc, gas)
        if precomputed is not None:
            traj = np.load(os.path.join(precomputed, f'sample_{i:03d}.npy')).astype(np.float64)
            Nx = traj.shape[-1]
        else:
            X = torch.from_numpy(box_average(raw[0], Nx, gamma).astype(np.float32))[None].to(device)
            if s == 0:
                with torch.no_grad():
                    model(X, **kw)   # warm-up (CUDA setup, allocator), not timed
            tot = lambda W: to_conserved(W, gamma).mean(axis=(-2, -1))   # [4] mean conserved on the model grid
            tot_old = tot(X[0].double().cpu().numpy())

        for c in range(T // per):
            t = (c + 1) * per                          # snapshot reached by this call
            if t > len(true) - 1:                      # stop where the truth ends
                break
            if precomputed is not None:
                if t >= len(traj):
                    break
                p = traj[t]
            else:
                if cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                calls = []                             # (state before the call, out) per substep
                with torch.no_grad():
                    for _ in range(substeps):
                        dX, out = model(X, return_levels=True, **kw)
                        calls.append((X, out))
                        X = X + dX
                if cuda:
                    torch.cuda.synchronize()
                    r['peak_mem'][s, t - 1] = torch.cuda.max_memory_allocated() / 2**30
                times[s, t - 1] = (time.perf_counter() - t0) / per
                cost = [block_cost(model, Xc, o['masks']) for Xc, o in calls]
                r['computed'][s, t - 1] = sum(c[0] for c in cost)
                r['pad_cells'][s, t - 1] = sum(c[1] for c in cost)
                r['block_waste'][s, t - 1] = np.mean([c[2] for c in cost])
                r['queries'][s, t - 1] = [sum(o['masks'][l].sum().item() for _, o in calls) for l in range(n_lev)]
                if 'floor' in out:
                    r['floor'][s, t - 1] = sum(np.asarray(o['floor']) for _, o in calls)
                if 'edge' in out:                      # what came through the edges over all substeps
                    out = {**out, 'edge': sum(o['edge'] for _, o in calls)}
                p = X[0].double().cpu().numpy()

            if not np.isfinite(p).all() or (p[[0, 3]] <= 0).any():
                r['blowup_step'][s] = t
                break
            if precomputed is None and 'edge' in out:   # change of the total vs what the edge faces let through
                tot_new = tot(p)
                edge = edge_to_raw(out['edge'][0].double().cpu().numpy(), gamma, sc)
                r['budget_err'][s, t - 1] = np.abs(tot_new - tot_old - edge) / ref
                tot_old = tot_new
            (r['l1'][s, t - 1], r['l1_shock_band'][s, t - 1], r['shock_overlap'][s, t - 1], r['totals_err'][s, t - 1],
             r['shock_dist'][s, t - 1], r['vrmse'][s, t - 1], r['corr'][s, t - 1]) = \
                score_step(box_average(p, R, gamma), true[t], ref, gamma, sc, thr, band, gas)
            if fail:
                r['worst_block_error'][s, t - 1] = worst_block_error(
                    *(model_vars(W, sc, gamma) for W in (box_average(p, R, gamma), true[t])), fail['blocks'], gas)

            if sp:   # spectra on the model grid: box-averaging to R would hide grid noise
                Ep, Et = ke_spectrum(p, sp['region']), ke_spectrum(box_average(raw[t].astype(np.float64), Nx, gamma),
                                                                   sp['region'])
                if 'band_energy' in r:
                    r['band_energy'][s, t - 1] = band_energy(Ep, Et, sp['bands'])
                if t in sp['steps']:
                    j = sp['steps'].index(t)
                    for who, E in (('pred', Ep), ('true', Et)):
                        r.setdefault(f'spectrum_{who}', nan(S, len(sp['steps']), len(E)))[s, j] = E

    r['corr_time'] = corr_time(r['corr'], r['blowup_step'], ev.get('corr_threshold', 0.8))
    if fail:
        r['failed_step'] = failed_step(r['worst_block_error'], r['blowup_step'], fail['limit'])
    done = np.isfinite(times).sum(axis=0)   # samples that reached each step
    r['step_time'] = np.where(done > 0, np.nansum(times, axis=0) / np.maximum(done, 1), np.nan)
    return r


def corr_time(corr, blowup, threshold):
    '''corr [S, T, 4], blowup_step [S] -> [S, 4]: first snapshot (1-based) with corr < threshold; the blowup snapshot
    if the run blew up first; T if neither (a lower bound). Snapshots that were not scored (NaN) are skipped.'''
    S, T, V = corr.shape
    out = np.full((S, V), float(T))
    for s in range(S):
        for v in range(V):
            below = np.flatnonzero(corr[s, :, v] < threshold)
            first = below[0] + 1 if len(below) else T
            out[s, v] = min(first, blowup[s]) if blowup[s] > 0 else first
    return out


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


def data_name(path):
    '''dataset config path -> short name for the results folder: its parent folder (experiments/dmr/... -> dmr)'''
    return os.path.basename(os.path.dirname(os.path.abspath(path)))


def run_entry(m, ev, data_cfg, out_dir, device):
    '''one eval-config model entry (all its step sizes) -> saved <label>[_k<k>].npz files'''
    model_cfg = load_config(m['config'])
    ev_m = {**ev, 'score_res': m.get('score_res', ev['score_res']), 'steps': data_cfg.get('steps', ev['steps'])}
    bc = m.get('boundary_condition') or data_cfg.get('boundary_condition')
    if bc:
        model_cfg['physics']['boundary_condition'] = bc
    if 'damping' in m:
        model_cfg['damping'] = m['damping']
    substeps = m.get('substeps', 1)
    model_cfg['physics']['domain']['dt'] /= substeps   # before the model is built: dt sets the Courant number input
    if m.get('precomputed'):
        runs = [(1, None)]
    else:
        model = load_model(model_cfg, device, m.get('weights'))
        runs = [(k, model) for k in m.get('k', [1])]
    for k, model in runs:
        r = evaluate_model(model, model_cfg, data_cfg, ev_m, device, k=k, precomputed=m.get('precomputed'),
                           substeps=substeps if model is not None else 1)
        label, name = (m['label'], m['label']) if k == 1 else (f"{m['label']} (k = {k})", f"{m['label']}_k{k}")
        out = os.path.join(out_dir, f'{name}.npz')
        np.savez(out, label=label, title=data_cfg.get('title', 'Test set'), **r)
        print('saved', out, '| blowups:', int((r['blowup_step'] > 0).sum()),
              *(['| failed:', int((r['failed_step'] > 0).sum())] if 'failed_step' in r else []))


if __name__ == '__main__':
    import argparse
    import torch
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/eval_config.yaml')
    p.add_argument('--families', nargs='+', default=None, help='model families to run (default: all in the config)')
    p.add_argument('--data', default=None, help='another dataset config (test set); results go to out_dir/<its folder name>/')
    args = p.parse_args()

    ev = load_config(args.config)
    data_cfg = load_config(args.data or ev['data'])
    out_dir = os.path.join(ev['out_dir'], data_name(args.data)) if args.data else ev['out_dir']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(out_dir, exist_ok=True)
    for m in models_of(ev, args.families):
        run_entry(m, ev, data_cfg, out_dir, device)
