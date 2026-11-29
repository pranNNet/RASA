'''
conservative/attn_diagnostics.py

evaluation/attn_diagnostics.py extended to the conservative models RPA-C and RFA. Same questions, the same figures
(drawn by its make_figures) and the same numbers; only what the flux models force is changed, plus the Rusanov
flux alone as a reference (no network: the heads' effect is the difference). One model step per test frame.
Assumes inviscid Euler data: there is no physical smoothing, so any smoothing the model does is numerics.

These models output face fluxes, not cell values. A cell's update uses its 4 faces, and each face reads the
cells around it, so a cell depends on a 7 x 7 window of its level. Effective stencil of a cell = gradient of
its update with respect to the 49 window cells. Measured in smooth cells whose 4 faces all come from their
own level. Attention queries: RPA-C cells (17 taps), RFA faces (18 face taps).

Figures (see evaluation/attn_diagnostics.py for each): h1_transport, h1_pressure_force, h1_damping,
h1_sound_speed, h1_dispersion (with the Rusanov flux alone), h1_direct, h1_direct_slopes, h2_scaling,
h2_selectivity, h2_selfsim (7 x 7 window), h3_roles. No h3_terms: the flux heads are not split per Euler term.

Run from rasa/:  python -m evaluation.conservative.attn_diagnostics --config evaluation/configs/conservative/attn_diag_c.yaml --model experiments/RPAC/config.yaml
'''
import os

import numpy as np
import torch
import torch.nn.functional as F

from preprocess.data import load_config
from evaluation.evaluate import box_average, model_vars
from evaluation.attn_diagnostics import (TYPES, head_groups, canonical, to_canonical, tap_grad, targeted_queries,
                                         levels_and_masks, iter_frames, physics_error, damping, _cat, head_off, heads_off,
                                         knockout_indices, change_stencil, split_parts, neg_index, selfsim_new, selfsim_add,
                                         selfsim_result, make_figures)
from evaluation.attn_diagnostics import stencil_numbers as stencil_numbers_17
from model.consistency import build_levels, pool_mask
from model.stencil import CENTER, OFFSETS, gather_stencil
from model.flux.rusanov import conserved
from model.flux.positivity import floor_to_model
from model.rpac.rpac import base_sends
from model.rfa.face_stencil import CELLS, FACE_OFFSETS, gather_faces, swap
from model.rfa.payload import payload as face_payload

# 7 x 7 window around a cell, (x, y) = (row, column) offsets in level cells
WIN = torch.tensor([(di, dj) for di in range(-3, 4) for dj in range(-3, 4)])     # [49, 2]
WC = 24                                                                           # window centre

def widx(di, dj):
    return (di + 3) * 7 + (dj + 3)

IN17 = [widx(di, dj) for di, dj in OFFSETS.tolist()]          # the cell's own 17 taps, inside the window
# RPA-C: 17 taps of the cell and its E, W, N, S neighbours (their sends make the cell's 4 faces)
NB = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
NB_IDX = torch.tensor([[widx(a + di, b + dj) for di, dj in OFFSETS.tolist()] for a, b in NB])    # [5, 17]
# RFA: 18 face taps of the E, W, N, S faces. x-faces: minus-side cell a at (0, 0) (E) or (-1, 0) (W).
# y-faces are read in the swapped frame (rows <-> columns): a at (0, 0) (N) or (0, -1) (S)
FACE_IDX = torch.tensor([[widx(di, dj) for di, dj in CELLS], [widx(di - 1, dj) for di, dj in CELLS],
                         [widx(dj, di) for di, dj in CELLS], [widx(dj, di - 1) for di, dj in CELLS]])   # [4, 18]
UV = [0, 2, 1, 3]                                              # swap u and v (x frame <-> y-face frame)

# ------------------------------------------------ helpers ------------------------------------------------
def is_face(model):
    '''RFA (face queries) or RPA-C (cell queries)'''
    return hasattr(model, 'axis_faces')

def tap_offsets(model):
    return FACE_OFFSETS if is_face(model) else OFFSETS.float()

def spacing(model):
    '''-> dx (finest level), dt'''
    d = model.cfg['physics']['domain']
    return d['Lx'] / d['Nx'], d['dt']

def covered(Ms):
    '''masks per level -> cells of each level under a finer level (their faces come from the finer level)'''
    cov = [torch.zeros_like(Ms[0])]
    for l in range(1, len(Ms)):
        cov.append(pool_mask(Ms[l - 1] | cov[-1]))
    return cov

def own_level_cells(M, cov):
    '''M, cov [B, n, n] -> M cells whose 4 faces all come from this level: neither the cell nor its 4 neighbours
    is under a finer level, and the 7 x 7 window stays inside the domain (no edge faces, no padding)'''
    P = F.pad(cov.float(), (1, 1, 1, 1))
    near = P[:, 1:-1, 1:-1] + P[:, :-2, 1:-1] + P[:, 2:, 1:-1] + P[:, 1:-1, :-2] + P[:, 1:-1, 2:]
    inner = torch.zeros_like(M)
    inner[:, 3:-3, 3:-3] = True
    return M & (near == 0) & inner

def gather_window(X, M):
    '''X [B, 4, n, n], M [B, n, n] -> windows [Q, 49, 4] of the M cells (row-major order, as gather_stencil)'''
    n = X.shape[-1]
    Xp = F.pad(X, (3, 3, 3, 3), mode='replicate').permute(0, 2, 3, 1)
    return torch.stack([Xp[:, 3 + di: 3 + di + n, 3 + dj: 3 + dj + n] for di, dj in WIN.tolist()], -2)[M]

def query_taps(model, X, M, cov):
    '''-> taps of the model's own queries on this level: RPA-C cells [Q, 17, 4], RFA x- and y-faces [F, 18, 4]
    (the faces axis_faces queries: touching an M cell, neither side under a finer level)'''
    if not is_face(model):
        return gather_stencil(X, M)[0]
    T = lambda m: m.transpose(-1, -2)
    out = []
    for Xa, Ma, ca in [(X, M, cov), (swap(X), T(M), T(cov))]:
        Mf = (Ma[:, :-1] | Ma[:, 1:]) & ~ca[:, :-1] & ~ca[:, 1:]
        out.append(gather_faces(Xa, Mf)[0])
    return torch.cat(out)

def canonical_face(vel):
    '''vel [F, 2] (u_n, u_t) -> perm [F, 18]: face tap k sits at slot perm[f, k] once the stencil is flipped
    so the flow points along +n and +t. Faces keep their normal, so there is no axis swap.'''
    o = FACE_OFFSETS.to(vel)
    off = o * torch.where(vel[:, None] < 0, -1.0, 1.0)                    # [F, 18, 2]
    return ((off[:, :, None] - o).abs().sum(-1) < 1e-6).float().argmax(-1)

def run_level(model, taps, l, swap_to=None):
    '''query taps, level l -> network output, attention of all heads [Q, K, taps].
    swap_to: change only the query's level feature. proj_query is linear, so that adds
    weight[:, level column] * (swap_to - l) to its output. Level column: RPA-C 2 (second-last), RFA 3.'''
    hook = None
    if swap_to is not None:
        p = model.Encoder.proj_query
        col = 3 if is_face(model) else p.in_features - 2
        add = p.weight[:, col] * (swap_to - l)
        hook = p.register_forward_hook(lambda m, i, o: o + add)
    try:
        x, W = model.local_update(taps, l, return_attn=True)
    finally:
        if hook is not None:
            hook.remove()
    return x, torch.cat(W, 1)

def targeted_faces(Xs, n_per, high, low, rng):
    '''RFA version of targeted_queries: same shock / contact / smooth labels on the top level, but at every level
    take the x-face on the +x edge of the top-level cell (between rows s(I+1)-1 and s(I+1), s = 2^(top - l)),
    in the nested column, so it is the same spot on every level.
    -> {type: (face taps per level [list of [n, 18, 4]], top-level velocity [n, 2])}'''
    top = len(Xs) - 1
    M = torch.ones_like(Xs[top][:, 0], dtype=torch.bool)
    M[:, -1] = False                                                     # needs a face on its +x side
    taps, (b, i, j) = gather_stencil(Xs[top], M)
    gP, gR = tap_grad(taps, 3), tap_grad(taps, 0)
    label = {'shock': gP > high, 'contact': (gR > high) & (gP < low), 'smooth': (gR < low) & (gP < low)}
    out = {}
    for t in TYPES:
        cand = label[t].nonzero()[:, 0].cpu().numpy()
        if len(cand) == 0:
            continue
        pick = torch.as_tensor(rng.choice(cand, min(n_per, len(cand)), replace=False), device=b.device)
        bt, it, jt = b[pick], i[pick], j[pick]
        per_level = []
        for l in range(top + 1):
            s, n = 2 ** (top - l), Xs[l].shape[-1]
            ff, jj = s * (it + 1) - 1, s * jt + max(s // 2 - 1, 0)
            Mf = torch.zeros(len(Xs[l]), n - 1, n, dtype=torch.bool, device=b.device)
            Mf[bt, ff, jj] = True
            tl, (bl, fl, jl) = gather_faces(Xs[l], Mf)                   # comes back in row-major order
            order = torch.searchsorted((bl * (n - 1) + fl) * n + jl, (bt * (n - 1) + ff) * n + jj)
            per_level.append(tl[order])
        out[t] = (per_level, taps[pick, CENTER, 1:3])
    return out

# ------------------------------------------------ effective stencil ------------------------------------------------
def window_faces(model, win, l, base=False):
    '''win [Q, 49, 4] -> fluxes through the cell's E, W, N, S faces, each [Q, 4] in the x, y frame.
    base: Rusanov only (no network).
    RPA-C: face = what one side sends minus what the other sends back (DIRS order E, W, N, S).
    RFA: the network's face flux, y-faces in the swapped frame and swapped back.'''
    Q = len(win)
    if is_face(model):
        t = win[:, FACE_IDX]                                             # [Q, 4, 18, 4]
        t = torch.cat([t[:, :2], t[:, 2:][..., UV]], 1).transpose(0, 1).reshape(4 * Q, 18, 4)
        f = (face_payload(t, model.gamma)[1] if base else model.local_update(t, l)[0]).view(4, Q, 4)
        return f[0], f[1], f[2][:, UV], f[3][:, UV]
    t = win[:, NB_IDX].transpose(0, 1).reshape(5 * Q, 17, 4)            # cell, E, W, N, S neighbours
    S = (base_sends(t, model.gamma) if base else model.local_update(t, l)[0]).view(5, Q, 4, 4)
    c, e, w, n, s = S
    return c[:, 0] - e[:, 1], w[:, 0] - c[:, 1], c[:, 2] - n[:, 3], s[:, 2] - c[:, 3]

def window_update(model, win, l, base=False):
    '''win [Q, 49, 4] model variables -> x_new [Q, 4]: the model's own update and floor of the centre cell,
    Q_new = Q - (a_inf dt / s) (F_E - F_W + F_N - F_S), as update_cells in flux/update.py'''
    E, W, N, S = window_faces(model, win, l, base)
    dx, dt = spacing(model)
    k = model.a_inf * dt / (2 ** l * dx)
    U = conserved(win[:, WC], model.gamma) - k * (E - W + N - S)
    return floor_to_model(U, model.gamma, model.cfg['flux']['rho_min'], model.cfg['flux']['p_min'])[0]

def effective_stencil(model, win, l, base=False):
    '''win [Q, 49, 4] model variables -> J [Q, 4, 49, 4] = d x_new[q, a] / d win[q, k, b].
    Each cell's update only depends on its own window, so one backward pass per output variable is enough.'''
    with torch.enable_grad():
        t = win.detach().clone().requires_grad_(True)
        x = window_update(model, t, l, base)
        J = [torch.autograd.grad(x[:, a].sum(), t, retain_graph=a < 3)[0] for a in range(4)]
    return torch.stack(J, 1)

NEG_WIN = neg_index(WIN)


def stencil_numbers(J, win, l, model):
    '''J [Q, 4, 49, 4], win [Q, 49, 4] at level l -> attn_diagnostics.stencil_numbers on the 7 x 7 window'''
    dx, dt = spacing(model)
    return stencil_numbers_17(J, win, l, model, offsets=WIN, center=WC, dx=dx, dt=dt)

def scaling_sums(model, win, l, L, kinds):
    '''Scaling test. The same 7 x 7 window run as level l2 describes the same flow stretched by 2^(l2 - l)
    (Euler has no length scale), which should change by 2^(l - l2) times as much in one step.
    The 1 / cell size in the update is exact, so this tests whether the learned flux changes with the level.
    win [Q, 49, 4] from level l, kinds: list of bool masks [Q] (cell types)
    -> num, den [L, len(kinds), 4]: sums of expected * actual and expected^2 per level run as, type and variable.
    Best-fit slope actual vs expected = num / den (1 = self-similar).'''
    c = win[:, WC]
    d = window_update(model, win, l) - c                               # change at its own level
    num, den = np.zeros((L, len(kinds), 4)), np.zeros((L, len(kinds), 4))
    for l2 in range(L):
        e = 2.0 ** (l - l2) * d                                         # Euler's expectation
        a = window_update(model, win, l2) - c
        for q, m in enumerate(kinds):
            num[l2, q] += (e[m] * a[m]).sum(0).cpu().numpy()
            den[l2, q] += (e[m] ** 2).sum(0).cpu().numpy()
    return num, den

# ------------------------------------------------ run ------------------------------------------------
@torch.no_grad()
def run(model, frames, cfg, ev, full=True, ko_groups=None):
    '''-> dict of numpy arrays with the keys of attn_diagnostics.run (its make_figures draws them), plus base_*:
    the cell numbers of the Rusanov flux alone on the same cells. full=False: only the level dependence (used for
    the untrained reference). ko_groups: {label: flat head indices} switched off together for H3'''
    ko_groups = ko_groups or {}
    L = model.cfg['refine']['n_levels']
    groups = head_groups(model)
    K = sum(H for _, H in groups)
    R, g, sc = ev['score_res'], model.gamma, model.cfg['physics']['scale']
    dx = spacing(model)[0]
    rng = np.random.default_rng(cfg['seed'])
    cells, base, direct = [], [], []
    pf = {k: [] for k in ['level_dependence', 'selectivity', 'importance', 'physics', 'damping', 'sound']}
    gk = {k: [] for k in ['importance', 'physics', 'damping', 'sound']}    # group knockouts [frames, groups]
    pat = {'smooth': []}
    sc_num, sc_den = np.zeros((L, L, 2, 4)), np.zeros((L, L, 2, 4))   # [from level, run as, smooth|shock, var]
    ss = selfsim_new(L, len(WIN))

    for fi, (n, f, X, true_next) in enumerate(frames):
        Xs, Ms = levels_and_masks(model, X)
        covs = covered(Ms)
        ld, ld_n, sel, sel_n, on, rus, off = np.zeros(K), 0, np.zeros(K), 0, [], [], [[] for _ in range(K)]
        off_g = [[] for _ in ko_groups]
        for l in range(L):
            # H2: attention change when the query is told another level
            taps = query_taps(model, Xs[l], Ms[l], covs[l])
            if len(taps):
                pick = rng.choice(len(taps), min(cfg['n_cells'], len(taps)), replace=False)
                taps = taps[torch.as_tensor(pick, device=taps.device)]
                A = run_level(model, taps, l)[1]
                sel += (A - 1 / A.shape[-1]).abs().sum(-1).mean(0).cpu().numpy()   # distance from equal weights
                sel_n += 1
                for l2 in range(L):
                    if l2 != l:
                        ld += (run_level(model, taps, l, swap_to=l2)[1] - A).abs().sum(-1).mean(0).cpu().numpy()
                        ld_n += 1
            if not full:
                continue

            # cells whose update the window gives exactly
            win = gather_window(Xs[l], own_level_cells(Ms[l], covs[l]))
            if len(win) == 0:
                continue
            pick = rng.choice(len(win), min(cfg['n_cells'], len(win)), replace=False)
            win = win[torch.as_tensor(pick, device=win.device)]
            t17 = win[:, IN17]

            # H2 scaling test: this level's cells, unchanged, run as every level
            sm = (tap_grad(t17, 0) < cfg['smooth_max']) & (tap_grad(t17, 3) < cfg['smooth_max'])
            n_, d_ = scaling_sums(model, win, l, L, [sm, tap_grad(t17, 3) > ev['shock']['threshold']])
            sc_num[l] += n_
            sc_den[l] += d_

            # H1 / H3: effective stencil of smooth cells, with all heads, Rusanov alone and with each head off
            if not sm.any():
                continue
            ws = win[sm]
            J0 = effective_stencil(model, ws, l)
            on.append({**stencil_numbers(J0, ws, l, model), 'level': np.full(len(ws), l), 'frame': np.full(len(ws), fi)})
            rus.append({**stencil_numbers(effective_stencil(model, ws, l, base=True), ws, l, model),
                        'level': np.full(len(ws), l)})
            for k in range(K):
                with head_off(model, k):
                    off[k].append(stencil_numbers(effective_stencil(model, ws, l), ws, l, model))
            for q, idx in enumerate(ko_groups.values()):
                with heads_off(model, idx):
                    off_g[q].append(stencil_numbers(effective_stencil(model, ws, l), ws, l, model))

            # H2 operator self-similarity: smooth cells minus exactly uniform ones
            mv = torch.stack([tap_grad(ws[:, IN17], c) for c in range(4)], 1).amax(1) > cfg.get('uniform_max', 1e-6)
            if not mv.any():
                continue
            wm = ws[mv]
            vel = wm[:, WC, 1:3]
            selfsim_add(ss, [split_parts(change_stencil(J0[mv] if l2 == l else effective_stencil(model, wm, l2), l2, WC),
                                         NEG_WIN) for l2 in range(L)], l, vel, canonical(vel, WIN))
        pf['level_dependence'].append(ld / max(ld_n, 1))
        pf['selectivity'].append(sel / max(sel_n, 1))
        if not full:
            continue

        # H1 direct check (no gradients): the model's own new value of each query cell minus its old value,
        # vs the true change (next frame averaged to that level, as the per-level training targets)
        _, out_l = model(X, return_levels=True)
        Xt = torch.from_numpy(box_average(true_next, X.shape[-1], g).astype(np.float32))[None].to(X.device)
        Ts = build_levels(model.to_model_vars(Xt), L, g)
        for l, (x_new, (b, i, j)) in enumerate(out_l['levels']):
            if len(b):
                x0 = Xs[l][b, :, i, j]
                direct.append(np.c_[np.full(len(b), l), (x_new - x0).cpu().numpy(), (Ts[l][b, :, i, j] - x0).cpu().numpy()])

        if on:
            d = _cat(on)
            cells.append(d)
            base.append(_cat(rus))
            e_on, s_on, c_on = physics_error(d), damping(d), np.nanmedian(d['sound_ratio'])
            # what the head adds = with all heads - with the head off (damping in upwind units, per cell)
            for res, o in [(pf, off), (gk, off_g)]:
                res['physics'].append(np.array([physics_error(_cat(v)) - e_on for v in o]))
                res['damping'].append(np.array([np.nanmean(s_on - damping(_cat(v))) for v in o]))
                res['sound'].append(np.array([c_on - np.nanmedian(_cat(v)['sound_ratio']) for v in o]))
        else:
            for res, n_ in [(pf, K), (gk, len(ko_groups))]:
                for key in ['physics', 'damping', 'sound']:
                    res[key].append(np.full(n_, np.nan))

        # importance: error increase vs the truth when the head is off, as a multiple of the normal error
        mv_true = model_vars(box_average(true_next, R, g), sc, g)
        err = lambda: np.abs(model_vars(box_average((X + model(X))[0].double().cpu().numpy(), R, g), sc, g)
                             - mv_true).mean()
        e0, imp = err(), np.zeros(K)
        for k in range(K):
            with head_off(model, k):
                imp[k] = err() / e0 - 1
        pf['importance'].append(imp)
        imp_g = []
        for idx in ko_groups.values():
            with heads_off(model, idx):
                imp_g.append(err() / e0 - 1)
        gk['importance'].append(np.array(imp_g))

        # attention at the same spot on every level (smooth spots picked on the top level; saved, no figure)
        targeted = targeted_faces if is_face(model) else targeted_queries
        for t, (per_level, vel) in targeted(Xs, cfg['n_per_type'], ev['shock']['threshold'],
                                            cfg['smooth_max'], rng).items():
            if t in pat:
                perm = canonical_face(vel) if is_face(model) else canonical(vel)
                pat[t].append(torch.stack([to_canonical(run_level(model, tl, l)[1], perm)
                                           for l, tl in enumerate(per_level)], 1).cpu().numpy())   # [n, L, K, taps]

    n_taps = len(tap_offsets(model))
    r = {'head_names': np.array([f'{nm} h{h}' for nm, H in groups for h in range(H)]),
         'head_group': np.array([q for q, (_, H) in enumerate(groups) for _ in range(H)]),
         'group_names': np.array([nm for nm, _ in groups]),
         'cell_size': np.array([2 ** l * dx for l in range(L)]),
         'tap_offsets': tap_offsets(model).numpy(), 'face': np.array(is_face(model))}
    r.update({f'pf_{k}': np.array(v) for k, v in pf.items() if v})
    if full and ko_groups:
        r['ko_labels'] = np.array(list(ko_groups))
        r.update({f'gk_{k}': np.array(v) for k, v in gk.items()})
    if full:
        r.update({f'cell_{k}': v for k, v in (_cat(cells) if cells else {}).items()})
        r.update({f'base_{k}': v for k, v in (_cat(base) if base else {}).items()})
        with np.errstate(invalid='ignore', divide='ignore'):
            r['scaling_slope'] = sc_num / sc_den                       # [from, run as, smooth|shock, var]
        r['scaling_den'] = sc_den
        r['direct'] = np.concatenate(direct) if direct else np.zeros((0, 9))   # [cells, level | pred 4 | true 4]
        for t, v in pat.items():
            r[f'pat_{t}'] = np.concatenate(v) if v else np.zeros((0, L, K, n_taps))
        r.update(selfsim_result(ss, WIN))
    return r


if __name__ == '__main__':
    import argparse
    from evaluation.evaluate import load_model
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/conservative/attn_diag_c.yaml')
    p.add_argument('--model', default=None, help='model config, overrides the one in --config '
                                                 '(experiments/RPAC/config.yaml or experiments/RFA/config.yaml)')
    args = p.parse_args()

    cfg = load_config(args.config)
    model_cfg = load_config(args.model or cfg['model'])
    data_cfg, ev = load_config(cfg['data']), load_config(cfg['eval'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Nx = model_cfg['physics']['domain']['Nx']
    model = load_model(model_cfg, device)
    ko = knockout_indices(model, (cfg.get('knockout_groups') or {}).get(model_cfg['name']))
    r = run(model, iter_frames(cfg, data_cfg, Nx, device), cfg, ev, ko_groups=ko)
    out = os.path.join(cfg['out_dir'], model_cfg['name'])
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'hypotheses.npz'), **r)

    ref = None
    if cfg['untrained_reference']:   # same architecture, fresh random weights: "learned nothing"
        torch.manual_seed(cfg['seed'])
        ref = run(type(model)(model_cfg).to(device).eval(), iter_frames(cfg, data_cfg, Nx, device), cfg, ev, full=False)
    make_figures(r, out, cfg, ref)
    print('saved to', out)
