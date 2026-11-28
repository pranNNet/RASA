'''
attn_diagnostics_c.py

attn_diagnostics.py (RPA) for the conservative models RPA-C and RFA. Same three questions, same figures and
wording; only what the flux models force is changed, plus a Rusanov-only reference. One model step per test
frame. Assumes inviscid Euler data: there is no physical smoothing, so any smoothing the model does is numerics.

These models output face fluxes, not cell values. A cell's update uses its 4 faces, and each face reads the
cells around it, so a cell depends on a 7 x 7 window of its level.
Effective stencil of a cell = how much each of the 49 window cells moves its update (gradient of the update
with respect to the window). Its lopsided part moves things (transport, with a speed); its symmetric part
smooths them (with a smoothing strength). Measured in smooth cells whose 4 faces all come from their own level.
Rusanov alone = the same numbers with the network removed (base flux only): the heads' effect is the difference.

H1  Is the model learning physics or numerics?
    h1_transport.png       learned transport speed vs true flow speed (physics: on the y = x line)
    h1_pressure_force.png  learned pressure -> velocity push vs the Euler value (physics: on the y = x line)
    h1_smoothing.png       learned smoothing vs cell size (numerics: grows with cell size), and Rusanov's alone
    h1_direct.png          check without gradients: predicted vs true change per level (1 = right amount)
H2  Is each head self-similar across levels?
    h2_level_dependence.png  attention change when a query is told another level, vs untrained heads
                             (queries: RPA-C cells, RFA faces)
    h2_selectivity.png       how much each head picks specific taps vs how much it changes with level
    h2_scaling.png / .md     a cell's 7 x 7 window run as every level: does its change scale as Euler says? (1 = yes)
    h2_patterns.png          two heads' average attention at every level, same spots, same colours
                             (RPA-C: 17 cell taps, RFA: 18 face taps around one face)
H3  What role does each head play? (a head can do physics, numerics, both or neither)
    h3_roles.png  per head: physics it provides vs smoothing it provides (dot size = importance), with a zoom
    h3_roles.md   the same as a table with 90% intervals, the share of Rusanov's smoothing it removes, and a role.
                  'removes base smoothing' = cuts smoothing while the model as a whole still smooths
                  (it cancels part of Rusanov's); 'sharpening' = the model as a whole sharpens.

Run from rasa/:  python -m evaluation.conservative.attn_diagnostics_c --model experiments/RPAC/config.yaml
'''
import os
import warnings
from contextlib import contextmanager

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from preprocess.data import load_config
from evaluation.conservative.evaluate import box_average, model_vars
from evaluation.attn_diagnostics import (TYPES, attention_module, head_groups, canonical, tap_grad,
                                         targeted_queries, levels_and_masks, iter_frames, physics_error,
                                         smoothing, _cat, boot, _save, _hist, _dots)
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

def to_canonical(A, perm):
    '''A [Q, ..., K] -> same weights moved to their canonical slots (K = 17 cell taps or 18 face taps)'''
    p = perm.view(len(perm), *([1] * (A.dim() - 2)), perm.shape[-1]).expand_as(A)
    return torch.zeros_like(A).scatter_(-1, p, A)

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

@contextmanager
def head_off(model, k):
    '''Flat head k switched off, restored after. Attention head: its input columns of out_proj set to 0.
    Stencil (flux) head: its r set to 0 (the b part of its coefficient map, after the N_val payload columns).'''
    for g, (name, H) in enumerate(head_groups(model)):
        if k < H:
            break
        k -= H
    if name == 'stencil':
        v = model.Heads.N_val
        params = [(model.Heads.W_C.data, (k, slice(None), slice(v, None))),
                  (model.Heads.b_C.data, (k, slice(v, None)))]
    else:
        mha = attention_module(model).layers[g].mha
        d = mha.embed_dim // mha.num_heads
        params = [(mha.out_proj.weight.data, (slice(None), slice(k * d, (k + 1) * d)))]
    saved = [w[i].clone() for w, i in params]
    for w, i in params:
        w[i] = 0
    try:
        yield
    finally:
        for (w, i), s in zip(params, saved):
            w[i] = s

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

def stencil_numbers(J, win, l, model):
    '''J [Q, 4, 49, 4], win [Q, 49, 4] at level l -> dict of per-cell numpy arrays [Q], physical units.
    Same numbers as attn_diagnostics.stencil_numbers, on the 7 x 7 window instead of the 17 taps:
    u, c                 true flow speed |u| and sound speed
    speed_rho, speed_P   learned transport speed along the flow: speed = -m1 . flow direction * dx_l / dt
    force, force_true    learned pressure push on velocity and the Euler value c'^2 = P'/rho'
    nu_rho, nu_P         learned smoothing: nu = trace(var) dx_l^2 / (4 dt)'''
    o = WIN.to(J)
    dx, dt = spacing(model)
    dxl, cinf = 2 ** l * dx, model.a_inf
    xc = win[:, WC]
    vel = xc[:, 1:3] * cinf
    speed = vel.norm(dim=1)
    flow = vel / speed.clamp_min(1e-12)[:, None]
    out = {'u': speed, 'c': torch.exp(0.5 * (xc[:, 3] - xc[:, 0])) * cinf}
    for name, a in [('rho', 0), ('P', 3)]:
        w = J[:, a, :, a]                                              # [Q, 49]
        m1 = w @ o                                                     # [Q, 2]
        var = torch.einsum('qk,ki,kj->qij', w, o, o) - m1[:, :, None] * m1[:, None, :]
        out[f'speed_{name}'] = -(m1 * flow).sum(1) * dxl / dt
        out[f'nu_{name}'] = (var[:, 0, 0] + var[:, 1, 1]) * dxl ** 2 / (4 * dt)
    m_u, m_v = J[:, 1, :, 3] @ o, J[:, 2, :, 3] @ o
    out['force'] = -model.gamma * dxl / (2 * cinf * dt) * (m_u[:, 0] + m_v[:, 1])
    out['force_true'] = torch.exp(xc[:, 3] - xc[:, 0])
    return {k: v.detach().cpu().numpy() for k, v in out.items()}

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
def run(model, frames, cfg, ev, full=True):
    '''-> dict of numpy arrays. full=False: only the level dependence (used for the untrained reference)'''
    L = model.cfg['refine']['n_levels']
    groups = head_groups(model)
    K = sum(H for _, H in groups)
    R, g, sc = ev['score_res'], model.gamma, model.cfg['physics']['scale']
    dx = spacing(model)[0]
    rng = np.random.default_rng(cfg['seed'])
    cells, base, direct = [], [], []
    pf = {k: [] for k in ['level_dependence', 'selectivity', 'importance', 'physics', 'smoothing', 'base_share']}
    pat = {'shock': [], 'smooth': []}
    sc_num, sc_den = np.zeros((L, L, 2, 4)), np.zeros((L, L, 2, 4))   # [from level, run as, smooth|shock, var]

    for n, f, X, true_next in frames:
        Xs, Ms = levels_and_masks(model, X)
        covs = covered(Ms)
        ld, ld_n, sel, sel_n, on, rus, off = np.zeros(K), 0, np.zeros(K), 0, [], [], [[] for _ in range(K)]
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
            on.append({**stencil_numbers(effective_stencil(model, ws, l), ws, l, model), 'level': np.full(len(ws), l)})
            rus.append({**stencil_numbers(effective_stencil(model, ws, l, base=True), ws, l, model),
                        'level': np.full(len(ws), l)})
            for k in range(K):
                with head_off(model, k):
                    off[k].append(stencil_numbers(effective_stencil(model, ws, l), ws, l, model))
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
            d, d_rus = _cat(on), _cat(rus)
            cells.append(d)
            base.append(d_rus)
            e_on, s_on = physics_error(d).mean(), smoothing(d)
            # per-cell scale: smoothing of a first-order upwind scheme at the fastest wave speed, (|u| + c) dx_l / 4
            s_ref = (d['u'] + d['c']) * 2.0 ** d['level'] * dx / 4
            pf['physics'].append(np.array([physics_error(_cat(off[k])).mean() - e_on for k in range(K)]))
            pf['smoothing'].append(np.array([((s_on - smoothing(_cat(off[k]))) / s_ref).mean() for k in range(K)]))
            # share of Rusanov's own smoothing the head removes (1 = all of it)
            pf['base_share'].append(np.array([(smoothing(_cat(off[k])).mean() - s_on.mean())
                                              / smoothing(d_rus).mean() for k in range(K)]))
        else:
            for key in ['physics', 'smoothing', 'base_share']:
                pf[key].append(np.full(K, np.nan))

        # importance: error increase vs the truth when the head is off, as a multiple of the normal error
        mv_true = model_vars(box_average(true_next, R, g), sc, g)
        err = lambda: np.abs(model_vars(box_average((X + model(X))[0].double().cpu().numpy(), R, g), sc, g)
                             - mv_true).mean()
        e0, imp = err(), np.zeros(K)
        for k in range(K):
            with head_off(model, k):
                imp[k] = err() / e0 - 1
        pf['importance'].append(imp)

        # H2 patterns: same spot at every level (shock and smooth cells picked on the top level)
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
    if full:
        r.update({f'cell_{k}': v for k, v in (_cat(cells) if cells else {}).items()})
        r.update({f'base_{k}': v for k, v in (_cat(base) if base else {}).items()})
        with np.errstate(invalid='ignore', divide='ignore'):
            r['scaling_slope'] = sc_num / sc_den                       # [from, run as, smooth|shock, var]
        r['scaling_den'] = sc_den
        r['direct'] = np.concatenate(direct) if direct else np.zeros((0, 9))   # [cells, level | pred 4 | true 4]
        for t, v in pat.items():
            r[f'pat_{t}'] = np.concatenate(v) if v else np.zeros((0, L, K, n_taps))
    return r

# ------------------------------------------------ figures ------------------------------------------------
def _rusanov_line(ax, x, y):
    '''best-fit line through 0 of the Rusanov-only cells, added to a _hist panel'''
    ok = np.isfinite(x) & np.isfinite(y)
    sl = (x[ok] * y[ok]).sum() / (x[ok] * x[ok]).sum()
    lim = ax.get_xlim()
    ax.plot(lim, [sl * lim[0], sl * lim[1]], color='grey', lw=1.5, ls=':', label=f'Rusanov alone: slope {sl:.2f}')
    ax.legend(fontsize=7, loc='lower right')

def make_figures(r, out, cfg, ref=None):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(cfg['seed'])
    names = r['head_names']
    L = len(r['cell_size'])
    face = bool(r['face'])
    o = r['tap_offsets']
    n_taps = len(o)
    c = {k[5:]: r[k] for k in r if k.startswith('cell_')}
    b = {k[5:]: r[k] for k in r if k.startswith('base_')}

    # ---- H1 ----
    if c:
        fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
        for ax, v, lab in [(axs[0], 'speed_rho', 'density'), (axs[1], 'speed_P', 'pressure')]:
            _hist(ax, c['u'], c[v], f'{lab} is carried at speed ...', 'true flow speed |u|',
                  f'learned speed {lab} is carried at', c['level'])
            _rusanov_line(ax, b['u'], b[v])
        fig.suptitle('H1: does the model move things at the real flow speed?', fontsize=11)
        _save(fig, out, 'h1_transport.png',
              'Each grey square counts smooth cells (darker = more). Cells on the red line move density / pressure '
              'exactly with the flow, as the Euler equations do.\nA cloud on the line points to physics; a flat '
              'cloud or wide scatter means the model is not tracking the flow speed. Dashed lines: fit per level. '
              'Grey dotted: the Rusanov flux alone (no network).')

        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        _hist(ax, c['force_true'], c['force'], '', "Euler value (c'^2 = P'/rho')", 'learned push', c['level'])
        _rusanov_line(ax, b['force_true'], b['force'])
        fig.suptitle('H1: does a pressure difference push the flow\nas hard as in the Euler equations?', fontsize=10)
        _save(fig, out, 'h1_pressure_force.png',
              'How strongly a pressure difference across a cell changes its velocity in one step, '
              'learned vs the Euler equations.\nOn the red line = the model uses the real pressure force. '
              'Dashed lines: fit per level. Grey dotted: the Rusanov flux alone.')

        fig, ax = plt.subplots(figsize=(5, 4))
        s = r['cell_size']
        def per_level(nu, lev):
            med = np.array([np.median(nu[lev == l]) if (lev == l).any() else np.nan for l in range(L)])
            q = np.array([np.percentile(nu[lev == l], [25, 75]) if (lev == l).any() else [np.nan] * 2
                          for l in range(L)])
            return med, q
        med, q = per_level(smoothing(c), c['level'])
        med_b, q_b = per_level(smoothing(b), b['level'])
        ax.errorbar(s, med, yerr=[med - q[:, 0], q[:, 1] - med], fmt='o-', color='k', capsize=3, label='model')
        ax.errorbar(s, med_b, yerr=[med_b - q_b[:, 0], q_b[:, 1] - med_b], fmt='o:', color='grey', capsize=3,
                    label='Rusanov alone (no network)')
        l0 = np.flatnonzero(np.isfinite(med))[0] if np.isfinite(med).any() else 0
        ax.plot(s, med[l0] * s / s[l0], color='C3', ls='--', label='grows with cell size (numerics)')
        ax.plot(s, np.full(L, med[l0]), color='C0', ls='--', label='same at every cell size')
        ax.axhline(0, color='grey', lw=0.8, ls=':')
        ax.set_xscale('log', base=2)
        ax.set_xticks(s, [f'L{l}\n({2 ** l} dx)' for l in range(L)])
        ax.set_xlabel('cell size')
        ax.set_ylabel('smoothing strength (median, 25-75%)')
        ax.legend(fontsize=7)
        fig.suptitle('H1: does the smoothing grow with cell size,\nas a numerical scheme\'s does?', fontsize=10)
        _save(fig, out, 'h1_smoothing.png',
              'Euler data has no physical smoothing, so any smoothing the model adds is numerics. '
              'A scheme\'s smoothing grows with cell size (red line).\nBelow 0 = the model sharpens. '
              'Grey = the Rusanov flux alone: black below grey = the heads remove part of Rusanov\'s smoothing.')

    if len(r.get('direct', [])):
        D = r['direct']
        fig, axs = plt.subplots(1, 4, figsize=(16, 4.2))
        for a, (ax, lab) in enumerate(zip(axs, ['log rho', "u'", "v'", 'log P'])):
            _hist(ax, D[:, 5 + a], D[:, 1 + a], lab, f'true change of {lab}', f'predicted change of {lab}',
                  D[:, 0], ref='predicted = true')
        fig.suptitle('H1 check without gradients: does each level change its cells by the right amount in one step?',
                     fontsize=11)
        _save(fig, out, 'h1_direct.png',
              "The model's own new value of each query cell minus its old value, against the true change (next frame "
              'averaged to that level). All query cells, not only smooth ones.\nDashed lines: fit per level. A slope '
              'below 1 at a level = that level moves too little per step.')

    # ---- H2 ----
    if 'scaling_slope' in r:
        fig, axs = plt.subplots(1, 2, figsize=(9, 4))
        for qq, (ax, t) in enumerate(zip(axs, ['smooth cells', 'shock cells'])):
            with warnings.catch_warnings():                             # levels with no cells of this type: NaN
                warnings.simplefilter('ignore', RuntimeWarning)
                mm = np.nanmean(r['scaling_slope'][:, :, qq], -1)       # mean over the 4 variables
            mm[(r['scaling_den'][:, :, qq] == 0).all(-1)] = np.nan
            ax.imshow(mm, cmap='RdBu_r', vmin=0, vmax=2)
            for i in range(L):
                for j in range(L):
                    ax.text(j, i, 'no cells' if not np.isfinite(mm[i, j]) else f'{mm[i, j]:.2f}', ha='center',
                            va='center', fontsize=9)
            ax.set_xticks(range(L), [f'run as L{l}' for l in range(L)])
            ax.set_yticks(range(L), [f'cells from L{l}' for l in range(L)])
            ax.set_title(t, fontsize=9)
        fig.suptitle('H2: run a cell\'s values as a coarser or finer cell. Does its change scale the way Euler says?',
                     fontsize=10)
        _save(fig, out, 'h2_scaling.png',
              'The same 7 x 7 window run as a level k times coarser describes the same flow stretched k times, which '
              'should change 1/k as much in one step (Euler has no length scale).\n1 = exactly self-similar, < 1 = it '
              'moves too little when run coarser (or too much when run finer), > 1 = the reverse. Diagonal = 1 by '
              'definition. Mean over log rho, u, v, log P.\nThe 1 / cell size in the flux update is exact, so '
              'anything other than 1 comes from the learned flux changing with the level.')
        with open(os.path.join(out, 'h2_scaling.md'), 'w') as fh:
            lines = ['# H2 scaling test: slope per variable (1 = self-similar)', '',
                     '| cells | from | run as | log rho | u | v | log P |', '|---|---|---|---|---|---|---|']
            for qq, t in enumerate(['smooth', 'shock']):
                for i in range(L):
                    for j in range(L):
                        if i != j:
                            lines.append(f'| {t} | L{i} | L{j} | ' + ' | '.join(f'{v:.2f}' for v in
                                                                              r['scaling_slope'][i, j, qq]) + ' |')
            fh.write('\n'.join(lines) + '\n')

    query = 'face' if face else 'cell'
    m, lo, hi = boot(r['pf_level_dependence'], cfg['n_boot'], cfg['ci'], rng)
    order = np.lexsort((m, r['head_group']))
    fig, ax = plt.subplots(figsize=(1.5 + 0.32 * len(names), 3.6))
    if ref is not None:
        band = np.nanpercentile(np.nanmean(ref['pf_level_dependence'], 0), [5, 95])
        ax.axhspan(*band, color='grey', alpha=0.25, label='untrained heads (5-95%)')
    _dots(ax, m, lo, hi, r, order)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('attention change when told another level\n(0 = none, 2 = completely different)', fontsize=8)
    ax.legend(fontsize=7)
    fig.suptitle('H2: does each head look at the same taps whatever level it is told it is on?', fontsize=10)
    _save(fig, out, 'h2_level_dependence.png',
          f'Lower = more self-similar. Dots below the grey band: training made the head less level-dependent than '
          f'random weights are.\nBars = 90% interval over test frames. Queries are {query}s.')

    sl, ld = np.nanmean(r['pf_selectivity'], 0), m
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    if ref is not None:
        ax.axhspan(*np.nanpercentile(np.nanmean(ref['pf_level_dependence'], 0), [5, 95]), color='grey', alpha=0.2,
                   label='untrained heads (5-95%)')
        ax.axvspan(*np.nanpercentile(np.nanmean(ref['pf_selectivity'], 0), [5, 95]), color='grey', alpha=0.2)
    for g, gname in enumerate(r['group_names']):
        k = r['head_group'] == g
        ax.scatter(sl[k], ld[k], color=f'C{g}', label=gname, ec='k', lw=0.4, s=40)
    for k in np.argsort(-sl)[:6]:                                       # label only the most selective heads
        ax.annotate(names[k], (sl[k], ld[k]), fontsize=7, xytext=(4, 3), textcoords='offset points')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f'selectivity: how far from equal weight on all {n_taps} taps\n'
                  f'(0 = flat, about {2 * (1 - 1 / n_taps):.1f} = all weight on one tap)', fontsize=8)
    ax.set_ylabel('attention change when told another level', fontsize=8)
    ax.legend(fontsize=7)
    fig.suptitle('H2: which heads pick specific taps, and do so the same way at every level?', fontsize=10)
    _save(fig, out, 'h2_selectivity.png',
          'Bottom right = picks specific taps and keeps the same choice at every level (real self-similarity). '
          'Bottom left = barely picks, so self-similar by default.\nTop = changes with level. '
          'Grey bands: untrained heads. Only the 6 most selective heads are labelled.')

    if 'pf_importance' in r and len(r['pat_shock']) + len(r['pat_smooth']):
        heads = [list(names).index(h) for h in (cfg.get('example_heads') or []) if h in names]
        if not heads:   # most important head, and the most self-similar of the more important half
            im, ld = np.nanmean(r['pf_importance'], 0), np.nanmean(r['pf_level_dependence'], 0)
            sl = np.nanmean(r['pf_selectivity'], 0)
            top = np.flatnonzero((im >= np.nanmedian(im)) & (sl >= np.nanmedian(sl)))
            top = top if len(top) else np.flatnonzero(im >= np.nanmedian(im))
            heads = list(dict.fromkeys([int(np.nanargmax(im)), int(top[np.nanargmin(ld[top])])]))
        types = [t for t in ['shock', 'smooth'] if len(r[f'pat_{t}'])]
        rows = [(k, t) for k in heads for t in types]
        P = {(k, t): r[f'pat_{t}'][:, :, k].mean(0) for k, t in rows}            # [L, taps]
        vmax = max(p.max() for p in P.values())
        xr, yr = np.abs(o[:, 0]).max() + 0.8, np.abs(o[:, 1]).max() + 0.8
        fig, axs = plt.subplots(len(rows), L, figsize=(2.4 * L, 2.5 * len(rows)), squeeze=False)
        for i, (k, t) in enumerate(rows):
            for j, l in enumerate(range(L - 1, -1, -1)):
                ax = axs[i, j]
                if face:
                    ax.axvline(0, color='C3', lw=1.2)                            # the face
                sc_ = ax.scatter(o[:, 0], o[:, 1], c=P[k, t][l], s=260, cmap='viridis', vmin=0, vmax=vmax, ec='k', lw=0.4)
                ax.annotate('', xy=(xr - 0.2, -yr + 0.2), xytext=(xr - 1.6, -yr + 0.2),
                            arrowprops=dict(arrowstyle='->', lw=1))
                ax.text(xr - 0.9, -yr - 0.15, 'flow', ha='center', fontsize=6)
                ax.set_xlim(-xr, xr)
                ax.set_ylim(-yr - 0.3, yr)
                ax.set_aspect('equal')
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f'L{l} ({2 ** l} dx)' if i == 0 else '', fontsize=9)
            ld_k = np.nanmean(r['pf_level_dependence'], 0)[k]
            sl_k = np.nanmean(r['pf_selectivity'], 0)[k]
            axs[i, 0].set_ylabel(f'{names[k]}\n{t} cells\n(level dep. {ld_k:.2f}, selectivity {sl_k:.2f})', fontsize=7)
        fig.colorbar(sc_, ax=axs.ravel().tolist(), shrink=0.8, label='attention weight')
        fig.suptitle('H2: the same spot on every level', fontsize=10)
        what = ('Each dot is one of the 18 face taps; the red line is the face, with its two cells on either side '
                '(x = across the face, y = along it). The face is the +x edge of the same top-level cell on every level.'
                if face else 'Each dot is one of the 17 taps, the centre dot is the cell itself.')
        _save(fig, out, 'h2_patterns.png',
              f'{what} Same colours along a row = the head does the same thing at every level.\n'
              'Level dep. and selectivity = the head\'s values in h2_selectivity.png.')

    # ---- H3 ----
    if 'pf_physics' in r:
        S = {k: boot(r[f'pf_{k}'], cfg['n_boot'], cfg['ci'], rng)
             for k in ['importance', 'physics', 'smoothing', 'base_share']}
        (im, _, _), (px, plo, phi), (sy, slo, shi), (bs, blo, bhi) = (S['importance'], S['physics'],
                                                                      S['smoothing'], S['base_share'])
        me = cfg['min_effect']
        net_smooths = not c or np.nanmedian(smoothing(c)) > 0     # does the whole model still smooth?
        roles = []
        for k in range(len(names)):
            role = []
            if plo[k] > 0 and px[k] >= me['physics']:
                role.append('physics')
            if slo[k] > 0 and sy[k] >= me['smoothing']:
                role.append('smoothing')
            if shi[k] < 0 and -sy[k] >= me['smoothing']:
                role.append('removes base smoothing' if net_smooths else 'sharpening')
            roles.append(' + '.join(role) or 'unclear')
        order = np.argsort(-np.nan_to_num(im, nan=-np.inf))

        # scatter, left: all heads; right: zoom on the crowded middle. Short labels (R0.1 = router 0 head 1,
        # S11 = stencil head 11) only on heads with a role, so the middle stays readable
        short = [n.replace('router ', 'R').replace('layer ', 'R').replace(' h', '.') if not n.startswith('stencil')
                 else 'S' + n.split('h')[-1] for n in names]
        size = 15 + 300 * np.clip(im, 0, None) / max(np.nanmax(im), 1e-12)
        far = np.zeros(len(names), bool)
        for v in (px, sy):                                              # the heads that set the full view's range
            a = np.abs(v - np.nanmedian(v))
            far |= a > 4 * max(np.nanpercentile(a, 75), 1e-12)
        fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
        for j, ax in enumerate(axs):
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvline(0, color='grey', lw=0.8)
            for g, gname in enumerate(r['group_names']):
                k = r['head_group'] == g
                ax.errorbar(px[k], sy[k], xerr=[px[k] - plo[k], phi[k] - px[k]],
                            yerr=[sy[k] - slo[k], shi[k] - sy[k]], fmt='none', ecolor=f'C{g}', alpha=0.35)
                ax.scatter(px[k], sy[k], s=size[k], color=f'C{g}', label=gname, ec='k', lw=0.4, zorder=3)
            show = far if j == 0 else ~far
            for k in np.flatnonzero(show & (np.array(roles) != 'unclear')):
                ax.annotate(short[k], (px[k], sy[k]), fontsize=7, xytext=(5, 4), textcoords='offset points')
            ax.set_xlabel('physics it provides\n(how much worse transport speed + pressure force get without it)',
                          fontsize=8)
        if (~far).any():
            pad = lambda a: 0.15 * (a.max() - a.min()) + 1e-6
            x, y = px[~far], sy[~far]
            axs[1].set_xlim(x.min() - pad(x), x.max() + pad(x))
            axs[1].set_ylim(y.min() - pad(y), y.max() + pad(y))
            (x0, x1), (y0, y1) = axs[1].get_xlim(), axs[1].get_ylim()
            axs[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='k', ls='--', lw=0.8))
        axs[0].set_title('all heads', fontsize=9)
        axs[1].set_title('zoom on the middle', fontsize=9)
        axs[0].set_ylabel('smoothing it provides\n(upwind-scheme units; < 0 = it removes smoothing)', fontsize=8)
        axs[0].legend(fontsize=7)
        fig.suptitle('H3: what does each head do?', fontsize=11)
        down = ('removes part of Rusanov\'s smoothing (the model as a whole still smooths)' if net_smooths
                else 'sharpening head (the model as a whole sharpens)')
        _save(fig, out, 'h3_roles.png',
              f'Right = physics head, up = smoothing (numerics) head, down = {down}, middle = neither in '
              'smooth flow. Dot size = how much the error grows without the head.\nLabels (R0.1 = router 0 head 1, '
              'S11 = stencil head 11) only on heads with a role in h3_roles.md. Lines = 90% interval over test frames.')

        lines = ['# H3: head roles', '',
                 'physics: transport speed + pressure force get worse without the head (interval above 0 and at least '
                 f'{me["physics"]}). smoothing / removes base smoothing: without the head the model loses / gains at '
                 f'least {me["smoothing"]} of a first-order upwind scheme\'s smoothing (interval excludes 0). '
                 'A smoothing-removing head is labelled "removes base smoothing" while the model as a whole still '
                 'smooths, "sharpening" once it sharpens. '
                 'Measured in smooth cells. '
                 'importance: error growth without the head, as a multiple of the normal error. '
                 'share of Rusanov smoothing removed: how much of the Rusanov flux\'s own smoothing the head cancels '
                 '(1 = all of it, < 0 = it adds smoothing).', '',
                 '| head | importance | physics it provides | smoothing it provides | share of Rusanov smoothing removed '
                 '| role |', '|---|---|---|---|---|---|']
        for k in order:
            lines.append(f'| {names[k]} | {im[k]:.2f} | {px[k]:.3f} [{plo[k]:.3f}, {phi[k]:.3f}] | '
                         f'{sy[k]:.2f} [{slo[k]:.2f}, {shi[k]:.2f}] | {bs[k]:.2f} [{blo[k]:.2f}, {bhi[k]:.2f}] | '
                         f'{roles[k]} |')
        with open(os.path.join(out, 'h3_roles.md'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')

if __name__ == '__main__':
    import argparse
    from evaluation.conservative.evaluate import load_model
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/conservative/configs/attn_diag_c.yaml')
    p.add_argument('--model', default=None, help='model config, overrides the one in --config '
                                                 '(experiments/RPAC/config.yaml or experiments/RFA/config.yaml)')
    args = p.parse_args()

    cfg = load_config(args.config)
    model_cfg = load_config(args.model or cfg['model'])
    data_cfg, ev = load_config(cfg['data']), load_config(cfg['eval'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Nx = model_cfg['physics']['domain']['Nx']
    model = load_model(model_cfg, device)
    r = run(model, iter_frames(cfg, data_cfg, Nx, device), cfg, ev)
    out = os.path.join(cfg['out_dir'], model_cfg['name'])
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'hypotheses.npz'), **r)

    ref = None
    if cfg['untrained_reference']:   # same architecture, fresh random weights: "learned nothing"
        torch.manual_seed(cfg['seed'])
        ref = run(type(model)(model_cfg).to(device).eval(), iter_frames(cfg, data_cfg, Nx, device), cfg, ev, full=False)
    make_figures(r, out, cfg, ref)
    print('saved to', out)