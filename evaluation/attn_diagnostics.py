'''
attn_diagnostics.py

Three questions about the attention heads of a trained RASA v1.1 (RASA, RPA) or BT-RASA (BT-RASA, BT-RASA-base)
model, a few simple figures each. BT-RASA: router heads are the folded router's, masks are block-rounded.
Conservative models (RPA-C, RFA): evaluation/conservative/attn_diagnostics.py, built on this file.
One model step per test frame. Assumes inviscid Euler data: there is no physical smoothing, so any
smoothing the model does is numerics.

Effective stencil of a cell = gradient of its update with respect to its 17 taps. Taylor-expanding the
taps about the cell turns its moments into PDE coefficients (see notes/bt_rasa_narrative.md, "How H1 is
measured"): first moment -> advection speed and pressure coefficient, spread (2nd cumulant) -> numerical
diffusion plus Euler's own sound spreading, 3rd cumulant along the flow -> dispersion. Real damping and sound speed
come from the eigenvalues of the stencil's 4 x 4 wave matrix (wave_numbers). Measured in smooth cells only.

H1  Is the model learning physics or numerics?
    h1_transport.png       model advection speed of log rho' and log P' vs flow speed |u| (Euler: y = x)
    h1_pressure_force.png  model coefficient on grad log P' in the u' update vs (a_inf / gamma) c'^2 (Euler: y = x)
    h1_damping.png         real damping of sound and slow waves per level (Euler: 0), from the stencil's wave matrix
    h1_sound_speed.png     model sound speed / Euler's per level (Euler: 1)
    h1_dispersion.png      dispersion per level vs first-order upwind and Euler (about 0)
    h1_direct.png          predicted vs true one-step change per level, all query cells
    h1_direct_slopes.png   the per-level best-fit slopes of h1_direct (1 = right amount)
H2  Is the update self-similar across levels?
    h2_scaling.png / .md   a cell's own taps told every level: does its change scale as Euler says? (1 = yes)
    h2_selectivity.png     how much each head picks specific taps vs how much it changes with level
    h2_selfsim.png / .md   the same taps told every level: is 2^level x (J - I) the same operator? (transport part)
H3  What role does each head play? (a head can do physics, numerics, both or neither)
    h3_roles.png  per head and per head group (knockout): physics error increase vs real damping it adds
    h3_roles.md   the same as a table with 90% intervals and a role label
    Models with stencil heads (RPA, BT-RASA), L0, smooth cells minus uniform ones (head_terms.py):
    h3_terms.png                  % of each stencil head going to each Euler term (exact per-head split of the stencil)
    h3_derivatives.png            % of each stencil head's input weight on each derivative
    h3_terms_vs_derivatives.png   per head: top % in h3_terms vs top % in h3_derivatives

Run from rasa/:  python -m evaluation.attn_diagnostics --config evaluation/configs/attn_diag.yaml [--model experiments/BT-RASA/config.yaml]
'''
import os
import warnings
from contextlib import ExitStack, contextmanager
from itertools import permutations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

from preprocess.data import load_config, load_window, sample_path, split_indices
from evaluation.evaluate import box_average, model_vars
from model.consistency import build_levels
from model.refinement import refinement_masks
from model.stencil import CENTER, OFFSETS, gather_stencil
from evaluation import head_terms as ht

IDX = {tuple(o): k for k, o in enumerate(OFFSETS.tolist())}   # tap offset (x, y) -> tap index
TYPES = ['shock', 'contact', 'smooth']

# ------------------------------------------------ helpers ------------------------------------------------
def attention_module(model):
    return model.Router if hasattr(model, 'Router') else model.Attention

def head_groups(model):
    '''-> list of (group name, number of heads), in the order local_update returns the maps'''
    att, name = attention_module(model), 'router' if hasattr(model, 'Router') else 'layer'
    g = [(f'{name} {a}', layer.mha.num_heads if hasattr(layer, 'mha') else layer.H)   # folded router: layer.H
         for a, layer in enumerate(att.layers)]
    if hasattr(model, 'Heads'):
        g.append(('stencil', model.Heads.H))
    return g

def canonical(vel, offsets=None):
    '''vel [Q, 2] (u, v) -> perm [Q, n]: tap k sits at slot perm[q, k] once the stencil is flipped
    so the local flow points along +x (flip x if u < 0, flip y if v < 0, then swap axes if |v| > |u|).
    offsets [n, 2] (default the 17 taps) must be symmetric under these flips (e.g. the conservative 7 x 7 window).'''
    o = (OFFSETS if offsets is None else offsets).long().to(vel.device)
    n, R = len(o), int(o.abs().max())
    off = o.expand(len(vel), n, 2).clone()
    off[..., 0] *= 1 - 2 * (vel[:, :1] < 0).long()
    off[..., 1] *= 1 - 2 * (vel[:, 1:] < 0).long()
    swap = (vel[:, 1].abs() > vel[:, 0].abs())[:, None, None]
    off = torch.where(swap, off.flip(-1), off)
    lut = torch.full((2 * R + 1, 2 * R + 1), -1, dtype=torch.long, device=vel.device)
    lut[o[:, 0] + R, o[:, 1] + R] = torch.arange(n, device=vel.device)
    return lut[off[..., 0] + R, off[..., 1] + R]

def to_canonical(A, perm):
    '''A [Q, ..., n] -> same weights moved to their canonical slots'''
    p = perm.view(len(perm), *([1] * (A.dim() - 2)), perm.shape[-1]).expand_as(A)
    return torch.zeros_like(A).scatter_(-1, p, A)

def tap_grad(taps, c):
    '''taps [Q, 17, 4] -> |grad| of channel c per cell [Q] (central differences, in cells)'''
    t = taps[..., c]
    gx = (t[:, IDX[(1, 0)]] - t[:, IDX[(-1, 0)]]) / 2
    gy = (t[:, IDX[(0, 1)]] - t[:, IDX[(0, -1)]]) / 2
    return torch.hypot(gx, gy)

def levels_and_masks(model, X):
    '''raw X [1, 4, N, N] -> model-variable levels Xs and the model's own query masks Ms'''
    Xs = build_levels(model.to_model_vars(X), model.cfg['refine']['n_levels'], model.gamma)
    Ms = refinement_masks(Xs, model.cfg['refine']['tol'], model.cfg['refine']['dilation'],
                          B=model.cfg['refine'].get('block_size'))   # BT-RASA: block-rounded, as in forward
    return Xs, Ms

def run_level(model, taps, l, swap_to=None):
    '''taps [Q, 17, 4], level l -> x_new [Q, 4], attention of all heads [Q, K, 17].
    swap_to: change only the query's level feature (second-last query feature in both encoders);
    proj_query is linear, so that adds weight[:, level column] * (swap_to - l) to its output.'''
    hook = None
    if swap_to is not None:
        p = model.Encoder.proj_query
        add = p.weight[:, p.in_features - 2] * (swap_to - l)
        hook = p.register_forward_hook(lambda m, i, o: o + add)
    try:
        x, W = model.local_update(taps, l, return_attn=True)
    finally:
        if hook is not None:
            hook.remove()
    return x, torch.cat(W, 1)

@contextmanager
def head_off(model, k):
    '''Flat head k switched off, restored after. Attention head: its input columns of out_proj
    (folded router: of W_O) set to 0.
    Stencil head: its r set to 0 (the b part of its coefficient map, after the N_val payload columns:
    12 for RPA / BT-RASA / RPA-C, 24 for RFA).'''
    for g, (name, H) in enumerate(head_groups(model)):
        if k < H:
            break
        k -= H
    if name == 'stencil':
        v = model.Heads.N_val
        params = [(model.Heads.W_C.data, (k, slice(None), slice(v, None))),
                  (model.Heads.b_C.data, (k, slice(v, None)))]
    else:
        layer = attention_module(model).layers[g]
        if hasattr(layer, 'mha'):
            W, d = layer.mha.out_proj.weight.data, layer.mha.embed_dim // layer.mha.num_heads
        else:                               # folded router
            W, d = layer.W_O.weight.data, layer.d_h
        params = [(W, (slice(None), slice(k * d, (k + 1) * d)))]
    saved = [w[i].clone() for w, i in params]
    for w, i in params:
        w[i] = 0
    try:
        yield
    finally:
        for (w, i), s in zip(params, saved):
            w[i] = s

@contextmanager
def heads_off(model, ks):
    '''several flat heads switched off together, restored after'''
    with ExitStack() as stack:
        for k in ks:
            stack.enter_context(head_off(model, k))
        yield

def short_name(n):
    '''router 0 h1 -> R0.1, layer 1 h2 -> R1.2, stencil h11 -> S11'''
    return 'S' + n.split('h')[-1] if n.startswith('stencil') else \
        n.replace('router ', 'R').replace('layer ', 'R').replace(' h', '.')

def knockout_indices(model, groups):
    '''{label: list of head-group names (e.g. "router 0", "stencil") or short head names (e.g. "S4")}
    -> {label: flat head indices}. Groups naming a head or group the model does not have are skipped.'''
    names, out = [], {}
    for nm, H in head_groups(model):
        names += [(nm, short_name(f'{nm} h{h}')) for h in range(H)]
    for label, entries in (groups or {}).items():
        idx = [k for k, (g, s) in enumerate(names) if g in entries or s in entries]
        known = {g for g, _ in names} | {s for _, s in names}
        if idx and all(e in known for e in entries):
            out[label] = idx
        else:
            print('knockout group skipped (unknown heads):', label)
    return out

def targeted_queries(Xs, n_per, high, low, rng):
    '''Label top-level cells shock / contact / smooth from the field, sample up to n_per of each,
    and take the nested cell under each at every finer level (2I, 2J at L1; 4I+1, 4J+1 at L0 ...).
    -> {type: (taps per level [list of [n, 17, 4]], top-level velocity [n, 2])}'''
    top = len(Xs) - 1
    taps, (b, i, j) = gather_stencil(Xs[top], torch.ones_like(Xs[top][:, 0], dtype=torch.bool))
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
            s = 2 ** (top - l)
            ii, jj, n = s * it + max(s // 2 - 1, 0), s * jt + max(s // 2 - 1, 0), Xs[l].shape[-1]
            M = torch.zeros_like(Xs[l][:, 0], dtype=torch.bool)
            M[bt, ii, jj] = True
            tl, (bl, il, jl) = gather_stencil(Xs[l], M)          # comes back in row-major order
            order = torch.searchsorted((bl * n + il) * n + jl, (bt * n + ii) * n + jj)
            per_level.append(tl[order])
        out[t] = (per_level, taps[pick, CENTER, 1:3])
    return out

def iter_frames(cfg, data_cfg, Nx, device='cpu'):
    '''-> (sample position in split, frame, X raw [1, 4, Nx, Nx] torch, next frame raw [4, N, N] numpy)'''
    g = data_cfg['gamma']
    for n, s in enumerate(split_indices(data_cfg)[cfg['split']][:cfg['samples']]):
        for f in cfg['frames']:
            raw = load_window(sample_path(data_cfg, s), f, 1, data_cfg['step_stride'], g)
            if len(raw) < 2:
                continue
            X = torch.from_numpy(box_average(raw[0], Nx, g).astype(np.float32))[None].to(device)
            yield n, f, X, raw[1].astype(np.float64)

# ------------------------------------------------ effective stencil ------------------------------------------------
def effective_stencil(model, taps, l):
    '''taps [Q, 17, 4] model variables -> J [Q, 4, 17, 4] = d x_new[q, a] / d taps[q, k, b].
    Each cell's update only depends on its own taps, so one backward pass per output variable is enough.'''
    with torch.enable_grad():
        t = taps.detach().clone().requires_grad_(True)
        x, _ = model.local_update(t, l)
        J = [torch.autograd.grad(x[:, a].sum(), t, retain_graph=a < 3)[0] for a in range(4)]
    return torch.stack(J, 1)

KAPPA = [np.pi / 8, np.pi / 4]       # wave analysis: wavenumber x dx_l (16 and 8 cells per wavelength)
N_ANGLES = 8                         # wave directions over 180 degrees
PERMS = np.array(list(permutations(range(4))))                           # [24, 4]

def euler_eigs(xc, k, dt, a_inf):
    '''exact one-step eigenvalues of linearised Euler at states xc [Q, 4] (model vars), wave k [2] (1/length)
    -> [Q, 4]: entropy, vorticity, sound +, sound -'''
    adv = a_inf * (xc[:, 1] * k[0] + xc[:, 2] * k[1])
    snd = a_inf * np.exp(0.5 * (xc[:, 3] - xc[:, 0])) * np.hypot(*k)
    return np.exp(-1j * dt * np.stack([adv, adv, adv + snd, adv - snd], 1))

def wave_numbers(J, xc, dxl, dt, a_inf, offsets):
    '''Real damping and sound speed from the full effective stencil (see notes/bt_rasa_narrative.md, smoothing).
    J [Q, 4, n_taps, 4], xc [Q, 4] centre states (model vars), offsets [n_taps, 2] in cells (x, y), numpy.
    For a plane wave k the stencil is a 4 x 4 matrix G(k) = sum_tap J[:, :, tap] exp(i dx_l offset . k); its
    eigenvalues are matched to exact Euler's (best of the 24 orderings). Exact Euler keeps every |eigenvalue| = 1,
    so only |eigenvalue| < 1 is real damping: nu = -ln|eigenvalue| / (|k|^2 dt) (< 0 = the wave grows).
    -> nu_sound (mean of the 2 sound waves), nu_slow (entropy + vorticity), sound_ratio (phase of the sound
    eigenvalues / Euler's; 1 = right speed), each [Q], averaged over KAPPA x N_ANGLES wavenumbers.'''
    J, xc, o, Q = J.astype(np.complex128), xc.astype(np.float64), offsets.astype(np.float64), len(J)
    ns, nl, sr, n = 0.0, 0.0, 0.0, 0
    for kap in KAPPA:
        for th in np.arange(N_ANGLES) * np.pi / N_ANGLES:
            k = kap / dxl * np.array([np.cos(th), np.sin(th)])
            G = np.einsum('qakb,k->qab', J, np.exp(1j * dxl * o @ k))                     # [Q, 4, 4]
            lam, ex = np.linalg.eigvals(G), euler_eigs(xc, k, dt, a_inf)                  # [Q, 4] each
            cand = lam[:, PERMS]                                                          # [Q, 24, 4]
            lm = cand[np.arange(Q), np.abs(cand - ex[:, None]).sum(-1).argmin(1)]         # entropy, vorticity, sound +, -
            with np.errstate(divide='ignore', invalid='ignore'):
                nu = -np.log(np.abs(lm)) / (k @ k * dt)
                sr = sr + (np.angle(lm[:, 2:]) / np.angle(ex[:, 2:])).mean(1)
            ns, nl, n = ns + nu[:, 2:].mean(1), nl + nu[:, :2].mean(1), n + 1
    return ns / n, nl / n, sr / n

def stencil_numbers(J, taps, l, model, offsets=None, center=CENTER, dx=None, dt=None):
    '''J [Q, 4, n, 4], taps [Q, n, 4] at level l -> dict of per-cell numpy arrays [Q], physical units.
    offsets [n, 2] (cells), center: tap index of the cell itself (default: the 17 taps); dx, dt default to the
    model's Encoder (the conservative models pass their 7 x 7 window and spacing):
    u, c                 true flow speed |u| and sound speed
    speed_rho, speed_P   model advection speed along the flow, from the log rho' -> log rho' and
                         log P' -> log P' stencils: first moment m1 (cells), speed = -m1 . flow direction * dx_l / dt
    force, force_true    model coefficient on grad log P' in the u' update, and Euler's: du'/dt = -(a_inf / gamma) c'^2
                         grad log P' + ..., so force = -dx_l / dt * m1 of the log P' -> u' (x) and log P' -> v' (y)
                         stencils (averaged); Euler value = (a_inf / gamma) c'^2, c'^2 = P'/rho'
    nu_rho, nu_P         numerical diffusion: spread of the stencil about m1, nu = trace(var) dx_l^2 / (4 dt)
    disp_rho, disp_P     dispersion: 3rd cumulant k3 of the stencil along the flow, disp = k3 dx_l^3 / (6 dt)
    nu_up, disp_up       first-order upwind's values at this cell (flow along an axis, CFL = |u| dt / dx_l):
                         nu = |u| dx_l (1 - CFL) / 4 (per direction, averaged over x and y),
                         disp = -|u| dx_l^2 (1 - CFL) (1 - 2 CFL) / 6
    nu_sound, nu_slow    real damping of the sound and slow (entropy, vorticity) waves (wave_numbers)
    sound_ratio          model sound speed / Euler's (wave_numbers)
    damp_up              upwind unit for damping: (|u| + c) dx_l / 4'''
    o = (OFFSETS if offsets is None else offsets).to(J)                # [n, 2] cells, (x, y)
    dx, dt = model.Encoder.dx if dx is None else dx, model.Encoder.dt if dt is None else dt
    dxl, cinf = 2 ** l * dx, model.a_inf
    xc = taps[:, center]
    vel = xc[:, 1:3] * cinf
    speed = vel.norm(dim=1)
    flow = vel / speed.clamp_min(1e-12)[:, None]
    C = speed * dt / dxl
    out = {'u': speed, 'c': torch.exp(0.5 * (xc[:, 3] - xc[:, 0])) * cinf,
           'nu_up': speed * dxl * (1 - C) / 4, 'disp_up': -speed * dxl ** 2 * (1 - C) * (1 - 2 * C) / 6}
    for name, a in [('rho', 0), ('P', 3)]:
        w = J[:, a, :, a]                                              # [Q, n]
        m1 = w @ o                                                     # [Q, 2]
        var = torch.einsum('qk,ki,kj->qij', w, o, o) - m1[:, :, None] * m1[:, None, :]
        s = flow @ o.T - (m1 * flow).sum(1, keepdim=True)              # [Q, n] tap offset along the flow, about m1
        out[f'speed_{name}'] = -(m1 * flow).sum(1) * dxl / dt
        out[f'nu_{name}'] = (var[:, 0, 0] + var[:, 1, 1]) * dxl ** 2 / (4 * dt)
        out[f'disp_{name}'] = (w * s ** 3).sum(1) * dxl ** 3 / (6 * dt)
    m_u, m_v = J[:, 1, :, 3] @ o, J[:, 2, :, 3] @ o
    out['force'] = -dxl / (2 * dt) * (m_u[:, 0] + m_v[:, 1])
    out['force_true'] = cinf / model.gamma * torch.exp(xc[:, 3] - xc[:, 0])
    out['damp_up'] = (out['u'] + out['c']) * dxl / 4
    out = {k: v.detach().cpu().numpy() for k, v in out.items()}
    out['nu_sound'], out['nu_slow'], out['sound_ratio'] = wave_numbers(
        J.detach().double().cpu().numpy(), xc.detach().double().cpu().numpy(), dxl, dt, cinf, o.double().cpu().numpy())
    return out

# ------------------------------------------------ operator self-similarity ------------------------------------------------
SELFSIM_PARTS = ['whole', 'transport', 'symmetric']
SELFSIM_PAIRS = ["log ρ′ → log ρ′", "log P′ → u along flow", "u along flow → log P′"]

def neg_index(offsets):
    '''offsets [n, 2] -> tap index at offset -o, for every tap'''
    o = offsets.tolist()
    return [o.index([-a, -b]) for a, b in o]

NEG = neg_index(OFFSETS)                               # tap index at offset -o

def change_stencil(J, l, center=CENTER):
    '''J [Q, 4, n, 4] told level l -> R = 2^l (J - I): the change part, rescaled. Euler (no length scale):
    R is the same whichever level the same taps are told'''
    R = J.clone()
    R[:, range(4), center, range(4)] -= 1
    return 2.0 ** l * R

def split_parts(R, neg=None):
    '''R [Q, 4, n, 4] -> {whole, transport (odd in the offset: holds all of m1), symmetric (even: sound spreading,
    damping, the centre)}. neg: neg_index of the offsets (default the 17 taps)'''
    Rn = R[:, :, NEG if neg is None else neg]
    return {'whole': R, 'transport': (R - Rn) / 2, 'symmetric': (R + Rn) / 2}

def flow_pairs(R, vel, perm):
    '''R [Q, 4, n, 4] -> [Q, 3, n] the SELFSIM_PAIRS stencils in the flow-aligned frame (canonical slots)'''
    swap = (vel[:, 1].abs() > vel[:, 0].abs())[:, None]
    sx, sy = 1 - 2 * (vel[:, :1] < 0).float(), 1 - 2 * (vel[:, 1:] < 0).float()   # same flips as canonical()
    out_along = torch.where(swap, R[:, 2, :, 3] * sy, R[:, 1, :, 3] * sx)          # log P' -> u along flow
    in_along = torch.where(swap, R[:, 3, :, 2] * sy, R[:, 3, :, 1] * sx)           # u along flow -> log P'
    return torch.stack([to_canonical(w, perm) for w in (R[:, 0, :, 0], out_along, in_along)], 1)

def selfsim_new(L, n):
    '''empty accumulator for the self-similarity numbers, L levels, n taps'''
    lists = lambda: [[[[] for _ in SELFSIM_PARTS] for _ in range(L)] for _ in range(L)]
    return {'mean': np.zeros((L, 3, n)), 'n': 0, 'sq': np.zeros((L, 4, 4)), 'cos': lists(), 'size': lists(),
            'pair': [[[] for _ in range(L)] for _ in range(L)]}

def selfsim_add(ss, Rs, l, vel, perm):
    '''Rs: split_parts of the same cells (own level l) told every level -> added to ss'''
    for l2, R in enumerate(Rs):
        ss['mean'][l2] += flow_pairs(R['transport'], vel, perm).sum(0).cpu().numpy()
    ss['n'] += len(vel)
    n_own = Rs[l]['transport'].norm(dim=2)                              # [Q, out, in] size of each pair's stencil
    ss['sq'][l] += (n_own ** 2).sum(0).cpu().numpy()
    for l2, R in enumerate(Rs):
        ss['pair'][l][l2].append((R['transport'].norm(dim=2) / n_own).cpu().numpy())
        for p, part in enumerate(SELFSIM_PARTS):
            a, b = R[part].flatten(1), Rs[l][part].flatten(1)
            ss['cos'][l][l2][p].append(torch.nn.functional.cosine_similarity(a, b, dim=1).cpu().numpy())
            ss['size'][l][l2][p].append((a.norm(dim=1) / b.norm(dim=1)).cpu().numpy())

def selfsim_result(ss, offsets):
    '''-> selfsim_* arrays for the results file (medians over cells)'''
    L = len(ss['sq'])
    med = lambda xs: np.nanmedian(np.concatenate(xs), 0) if xs else np.nan
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return {'selfsim_mean': ss['mean'] / max(ss['n'], 1),               # [told, pair, n] mean transport part
                'selfsim_offsets': np.asarray(offsets.tolist()),
                'selfsim_cos': np.array([[[med(ss['cos'][i][j][p]) for p in range(3)] for j in range(L)] for i in range(L)]),
                'selfsim_size': np.array([[[med(ss['size'][i][j][p]) for p in range(3)] for j in range(L)] for i in range(L)]),
                'selfsim_pair': np.array([[med(ss['pair'][i][j]) * np.ones((4, 4)) for j in range(L)] for i in range(L)]),
                'selfsim_share': ss['sq'] / ss['sq'].sum((1, 2), keepdims=True)}   # [own, out, in] share of |transport|^2

def scaling_sums(model, taps, l, L, kinds):
    '''Scaling test. The same 17 tap values run as level l2 describe the same flow stretched by 2^(l2 - l)
    (Euler has no length scale), which should change by 2^(l - l2) times as much in one step.
    taps [Q, 17, 4] from level l, kinds: list of bool masks [Q] (cell types)
    -> num, den [L, len(kinds), 4]: sums of expected * actual and expected^2 per level run as, type and variable.
    Best-fit slope actual vs expected = num / den (1 = self-similar).'''
    c = taps[:, CENTER]
    d = model.local_update(taps, l)[0] - c                            # change at its own level
    num, den = np.zeros((L, len(kinds), 4)), np.zeros((L, len(kinds), 4))
    for l2 in range(L):
        e = 2.0 ** (l - l2) * d                                         # Euler's expectation
        a = model.local_update(taps, l2)[0] - c
        for q, m in enumerate(kinds):
            num[l2, q] += (e[m] * a[m]).sum(0).cpu().numpy()
            den[l2, q] += (e[m] ** 2).sum(0).cpu().numpy()
    return num, den


def physics_error(d):
    '''one number for a set of cells: mean of the relative transport-speed error (mean over cells), the relative
    pressure-coefficient error (mean) and |sound speed ratio - 1| (median: the ratio is unstable near Mach 1)'''
    return (np.mean(np.abs(d['speed_rho'] - d['u']) / (d['u'] + d['c']))
            + np.mean(np.abs(d['force'] - d['force_true']) / d['force_true'])
            + np.abs(np.nanmedian(d['sound_ratio']) - 1)) / 3

def damping(d):
    '''per cell: real damping, mean of the sound and slow waves, in upwind units'''
    return 0.5 * (d['nu_sound'] + d['nu_slow']) / d['damp_up']

def dispersion(d):
    return 0.5 * (d['disp_rho'] + d['disp_P'])

def _cat(ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}

# ------------------------------------------------ run ------------------------------------------------
@torch.no_grad()
def run(model, frames, cfg, ev, full=True, ko_groups=None):
    '''-> dict of numpy arrays. full=False: only the level dependence (used for the untrained reference).
    ko_groups: {label: flat head indices} switched off together for H3 (from knockout_indices)'''
    ko_groups = ko_groups or {}
    L = model.cfg['refine']['n_levels']
    groups = head_groups(model)
    K = sum(H for _, H in groups)
    R, g, sc = ev['score_res'], model.gamma, model.cfg['physics']['scale']
    rng = np.random.default_rng(cfg['seed'])
    cells, direct = [], []
    pf = {k: [] for k in ['level_dependence', 'selectivity', 'importance', 'physics', 'damping', 'sound']}
    gk = {k: [] for k in ['importance', 'physics', 'damping', 'sound']}    # group knockouts [frames, groups]
    pat = {'smooth': []}
    ss = selfsim_new(L, 17)
    split = full and ht.has_stencil_heads(model)                       # H3 terms: models with stencil heads, L0
    h3_terms, h3_maps, h3_n = 0, 0, 0
    sc_num, sc_den = np.zeros((L, L, 2, 4)), np.zeros((L, L, 2, 4))   # [from level, run as, smooth|shock, var]

    for fi, (n, f, X, true_next) in enumerate(frames):
        Xs, Ms = levels_and_masks(model, X)
        ld, ld_n, sel, sel_n, on, off = np.zeros(K), 0, np.zeros(K), 0, [], [[] for _ in range(K)]
        off_g = [[] for _ in ko_groups]
        for l in range(L):
            taps, _ = gather_stencil(Xs[l], Ms[l])
            if len(taps) == 0:
                continue
            pick = rng.choice(len(taps), min(cfg['n_cells'], len(taps)), replace=False)
            taps = taps[torch.as_tensor(pick, device=taps.device)]

            # H2: attention change when the cell is told another level
            A = run_level(model, taps, l)[1]
            sel += (A - 1 / 17).abs().sum(-1).mean(0).cpu().numpy()     # distance from equal weights (0 = flat)
            sel_n += 1
            for l2 in range(L):
                if l2 != l:
                    ld += (run_level(model, taps, l, swap_to=l2)[1] - A).abs().sum(-1).mean(0).cpu().numpy()
                    ld_n += 1
            if not full:
                continue

            # H2 scaling test: this level's cells, unchanged, run as every level
            sm = (tap_grad(taps, 0) < cfg['smooth_max']) & (tap_grad(taps, 3) < cfg['smooth_max'])
            n_, d_ = scaling_sums(model, taps, l, L, [sm, tap_grad(taps, 3) > ev['shock']['threshold']])
            sc_num[l] += n_
            sc_den[l] += d_

            # H1 / H3: effective stencil of smooth cells, with all heads and with each head off
            sm = (tap_grad(taps, 0) < cfg['smooth_max']) & (tap_grad(taps, 3) < cfg['smooth_max'])
            if not sm.any():
                continue
            ts = taps[sm]
            J0 = effective_stencil(model, ts, l)
            on.append({**stencil_numbers(J0, ts, l, model), 'level': np.full(len(ts), l), 'frame': np.full(len(ts), fi)})
            for k in range(K):
                with head_off(model, k):
                    off[k].append(stencil_numbers(effective_stencil(model, ts, l), ts, l, model))
            for q, idx in enumerate(ko_groups.values()):
                with heads_off(model, idx):
                    off_g[q].append(stencil_numbers(effective_stencil(model, ts, l), ts, l, model))

            # H2 operator self-similarity (and H3 terms at L0): smooth cells minus exactly uniform ones
            mv = torch.stack([tap_grad(ts, c) for c in range(4)], 1).amax(1) > cfg.get('uniform_max', 1e-6)
            if not mv.any():
                continue
            tm = ts[mv]
            vel = tm[:, CENTER, 1:3]
            perm = canonical(vel)
            selfsim_add(ss, [split_parts(change_stencil(J0[mv] if l2 == l else effective_stencil(model, tm, l2), l2))
                             for l2 in range(L)], l, vel, perm)
            if split and l == 0:
                h3_terms = h3_terms + ht.terms(ht.split_stencil(model, tm, l), tm, l, model).sum(1).cpu().numpy()
                h3_maps = h3_maps + ht.to_flow_frame(ht.maps(model, tm, l)[0], vel).sum(0).cpu().numpy()
                h3_n += len(tm)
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

        # H2 focus: attention at the same spot on every level (smooth spots picked on the top level)
        for t, (per_level, vel) in targeted_queries(Xs, cfg['n_per_type'], ev['shock']['threshold'],
                                                    cfg['smooth_max'], rng).items():
            if t in pat:
                perm = canonical(vel)
                pat[t].append(torch.stack([to_canonical(run_level(model, tl, l)[1], perm)
                                           for l, tl in enumerate(per_level)], 1).cpu().numpy())   # [n, L, K, 17]

    r = {'head_names': np.array([f'{nm} h{h}' for nm, H in groups for h in range(H)]),
         'head_group': np.array([q for q, (_, H) in enumerate(groups) for _ in range(H)]),
         'group_names': np.array([nm for nm, _ in groups]),
         'cell_size': np.array([2 ** l * model.Encoder.dx for l in range(L)])}
    r.update({f'pf_{k}': np.array(v) for k, v in pf.items() if v})
    if full and ko_groups:
        r['ko_labels'] = np.array(list(ko_groups))
        r.update({f'gk_{k}': np.array(v) for k, v in gk.items()})
    if full:
        r.update({f'cell_{k}': v for k, v in (_cat(cells) if cells else {}).items()})
        with np.errstate(invalid='ignore', divide='ignore'):
            r['scaling_slope'] = sc_num / sc_den                       # [from, run as, smooth|shock, var]
        r['scaling_den'] = sc_den
        r['direct'] = np.concatenate(direct) if direct else np.zeros((0, 9))   # [cells, level | pred 4 | true 4]
        for t, v in pat.items():
            r[f'pat_{t}'] = np.concatenate(v) if v else np.zeros((0, L, K, 17))
        r.update(selfsim_result(ss, OFFSETS))
        if h3_n:
            r['h3_terms'] = h3_terms / h3_n                             # [readers, 6] mean term value per reader, L0
            r['h3_maps'] = h3_maps / h3_n                               # [stencil heads, 4, 12] mean r l^T, flow frame
            r['h3_n_router'] = np.array(ht.n_router(model))
    return r

# ------------------------------------------------ figures ------------------------------------------------
def boot(v, n_boot, ci, rng):
    '''per-frame values [F, K] -> mean, lo, hi [K]: 90% interval from resampling frames'''
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        b = np.nanmean(v[rng.integers(0, len(v), (n_boot, len(v)))], 1)
        a = (1 - ci) / 2
        return np.nanmean(v, 0), np.nanquantile(b, a, 0), np.nanquantile(b, 1 - a, 0)

LEVEL_TICKS = lambda L: [f'L{l}\n({2 ** l} dx)' for l in range(L)]
STYLE = {'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10, 'legend.fontsize': 8,
         'xtick.labelsize': 9, 'ytick.labelsize': 9}

def _save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=150, bbox_inches='tight')
    plt.close(fig)

def _slope(x, y):
    '''best-fit slope through 0 (1 = matches)'''
    ok = np.isfinite(x) & np.isfinite(y)
    return (x[ok] * y[ok]).sum() / (x[ok] * x[ok]).sum()

def _hist(ax, x, y, level, cloud, ref, slopes_in_legend=True):
    '''cells against the y = x line (ref = its label), with one best-fit line per level.
    cloud: also draw the cells as a faint 2D histogram (darker = more cells)'''
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, level = x[ok], y[ok], level[ok]
    lim = [min(0, np.percentile(np.r_[x, y], 1)), np.percentile(np.r_[x, y], 99)]
    if cloud:
        ax.hist2d(x, y, bins=60, range=[lim, lim], cmap='Greys', norm=LogNorm(), alpha=0.5)
    ax.plot(lim, lim, color='k', lw=1.5, label=ref)
    for l in np.unique(level):
        sl = _slope(x[level == l], y[level == l])
        ax.plot(lim, [sl * lim[0], sl * lim[1]], color=f'C{int(l)}', lw=1.3, ls='--',
                label=f'L{int(l)} fit: slope {sl:.2f}' if slopes_in_legend else f'L{int(l)} fit')
    ax.set_xlim(lim)
    ax.set_ylim(lim)

def _base_fit(ax, b, x, y):
    '''conservative models: best-fit line of the Rusanov flux alone (b = its cell numbers), if there are any'''
    if x in b:
        sl, lim = _slope(b[x], b[y]), ax.get_xlim()
        ax.plot(lim, [sl * lim[0], sl * lim[1]], color='0.5', lw=1.5, ls=':', label=f'Rusanov flux alone: slope {sl:.2f}')

def _per_level(ax, v, ref, level, s, L, ylabel, zero='Euler (about 0)', base=None):
    '''model median per level with the middle 50% of cells as bars, first-order upwind's median (if given),
    a reference line at 0, and base = (values, level) of the conservative models' Rusanov flux alone (if given)'''
    q = np.array([np.nanpercentile(v[level == l], [25, 50, 75]) if (level == l).any() else [np.nan] * 3
                  for l in range(L)])
    if zero:
        ax.axhline(0, color='grey', lw=1, ls=':', label=zero)
    if ref is not None:
        ax.plot(s, [np.median(ref[level == l]) if (level == l).any() else np.nan for l in range(L)],
                'o--', color='C3', label='first-order upwind')
    if base is not None:
        bv, bl = base
        ax.plot(s, [np.nanmedian(bv[bl == l]) if (bl == l).any() else np.nan for l in range(L)],
                's--', color='0.5', label='Rusanov flux alone')
    ax.errorbar(s, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt='o-', color='k', capsize=3,
                label='model (bars: middle 50% of cells)')
    ax.set_xscale('log', base=2)
    ax.set_xticks(s, LEVEL_TICKS(L))
    ax.minorticks_off()
    ax.set_xlabel('level (cell size)')
    ax.set_ylabel(ylabel)
    ax.legend()

def _selfsim_figure(mean, o, L, path):
    '''mean [told, pair, n] at offsets o [n, 2] -> rows = told L0 .. L(L-1), then told L(L-1) - told L0;
    columns = SELFSIM_PAIRS. Grid squares that are not taps stay blank.'''
    R = int(np.abs(o).max())
    rows = [mean[l2] for l2 in range(L)] + [mean[L - 1] - mean[0]]
    labels = [f'told L{l2}' for l2 in range(L)] + [f'L{L - 1} − L0']
    fig, axes = plt.subplots(len(rows), 3, figsize=(6.6, 1.75 * len(rows) + 0.9), squeeze=False, layout='constrained')
    for p, name in enumerate(SELFSIM_PAIRS):
        v = max(np.abs(mean[:, p]).max(), 1e-12)
        for i, row in enumerate(rows):
            img = np.full((2 * R + 1, 2 * R + 1), np.nan)
            img[o[:, 0] + R, o[:, 1] + R] = row[p]
            ax = axes[i, p]
            im = ax.imshow(img.T, origin='lower', cmap='RdBu_r', vmin=-v, vmax=v)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(name)
            if p == 0:
                ax.set_ylabel(labels[i])
        fig.colorbar(im, ax=axes[:, p].tolist(), location='bottom', shrink=0.9, aspect=12, label='2^level × weight')
    fig.suptitle('Is the update the same operator at every level?\n(transport part, flow along +x)')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def _head_axis(ax, order, groups):
    '''x axis = stencil heads in group order, with a bracket and label above each group'''
    ax.set_xticks(range(len(order)), [f'S{h}' for h in order], fontsize=8)
    ax.set_xlim(-0.6, len(order) - 0.4)
    tr, x = ax.get_xaxis_transform(), 0
    for name, hs in groups:
        if x:
            ax.axvline(x - 0.5, color='0.8', lw=0.8, zorder=0)
        if name:
            ax.plot([x - 0.35, x + len(hs) - 0.65], [1.015, 1.015], color='0.3', lw=1, transform=tr, clip_on=False)
            ax.text(x + (len(hs) - 1) / 2, 1.03, name.replace(' ', '\n', 1) if len(hs) <= 2 else name, transform=tr,
                    ha='center', va='bottom', fontsize=7, linespacing=0.9)
        x += len(hs)

def _per_head(P, pos, labels, title, ylabel, even, path, order, groups, lines):
    '''P [heads, n] % per head and category; pos [heads, n] (False = works against it: open marker)'''
    fig, ax = plt.subplots(figsize=(7, 3.8), layout='constrained')
    for j, lab in enumerate(labels):
        y, p = P[order, j], pos[order, j]
        col, m = plt.get_cmap('tab10').colors[j], 'osD^vP'[j]
        if lines:
            ax.plot(range(len(order)), y, color=col, lw=0.8, alpha=0.6)
        ax.scatter(np.flatnonzero(p), y[p], marker=m, color=col, s=36, label=lab, zorder=3)
        ax.scatter(np.flatnonzero(~p), y[~p], marker=m, facecolors='none', edgecolors=col, s=36, zorder=3)
    ax.axhline(even, color='0.4', ls='--', lw=1)
    _head_axis(ax, order, groups)
    ax.set_ylim(0, 100)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=34)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)

def make_figures(r, out, cfg, ref=None, term_groups=None):
    '''term_groups: {label: short head names (S0, ...)} for the h3_terms brackets (config term_groups[model name])'''
    with plt.rc_context(STYLE):
        _make_figures(r, out, cfg, ref, term_groups)

def _make_figures(r, out, cfg, ref=None, term_groups=None):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(cfg['seed'])
    names = r['head_names']
    short = np.array([short_name(n) for n in names])
    L = len(r['cell_size'])
    s = r['cell_size']
    c = {k[5:]: r[k] for k in r if k.startswith('cell_')}
    b = {k[5:]: r[k] for k in r if k.startswith('base_')}             # conservative models: Rusanov flux alone
    cloud = cfg.get('cloud', True)
    lev = lambda: [plt.Line2D([], [], color='k', lw=1.5)] + \
        [plt.Line2D([], [], color=f'C{l}', ls='--') for l in range(L)]

    # ---- H1 ----
    if c:
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.9))
        for ax, v, lab in [(axs[0], 'speed_rho', "density, log ρ'"), (axs[1], 'speed_P', "pressure, log P'")]:
            _hist(ax, c['u'], c[v], c['level'], cloud, 'Euler: advected at |u|')
            _base_fit(ax, b, 'u', v)
            ax.set(title=lab, xlabel='flow speed |u|', ylabel='model advection speed')
            ax.legend(loc='lower right')
        fig.suptitle('Does the model advect density and pressure at the flow speed?')
        fig.tight_layout()
        _save(fig, out, 'h1_transport.png')

        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        _hist(ax, c['force_true'], c['force'], c['level'], cloud, 'Euler')
        _base_fit(ax, b, 'force_true', 'force')
        ax.set(xlabel=r"$(a_\infty/\gamma)\,c'^2$", ylabel=r"model coefficient on $\nabla \log P'$")
        ax.legend(loc='lower right')
        fig.suptitle('Does a pressure gradient push the flow\nas hard as in Euler?')
        _save(fig, out, 'h1_pressure_force.png')

        if 'nu_sound' in c:
            fig, ax = plt.subplots(figsize=(4.8, 4))
            ax.axhline(0, color='grey', lw=1, ls=':', label='Euler (no damping)')
            for j, (key, lab, m) in enumerate([('nu_sound', 'sound waves', 'o'), ('nu_slow', 'entropy + vorticity waves', 's')]):
                v = c[key] / c['damp_up']
                per = np.array([[np.nanmean(v[(c['level'] == l) & (c['frame'] == f)]) if ((c['level'] == l) & (c['frame'] == f)).any()
                                 else np.nan for l in range(L)] for f in np.unique(c['frame'])])      # [frames, L]
                mean, lo, hi = boot(per, cfg['n_boot'], cfg['ci'], rng)
                x = s * 2 ** ((j - 0.5) * 0.08)                         # small offset so the bars do not overlap
                ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt=f'{m}-', color=f'C{j}', capsize=3, label=lab)
                if 'nu_sound' in b:
                    bv = b[key] / b['damp_up']
                    ax.plot(s, [np.nanmean(bv[b['level'] == l]) if (b['level'] == l).any() else np.nan for l in range(L)],
                            f'{m}--', color=f'C{j}', mfc='none', label='Rusanov flux alone' if j else None)
            dd = cfg.get('data_damping_L0')
            if dd:                                                       # the data's own value, reliable at L0 only
                for j, key in enumerate(['sound', 'slow']):
                    ax.plot(s[0], dd[key], 'x', color=f'C{j}', ms=7, mew=1.5)
                ax.plot([], [], 'x', color='0.4', label='data, L0 (same colours)')
            ax.set_xscale('log', base=2)
            ax.set_xticks(s, LEVEL_TICKS(L))
            ax.minorticks_off()
            ax.set(xlabel='level (cell size)', ylabel='real damping (upwind units)')
            ax.legend()
            fig.suptitle('How much does the model damp\nwaves at each level?')
            _save(fig, out, 'h1_damping.png')

            fig, ax = plt.subplots(figsize=(4.8, 4))
            ax.axhline(1, color='grey', lw=1, ls=':', label='Euler')
            _per_level(ax, c['sound_ratio'], None, c['level'], s, L, 'model sound speed / Euler', zero=None)
            fig.suptitle('Does sound travel at the\nright speed at each level?')
            _save(fig, out, 'h1_sound_speed.png')

        if 'disp_rho' in c:
            fig, ax = plt.subplots(figsize=(4.8, 4))
            _per_level(ax, dispersion(c), c.get('disp_up'), c['level'], s, L, 'dispersion coefficient',
                       base=(dispersion(b), b['level']) if 'disp_rho' in b else None)
            fig.suptitle('How much dispersion does\nthe model add at each level?')
            _save(fig, out, 'h1_dispersion.png')

    if len(r.get('direct', [])):
        D = r['direct']
        labs = ["density, log ρ'", "x velocity, u'", "y velocity, v'", "pressure, log P'"]
        fig, axs = plt.subplots(2, 2, figsize=(7.5, 6.8))
        for a, (ax, lab) in enumerate(zip(axs.ravel(), labs)):
            _hist(ax, D[:, 5 + a], D[:, 1 + a], D[:, 0], cloud, 'predicted = true', slopes_in_legend=False)
            ax.set(title=lab, xlabel='true change', ylabel='predicted change')
        fig.legend(lev(), ['predicted = true'] + [f'L{l} fit' for l in range(L)], loc='lower center',
                   ncol=L + 1, bbox_to_anchor=(0.5, -0.04))
        fig.suptitle('Does each level change its cells by the right amount in one step?')
        fig.tight_layout()
        _save(fig, out, 'h1_direct.png')

        fig, ax = plt.subplots(figsize=(4.4, 3.6))
        ax.axhline(1, color='k', lw=1, label='right amount')
        for a, (lab, m) in enumerate(zip(labs, 'os^D')):
            sl = [_slope(D[D[:, 0] == l, 5 + a], D[D[:, 0] == l, 1 + a]) if (D[:, 0] == l).any() else np.nan
                  for l in range(L)]
            ax.plot(np.arange(L) + (a - 1.5) * 0.06, sl, marker=m, ls='-', lw=1, label=lab)
        ax.set_xticks(range(L), LEVEL_TICKS(L))
        ax.set(xlabel='level (cell size)', ylabel='slope of predicted vs true change')
        ax.legend()
        fig.suptitle('Size of the one-step change at each level')
        _save(fig, out, 'h1_direct_slopes.png')

    # ---- H2 ----
    if 'scaling_slope' in r:
        with warnings.catch_warnings():                                 # levels with no cells: NaN
            warnings.simplefilter('ignore', RuntimeWarning)
            mm = np.nanmean(r['scaling_slope'][:, :, 0], -1)            # smooth cells, mean over the 4 variables
        mm[(r['scaling_den'][:, :, 0] == 0).all(-1)] = np.nan
        fig, ax = plt.subplots(figsize=(4.8, 4))
        show = mm.copy()
        np.fill_diagonal(show, np.nan)                                  # own level: 1 by definition, greyed out
        ax.set_facecolor('0.9')
        im = ax.imshow(show, cmap='RdBu_r', vmin=0, vmax=2)
        for i in range(L):
            for j in range(L):
                t = '1 (own level)' if i == j else ('no cells' if not np.isfinite(mm[i, j]) else f'{mm[i, j]:.2f}')
                ax.text(j, i, t, ha='center', va='center', fontsize=9, color='0.4' if i == j else 'k')
        ax.set_xticks(range(L), [f'run as L{l}' for l in range(L)])
        ax.set_yticks(range(L), [f'cells from L{l}' for l in range(L)])
        fig.colorbar(im, ax=ax, shrink=0.8, label='slope (1 = self-similar)')
        fig.suptitle('Does the update scale with cell size\nthe way Euler says? (smooth cells)')
        _save(fig, out, 'h2_scaling.png')
        with open(os.path.join(out, 'h2_scaling.md'), 'w') as fh:
            lines = ['# H2 scaling test: slope per variable (1 = self-similar)', '',
                     '| cells | from | run as | log rho | u | v | log P |', '|---|---|---|---|---|---|---|']
            for q, t in enumerate(['smooth', 'shock']):
                for i in range(L):
                    for j in range(L):
                        if i != j:
                            lines.append(f'| {t} | L{i} | L{j} | ' + ' | '.join(f'{v:.2f}' for v in
                                                                              r['scaling_slope'][i, j, q]) + ' |')
            fh.write('\n'.join(lines) + '\n')

    if 'selfsim_mean' in r:
        _selfsim_figure(r['selfsim_mean'], r['selfsim_offsets'], L, os.path.join(out, 'h2_selfsim.png'))
        V = ['log ρ′', 'u', 'v', 'log P′']
        lines = ['# Is the update the same operator at every level?', '',
                 'Same taps told every level; R = 2^level (J - I). Self-similar: shape (cosine) 1 and size 1 for every '
                 'level told. Smooth cells minus exactly uniform ones, medians over cells. transport = odd part '
                 '(all of m1), symmetric = even part (sound spreading, damping; not expected to follow the 2^level rule).',
                 '', '| own → told | ' + ' | '.join(f'{p}: shape, size' for p in SELFSIM_PARTS) + ' |',
                 '|---|' + '---|' * len(SELFSIM_PARTS)]
        for i in range(L):
            for j in range(L):
                lines.append(f'| L{i} → L{j} | ' + ' | '.join(
                    f'{r["selfsim_cos"][i, j, p]:.3f}, {r["selfsim_size"][i, j, p]:.3f}' for p in range(3)) + ' |')
        lines += ['', '## Transport size per variable pair', '',
                  'Median |R_t told| / |R_t own| per output (row) and input (column), u, v in the grid frame; '
                  'in brackets the pair\'s share of the transport part at the own level.', '']
        for i in range(L):
            for j in range(L):
                if i != j:
                    lines += [f'### L{i} → L{j}', '', '| out \\ in | ' + ' | '.join(V) + ' |', '|---|---|---|---|---|']
                    lines += [f'| {V[a]} | ' + ' | '.join(f'{r["selfsim_pair"][i, j, a, b]:.2f} '
                                                          f'({100 * r["selfsim_share"][i, a, b]:.0f}%)' for b in range(4))
                              + ' |' for a in range(4)]
                    lines.append('')
        with open(os.path.join(out, 'h2_selfsim.md'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')

    sl, ld = np.nanmean(r['pf_selectivity'], 0), np.nanmean(r['pf_level_dependence'], 0)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    if ref is not None:
        ax.axhspan(*np.nanpercentile(np.nanmean(ref['pf_level_dependence'], 0), [5, 95]), color='grey', alpha=0.2,
                   label='untrained heads (5-95%)')
        ax.axvspan(*np.nanpercentile(np.nanmean(ref['pf_selectivity'], 0), [5, 95]), color='grey', alpha=0.2)
    for g, gname in enumerate(r['group_names']):
        k = r['head_group'] == g
        ax.scatter(sl[k], ld[k], color=f'C{g}', label=gname, ec='k', lw=0.4, s=40, zorder=3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    # short labels; heads in a tight cluster get one shared label instead of overlapping ones
    xy = np.c_[sl / ax.get_xlim()[1], ld / ax.get_ylim()[1]]
    crowded = (np.linalg.norm(xy[:, None] - xy[None], axis=-1) < 0.05).sum(1) > 2
    for k in np.flatnonzero(~crowded):
        ax.annotate(short[k], (sl[k], ld[k]), fontsize=7, xytext=(4, 3), textcoords='offset points')
    if crowded.any():
        names_c = list(short[crowded])
        text = '\n'.join(', '.join(names_c[i:i + 6]) for i in range(0, len(names_c), 6))
        ax.annotate(text, (sl[crowded].mean(), ld[crowded].min()), fontsize=7, ha='center', va='top',
                    xytext=(0, -8), textcoords='offset points')
    ax.set_xlabel('selectivity: how far from equal weight on all 17 taps\n(0 = equal, about 1.9 = all on one tap)')
    ax.set_ylabel('attention change when told another level\n(0 = none, 2 = completely different)')
    ax.legend()
    fig.suptitle('Which heads pick specific taps,\nand keep the same choice at every level?')
    _save(fig, out, 'h2_selectivity.png')

    # ---- H3 ----
    if 'pf_physics' in r:
        keys = ['importance', 'physics', 'damping', 'sound']
        S = {k: boot(r[f'pf_{k}'], cfg['n_boot'], cfg['ci'], rng) for k in keys}
        (im, _, _), (px, plo, phi), (sy, slo, shi), (cs, clo, chi) = [S[k] for k in keys]
        G = {k: boot(r[f'gk_{k}'], cfg['n_boot'], cfg['ci'], rng) for k in keys} \
            if 'ko_labels' in r and len(r['ko_labels']) else None
        me = cfg['min_effect']
        def role(p, plo_, s_, slo_, shi_, c_, clo_, chi_):
            out_ = []
            if plo_ > 0 and p >= me['physics']:
                out_.append('physics')
            if (clo_ > 0 or chi_ < 0) and abs(c_) >= me['sound']:
                out_.append('sound')
            if slo_ > 0 and s_ >= me['damping']:
                out_.append('damping')
            if shi_ < 0 and -s_ >= me['damping']:
                out_.append('negative damping')
            return ' + '.join(out_) or 'unclear'
        roles = [role(px[k], plo[k], sy[k], slo[k], shi[k], cs[k], clo[k], chi[k]) for k in range(len(names))]
        order = np.argsort(-np.nan_to_num(im, nan=-np.inf))

        # left: all heads (and head groups); right: zoom on the crowded middle. Short labels only on heads with a role
        size = 15 + 300 * np.clip(im, 0, None) / max(np.nanmax(im), 1e-12)
        far = np.zeros(len(names), bool)
        for v in (px, sy):                                              # the heads that set the full view's range
            a = np.abs(v - np.nanmedian(v))
            far |= a > 4 * max(np.nanpercentile(a, 75), 1e-12)
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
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
            if G is not None and j == 0:
                gx, gy = G['physics'][0], G['damping'][0]
                ax.scatter(gx, gy, s=90, marker='D', facecolor='none', ec='k', lw=1.3, zorder=4,
                           label='heads switched off together')
                for q, lab in enumerate(r['ko_labels']):
                    ax.annotate(str(lab), (gx[q], gy[q]), fontsize=7, xytext=(8, 3), textcoords='offset points')
            ax.set_xlabel('increase in physics error\nwhen the head is removed')
        if (~far).any():
            pad = lambda a: 0.15 * (a.max() - a.min()) + 1e-6
            x, y = px[~far], sy[~far]
            axs[1].set_xlim(x.min() - pad(x), x.max() + pad(x))
            axs[1].set_ylim(y.min() - pad(y), y.max() + pad(y))
            (x0, x1), (y0, y1) = axs[1].get_xlim(), axs[1].get_ylim()
            axs[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='k', ls='--', lw=0.8))
        axs[0].set_title('all heads')
        axs[1].set_title('zoom on the middle')
        axs[0].set_ylabel('real damping the head adds\n(upwind units; < 0 = waves grow)')
        axs[0].legend(loc='lower left')
        fig.suptitle('What does each head do?')
        _save(fig, out, 'h3_roles.png')

        lines = ['# H3: head roles', '',
                 'physics: transport speed + pressure coefficient + sound speed get worse without the head (interval '
                 f'above 0 and at least {me["physics"]}). sound: the head changes the sound speed ratio by at least '
                 f'{me["sound"]} (interval excludes 0). damping / negative damping: without the head the model loses / '
                 f'gains at least {me["damping"]} upwind units of real damping (interval excludes 0). '
                 'Measured in smooth cells. '
                 'importance: error growth without the head, as a multiple of the normal error.', '',
                 '| head | importance | physics error increase | real damping it adds | sound speed change | role |',
                 '|---|---|---|---|---|---|']
        for k in order:
            lines.append(f'| {names[k]} | {im[k]:.2f} | {px[k]:.3f} [{plo[k]:.3f}, {phi[k]:.3f}] | '
                         f'{sy[k]:.2f} [{slo[k]:.2f}, {shi[k]:.2f}] | {cs[k]:.3f} [{clo[k]:.3f}, {chi[k]:.3f}] | '
                         f'{roles[k]} |')
        if G is not None:
            lines += ['', '## Heads switched off together', '',
                      '| group | importance | physics error increase | real damping it adds | sound speed change | role |',
                      '|---|---|---|---|---|---|']
            for q, lab in enumerate(r['ko_labels']):
                (gi, _, _), (gp, gpl, gph), (gs, gsl, gsh), (gc, gcl, gch) = [(G[k][0][q], G[k][1][q], G[k][2][q])
                                                                              for k in keys]
                lines.append(f'| {lab} | {gi:.2f} | {gp:.3f} [{gpl:.3f}, {gph:.3f}] | {gs:.2f} [{gsl:.2f}, {gsh:.2f}] | '
                             f'{gc:.3f} [{gcl:.3f}, {gch:.3f}] | {role(gp, gpl, gs, gsl, gsh, gc, gcl, gch)} |')
        with open(os.path.join(out, 'h3_roles.md'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')

    if 'h3_terms' in r:                                                 # models with stencil heads, L0
        nR, M = int(r['h3_n_router']), r['h3_maps']
        nS = len(M)
        with np.errstate(invalid='ignore', divide='ignore'):
            v = (r['h3_terms'] / r['h3_terms'].sum(0, keepdims=True))[nR:nR + nS]   # share of the model total, signed
            P1 = 100 * np.abs(v) / np.abs(v).sum(1, keepdims=True)
            w = (M ** 2).sum(1)                                         # [heads, 12] squared weight per input channel
            P2 = 100 * np.stack([w[:, idx].sum(1) for _, idx in ht.DERIVS], 1) / w.sum(1, keepdims=True)
        groups = [(lab, [int(h[1:]) for h in hs if h[1:].isdigit() and int(h[1:]) < nS])
                  for lab, hs in (term_groups or {}).items()]
        groups = [(lab, hs) for lab, hs in groups if hs]
        rest = [h for h in range(nS) if all(h not in hs for _, hs in groups)]
        groups += [('', rest)] if rest else []
        order = [h for _, hs in groups for h in hs]
        lines_on = cfg.get('h3_lines', False)
        _per_head(P1, v >= 0, ht.TERM_LABELS, 'How much of each head goes to each Euler term?',
                  "% of the head's contribution", 100 / 6, os.path.join(out, 'h3_terms.png'), order, groups, lines_on)
        _per_head(P2, np.ones_like(P2, bool), [d for d, _ in ht.DERIVS], 'How much of each head goes to each derivative?',
                  "% of the head's input weight", 100 / len(ht.DERIVS), os.path.join(out, 'h3_derivatives.png'),
                  order, groups, lines_on)
        fig, ax = plt.subplots(figsize=(4.6, 4.2), layout='constrained')
        for k, (lab, hs) in enumerate(groups):
            ax.scatter(P1[hs].max(1), P2[hs].max(1), color=f'C{k}', s=40, label=lab.replace('\n', ' ') or 'no group',
                       zorder=3)
            for h in hs:
                ax.annotate(f'S{h}', (P1[h].max(), P2[h].max()), xytext=(3, 3), textcoords='offset points', fontsize=7)
        ax.plot([0, 100], [0, 100], color='0.4', ls='--', lw=1)
        ax.set(xlim=(0, 100), ylim=(0, 100), xlabel='% on its top Euler term', ylabel='% on its top derivative')
        ax.set_title('Do heads specialise by term or by derivative?')
        ax.legend(frameon=False, loc='lower right')
        fig.savefig(os.path.join(out, 'h3_terms_vs_derivatives.png'), dpi=200)
        plt.close(fig)

if __name__ == '__main__':
    import argparse
    from evaluation.evaluate import load_model
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/attn_diag.yaml')
    p.add_argument('--model', default=None, help='model config, overrides the one in --config (e.g. experiments/RPA/config.yaml)')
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
    make_figures(r, out, cfg, ref, (cfg.get('term_groups') or {}).get(model_cfg['name']))
    print('saved to', out)