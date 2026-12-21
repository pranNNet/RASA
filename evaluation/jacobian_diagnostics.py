'''
jacobian_diagnostics.py

Layer 3 of the evaluation suite: is the model learning the physics, the numerics, or both? Read from its effective
stencil J (gradient of a cell's one-step update with respect to its taps, measured in smooth cells) and from the
full one-step map. Runs on RASA, RPA, BT-RASA and its ablations, BT-RASA-base and LS-RASA (any tap layout: 17, 9 or
rings; an averaged ring tap's weight is spread back onto the cells it reads, ring_kernel). The full-map tools
(coupling, monitor, amplitude) only need forward(X), so they also run on any other model. Conservative models:
evaluation/conservative/attn_diagnostics.py, built on this file. Assumes inviscid Euler data: there is no physical
smoothing, so any smoothing the model does is numerics. Taylor-expanding the taps about the cell turns J's moments
into PDE coefficients (notes/bt_rasa_narrative.md, "How H1 is measured").

Physics (Euler terms; reference = exact Euler)
    transport.png       model advection speed of log rho' and log P' vs flow speed |u| (Euler: y = x)
    pressure_force.png  model coefficient on grad log P' in the u' update vs (a_inf / gamma) c'^2 (Euler: y = x)
    sound_speed.png     model sound speed / Euler's per level (Euler: 1)
Numerics (what Euler does not have; references = 0, first-order upwind, the data's own best one-step linear
predictor (data_damping_L0), the solver's own damping and dispersion (solver_reference))
    damping.png         real damping of sound and of entropy + vorticity waves per level, from J's 4 x 4 wave matrix
    dispersion.png      dispersion per level vs first-order upwind
    amplification.png   largest one-step growth of any Fourier mode per level: largest singular value of the wave
                           matrix (catches non-normal growth, Pervez & Locatello 2026), largest |eigenvalue|, and the
                           growth of the level's checkerboard mode (1 = neither grows nor decays)
    damping_vs_interface.png  damping per level against distance to the nearest cell of another level
    checkerboard_map.png  checkerboard growth of every query cell on chosen frames, with the level map (config
                           checkerboard_map: dataset samples, frames)
    coupling.png        cross-mode coupling: a single Fourier mode pushed through the full one-step map (JVP) on
                           real frames; share of the change's energy outside the input mode (Gao, Yang & Karniadakis
                           2026). Bounds how far the per-wavenumber readings can be trusted
    solver_reference.png / provenance.png  the solver's own per-wavenumber damping and sound speed (approximate
                           dispersion relation, from saved solver runs of single Fourier modes, Pirozzoli 2006) next
                           to the model's per level; provenance alpha = model / solver for damping and
                           (model - 1) / (solver - 1) for sound speed (0 = exact Euler, 1 = the solver), shown only
                           where the solver differs from Euler by more than alpha_min (near the grid cutoff)
    amplitude.png       plane sound waves of growing amplitude through the full model, one step: damping and
                           phase speed vs amplitude (Pirozzoli 2006); the share of cells refined to L0
    amplification_monitor.png along a rollout: top singular value of the full one-step map (power iteration), largest
                           per-block growth of the L0 checkerboard mode, and the small-scale energy pred / true
                           (does amplification rise before noise shows?)
    shock_lean.png      L0 smooth vs shock cells: stencil weight upstream minus downstream for each characteristic
                           family (sound -, entropy, shear, sound +), from J projected on the Euler eigenvectors along
                           the pressure gradient. +1 = upwind only, 0 = even, -1 = downwind only
    shock_vs_smooth.png one smooth and one shock cell at L0: log P' on the taps and their weight on new log P'
Trust in the linear view
    linear_check.png    how well J predicts the model's actual change, per level, smooth vs shock cells
    direct.png / direct_slopes.png  predicted vs true one-step change per level, all query cells (no gradients)

Results: out_dir/<model name>/jacobian.npz. Run on another checkpoint with --weights <file> (results go to
out_dir/<model name> (<file stem>)/).
A model without local_update (e.g. a U-Net baseline) gets only the full-map tools until a field-stencil adapter for it
is added.

Run from rasa/:  python -m evaluation.jacobian_diagnostics --config evaluation/configs/jacobian_diagnostics.yaml [--model experiments/bt_rasa/config.yaml] [--weights <file>]
'''
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

from preprocess.data import load_config, load_window, sample_path, split_indices
from evaluation.evaluate import box_average, model_vars, ke_spectrum, band_energy
from model.consistency import build_levels
from model.refinement import refinement_masks
from model.stencil import CENTER, OFFSETS, gather_stencil, gather_rings

IDX = {tuple(o): k for k, o in enumerate(OFFSETS.tolist())}   # tap offset (x, y) -> tap index

# ------------------------------------------------ helpers ------------------------------------------------
def canonical(vel, offsets=None):
    '''vel [Q, 2] (u, v) -> perm [Q, n]: tap k sits at slot perm[q, k] once the stencil is flipped
    so the local flow points along +x (flip x if u < 0, flip y if v < 0, then swap axes if |v| > |u|).
    offsets [n, 2] (default the 17 taps) must be symmetric under these flips (e.g. the conservative 7 x 7 window);
    each group of repeated offsets too (LS-RASA ring taps on own-tap points).'''
    o = (OFFSETS if offsets is None else offsets).long().to(vel.device)
    n, R = len(o), int(o.abs().max())
    off = o.expand(len(vel), n, 2).clone()
    off[..., 0] *= 1 - 2 * (vel[:, :1] < 0).long()
    off[..., 1] *= 1 - 2 * (vel[:, 1:] < 0).long()
    swap = (vel[:, 1].abs() > vel[:, 0].abs())[:, None, None]
    off = torch.where(swap, off.flip(-1), off)
    ol = o.tolist()                                                    # repeated offsets (a ring over the own taps) stay apart:
    occ = torch.tensor([ol[:k].count(ol[k]) for k in range(n)], device=vel.device)   # k-th repeat maps to the k-th repeat
    lut = torch.full((int(occ.max()) + 1, 2 * R + 1, 2 * R + 1), -1, dtype=torch.long, device=vel.device)
    lut[occ, o[:, 0] + R, o[:, 1] + R] = torch.arange(n, device=vel.device)
    return lut[occ, off[..., 0] + R, off[..., 1] + R]

def to_canonical(A, perm):
    '''A [Q, ..., n] -> same weights moved to their canonical slots'''
    p = perm.view(len(perm), *([1] * (A.dim() - 2)), perm.shape[-1]).expand_as(A)
    return torch.zeros_like(A).scatter_(-1, p, A)

def tap_gradvec(taps, c):
    '''taps [Q, K, 4] -> grad of channel c per cell [Q, 2] (x, y; central differences, in cells)'''
    t = taps[..., c]
    return torch.stack([t[:, IDX[(1, 0)]] - t[:, IDX[(-1, 0)]], t[:, IDX[(0, 1)]] - t[:, IDX[(0, -1)]]], 1) / 2

def tap_grad(taps, c):
    '''taps [Q, K, 4] -> |grad| of channel c per cell [Q] (central differences, in cells)'''
    return tap_gradvec(taps, c).norm(dim=1)

def levels_and_masks(model, X):
    '''raw X [1, 4, N, N] -> model-variable levels Xs and the model's own query masks Ms'''
    Xs = build_levels(model.to_model_vars(X), model.cfg['refine']['n_levels'], model.gamma)
    Ms = refinement_masks(Xs, model.cfg['refine']['tol'], model.cfg['refine']['dilation'],
                          B=model.cfg['refine'].get('block_size'),   # BT-RASA: block-rounded, as in forward
                          bc=getattr(model, 'bc', 'outflow'))
    return Xs, Ms

def cell_taps(model, X, M):
    '''X [B, 4, n, n] one level, M [B, n, n] -> taps [Q, K, 4] in the model's own tap layout (17 taps, the 3 x 3 only,
    or LS-RASA's rings), (b, i, j) each [Q]: one row per masked cell, row-major (as gather_stencil). The first 9 taps
    are always the 3 x 3 in OFFSETS order, so CENTER and tap_grad hold for every layout.'''
    if hasattr(model, 'spacing'):                                      # LS-RASA ring stencil
        taps, idx, _ = gather_rings(X, M, None, rings=model.rings, gamma=model.gamma, spacing=model.spacing,
                                    own=model.own_taps)
        return taps, idx
    taps, idx = gather_stencil(X, M, getattr(model, 'bc', 'outflow'))
    return taps[:, :getattr(model, 'own_taps', 17)], idx

def tap_offsets(model):
    '''-> [K, 2] long: each tap's offset in level cells (a ring tap at the point it is read at)'''
    return model.Encoder.offsets.round().long().cpu()

def ring_kernel(model):
    '''LS-RASA averaged rings: a ring tap is a bilinear read of the level averaged over D x D boxes, so it is a weighted
    sum of the level's cells. The weights depend on where the cell sits in the largest box (its phase p = (i mod D) D +
    j mod D, D = largest ring spacing). Linear about a uniform state (conserved averaging is then a plain average),
    found with autograd through gather_rings itself.
    -> (offsets [P, 2] long in cells, symmetric, W [D * D, K, P]): tap k of a cell with phase p = sum W[p, k] x[cell + offsets].
    None for models whose taps are single cells.'''
    if not (getattr(model, 'spacing', None) and model.rings == 'averaged'):
        return None
    D = max(model.spacing)
    S, R = 8 * D, 4 * D - 1                                            # phase cells S + 1 apart, window radius R > reach (about 2.5 D)
    pos = 4 * D + torch.arange(D) * (S + 1)                            # pos[a] mod D = a
    n = D * (S + 9)                                                    # multiple of D (the coarsest averaging)
    X = torch.zeros(1, 4, n, n, requires_grad=True)
    M = torch.zeros(1, n, n, dtype=torch.bool)
    M[0, pos[:, None], pos[None, :]] = True
    with torch.enable_grad():
        taps, (_, i, j), _ = gather_rings(X, M, None, rings='averaged', gamma=model.gamma, spacing=model.spacing,
                                          own=model.own_taps)
        K = taps.shape[1]
        W = torch.zeros(D * D, K, 2 * R + 1, 2 * R + 1)
        for k in range(K):                                             # channels don't mix about a uniform state: channel 0 is enough
            g = torch.autograd.grad(taps[:, k, 0].sum(), X, retain_graph=k < K - 1)[0][0, 0]
            for q in range(len(i)):
                W[(i[q] % D) * D + j[q] % D, k] = g[i[q] - R:i[q] + R + 1, j[q] - R:j[q] + R + 1]
    keep = (W.abs() > 1e-9).any(0).any(0)
    keep = keep | keep.flip(0, 1)                                      # every offset has its -offset (canonical, neg_index)
    r = torch.arange(-R, R + 1)
    return torch.stack(torch.meshgrid(r, r, indexing='ij'), -1)[keep], W[:, :, keep]

def phase(model, i, j):
    '''level cell indices [Q] -> ring_kernel phase [Q] (0 for models without averaged rings)'''
    D = max(model.spacing) if getattr(model, 'spacing', None) else 1
    return (i % D) * D + j % D

def expand(J, ker, ph):
    '''J [Q, 4, K, 4] on the taps -> [Q, 4, P, 4] on the cells the taps read (ring_kernel), unchanged if ker is None'''
    return J if ker is None else torch.einsum('qakb,qkp->qapb', J, ker[1].to(J)[ph])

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

def linear_error(model, taps, delta, l, scales):
    '''taps, delta [Q, 17, 4] -> [Q, S]: |f(x + s delta) - f(x) - J s delta| / |f(x + s delta) - f(x)| per scale s
    (f = the model's new cell value, norm over the 4 model variables). 0 = the linear view is exact; NaN = no change'''
    J = effective_stencil(model, taps, l)                              # [Q, 4, 17, 4]
    with torch.no_grad():
        x0 = model.local_update(taps, l)[0]
        out = []
        for s in scales:
            d = s * delta
            dx = model.local_update(taps + d, l)[0] - x0
            e = (dx - torch.einsum('qakb,qkb->qa', J, d)).norm(dim=1) / dx.norm(dim=1)
            out.append(torch.where(dx.norm(dim=1) > 1e-10, e, torch.full_like(e, float('nan'))))
    return torch.stack(out, 1)

_POOL = ThreadPoolExecutor(os.cpu_count() or 1)

def in_threads(f, A):
    '''f applied to A [Q, ...] in row chunks on all CPU cores, results joined along the first axis. Bit-identical to
    f(A) for row-wise numpy linear algebra (eigvals, svd), which releases the GIL'''
    if len(A) < 256:
        return f(A)
    return np.concatenate(list(_POOL.map(f, np.array_split(A, _POOL._max_workers))))

KAPPA = [np.pi / 8, np.pi / 4]       # wave analysis: wavenumber x dx_l (16 and 8 cells per wavelength)
N_ANGLES = 8                         # wave directions over 180 degrees
PERMS = np.array(list(permutations(range(4))))                           # [24, 4]

def euler_eigs(xc, k, dt, a_inf):
    '''exact one-step eigenvalues of linearised Euler at states xc [Q, 4] (model vars), wave k [2] (1/length)
    -> [Q, 4]: entropy, vorticity, sound +, sound -'''
    adv = a_inf * (xc[:, 1] * k[0] + xc[:, 2] * k[1])
    snd = a_inf * np.exp(0.5 * (xc[:, 3] - xc[:, 0])) * np.hypot(*k)
    return np.exp(-1j * dt * np.stack([adv, adv, adv + snd, adv - snd], 1))

def symbol(J, offsets, k, dxl):
    '''J [Q, 4, n, 4] numpy, offsets [n, 2] cells, wave k [2] (1/length) -> wave matrix G(k) [Q, 4, 4]:
    sum over taps of J[:, :, tap] exp(i dx_l offset . k)'''
    return np.einsum('qakb,k->qab', J.astype(np.complex128, copy=False), np.exp(1j * dxl * offsets.astype(np.float64) @ k))

def match_euler(lam, xc, k, dt, a_inf):
    '''eigenvalues lam [Q, 4] of the wave matrix G(k) at wave k -> real damping nu [Q, 4] (entropy, vorticity, sound +, sound -; matched to
    exact Euler's eigenvalues, best of the 24 orderings; nu = -ln|eigenvalue| / (|k|^2 dt), < 0 = grows) and sound
    speed ratio [Q] (phase of the sound eigenvalues / Euler's)'''
    Q, ex = len(lam), euler_eigs(xc, k, dt, a_inf)                                   # ex [Q, 4]
    cand = lam[:, PERMS]                                                              # [Q, 24, 4]
    lm = cand[np.arange(Q), np.abs(cand - ex[:, None]).sum(-1).argmin(1)]             # entropy, vorticity, sound +, -
    with np.errstate(divide='ignore', invalid='ignore'):
        return -np.log(np.abs(lm)) / (k @ k * dt), (np.angle(lm[:, 2:]) / np.angle(ex[:, 2:])).mean(1)

def wave_numbers(J, xc, dxl, dt, a_inf, offsets):
    '''Real damping and sound speed from the full effective stencil (see notes/bt_rasa_narrative.md, smoothing).
    J [Q, 4, n_taps, 4], xc [Q, 4] centre states (model vars), offsets [n_taps, 2] in cells (x, y), numpy.
    For a plane wave k the stencil is a 4 x 4 matrix G(k) (symbol); its eigenvalues are matched to exact Euler's
    (match_euler). Exact Euler keeps every |eigenvalue| = 1, so only |eigenvalue| < 1 is real damping.
    -> nu_sound (mean of the 2 sound waves), nu_slow (entropy + vorticity), sound_ratio (1 = right speed), each [Q],
    averaged over KAPPA x N_ANGLES wavenumbers.'''
    xc, J = xc.astype(np.float64), J.astype(np.complex128)          # complex once, not per wavenumber
    ks = [kap / dxl * np.array([np.cos(th), np.sin(th)]) for kap in KAPPA for th in np.arange(N_ANGLES) * np.pi / N_ANGLES]
    lam = in_threads(np.linalg.eigvals, np.concatenate([symbol(J, offsets, k, dxl) for k in ks]))   # all waves at once
    ns, nl, sr = 0.0, 0.0, 0.0
    for k, lk in zip(ks, lam.reshape(len(ks), len(J), 4)):
        nu, r = match_euler(lk, xc, k, dt, a_inf)
        ns, nl, sr = ns + nu[:, 2:].mean(1), nl + nu[:, :2].mean(1), sr + r
    return ns / len(ks), nl / len(ks), sr / len(ks)

AMP_KAPPA = [np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]      # amplification: wavenumber x dx_l

def amplification(J, offsets, dxl):
    '''J [Q, 4, n, 4] numpy -> amp_sv (largest singular value of G(k)), amp_eig (largest |eigenvalue|), both max over
    AMP_KAPPA x N_ANGLES, and amp_cb (largest singular value at the checkerboard mode k = (pi, pi) / dx_l), each [Q].
    One step of the whole update (J includes the cell's own value), so 1 = a mode neither grows nor decays.'''
    Jc = J.astype(np.complex128)
    G = np.concatenate([symbol(Jc, offsets, kap / dxl * np.array([np.cos(th), np.sin(th)]), dxl)
                        for kap in AMP_KAPPA for th in np.arange(N_ANGLES) * np.pi / N_ANGLES])   # all waves at once
    sv = in_threads(lambda A: np.linalg.svd(A, compute_uv=False), G)[:, 0].reshape(-1, len(J)).max(0)
    ev = np.abs(in_threads(np.linalg.eigvals, G)).max(1).reshape(-1, len(J)).max(0)
    return sv, ev, checkerboard_gain(J, offsets)

def checkerboard_gain(J, offsets):
    '''J [Q, 4, n, 4] numpy, offsets [n, 2] -> [Q] largest singular value of the wave matrix at the checkerboard mode
    k = (pi, pi) / dx_l, where exp(i dx_l offset . k) = (-1)^(o_x + o_y)'''
    return np.linalg.svd(np.einsum('qakb,k->qab', J, (-1.0) ** offsets.sum(1)), compute_uv=False)[:, 0]

def stencil_numbers(J, taps, l, model, offsets=None, center=CENTER, dx=None, dt=None, tap_center=None,
                    with_amplification=True):
    '''J [Q, 4, n, 4], taps [Q, n, 4] at level l -> dict of per-cell numpy arrays [Q], physical units.
    offsets [n, 2] (cells), center: tap index of the cell itself (default: the 17 taps); dx, dt default to the
    model's Encoder (the conservative models pass their 7 x 7 window and spacing). tap_center: the cell's index in
    taps when J is on other offsets than taps (expand); default center:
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
    damp_up              upwind unit for damping: (|u| + c) dx_l / 4
    amp_sv, amp_eig, amp_cb   one-step growth (amplification); left out when with_amplification is False (it costs
                         about twice the rest of the wave analysis)'''
    o = (OFFSETS if offsets is None else offsets).to(J)                # [n, 2] cells, (x, y)
    dx, dt = model.Encoder.dx if dx is None else dx, model.Encoder.dt if dt is None else dt
    dxl, cinf = 2 ** l * dx, model.a_inf
    xc = taps[:, center if tap_center is None else tap_center]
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
    Jn, on_ = J.detach().double().cpu().numpy(), o.double().cpu().numpy()
    out['nu_sound'], out['nu_slow'], out['sound_ratio'] = wave_numbers(Jn, xc.detach().double().cpu().numpy(), dxl, dt,
                                                                       cinf, on_)
    if with_amplification:
        out['amp_sv'], out['amp_eig'], out['amp_cb'] = amplification(Jn, on_, dxl)
    return out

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

# ------------------------------------------------ characteristic lean, interfaces ------------------------------------------------
FAMILIES = ['sound −', 'entropy', 'shear', 'sound +']

def char_lean(J, taps, offsets, gamma, tap_center=CENTER):
    '''J [Q, 4, n, 4] on offsets [n, 2] (cells), taps [Q, K, 4] -> lean [Q, 4] per characteristic family (FAMILIES):
    (weight upstream - weight downstream) / total, along n = direction of grad log P'. J is moved to the characteristic
    variables of linearised Euler along n: rows of L (model variables, velocities and c' in a_inf units)
    sound -/+ (0, -/+ (gamma / c') n_x, -/+ (gamma / c') n_y, 1), entropy (1, 0, 0, -1 / gamma), shear (0, -n_y, n_x, 0),
    with speeds u_n - c', u_n, u_n, u_n + c'. Weight of tap k for family f = |(L J_k L^-1)[f, f]|; upstream = taps with
    (offset . n) sign(speed) < 0, taps with offset . n = 0 left out. +1 = upwind only, 0 = even, -1 = downwind only.'''
    xc = taps[:, tap_center].double()
    n = tap_gradvec(taps, 3).double()
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)
    c = torch.exp(0.5 * (xc[:, 3] - xc[:, 0]))
    z, one, a = torch.zeros_like(c), torch.ones_like(c), gamma / c
    Lm = torch.stack([torch.stack([z, -a * n[:, 0], -a * n[:, 1], one], 1),
                      torch.stack([one, z, z, -one / gamma], 1),
                      torch.stack([z, -n[:, 1], n[:, 0], z], 1),
                      torch.stack([z, a * n[:, 0], a * n[:, 1], one], 1)], 1)       # [Q, 4, 4]
    Jc = torch.einsum('qfa,qakb,qbg->qkfg', Lm, J.double(), torch.linalg.inv(Lm))  # [Q, n, 4, 4]
    w = torch.diagonal(Jc, dim1=2, dim2=3).abs()                                    # [Q, n, 4]
    un = (xc[:, 1:3] * n).sum(1)
    side = (n @ offsets.to(n).T)[:, :, None] * torch.sign(torch.stack([un - c, un, un, un + c], 1))[:, None]
    up, down = (w * (side < 0)).sum(1), (w * (side > 0)).sum(1)
    return ((up - down) / (up + down + 1e-12)).float()

def interface_distance(M):
    '''M [B, n, n] query mask of one level -> numpy [B, n, n]: distance (level cells) from each query cell to the nearest
    cell of this level that is not a query cell (it belongs to another level); NaN when every cell is a query cell'''
    from scipy.ndimage import distance_transform_edt
    return np.stack([np.full(m.shape, np.nan) if m.all() else distance_transform_edt(m) for m in M.cpu().numpy()])

# ------------------------------------------------ full one-step map ------------------------------------------------
def full_map(model):
    '''-> f(Y [1, 4, N, N] model variables) = model variables one full model step later (all levels)'''
    def f(Y):
        X = model.from_model_vars(Y)
        return model.to_model_vars(X + model(X))
    return f

def jvp(f, Y, v):
    with torch.enable_grad():
        return torch.autograd.functional.jvp(f, Y, v)[1]

def vjp(f, Y, u):
    with torch.enable_grad():
        return torch.autograd.functional.vjp(f, Y, u)[1]

def mode(m, N, device):
    '''cycles per domain m = (m_x, m_y) -> cos(2 pi (m_x i + m_y j) / N) [N, N], i along x (axis 1 of a field)'''
    i = torch.arange(N, device=device, dtype=torch.float32)
    return torch.cos(2 * np.pi * (m[0] * i[:, None] + m[1] * i[None, :]) / N)

def fourier_coef(Y, m):
    '''Y [..., N, N] numpy -> complex coefficient of exp(2 pi i (m_x i + m_y j) / N): A for A cos(...). A mode that is its
    own conjugate (each of m_x, m_y is 0 or N/2, e.g. the Nyquist mode) has a single Fourier term, so its factor is 1, not 2'''
    N = Y.shape[-1]
    i = np.arange(N)
    c = 1 if (2 * m[0]) % N == 0 and (2 * m[1]) % N == 0 else 2
    return c / N ** 2 * (Y * np.exp(-2j * np.pi * (m[0] * i[:, None] + m[1] * i[None, :]) / N)).sum((-2, -1))

def coupling(model, frames, cp):
    '''Cross-mode coupling: a cos mode in log P' (cp['modes'] cycles per domain, even numbers) pushed through the full
    one-step map (JVP) on real frames -> coupling_share [F, M]: share of the response's energy (all 4 variables, central
    half of the domain, which holds whole periods) outside the input mode, coupling_modes [M, 2], coupling_N'''
    f, out, N = full_map(model), [], None
    for _, _, X, _ in frames:
        Y = model.to_model_vars(X)
        N = Y.shape[-1]
        a, b = N // 4, N // 4 + N // 2
        row = []
        for m in cp['modes']:
            assert m[0] % 2 == 0 and m[1] % 2 == 0, 'coupling modes: even numbers of cycles per domain'
            v = torch.zeros_like(Y)
            v[0, 3] = mode(m, N, Y.device)
            E = np.abs(np.fft.fft2(jvp(f, Y, v)[0, :, a:b, a:b].double().cpu().numpy())) ** 2   # [4, n, n]
            n = b - a
            kx, ky = m[0] // 2, m[1] // 2
            row.append(1 - (E[:, kx % n, ky % n].sum() + E[:, -kx % n, -ky % n].sum()) / E.sum())
        out.append(row)
    return {'coupling_share': np.array(out), 'coupling_modes': np.array(cp['modes']), 'coupling_N': np.array(N)}

# ------------------------------------------------ checkerboard map ------------------------------------------------
def checkerboard_map(model, cm, data_cfg, Nx, device, chunk):
    '''Checkerboard growth (checkerboard_gain) of every query cell, painted on the finest grid, for dataset samples
    cm['samples'] (dataset indices) x frames cm['frames'] -> cb_map, cb_level [M, Nx, Nx] (level of each finest
    cell), cb_label [M]'''
    to, ker = tap_offsets(model), ring_kernel(model)
    offs = (to if ker is None else ker[0]).numpy()
    g, maps, levs, labs = data_cfg['gamma'], [], [], []
    for s in cm['samples']:
        for f in cm['frames']:
            raw = load_window(sample_path(data_cfg, s), f, 0, data_cfg['step_stride'], g)
            X = torch.from_numpy(box_average(raw[0], Nx, g).astype(np.float32))[None].to(device)
            Xs, Ms = levels_and_masks(model, X)
            cb, lv = np.full((Nx, Nx), np.nan), np.full((Nx, Nx), np.nan)
            for l in reversed(range(len(Xs))):                          # finer levels painted last
                taps, (_, i, j) = cell_taps(model, Xs[l], Ms[l])
                if len(taps) == 0:
                    continue
                ph = phase(model, i, j)
                v = np.concatenate([checkerboard_gain(expand(effective_stencil(model, taps[a:a + chunk], l), ker,
                                                             ph[a:a + chunk]).double().cpu().numpy(), offs)
                                    for a in range(0, len(taps), chunk)])
                ii, jj, w = i.cpu().numpy() * 2 ** l, j.cpu().numpy() * 2 ** l, 2 ** l
                for p in range(w):
                    for q in range(w):
                        cb[ii + p, jj + q], lv[ii + p, jj + q] = v, l
            maps.append(cb)
            levs.append(lv)
            labs.append(f'sample {s}, frame {f}')
    return {'cb_map': np.array(maps), 'cb_level': np.array(levs), 'cb_label': np.array(labs)}

# ------------------------------------------------ solver reference ------------------------------------------------
def model_wave_matrix(model, state, l, ks):
    '''uniform raw state [4] -> wave matrix G [K, 4, 4] of a level-l cell for wavenumbers ks [K, 2] (1/length), from
    its effective stencil at that state; centre state xc [4] (model variables)'''
    dev = next(model.parameters()).device
    xc = model.to_model_vars(torch.tensor(state, dtype=torch.float32, device=dev).view(1, 4, 1, 1))[0, :, 0, 0]
    to, ker = tap_offsets(model), ring_kernel(model)
    J = expand(effective_stencil(model, xc.expand(1, len(to), 4).contiguous(), l), ker,
               torch.zeros(1, dtype=torch.long, device=dev)).double().cpu().numpy()
    offs, dxl = (to if ker is None else ker[0]).numpy(), 2 ** l * model.Encoder.dx
    return np.stack([symbol(J, offs, k, dxl)[0] for k in ks]), xc.double().cpu().numpy()

def solver_wave_matrix(path, model):
    '''Saved solver run of single Fourier modes on a uniform state (npz): m [K, 2] cycles per domain (x, y), eps,
    state [4] raw, X1 [K, 4, 4, n, n] raw after one model step, where X1[q, b] started from the state with
    eps cos(2 pi (m_x i + m_y j) / n) added to model variable b. -> k [K, 2] (1/length), G [K, 4, 4], state'''
    d = np.load(path)
    sc, g = model.cfg['physics']['scale'], model.gamma
    Y1 = model_vars(d['X1'].astype(np.float64), sc, g)                             # [K, b, a, n, n]
    Y0 = model_vars(np.asarray(d['state'], np.float64).reshape(4, 1, 1), sc, g)    # [a, 1, 1]
    G = np.stack([fourier_coef(Y1[q] - Y0, m).T / float(d['eps']) for q, m in enumerate(d['m'])])   # [K, a, b]
    return 2 * np.pi * d['m'] / model.cfg['physics']['domain']['Lx'], G, d['state']

def sound_numbers(G, xc, ks, dt, a_inf):
    '''G [K, 4, 4] at ks [K, 2] -> damping per step of the sound waves (1 - |eigenvalue|, mean of the two) [K] and
    sound speed / Euler [K] (match_euler)'''
    out = [match_euler(np.linalg.eigvals(G[q:q + 1]), xc[None], k, dt, a_inf) for q, k in enumerate(ks)]
    nu = np.array([o[0][0, 2:].mean() for o in out])
    return 1 - np.exp(-nu * (ks ** 2).sum(1) * dt), np.array([o[1][0] for o in out])

def solver_reference(model, sr):
    '''sr['files']: one saved solver run per level (null = none; the solver run on that level's grid) -> per level l
    with a file: sref_kdx_L{l} [K] (|k| dx_l), sref_damp_{solver,model}_L{l}, sref_ratio_{solver,model}_L{l},
    alpha_damp_L{l} = model / solver damping, alpha_sound_L{l} = (model ratio - 1) / (solver ratio - 1): 0 = exact
    Euler, 1 = the solver; NaN where the solver is within sr['alpha_min'] of Euler'''
    r, dt = {}, model.Encoder.dt
    for l, path in enumerate(sr['files']):
        if not path:
            continue
        ks, Gs, state = solver_wave_matrix(path, model)
        Gm, xc = model_wave_matrix(model, state, l, ks)
        (ds, rs), (dm, rm) = sound_numbers(Gs, xc, ks, dt, model.a_inf), sound_numbers(Gm, xc, ks, dt, model.a_inf)
        with np.errstate(invalid='ignore', divide='ignore'):
            r.update({f'sref_kdx_L{l}': np.hypot(*ks.T) * 2 ** l * model.Encoder.dx,
                      f'sref_damp_solver_L{l}': ds, f'sref_damp_model_L{l}': dm,
                      f'sref_ratio_solver_L{l}': rs, f'sref_ratio_model_L{l}': rm,
                      f'alpha_damp_L{l}': np.where(np.abs(ds) > sr['alpha_min'], dm / ds, np.nan),
                      f'alpha_sound_L{l}': np.where(np.abs(rs - 1) > sr['alpha_min'], (rm - 1) / (rs - 1), np.nan)})
    return r

# ------------------------------------------------ amplitude dependence ------------------------------------------------
def snapshots_per_call(model):
    sub = (model.cfg.get('step') or {}).get('subcycle', False)
    return 2 ** (model.cfg['refine']['n_levels'] - 1) if sub else 1

def amplitude_test(model, am, device):
    '''Right-going plane sound wave along x (am['cycles'] per domain) on a uniform raw state am['state'] (null: rho_inf,
    0, 0, P_inf), amplitude A
    in log P' (exact Euler eigenvector: log rho' A / gamma, u' A c' / gamma), one full model step per amplitude
    -> amp_amps [A], amp_damp [A] (1 - |log P' wave after / before|), amp_speed [A] (phase speed / exact Euler's
    u + c), amp_l0 [A] (share of finest cells refined to L0)'''
    N, Lx = model.cfg['physics']['domain']['Nx'], model.cfg['physics']['domain']['Lx']
    dt = model.cfg['physics']['domain']['dt'] * snapshots_per_call(model)
    m = (am['cycles'], 0)
    sc = model.cfg['physics']['scale']
    state = am.get('state') or [sc['rho_inf'], 0.0, 0.0, sc['P_inf']]
    Y0 = model.to_model_vars(torch.tensor(state, dtype=torch.float32, device=device).view(1, 4, 1, 1)
                             .expand(1, 4, N, N).contiguous())
    c = torch.exp(0.5 * (Y0[0, 3, 0, 0] - Y0[0, 0, 0, 0])).item()
    shape = torch.tensor([1 / model.gamma, c / model.gamma, 0, 1], device=device).view(1, 4, 1, 1) * mode(m, N, device)
    exact = -(Y0[0, 1, 0, 0].item() + c) * model.a_inf * 2 * np.pi * am['cycles'] / Lx * dt
    damp, speed, l0 = [], [], []
    with torch.no_grad():
        for A in am['amps']:
            X = model.from_model_vars(Y0 + A * shape)
            dX, out = model(X, return_levels=True)
            ratio = fourier_coef((model.to_model_vars(X + dX) - Y0)[0, 3].double().cpu().numpy(), m) / A
            damp.append(1 - abs(ratio))
            speed.append(np.angle(ratio) / exact)
            l0.append(out['masks'][0].float().mean().item())
    return {'amp_amps': np.array(am['amps']), 'amp_damp': np.array(damp), 'amp_speed': np.array(speed),
            'amp_l0': np.array(l0)}

# ------------------------------------------------ amplification monitor ------------------------------------------------
def top_singular(f, Y, n_iter, seed=0):
    '''largest singular value of the full one-step map at Y, by power iteration on J^T J (JVP then VJP)'''
    g = torch.Generator(device='cpu').manual_seed(seed)
    v = torch.randn(Y.shape, generator=g).to(Y)
    v, s = v / v.norm(), np.nan
    for _ in range(n_iter):
        w = vjp(f, Y, jvp(f, Y, v))
        s, v = (v * w).sum().clamp_min(0).sqrt().item(), w / w.norm()
    return s

def block_checkerboard_gain(f, Y, block):
    '''largest growth over block x block patches of the checkerboard mode (-1)^(i+j) (all 4 variables) in one full
    model step: rms of the checkerboard part of the response per patch'''
    from evaluation.physics_tests import checkerboard_part
    N = Y.shape[-1]
    i = torch.arange(N, device=Y.device)
    v = ((-1.0) ** (i[:, None] + i[None, :])).expand_as(Y).contiguous().to(Y)
    C = checkerboard_part(jvp(f, Y, v))
    return torch.nn.functional.avg_pool2d(C.pow(2).mean(1, keepdim=True), block).sqrt().max().item()

def monitor(model, mo, data_cfg, split, device):
    '''Along a rollout from frame 0 of the first mo['samples'] samples of the split, every mo['every'] steps:
    mon_sv [S, T] top singular value of the full one-step map (model variables), mon_cb [S, T] largest per-block
    checkerboard growth, mon_high [S, T] small-scale kinetic energy pred / true (last band of mo['bands']); mon_steps [T]'''
    Nx, g = model.cfg['physics']['domain']['Nx'], data_cfg['gamma']
    f = full_map(model)
    steps = list(range(0, mo['steps'] + 1, mo['every']))
    sv, cb, hi = (np.full((mo['samples'], len(steps)), np.nan) for _ in range(3))
    for s, i in enumerate(split_indices(data_cfg)[split][:mo['samples']]):
        raw = load_window(sample_path(data_cfg, i), 0, mo['steps'], data_cfg['step_stride'], g)
        X = torch.from_numpy(box_average(raw[0], Nx, g).astype(np.float32))[None].to(device)
        for t in range(min(mo['steps'], len(raw) - 1) + 1):
            if t in steps:
                k, Y = steps.index(t), model.to_model_vars(X)
                sv[s, k] = top_singular(f, Y, mo['n_iter'])
                cb[s, k] = block_checkerboard_gain(f, Y, mo['block'])
                Ep = ke_spectrum(X[0].double().cpu().numpy(), mo.get('region'))
                Et = ke_spectrum(box_average(raw[t].astype(np.float64), Nx, g), mo.get('region'))
                hi[s, k] = band_energy(Ep, Et, mo['bands'])[-1]
            with torch.no_grad():
                X = X + model(X)
            p = X[0]
            if not torch.isfinite(p).all() or (p[[0, 3]] <= 0).any():
                break
    return {'mon_steps': np.array(steps), 'mon_sv': sv, 'mon_cb': cb, 'mon_high': hi}

# ------------------------------------------------ run ------------------------------------------------
@torch.no_grad()
def run(model, frames, cfg, ev):
    '''Effective-stencil numbers on test frames (one model step each) -> dict of numpy arrays:
    cell_* per smooth cell (stencil_numbers, level, frame, dist = interface_distance), direct [cells, 9]
    (level | predicted change 4 | true change 4), lin_* (linear check), lean_smooth / lean_shock [cells, 4] (char_lean,
    L0), ex_* (example cells), cell_size [L], n_taps'''
    L = model.cfg['refine']['n_levels']
    g = model.gamma
    rng = np.random.default_rng(cfg['seed'])
    cells, direct = [], []
    to, ker = tap_offsets(model), ring_kernel(model)                   # taps; cells the taps read (rings only)
    offs = to if ker is None else ker[0]                                # offsets the stencil numbers are taken on
    center = offs.tolist().index([0, 0])
    J_of = lambda t, p, l_: expand(effective_stencil(model, t, l_), ker, p)   # effective stencil on offs
    leans = {'smooth': [], 'shock': []}
    ex = {}                                                            # L0 example cells: 'smooth', 'shock'
    lc = cfg.get('linear_check')
    lin = {'err': [], 'level': [], 'type': []}                        # type 0 smooth, 1 shock, 2 other
    for fi, (n, f, X, true_next) in enumerate(frames):
        Xs, Ms = levels_and_masks(model, X)
        Xt = torch.from_numpy(box_average(true_next, X.shape[-1], g).astype(np.float32))[None].to(X.device)
        Ts = build_levels(model.to_model_vars(Xt), L, g)               # next true frame, same levels
        for l in range(L):
            taps, (tb, ti, tj) = cell_taps(model, Xs[l], Ms[l])
            if len(taps) == 0:
                continue
            pick = torch.as_tensor(rng.choice(len(taps), min(cfg['n_cells'], len(taps)), replace=False), device=taps.device)
            taps, ph = taps[pick], phase(model, ti[pick], tj[pick])
            dist = interface_distance(Ms[l])[tb[pick].cpu().numpy(), ti[pick].cpu().numpy(), tj[pick].cpu().numpy()]
            gR, gP = tap_grad(taps, 0), tap_grad(taps, 3)
            sm, shock = (gR < cfg['smooth_max']) & (gP < cfg['smooth_max']), gP > ev['shock']['threshold']
            if lc:                                                     # delta = the same cells' taps one true step later - now
                delta = cell_taps(model, Ts[l], Ms[l])[0][pick] - taps
                lin['err'].append(linear_error(model, taps, delta, l, lc['scales']).cpu().numpy())
                lin['type'].append(torch.where(sm, 0, torch.where(shock, 1, 2)).cpu().numpy())
                lin['level'].append(np.full(len(taps), l))
            if l == 0:                                                 # lean and examples: smooth (not uniform) and shock cells
                sm0 = sm & (gP > cfg.get('uniform_max', 1e-6))
                for name, m, pick_ in [('smooth', sm0, torch.argmin), ('shock', shock, torch.argmax)]:
                    if not m.any():
                        continue
                    leans[name].append(char_lean(J_of(taps[m], ph[m], 0), taps[m], offs, g).cpu().numpy())
                    if name not in ex:                                 # smallest / largest |grad log P'|
                        q = m.nonzero()[:, 0][pick_(gP[m])]
                        Jq = J_of(taps[q:q + 1], ph[q:q + 1], 0)[0, 3, :, 3].cpu().numpy()
                        Jq[center] -= 1
                        ex[name] = (taps[q, :, 3].cpu().numpy(), Jq)
            if not sm.any():
                continue
            ts = taps[sm]
            cells.append({**stencil_numbers(J_of(ts, ph[sm], l), ts, l, model, offs, center, tap_center=CENTER),
                          'level': np.full(len(ts), l), 'frame': np.full(len(ts), fi), 'dist': dist[sm.cpu().numpy()]})

        # direct check (no gradients): each query cell's new value minus its old value vs the true change
        _, out_l = model(X, return_levels=True)
        for l, (x_new, (b, i, j)) in enumerate(out_l['levels']):
            if len(b):
                x0 = Xs[l][b, :, i, j]
                direct.append(np.c_[np.full(len(b), l), (x_new - x0).cpu().numpy(), (Ts[l][b, :, i, j] - x0).cpu().numpy()])

    r = {'cell_size': np.array([2 ** l * model.Encoder.dx for l in range(L)]), 'n_taps': np.array(len(to)),
         'direct': np.concatenate(direct) if direct else np.zeros((0, 9))}
    r.update({f'cell_{k}': v for k, v in (_cat(cells) if cells else {}).items()})
    for name, v in leans.items():
        r[f'lean_{name}'] = np.concatenate(v) if v else np.zeros((0, 4))
    if len(ex) == 2:
        r['ex_logP'] = np.stack([ex[k][0] for k in ('smooth', 'shock')])   # [smooth|shock, K] log P' on the taps
        r['ex_J'] = np.stack([ex[k][1] for k in ('smooth', 'shock')])      # [smooth|shock, n] J - I, log P' -> log P'
        r['ex_offsets'], r['ex_J_offsets'] = to.numpy(), offs.numpy()
    if lc and lin['err']:
        r.update({f'lin_{k}': np.concatenate(v) for k, v in lin.items()})
        r['lin_scales'] = np.array(lc['scales'])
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

def _per_level(ax, v, ref, level, s, L, ylabel, zero='Euler (about 0)'):
    '''model median per level with the middle 50% of cells as bars, first-order upwind's median (if given),
    and a reference line at 0'''
    q = np.array([np.nanpercentile(v[level == l], [25, 50, 75]) if (level == l).any() else [np.nan] * 3
                  for l in range(L)])
    if zero:
        ax.axhline(0, color='grey', lw=1, ls=':', label=zero)
    if ref is not None:
        ax.plot(s, [np.median(ref[level == l]) if (level == l).any() else np.nan for l in range(L)],
                'o--', color='C3', label='first-order upwind')
    ax.errorbar(s, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt='o-', color='k', capsize=3,
                label='model (bars: middle 50% of cells)')
    ax.set_xscale('log', base=2)
    ax.set_xticks(s, LEVEL_TICKS(L))
    ax.minorticks_off()
    ax.set_xlabel('level (cell size)')
    ax.set_ylabel(ylabel)
    ax.legend()

def _example_figure(r, path):
    '''One smooth and one shock cell at L0: log P' on the taps, and how much each cell's log P' moves the cell's
    new log P' (effective stencil minus identity, all heads together). One colour scale per column.'''
    oP = np.asarray(r['ex_offsets']) if 'ex_offsets' in r else np.asarray(OFFSETS.tolist())   # taps
    oJ = np.asarray(r['ex_J_offsets']) if 'ex_J_offsets' in r else oP                         # cells the taps read
    R = int(max(np.abs(oP).max(), np.abs(oJ).max()))
    w = np.abs(r['ex_J']).max()
    cols = [(r['ex_logP'], oP, 'coolwarm', r['ex_logP'].min(), r['ex_logP'].max()), (r['ex_J'], oJ, 'RdBu_r', -w, w)]
    fig, axes = plt.subplots(2, 2, figsize=(4.6, 5.0), layout='constrained')
    for j, (v, o, cmap, lo, hi) in enumerate(cols):
        for i, lab in enumerate(['smooth flow', 'shock']):
            img = np.full((2 * R + 1, 2 * R + 1), np.nan)
            img[o[:, 0] + R, o[:, 1] + R] = v[i]
            ax = axes[i, j]
            im = ax.imshow(img.T, origin='lower', cmap=cmap, vmin=lo, vmax=hi)
            ax.plot(R, R, 'k+', ms=6)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(lab)
        axes[0, j].set_title(['pressure (log P′)', 'weight on new log P′'][j])
        fig.colorbar(im, ax=axes[:, j].tolist(), location='bottom', shrink=0.9, aspect=12)
    fig.suptitle('Which taps does the update use?')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def _level_median(ax, v, level, s, L, label, fmt, color, shift=0.0):
    '''median per level with the middle 50% of cells as bars'''
    q = np.array([np.nanpercentile(v[level == l], [25, 50, 75]) if (level == l).any() else [np.nan] * 3
                  for l in range(L)])
    ax.errorbar(s * 2 ** shift, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt=fmt, color=color, capsize=3,
                label=label)

def _level_axis(ax, s, L):
    ax.set_xscale('log', base=2)
    ax.set_xticks(s, LEVEL_TICKS(L))
    ax.minorticks_off()
    ax.set_xlabel('level (cell size)')

def make_figures(r, out, cfg):
    with plt.rc_context(STYLE):
        _make_figures(r, out, cfg)

def _make_figures(r, out, cfg):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(cfg['seed'])
    L = len(r['cell_size'])
    s = r['cell_size']
    c = {k[5:]: r[k] for k in r if k.startswith('cell_')}
    cloud = cfg.get('cloud', True)
    lev = lambda: [plt.Line2D([], [], color='k', lw=1.5)] + \
        [plt.Line2D([], [], color=f'C{l}', ls='--') for l in range(L)]

    # ---- physics ----
    if c:
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.9))
        for ax, v, lab in [(axs[0], 'speed_rho', "density, log ρ'"), (axs[1], 'speed_P', "pressure, log P'")]:
            _hist(ax, c['u'], c[v], c['level'], cloud, 'Euler: advected at |u|')
            ax.set(title=lab, xlabel='flow speed |u|', ylabel='model advection speed')
            ax.legend(loc='lower right')
        fig.suptitle('Does the model advect density and pressure at the flow speed?')
        fig.tight_layout()
        _save(fig, out, 'transport.png')

        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        _hist(ax, c['force_true'], c['force'], c['level'], cloud, 'Euler')
        ax.set(xlabel=r"$(a_\infty/\gamma)\,c'^2$", ylabel=r"model coefficient on $\nabla \log P'$")
        ax.legend(loc='lower right')
        fig.suptitle('Does a pressure gradient push the flow\nas hard as in Euler?')
        _save(fig, out, 'pressure_force.png')

        fig, ax = plt.subplots(figsize=(4.8, 4))
        ax.axhline(1, color='grey', lw=1, ls=':', label='Euler')
        _per_level(ax, c['sound_ratio'], None, c['level'], s, L, 'model sound speed / Euler', zero=None)
        fig.suptitle('Does sound travel at the\nright speed at each level?')
        _save(fig, out, 'sound_speed.png')

        # ---- numerics ----
        fig, ax = plt.subplots(figsize=(4.8, 4))
        ax.axhline(0, color='grey', lw=1, ls=':', label='Euler (no damping)')
        for j, (key, lab, m) in enumerate([('nu_sound', 'sound waves', 'o'), ('nu_slow', 'entropy + vorticity waves', 's')]):
            v = c[key] / c['damp_up']
            per = np.array([[np.nanmean(v[(c['level'] == l) & (c['frame'] == f)]) if ((c['level'] == l) & (c['frame'] == f)).any()
                             else np.nan for l in range(L)] for f in np.unique(c['frame'])])      # [frames, L]
            mean, lo, hi = boot(per, cfg['n_boot'], cfg['ci'], rng)
            x = s * 2 ** ((j - 0.5) * 0.08)                             # small offset so the bars do not overlap
            ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt=f'{m}-', color=f'C{j}', capsize=3, label=lab)
        dd = cfg.get('data_damping_L0')
        if dd:                                                           # the data's own value, reliable at L0 only
            for j, key in enumerate(['sound', 'slow']):
                ax.plot(s[0], dd[key], 'x', color=f'C{j}', ms=7, mew=1.5)
            ax.plot([], [], 'x', color='0.4', label='data, L0 (same colours)')
        _level_axis(ax, s, L)
        ax.set_ylabel('real damping (upwind units)')
        ax.legend()
        fig.suptitle('How much does the model damp\nwaves at each level?')
        _save(fig, out, 'damping.png')

        fig, ax = plt.subplots(figsize=(4.8, 4))
        _per_level(ax, dispersion(c), c.get('disp_up'), c['level'], s, L, 'dispersion coefficient')
        fig.suptitle('How much dispersion does\nthe model add at each level?')
        _save(fig, out, 'dispersion.png')

        fig, ax = plt.subplots(figsize=(4.8, 4))
        ax.axhline(1, color='grey', lw=1, ls=':', label='neither grows nor decays')
        for j, (key, lab, fmt) in enumerate([('amp_sv', 'largest singular value', 'o-'),
                                             ('amp_eig', 'largest |eigenvalue|', 's--'),
                                             ('amp_cb', 'checkerboard mode', '^-')]):
            _level_median(ax, c[key], c['level'], s, L, lab, fmt, f'C{j}', (j - 1) * 0.06)
        _level_axis(ax, s, L)
        ax.set_ylabel('one-step growth of a Fourier mode')
        ax.legend()
        fig.suptitle('Does any wave grow in one step?\n(smooth cells, middle 50% as bars)')
        _save(fig, out, 'amplification.png')

        if 'dist' in c and np.isfinite(c['dist']).any():
            e = np.asarray(cfg.get('interface_bins', [0.5, 1.5, 2.5, 4.5, 8.5, 1e9]), float)
            mid = [f'{e[a] + 0.5:g}' if e[a + 1] - e[a] == 1 else
                   (f'{e[a] + 0.5:g}–{e[a + 1] - 0.5:g}' if e[a + 1] < 1e8 else f'≥ {e[a] + 0.5:g}') for a in range(len(e) - 1)]
            dmp = damping(c)
            fig, ax = plt.subplots(figsize=(4.8, 4))
            ax.axhline(0, color='grey', lw=1, ls=':', label='Euler (no damping)')
            for l in range(L):
                v = [np.nanmedian(dmp[(c['level'] == l) & (c['dist'] >= e[a]) & (c['dist'] < e[a + 1])])
                     if ((c['level'] == l) & (c['dist'] >= e[a]) & (c['dist'] < e[a + 1])).any() else np.nan
                     for a in range(len(e) - 1)]
                ax.plot(range(len(mid)), v, 'o-', color=f'C{l}', label=f'L{l}')
            ax.set_xticks(range(len(mid)), mid)
            ax.set(xlabel='distance to the nearest cell of another level (level cells)',
                   ylabel='real damping, median (upwind units)')
            ax.legend()
            fig.suptitle('Is the damping made at level interfaces?')
            _save(fig, out, 'damping_vs_interface.png')

    if len(r.get('lean_shock', [])) or len(r.get('lean_smooth', [])):
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        ax.axhline(0, color='grey', lw=1, ls=':')
        for j, name in enumerate(['smooth', 'shock']):
            v = r[f'lean_{name}']
            if len(v):
                q = np.nanpercentile(v, [25, 50, 75], axis=0)
                ax.errorbar(np.arange(4) + (j - 0.5) * 0.15, q[1], yerr=[q[1] - q[0], q[2] - q[1]], fmt='os'[j],
                            color=f'C{j}', capsize=3, label=f'{name} cells ({len(v)})')
        ax.set_xticks(range(4), FAMILIES)
        ax.set(ylim=(-1.05, 1.05), xlabel='characteristic family (along the pressure gradient)',
               ylabel='stencil lean (+1 upwind only, −1 downwind only)')
        ax.legend()
        fig.suptitle('Does each wave family read from upstream? (L0, median, middle 50%)')
        _save(fig, out, 'shock_lean.png')

    if 'cb_map' in r:
        M = len(r['cb_map'])
        fig, axs = plt.subplots(M, 2, figsize=(7.6, 3.6 * M), squeeze=False, layout='constrained')
        v = r['cb_map'][np.isfinite(r['cb_map'])]
        a = max(v.max(), 1 / max(v.min(), 1e-6), 1.01) if len(v) else 2
        for k in range(M):
            im0 = axs[k, 0].imshow(r['cb_level'][k].T, origin='lower', cmap=plt.get_cmap('viridis', L), vmin=-0.5,
                                   vmax=L - 0.5)
            im1 = axs[k, 1].imshow(r['cb_map'][k].T, origin='lower', cmap='RdBu_r', norm=LogNorm(1 / a, a))
            axs[k, 0].set_ylabel(str(r['cb_label'][k]))
            for ax in axs[k]:
                ax.set_xticks([])
                ax.set_yticks([])
        axs[0, 0].set_title('level of each cell')
        axs[0, 1].set_title('one-step growth of the checkerboard mode')
        fig.colorbar(im0, ax=axs[:, 0].tolist(), location='bottom', ticks=range(L), label='level', shrink=0.8)
        cb1 = fig.colorbar(im1, ax=axs[:, 1].tolist(), location='bottom', label='growth (1 = neither grows nor decays)',
                           shrink=0.8)
        cb1.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        cb1.set_ticks([1 / a, 1, a], labels=[f'{1 / a:.3g}', '1', f'{a:.3g}'])
        _save(fig, out, 'checkerboard_map.png')

    if 'coupling_share' in r:
        lam = r['coupling_N'] / np.hypot(*r['coupling_modes'].T)
        v = 100 * r['coupling_share']
        med = np.nanmedian(v, 0)
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        ax.errorbar(lam, med, yerr=[med - np.nanmin(v, 0), np.nanmax(v, 0) - med], fmt='o-', color='k', capsize=3,
                    label='median over frames (bars: lowest to highest)')
        ax.set_xscale('log', base=2)
        ax.set_ylim(bottom=0)
        ax.set(xlabel='wavelength of the input mode (finest cells)',
               ylabel="% of the response outside the input mode")
        ax.legend()
        fig.suptitle('How much does one step move a wave\ninto other wavenumbers?')
        _save(fig, out, 'coupling.png')

    lv = [l for l in range(L) if f'sref_kdx_L{l}' in r]
    if lv:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
        for l in lv:
            o = np.argsort(r[f'sref_kdx_L{l}'])
            x = r[f'sref_kdx_L{l}'][o]
            for ax, key in [(axs[0], 'damp'), (axs[1], 'ratio')]:
                ax.plot(x, r[f'sref_{key}_model_L{l}'][o], 'o-', color=f'C{l}', label=f'model, L{l}')
                ax.plot(x, r[f'sref_{key}_solver_L{l}'][o], 'x--', color=f'C{l}', label=f'solver, L{l} grid')
        axs[0].axhline(0, color='grey', lw=1, ls=':')
        axs[1].axhline(1, color='grey', lw=1, ls=':', label='Euler')
        axs[0].set(xlabel='wavenumber × cell size', ylabel='sound damping per step (1 − |eigenvalue|)')
        axs[1].set(xlabel='wavenumber × cell size', ylabel='sound speed / Euler')
        axs[1].legend()
        fig.suptitle('Model vs solver: damping and sound speed per wavenumber')
        fig.tight_layout()
        _save(fig, out, 'solver_reference.png')

        fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
        for ax, key, lab in [(axs[0], 'damp', 'damping: model / solver'),
                             (axs[1], 'sound', 'sound speed error: model / solver')]:
            ax.axhline(0, color='grey', lw=1, ls=':', label='exact Euler')
            ax.axhline(1, color='k', lw=1, ls='--', label='the solver')
            for l in lv:
                o = np.argsort(r[f'sref_kdx_L{l}'])
                ax.plot(r[f'sref_kdx_L{l}'][o], r[f'alpha_{key}_L{l}'][o], 'o-', color=f'C{l}', label=f'L{l}')
            ax.set(xlabel='wavenumber × cell size', title=lab)
        axs[0].set_ylabel('α (0 = exact Euler, 1 = the solver)')
        axs[1].legend()
        fig.suptitle('Where the solver differs from Euler, does the model follow the solver?')
        fig.tight_layout()
        _save(fig, out, 'provenance.png')

    if 'amp_amps' in r:
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
        for ax, key, lab, ref in [(axs[0], 'amp_damp', 'damping per step (1 − |after / before|)', 0),
                                  (axs[1], 'amp_speed', 'phase speed / Euler (u + c)', 1),
                                  (axs[2], 'amp_l0', 'share of cells at L0', None)]:
            ax.plot(r['amp_amps'], r[key], 'o-', color='k')
            if ref is not None:
                ax.axhline(ref, color='grey', lw=1, ls=':')
            ax.set_xscale('log')
            ax.set(xlabel="wave amplitude (log P')", ylabel=lab)
        fig.suptitle('One step of a plane sound wave: does the answer depend on the amplitude?')
        fig.tight_layout()
        _save(fig, out, 'amplitude.png')

    if 'mon_sv' in r:
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
        for ax, key, lab, ref in [(axs[0], 'mon_sv', 'largest singular value, one step', 1),
                                  (axs[1], 'mon_cb', 'largest checkerboard growth per block', 1),
                                  (axs[2], 'mon_high', 'small-scale kinetic energy, pred / true', 1)]:
            for k, v in enumerate(r[key]):
                ax.plot(r['mon_steps'], v, 'o-', ms=3, color=f'C{k}', label=f'sample {k}')
            ax.axhline(ref, color='grey', lw=1, ls=':')
            ax.set(xlabel='step', ylabel=lab)
        axs[2].set_yscale('log')
        axs[0].legend()
        fig.suptitle('Does amplification rise before noise shows?')
        fig.tight_layout()
        _save(fig, out, 'amplification_monitor.png')

    # ---- trust in the linear view ----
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
        _save(fig, out, 'direct.png')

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
        _save(fig, out, 'direct_slopes.png')

    if 'lin_err' in r:
        sc_ = r['lin_scales']
        fig, ax = plt.subplots(figsize=(4.8, 4))
        for l in range(L):
            for t, ls, name in [(0, '-', 'smooth'), (1, '--', 'shock')]:
                m = (r['lin_level'] == l) & (r['lin_type'] == t)
                if m.any():
                    ax.plot(sc_, 100 * np.nanmedian(r['lin_err'][m], 0), f'o{ls}', color=f'C{l}',
                            label=f'L{l}, {name} ({m.sum()} cells)')
        ax.set_xscale('log', base=2)
        ax.set_xticks(sc_, [f'{s:g}x' for s in sc_])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.set(xlabel="size of the nudge\n(1x = the cell's real one-step change)",
               ylabel='linear view error (%, median)\n|actual change − J·δ| / |actual change|')
        ax.legend()
        fig.suptitle('How well does the linear view (J)\npredict the model\'s actual change?')
        _save(fig, out, 'linear_check.png')

    if 'ex_J' in r:
        _example_figure(r, os.path.join(out, 'shock_vs_smooth.png'))

def results_folder(out_dir, model_name, weights=None):
    '''out_dir/<model name>/, or out_dir/<model name> (<weights file stem>)/ for another checkpoint'''
    stem = os.path.splitext(os.path.basename(weights))[0] if weights else None
    return os.path.join(out_dir, f'{model_name} ({stem})' if stem else model_name)

if __name__ == '__main__':
    import argparse
    from evaluation.evaluate import load_model
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/jacobian_diagnostics.yaml')
    p.add_argument('--model', default=None, help='model config, overrides the one in --config')
    p.add_argument('--weights', default=None, help='weights file (default <model_save_dir>/model.pt)')
    args = p.parse_args()

    cfg = load_config(args.config)
    model_cfg = load_config(args.model or cfg['model'])
    data_cfg, ev = load_config(cfg['data']), load_config(cfg['eval'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Nx = model_cfg['physics']['domain']['Nx']
    model = load_model(model_cfg, device, args.weights)
    frames = lambda: iter_frames(cfg, data_cfg, Nx, device)
    local = hasattr(model, 'local_update')                              # effective stencil per cell
    r = run(model, frames(), cfg, ev) if local else {}
    if cfg.get('coupling'):
        r.update(coupling(model, frames(), cfg['coupling']))
    if local and cfg.get('checkerboard_map'):
        r.update(checkerboard_map(model, cfg['checkerboard_map'], data_cfg, Nx, device, cfg['n_cells']))
    if local and cfg.get('solver_reference'):
        r.update(solver_reference(model, cfg['solver_reference']))
    if cfg.get('amplitude'):
        r.update(amplitude_test(model, cfg['amplitude'], device))
    if cfg.get('monitor'):
        r.update(monitor(model, cfg['monitor'], data_cfg, cfg['split'], device))
    out = results_folder(cfg['out_dir'], model_cfg['name'], args.weights)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'jacobian.npz'), **r)
    make_figures(r, out, cfg)
    print('saved to', out)
