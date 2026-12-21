'''
physics_tests.py

Layer 2 of the evaluation suite: does the model get the physics right? Physics tests on hand-made initial states for
any model with forward(X) -> dX (raw primitives rho, u, v, P [B, 4, N, N]) and for saved solver runs (precomputed),
plus tests on data frames (symmetry, update nonlinearity). The model runs the cases of a test together, batch_size
cases per batch (config). Full nonlinear rollouts, except the update nonlinearity test (one step). No dataset except
for the symmetry and update nonlinearity tests; --data <dataset config> swaps their dataset. Axis 1 of a field is x, axis 2 is y. Results: out_dir/<label>/physics.npz
and the figures below. Approach after the "dynamical tests" of Hakim & Masanam 2024.

shock_speed.png    Planar shock (one wave only: the post-shock state follows from the Rankine-Hugoniot (RH) relations
                   for the pressure ratio), along x and along y, several pressure ratios and Courant numbers.
                   Panels: shock speed error (fitted speed / RH speed - 1), RH residual |s [U] - [F]| / |[F]| from the
                   measured speed s and measured side states (U conserved variables, F their flux, [.] the jump), and
                   the post-shock density error. Shock position from the mass in a window (sub-cell), y-averaged.
                   Also saved: position track and exact track, drift (cells), entropy-violation fraction (share of
                   rows and steps where specific entropy log(P / rho^gamma) does not rise across the shock).
                   Non-conservative schemes can converge to wrong shock speeds (Hou & LeFloch 1994).
expansion.png      Entropy condition. The same two states, swapped: the jump satisfies RH but entropy would fall
                   across it, so the correct solution is not a moving jump. Panels: profile L1 error vs the exact
                   Riemann solution, and the largest cell-to-cell log P jump vs the exact one (a model that keeps the
                   jump sharp is making an expansion shock).
acoustic_pulse.png Small isentropic Gaussian pressure bump in still gas through the full model. Panels: ring radius
                   (model, exact linear Euler) and peak height model / exact, vs step.
symmetry.png       Test frames rotated by 90 degrees and mirrored (8 symmetries of the square, u and v transformed
                   with them). Equivariance error |f(gX) - g f(X)| / |f(X) - X| per level after one step, and over a
                   rollout. Yardstick: the seed spread (ablation sub-suite); a solver is symmetric to rounding.
odd_even.png       Quirk's odd-even test: a moving planar shock, grid-aligned and at 45 degrees, with the density on the
                   centre line (along the shock normal) raised by eps, run next to the same shock without the kick.
                   Size of the log P difference at the shock near the centre line / eps vs step. Growth = odd-even
                   decoupling / carbuncle. Read it against a solver's saved run of the same cases.
jump_probe.png     Wiggle growth at jumps at rest (from the former damping_tests.py, unchanged): a flat jump stepped
                   clean and with tiny white noise; g = growth per step of the checkerboard part of the difference.
update_nonlinearity.png  Stencil models only (local_update). On data frames, each query cell's one-step update splits as
                   f(T) = f(T_flat) + J_flat (T - T_flat) + R, with T the cell's taps, T_flat all taps set to the
                   centre value, J_flat the effective stencil there (jacobian_diagnostics) and R the nonlinear rest.
                   Per level, smooth and shock cells: nonlinear share RMS |R| / RMS |f(T) - centre| and one-step error
                   of the linear part only / of the full model, both against the true next frame (ratio > 1: the
                   nonlinear part helps). Run on out-of-distribution data (--data) to see whether the learned
                   nonlinearity carries over. Cells as the Jacobian diagnostics choose them.
Implosion test (mirror symmetry with reflecting walls): needs wall boundaries, which the models do not have yet.

Saved solver runs: --export-cases <dir> writes every hand-made initial state as <case>.npy [4, N, N] raw and
cases.yaml (N, L, dt = one snapshot, gamma, bc, case -> steps). The solver steps each one and saves <case>.npy [steps + 1, 4, N, N] (one entry per
snapshot) in a folder named in the config's precomputed list; it then runs through the same measurements.
Symmetry is skipped for saved runs.

Run from rasa/:  python -m evaluation.physics_tests --config evaluation/configs/physics_tests.yaml [--model experiments/bt_rasa/config.yaml]
                 python -m evaluation.physics_tests --config ... --export-cases results/solver/cases/
'''
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from preprocess.data import load_config, load_window, sample_path, split_indices
from evaluation.evaluate import box_average, model_vars

# ------------------------------------------------ setup ------------------------------------------------
def physics_of(model_cfg):
    '''model config -> N, L (domain length), dt (one snapshot), gamma, scale {rho_inf, P_inf}'''
    d = model_cfg['physics']['domain']
    return {'N': d['Nx'], 'L': d['Lx'], 'dt': d['dt'], 'gamma': model_cfg['physics']['gamma'],
            'sc': model_cfg['physics']['scale']}


def per_case(steps, n):
    '''steps: one int for all n cases, or one per case -> list of n ints'''
    return [int(steps)] * n if np.isscalar(steps) else [int(s) for s in steps]


def model_roller(model, device, batch_size=None):
    '''-> roll(X0s: list of raw [4, N, N] numpy, steps: int or one per case, cases: names) -> yields one trajectory
    [steps + 1, 4, N, N] float64 per case, in order (NaN after a blowup). The cases run batch_size at a time (None = all
    together); a case drops out of the batch when it blows up or reaches its steps. Steps are kept as float32 on the
    CPU until yielded (the model's own precision, so nothing is lost).'''
    import torch

    def roll(X0s, steps, cases=None):
        steps = per_case(steps, len(X0s))
        size = batch_size or len(X0s)
        for s0 in range(0, len(X0s), size):
            X0b, st = np.stack(X0s[s0:s0 + size]).astype(np.float64), np.array(steps[s0:s0 + size])
            out = np.full((len(st), st.max()) + X0b.shape[1:], np.nan, np.float32)      # steps 1 .. max
            X, active = torch.from_numpy(X0b.astype(np.float32)).to(device), np.flatnonzero(st > 0)
            X = X[torch.as_tensor(active, device=device)]
            with torch.no_grad():
                for n in range(1, st.max() + 1):
                    if not len(active):
                        break
                    X = X + model(X)
                    p = X.cpu().numpy()
                    ok = np.isfinite(p).all((1, 2, 3)) & (p[:, [0, 3]] > 0).all((1, 2, 3))
                    out[active[ok], n - 1] = p[ok]
                    keep = ok & (st[active] > n)
                    X, active = X[torch.as_tensor(keep, device=device)], active[keep]
            for b in range(len(st)):
                yield np.concatenate([X0b[b:b + 1], out[b, :st[b]].astype(np.float64)])
    return roll


def case_by_case(roll1):
    '''single-case roller roll1(X0, steps, case) -> [steps + 1, 4, N, N] -> the batched interface of model_roller'''
    def roll(X0s, steps, cases=None):
        for X0, s, c in zip(X0s, per_case(steps, len(X0s)), cases or [None] * len(X0s)):
            yield roll1(X0, s, c)
    return roll


def saved_roller(folder):
    '''saved solver runs: <folder>/<case>.npy [>= steps + 1, 4, N, N] -> same interface as model_roller'''
    def roll1(X0, steps, case):
        T = np.load(os.path.join(folder, f'{case}.npy')).astype(np.float64)[:steps + 1]
        out = np.full((steps + 1,) + X0.shape, np.nan)
        out[:len(T)] = T
        return out
    return case_by_case(roll1)


def export_roller(folder, cases):
    '''--export-cases: saves each initial state and its step count instead of running it'''
    os.makedirs(folder, exist_ok=True)

    def roll1(X0, steps, case):
        np.save(os.path.join(folder, f'{case}.npy'), X0)
        cases[case] = int(steps)
        return np.full((steps + 1,) + X0.shape, np.nan)
    return case_by_case(roll1)


def flux_x(W, g):
    '''raw (rho, u, v, P) [4, ...] -> conserved U and x flux F, each [4, ...]'''
    rho, u, v, P = W
    E = P / (g - 1) + 0.5 * rho * (u ** 2 + v ** 2)
    return np.stack([rho, rho * u, rho * v, E]), np.stack([rho * u, rho * u ** 2 + P, rho * u * v, u * (E + P)])


def shock_states(ratio, C, ph):
    '''pressure ratio P2 / P1 across a shock moving +x into gas at rest, Courant number C = max(|u| + c) dt / dx
    -> pre (rho, u, P), post (rho, u, P), shock speed S (raw units). Pre state: rho_inf, P scaled for C.'''
    g, cf = ph['gamma'], ph['dt'] * ph['N'] / ph['L']
    r1, p1 = ph['sc']['rho_inf'], ph['sc']['P_inf']
    M2 = 1 + (g + 1) / (2 * g) * (ratio - 1)                        # shock Mach number squared
    r2 = r1 * (g + 1) * M2 / ((g - 1) * M2 + 2)
    c1 = (g * p1 / r1) ** 0.5
    S = M2 ** 0.5 * c1
    u2 = S * (1 - r1 / r2)
    c2 = (g * ratio * p1 / r2) ** 0.5
    s = (C / (cf * max(u2 + c2, c1))) ** 2                           # speeds scale by sqrt(s) when P does by s
    q = s ** 0.5
    return (r1, 0.0, p1 * s), (r2, u2 * q, ratio * p1 * s), S * q


def planar(left, right, ph, front, direction='x'):
    '''raw [4, N, N]: left state where the front coordinate (cells) < front, right state elsewhere.
    direction x: front coordinate = i (velocity along x); y: = j; diag: (i + j) / sqrt 2 (velocity along (1, 1)/sqrt 2)'''
    N = ph['N']
    i, j = np.meshgrid(np.arange(N) + 0.5, np.arange(N) + 0.5, indexing='ij')
    coord = {'x': i, 'y': j, 'diag': (i + j) / 2 ** 0.5}[direction]
    W = np.zeros((4, N, N))
    for side, m in ((left, coord < front), (right, coord >= front)):
        r, un, P = side
        W[0][m], W[3][m] = r, P
        if direction == 'x':
            W[1][m] = un
        elif direction == 'y':
            W[2][m] = un
        else:
            W[1][m] = W[2][m] = un / 2 ** 0.5
    return W


def to_x(W, direction):
    '''field with a front along y (direction y) -> the same seen with the front along x (u, v swapped)'''
    return W if direction == 'x' else W.swapaxes(-1, -2)[..., [0, 2, 1, 3], :, :]

# ------------------------------------------------ shock speed ------------------------------------------------
def shock_position(W, a, b, r_post, r_pre, dx):
    '''raw [..., 4, N, N] with a shock along x between cells a and b -> position (from the left edge, same units as dx)
    from the mass in the window: m = r_post (x - a dx) + r_pre (b dx - x), y-averaged'''
    m = W[..., 0, a:b, :].mean(-1).sum(-1) * dx
    return (r_pre * b * dx - r_post * a * dx - m) / (r_pre - r_post)


def side_states(W, x_s, dx, near=4, far=12):
    '''y-averaged raw [4, N] (or one row each: [4, N, N]) -> mean raw state behind (cells x_s - far .. - near) and
    ahead (+ near .. + far), each [4] (or [4, N], per row)'''
    i = int(round(x_s / dx))
    N = W.shape[1]
    lo, hi = slice(max(i - far, 0), max(i - near, 1)), slice(min(i + near, N - 1), min(i + far, N))
    return W[:, lo].mean(1), W[:, hi].mean(1)


def shock_test(roll, ph, cfg):
    '''-> dict of results over cases [direction, ratio, courant]'''
    g, N, dx, dt = ph['gamma'], ph['N'], ph['L'] / ph['N'], ph['dt']
    D, R, C = cfg['directions'], cfg['pressure_ratios'], cfg['courants']
    shape = (len(D), len(R), len(C))
    out = {k: np.full(shape, np.nan) for k in ['speed_err', 'drift', 'rh', 'rho_err', 'u_err', 'P_err', 'entropy_viol']}
    tracks = []
    i0 = int(cfg['start'] * N)
    cases = [(a, b, c, d, ratio, Cn, *shock_states(ratio, Cn, ph))
             for a, d in enumerate(D) for b, ratio in enumerate(R) for c, Cn in enumerate(C)]
    n_steps = [min(cfg['max_steps'], int((0.8 - cfg['start']) * ph['L'] / (S * dt))) for *_, S in cases]
    trajs = roll([planar(post, pre, ph, i0, d) for _, _, _, d, _, _, pre, post, _ in cases], n_steps,
                 [f'shock_{d}_p{ratio:g}_C{Cn:g}' for _, _, _, d, ratio, Cn, *_ in cases])
    for (a, b, c, d, ratio, Cn, pre, post, S), steps, traj in zip(cases, n_steps, trajs):
        traj = to_x(traj, d)
        lo, hi = max(i0 - N // 8, 0), N - N // 16
        pos = shock_position(traj, lo, hi, post[0], pre[0], dx)          # [steps + 1]
        exact = i0 * dx + S * dt * np.arange(steps + 1)
        tracks.append((d, ratio, Cn, pos, exact))
        t = np.arange(steps + 1) * dt
        ok = np.isfinite(pos) & (np.arange(steps + 1) >= cfg['fit_from'])
        if ok.sum() < 3:
            continue
        s_fit = np.polyfit(t[ok], pos[ok], 1)[0]
        last = np.flatnonzero(np.isfinite(pos))[-1]
        Wy = traj[last].mean(-1)                                           # [4, N] y-averaged
        WL, WR = side_states(Wy, pos[last], dx)
        (UL, FL), (UR, FR) = flux_x(WL, g), flux_x(WR, g)
        ent = lambda W: np.log(W[3] / W[0] ** g)
        sides = [side_states(traj[k], pos[k], dx) for k in np.flatnonzero(ok)]  # entropy check on every row and step
        behind = np.concatenate([B.T for B, _ in sides])                  # [steps * N, 4]
        ahead = np.concatenate([A.T for _, A in sides])
        out['speed_err'][a, b, c] = s_fit / S - 1
        out['drift'][a, b, c] = (pos[last] - exact[last]) / dx
        out['rh'][a, b, c] = np.linalg.norm(s_fit * (UL - UR) - (FL - FR)) / np.linalg.norm(FL - FR)
        out['rho_err'][a, b, c] = WL[0] / post[0] - 1
        out['u_err'][a, b, c] = WL[1] / post[1] - 1
        out['P_err'][a, b, c] = WL[3] / post[2] - 1
        out['entropy_viol'][a, b, c] = np.mean(ent(behind.T) <= ent(ahead.T))
    r = {f'shock_{k}': v for k, v in out.items()}
    r['shock_tracks'] = np.array([np.pad(np.c_[p, e], ((0, cfg['max_steps'] + 1 - len(p)), (0, 0)),
                                         constant_values=np.nan) for _, _, _, p, e in tracks])   # [cases, steps + 1, 2]
    return r

def exact_riemann(WL, WR, g):
    '''WL, WR = (rho, u, P) raw, u normal to the jump. Returns sample(xi) -> (rho, u, P) at x/t = xi. Toro ch. 4, no vacuum.'''
    rL, uL, pL = WL
    rR, uR, pR = WR
    cL, cR = np.sqrt(g * pL / rL), np.sqrt(g * pR / rR)

    def fK(p, rK, pK, cK):
        if p > pK:
            A, B = 2 / ((g + 1) * rK), (g - 1) / (g + 1) * pK
            q = np.sqrt(A / (p + B))
            return (p - pK) * q, q * (1 - 0.5 * (p - pK) / (p + B))
        f = 2 * cK / (g - 1) * ((p / pK) ** ((g - 1) / (2 * g)) - 1)
        return f, (p / pK) ** (-(g + 1) / (2 * g)) / (rK * cK)

    p = max(1e-8, 0.5 * (pL + pR) - 0.125 * (uR - uL) * (rL + rR) * (cL + cR))
    for _ in range(100):
        f1, d1 = fK(p, rL, pL, cL)
        f2, d2 = fK(p, rR, pR, cR)
        pn = max(1e-10, p - (f1 + f2 + uR - uL) / (d1 + d2))
        done = abs(pn - p) < 1e-12 * (pn + p)
        p = pn
        if done:
            break
    f1, _ = fK(p, rL, pL, cL)
    f2, _ = fK(p, rR, pR, cR)
    us = 0.5 * (uL + uR) + 0.5 * (f2 - f1)

    def sample(xi):
        if xi <= us:                                    # left of the contact
            if p > pL:                                  # left shock
                S = uL - cL * np.sqrt((g + 1) / (2 * g) * p / pL + (g - 1) / (2 * g))
                if xi <= S:
                    return rL, uL, pL
                return rL * ((p / pL + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * p / pL + 1)), us, p
            cs = cL * (p / pL) ** ((g - 1) / (2 * g))   # left rarefaction
            if xi <= uL - cL:
                return rL, uL, pL
            if xi >= us - cs:
                return rL * (p / pL) ** (1 / g), us, p
            u = 2 / (g + 1) * (cL + (g - 1) / 2 * uL + xi)
            c = 2 / (g + 1) * (cL + (g - 1) / 2 * (uL - xi))
            return rL * (c / cL) ** (2 / (g - 1)), u, pL * (c / cL) ** (2 * g / (g - 1))
        if p > pR:                                      # right shock
            S = uR + cR * np.sqrt((g + 1) / (2 * g) * p / pR + (g - 1) / (2 * g))
            if xi >= S:
                return rR, uR, pR
            return rR * ((p / pR + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * p / pR + 1)), us, p
        cs = cR * (p / pR) ** ((g - 1) / (2 * g))       # right rarefaction
        if xi >= uR + cR:
            return rR, uR, pR
        if xi <= us + cs:
            return rR * (p / pR) ** (1 / g), us, p
        u = 2 / (g + 1) * (-cR + (g - 1) / 2 * uR + xi)
        c = 2 / (g + 1) * (cR - (g - 1) / 2 * (uR - xi))
        return rR * (c / cR) ** (2 / (g - 1)), u, pR * (c / cR) ** (2 * g / (g - 1))

    return sample

# ------------------------------------------------ expansion (entropy condition) ------------------------------------------------
def expansion_test(roll, ph, cfg):
    '''swapped shock states -> profile L1 error vs exact Riemann solution, and largest log P jump (model, exact),
    each [ratios, steps + 1]'''
    g, N, dx, dt = ph['gamma'], ph['N'], ph['L'] / ph['N'], ph['dt']
    R, steps, i0 = cfg['pressure_ratios'], cfg['steps'], N // 2
    err, jump, jump_ex = (np.full((len(R), steps + 1), np.nan) for _ in range(3))
    xc = (np.arange(N) + 0.5 - i0) * dx                                   # cell centres from the jump
    states = [shock_states(ratio, cfg['courant'], ph)[:2] for ratio in R]   # swapped: entropy would fall across the jump
    trajs = roll([planar(pre, post, ph, i0) for pre, post in states], steps, [f'expansion_p{ratio:g}' for ratio in R])
    for b, ((left, right), traj) in enumerate(zip(states, trajs)):
        sample = exact_riemann(left, right, g)
        for n in range(steps + 1):
            if n == 0:
                ex = np.array([left if x < 0 else right for x in xc]).T
            else:
                ex = np.array([sample(x / (n * dt)) for x in xc]).T       # (rho, u, P) [3, N]
            W = traj[n].mean(-1)                                          # [4, N] y-averaged
            jump_ex[b, n] = np.abs(np.diff(np.log(ex[2]))).max()
            if np.isfinite(W).all():
                err[b, n] = np.mean(np.abs(np.log(W[[0, 3]]) - np.log(ex[[0, 2]])))
                jump[b, n] = np.abs(np.diff(np.log(W[3]))).max()
    return {'exp_err': err, 'exp_jump': jump, 'exp_jump_exact': jump_ex}

# ------------------------------------------------ acoustic pulse ------------------------------------------------
def pulse(n, amp, width):
    '''-> log P' bump [n, n]: Gaussian of height amp and width (cells), centred on cell (n//2, n//2)'''
    i = np.arange(n) - n // 2
    return amp * np.exp(-(i[:, None] ** 2 + i[None, :] ** 2) / (2 * width ** 2))


def euler_exact(p0, t, c, dx):
    '''exact linearised Euler, still gas, starting at rest (periodic): log P' [n, n] after time t.
    Every Fourier mode is a standing sound wave, p(t) = p0 cos(c |k| t), which turns the bump into an outgoing ring.'''
    k = 2 * np.pi * np.fft.fftfreq(p0.shape[0], dx)
    K = np.hypot(k[:, None], k[None, :])
    return np.fft.ifft2(np.fft.fft2(p0) * np.cos(c * K * t)).real


def radial(p):
    '''[n, n] -> mean over rings of integer radius (cells) about (n//2, n//2), radius 0 .. n//2 - 1'''
    n = p.shape[0]
    i = np.arange(n) - n // 2
    r = np.rint(np.hypot(i[:, None], i[None, :])).astype(int)
    m = r < n // 2
    return np.bincount(r[m], p[m], n // 2) / np.maximum(np.bincount(r[m], minlength=n // 2), 1)


def ring(prof, r_min):
    '''radial profile -> (radius, height) of its highest point at radius >= r_min'''
    i = r_min + int(np.argmax(prof[r_min:]))
    return i, prof[i]


def pulse_test(roll, ph, cfg):
    '''-> pulse_radius, pulse_radius_exact, pulse_peak_ratio [steps + 1]'''
    g, N, dx, dt = ph['gamma'], ph['N'], ph['L'] / ph['N'], ph['dt']
    r0, P0 = ph['sc']['rho_inf'], ph['sc']['P_inf']
    c = (g * P0 / r0) ** 0.5
    steps = min(cfg['steps'], int(0.4 * ph['L'] / (c * dt)))
    p0 = pulse(N, cfg['amp'], cfg['width'])
    X0 = np.stack([r0 * np.exp(p0 / g), 0 * p0, 0 * p0, P0 * np.exp(p0)])
    traj = next(roll([X0], steps, ['pulse']))
    rad, rad_ex, peak = (np.full(steps + 1, np.nan) for _ in range(3))
    for n in range(1, steps + 1):
        rm = 2 * cfg['width'] if c * n * dt / dx > 2 * cfg['width'] else 0    # look past the centre once the ring has left it
        (re, he) = ring(radial(euler_exact(p0, n * dt, c, dx)), rm)
        rad_ex[n] = re
        if np.isfinite(traj[n]).all():
            rm_, hm = ring(radial(np.log(traj[n][3] / P0)), rm)
            rad[n], peak[n] = rm_, hm / he
    return {'pulse_radius': rad, 'pulse_radius_exact': rad_ex, 'pulse_peak_ratio': peak}

# ------------------------------------------------ symmetry ------------------------------------------------
SYMMETRIES = [(t, fx, fy) for t in (False, True) for fx in (False, True) for fy in (False, True)][1:]   # 7, no identity


def transform(W, sym):
    '''raw field [..., 4, N, N] -> mirrored in x (u -> -u) and / or y (v -> -v), then transposed (u <-> v)'''
    t, fx, fy = sym
    W = W.copy()
    if fx:
        W = W[..., ::-1, :]
        W[..., 1, :, :] *= -1
    if fy:
        W = W[..., :, ::-1]
        W[..., 2, :, :] *= -1
    if t:
        W = W.swapaxes(-1, -2)[..., [0, 2, 1, 3], :, :]
    return np.ascontiguousarray(W)


def level_map(masks, N):
    '''model masks (list of [1, n_l, n_l] bool, finest first) -> [N, N] level of every finest cell'''
    lm = np.zeros((N, N), int)
    for l, M in enumerate(masks):
        m = M[0].cpu().numpy().repeat(2 ** l, 0).repeat(2 ** l, 1)
        lm[m] = l
    return lm


def symmetry_test(model, roll, frames, ph, cfg, device):
    '''-> sym_step [frames, 7, L]: one-step equivariance error per level; sym_roll [frames, 7, steps].
    roll: model_roller of the same model; each frame runs with its 7 transformed copies (the first step of each
    rollout is the one-step test)'''
    import torch
    L = model.cfg['refine']['n_levels'] if hasattr(model, 'cfg') and 'refine' in model.cfg else 1
    g, sc = ph['gamma'], ph['sc']
    mv = lambda W: model_vars(W, sc, g)
    sym_step, sym_roll = [], []
    for X0 in frames:
        with torch.no_grad():
            out = model(torch.from_numpy(X0.astype(np.float32))[None].to(device), return_levels=True)[1]
        lm = level_map(out['masks'], X0.shape[-1]) if 'masks' in out else np.zeros(X0.shape[-2:], int)
        gXs = [transform(X0, sym) for sym in SYMMETRIES]
        trajs = roll([X0] + gXs, cfg['rollout_steps'])
        roll0 = next(trajs)                                              # unrotated rollout, shared by all symmetries
        Y = roll0[1]
        rs, rr = np.full((len(SYMMETRIES), L), np.nan), np.full((len(SYMMETRIES), cfg['rollout_steps']), np.nan)
        for q, (sym, gX, A) in enumerate(zip(SYMMETRIES, gXs, trajs)):
            gY, glm = transform(Y, sym), transform(np.stack([lm] * 4).astype(float), sym)[0]
            mA, mB, mgX, mgY = mv(A), mv(transform(roll0, sym)), mv(gX), mv(gY)
            e = np.linalg.norm(mA[1] - mgY, axis=0)                            # [N, N]
            ch = np.linalg.norm(mgY - mgX, axis=0)
            for l in range(L):
                m = glm == l
                if m.any():
                    rs[q, l] = e[m].mean() / ch[m].mean()
            for n in range(1, cfg['rollout_steps'] + 1):
                if np.isfinite(mA[n]).all() and np.isfinite(mB[n]).all():
                    rr[q, n - 1] = np.linalg.norm(mA[n] - mB[n]) / np.linalg.norm(mB[n] - mgX)
        sym_step.append(rs)
        sym_roll.append(rr)
    return {'sym_step': np.array(sym_step), 'sym_roll': np.array(sym_roll)}

# ------------------------------------------------ update nonlinearity ------------------------------------------------
def update_split(model, T, l):
    '''taps T [Q, K, 4] (model variables) of level l -> f, lin, f0, each [Q, 4]: f = the model's new cell value f(T),
    lin = f(T_flat) + J_flat (T - T_flat) its linear part about the flat state T_flat (all taps set to the centre
    value), f0 = f(T_flat) (= the centre value for a model built on stencil differences). R = f - lin.'''
    import torch
    from evaluation.jacobian_diagnostics import effective_stencil
    from model.stencil import CENTER
    Tf = T[:, CENTER:CENTER + 1].expand_as(T).contiguous()
    J = effective_stencil(model, Tf, l)                                    # [Q, 4, K, 4]
    with torch.no_grad():
        f, f0 = model.local_update(T, l)[0], model.local_update(Tf, l)[0]
        return f, f0 + torch.einsum('qakb,qkb->qa', J, T - Tf), f0


def nonlinearity_cells(model, data_cfg, sel, device='cpu'):
    '''sel: split, samples, frames, n_cells, seed, smooth_max, shock_threshold. Frames and cells as the Jacobian
    diagnostics (iter_frames; n_cells random query cells per level and frame, in the same random order)
    -> yields per frame and level: l, T [Q, K, 4] taps, y [Q, 4] true next value of the cell, f, lin, f0 [Q, 4]
    (update_split), typ [Q] (0 smooth: |grad log rho'| and |grad log P'| < smooth_max; 1 shock: |grad log P'| >
    shock_threshold; 2 other)'''
    import torch
    from evaluation.jacobian_diagnostics import iter_frames, levels_and_masks, cell_taps, tap_grad
    from model.consistency import build_levels
    from model.stencil import CENTER
    rng = np.random.default_rng(sel['seed'])
    L, g = model.cfg['refine']['n_levels'], model.gamma
    for _, _, X, true_next in iter_frames(sel, data_cfg, model.cfg['physics']['domain']['Nx'], device):
        Xs, Ms = levels_and_masks(model, X)
        Xt = torch.from_numpy(box_average(true_next, X.shape[-1], g).astype(np.float32))[None].to(device)
        Ts = build_levels(model.to_model_vars(Xt), L, g)
        for l in range(L):
            taps, _ = cell_taps(model, Xs[l], Ms[l])
            if len(taps) == 0:
                continue
            pick = torch.as_tensor(rng.choice(len(taps), min(sel['n_cells'], len(taps)), replace=False), device=device)
            T, y = taps[pick], cell_taps(model, Ts[l], Ms[l])[0][pick][:, CENTER]
            f, lin, f0 = update_split(model, T, l)
            gR, gP = tap_grad(T, 0), tap_grad(T, 3)
            typ = torch.where((gR < sel['smooth_max']) & (gP < sel['smooth_max']), 0,
                              torch.where(gP > sel['shock_threshold'], 1, 2))
            yield l, T, y, f, lin, f0, typ


def nonlinearity_test(model, data_cfg, sel, device='cpu'):
    '''-> nl_share [L, 2] RMS |R| / RMS |f(T) - centre|, nl_err_ratio [L, 2] RMS |lin - y| / RMS |f - y|, nl_cells [L, 2]
    for smooth (0) and shock (1) cells (|.| = norm over the 4 model variables; NaN with fewer than sel['min_cells']
    cells), nl_flat_max = largest |f(T_flat) - centre| (should be about 0)'''
    from model.stencil import CENTER
    L = model.cfg['refine']['n_levels']
    acc, n, flat = np.zeros((L, 2, 4)), np.zeros((L, 2), int), 0.0     # acc: sums of |R|^2, |f - c|^2, |lin - y|^2, |f - y|^2
    for l, T, y, f, lin, f0, typ in nonlinearity_cells(model, data_cfg, sel, device):
        c, t = T[:, CENTER], typ.cpu().numpy()
        sq = np.stack([((a - b) ** 2).sum(1).cpu().numpy() for a, b in ((f, lin), (f, c), (lin, y), (f, y))], 1)
        for k in (0, 1):
            acc[l, k] += sq[t == k].sum(0)
            n[l, k] += (t == k).sum()
        flat = max(flat, (f0 - c).norm(dim=1).max().item())
    ok = n >= sel['min_cells']
    with np.errstate(divide='ignore', invalid='ignore'):
        share, err = np.sqrt(acc[..., 0] / acc[..., 1]), np.sqrt(acc[..., 2] / acc[..., 3])
    return {'nl_share': np.where(ok, share, np.nan), 'nl_err_ratio': np.where(ok, err, np.nan), 'nl_cells': n,
            'nl_flat_max': np.array(flat)}

# ------------------------------------------------ odd-even (Quirk) ------------------------------------------------
def kick_size(A, B, direction, band, width=6):
    '''clean A and kicked B raw [4, N, N] -> rms of log P (B) - log P (A) over the cells within band of the centre line
    (the kicked line) and within width lines of the shock (the steepest jump of A's line averages along the shock:
    rows for an x shock, anti-diagonals for a diag shock), domain edges (4 cells) left out'''
    pa, d = np.log(A[3]), np.log(B[3]) - np.log(A[3])
    N = pa.shape[0]
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    near = np.abs(j - N // 2) <= band if direction == 'x' else np.abs(i - j) <= band
    m = near & (i >= 4) & (i < N - 4) & (j >= 4) & (j < N - 4)
    s = i if direction == 'x' else i + j
    cnt = np.bincount(s[m], minlength=s.max() + 1)
    avg = np.bincount(s[m], pa[m], s.max() + 1) / np.maximum(cnt, 1)
    have = np.flatnonzero(cnt)
    front = have[np.argmax(np.abs(np.diff(avg[have])))]                # shock line
    m &= np.abs(s - front) <= width
    return np.sqrt((d[m] ** 2).mean())


def odd_even_test(roll, ph, cfg):
    '''-> oe_size [2 (aligned, 45 degrees), steps + 1] rms log P difference kicked - clean at the shock / eps (the
    density kick), oe_growth [2] its growth per step from measure_from to the end (> 1 grows). Comparing with a clean
    run of the same shock removes what the domain edges do to a 45 degree shock.'''
    N, dt = ph['N'], ph['dt']
    pre, post, S = shock_states(cfg['pressure_ratio'], cfg['courant'], ph)
    steps = int(0.3 * ph['L'] / (S * dt))
    size, growth = np.full((2, steps + 1), np.nan), np.full(2, np.nan)
    shocks = [('x', N // 4), ('diag', N / 2 ** 0.5 * 0.5)]
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    X0s = []
    for d, front in shocks:                                            # clean and kicked run of each shock
        X0 = planar(post, pre, ph, front, d)
        K0 = X0.copy()
        K0[0][(j == N // 2) if d == 'x' else (i == j)] *= 1 + cfg['eps']
        X0s += [X0, K0]
    trajs = roll(X0s, steps, [f'odd_even_{d}_{k}' for d, _ in shocks for k in ('clean', 'kicked')])
    for a, (d, _) in enumerate(shocks):
        A, B = next(trajs), next(trajs)
        for n in range(1, steps + 1):
            if np.isfinite(A[n]).all() and np.isfinite(B[n]).all():
                size[a, n] = kick_size(A[n], B[n], d, cfg['band']) / cfg['eps']
        m = cfg['measure_from']
        if np.isfinite(size[a, [m, steps]]).all():
            growth[a] = (size[a, steps] / size[a, m]) ** (1 / (steps - m))
    return {'oe_size': size, 'oe_growth': growth}


# ------------------------------------------------ jump probe at rest (from damping_tests.py) ------------------------------------------------
def checkerboard_part(E):
    '''E [1, 4, N, N] -> its checkerboard part (3 modes, local amplitude by a 5 x 5 binomial)'''
    import torch
    import torch.nn.functional as F
    N = E.shape[-1]
    i = torch.arange(N, device=E.device)
    pi, pj = (-1.0) ** i[:, None], (-1.0) ** i[None, :]
    w = torch.tensor([1., 4., 6., 4., 1.], dtype=E.dtype, device=E.device) / 16
    K = (w[:, None] * w[None, :]).expand(4, 1, 5, 5).contiguous()
    C = torch.zeros_like(E)
    for cb in (pi * pj, pi.expand(N, N), pj.expand(N, N)):
        C += F.conv2d(F.pad(E * cb, (2, 2, 2, 2), mode='replicate'), K, groups=4) * cb
    return C


def jump_band(X, band, edge):
    '''X [1, 4, N, N] raw -> [N, N] bool: cells within band of a log rho or log P jump > 0.01, domain edges left out'''
    import torch
    import torch.nn.functional as F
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
    import torch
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


def jump_probe(roll, jp, ph):
    '''-> jump_g [jumps, ratios, courants] (nan where the run blew up)'''
    import torch
    N, g_, cf = ph['N'], ph['gamma'], ph['dt'] * ph['N'] / ph['L']

    def rms_on(E, m):
        return E[..., m].pow(2).mean().sqrt().item()

    g = np.full((len(jp['jumps']), len(jp['ratios']), len(jp['courants'])), np.nan)
    cases, X0s, names = [], [], []                                     # a clean and a noisy run of every jump
    for a, kind in enumerate(jp['jumps']):
        for b, r in enumerate(jp['ratios']):
            for c, C in enumerate(jp['courants']):
                X = jump_state(kind, r, C, N, g_, cf).double()
                S = torch.stack([X[0, 0].mean(), *[(g_ * X[0, 3] / X[0, 0]).sqrt().mean()] * 2,
                                 X[0, 3].mean()]).view(1, 4, 1, 1)     # size per variable
                torch.manual_seed(0)
                d = torch.randn(X.shape, dtype=X.dtype)
                d = d / d.abs().amax()
                cases.append((a, b, c, S, rms_on(checkerboard_part(d), jump_band(X, jp['band'], jp['edge']))))
                X0s += [X[0].numpy(), (X + jp['eps'] * S * d)[0].numpy()]
                names += [f'probe_{kind}_r{r:g}_C{C:g}_clean', f'probe_{kind}_r{r:g}_C{C:g}_noisy']
    trajs = roll(X0s, jp['steps'], names)
    for a, b, c, S, c0 in cases:
        A, B = torch.from_numpy(next(trajs)), torch.from_numpy(next(trajs))
        size = {}
        for n in (jp['measure_from'], jp['steps']):
            if torch.isfinite(A[n]).all() and torch.isfinite(B[n]).all():
                m = jump_band(A[n][None], jp['band'], jp['edge'])
                size[n] = rms_on(checkerboard_part((B[n] - A[n])[None] / (jp['eps'] * S)), m) / c0
        if len(size) == 2:
            g[a, b, c] = (size[jp['steps']] / size[jp['measure_from']]) ** (1 / (jp['steps'] - jp['measure_from']))
    return {'jump_g': g}

# ------------------------------------------------ run ------------------------------------------------
def symmetry_frames(cfg, ph):
    '''test frames for the symmetry test, raw [4, N, N] on the model grid'''
    data_cfg = load_config(cfg['data'])
    sy = cfg['symmetry']
    for s in split_indices(data_cfg)[cfg['split']][:sy['samples']]:
        for f in sy['frames']:
            raw = load_window(sample_path(data_cfg, s), f, 0, data_cfg['step_stride'], data_cfg['gamma'])
            yield box_average(raw[0].astype(np.float64), ph['N'], ph['gamma'])


def run(roll, ph, cfg, model=None, device='cpu'):
    '''all tests whose block is in cfg -> dict of numpy arrays. model: also the symmetry test (needs the model itself;
    roll is then its model_roller)'''
    r = {}
    if cfg.get('shock'):
        r.update(shock_test(roll, ph, cfg['shock']))
    if cfg.get('expansion'):
        r.update(expansion_test(roll, ph, cfg['expansion']))
    if cfg.get('pulse'):
        r.update(pulse_test(roll, ph, cfg['pulse']))
    if cfg.get('odd_even'):
        r.update(odd_even_test(roll, ph, cfg['odd_even']))
    if cfg.get('jump_probe'):
        r.update(jump_probe(roll, cfg['jump_probe'], ph))
    if cfg.get('symmetry') and model is not None:
        r.update(symmetry_test(model, roll, symmetry_frames(cfg, ph), ph, cfg['symmetry'], device))
    if cfg.get('update_nonlinearity') and hasattr(model, 'local_update'):
        sel = {**cfg['update_nonlinearity'], 'split': cfg['split']}
        r.update(nonlinearity_test(model, load_config(cfg['data']), sel, device))
    return r

# ------------------------------------------------ figures ------------------------------------------------
def _save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=150, bbox_inches='tight')
    plt.close(fig)


def make_figures(r, out, cfg):
    os.makedirs(out, exist_ok=True)
    if 'shock_speed_err' in r:
        sc = cfg['shock']
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, k, lab in [(axs[0], 'speed_err', 'shock speed / RH speed − 1'),
                           (axs[1], 'rh', 'RH residual |s[U] − [F]| / |[F]|'),
                           (axs[2], 'rho_err', 'post-shock density / exact − 1')]:
            for a, d in enumerate(sc['directions']):
                for c, C in enumerate(sc['courants']):
                    ax.plot(sc['pressure_ratios'], r[f'shock_{k}'][a, :, c], 'o-' if d == 'x' else 's--',
                            color=f'C{c}', label=f'along {d}, Courant {C:g}')
            if k != 'rh':
                ax.axhline(0, color='k', lw=0.8)
            ax.set_xscale('log')
            ax.set(xlabel='pressure ratio across the shock', ylabel=lab)
        axs[0].legend()
        fig.suptitle('Does a shock move at the Rankine–Hugoniot speed?')
        fig.tight_layout()
        _save(fig, out, 'shock_speed.png')

    if 'exp_err' in r:
        R = cfg['expansion']['pressure_ratios']
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        for b, ratio in enumerate(R):
            axs[0].plot(r['exp_err'][b], color=f'C{b}', label=f'pressure ratio {ratio:g}')
            axs[1].plot(r['exp_jump'][b], color=f'C{b}', label=f'model, ratio {ratio:g}')
            axs[1].plot(r['exp_jump_exact'][b], '--', color=f'C{b}', label=f'exact, ratio {ratio:g}')
        axs[0].set(xlabel='step', ylabel='mean |log ρ, log P error| vs exact')
        axs[1].set(xlabel='step', ylabel='largest cell-to-cell jump in log P')
        axs[0].legend(), axs[1].legend()
        fig.suptitle('Does a jump that should spread out (rarefaction) spread out?')
        fig.tight_layout()
        _save(fig, out, 'expansion.png')

    if 'pulse_radius' in r:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        n = np.arange(len(r['pulse_radius']))
        axs[0].plot(n, r['pulse_radius_exact'], 'k--', label='exact linear Euler')
        axs[0].plot(n, r['pulse_radius'], 'C0', label='model')
        axs[0].set(xlabel='step', ylabel='ring radius (cells)')
        axs[1].axhline(1, color='k', lw=0.8, ls='--')
        axs[1].plot(n, r['pulse_peak_ratio'], 'C0')
        axs[1].set(xlabel='step', ylabel='ring height, model / exact')
        axs[0].legend()
        fig.suptitle('Does a sound pulse travel at the speed of sound without fading?')
        fig.tight_layout()
        _save(fig, out, 'acoustic_pulse.png')

    if 'sym_step' in r:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        v = r['sym_step']                                                  # [frames, 7, L]
        L = v.shape[-1]
        per_g = np.nanmean(v, 0)                                           # [7, L]
        m = np.nanmean(per_g, 0)
        axs[0].errorbar(range(L), m, yerr=[m - np.nanmin(per_g, 0), np.nanmax(per_g, 0) - m], fmt='o', capsize=3,
                        color='k', label='mean over the 7 symmetries (bars: min to max)')
        axs[0].set_xticks(range(L), [f'L{l}' for l in range(L)])
        axs[0].set(xlabel='level', ylabel='|f(gX) − g f(X)| / |f(X) − X|, one step')
        axs[0].legend()
        rr = np.nanmean(r['sym_roll'], (0, 1))
        axs[1].plot(np.arange(1, len(rr) + 1), rr, 'C0')
        axs[1].set(xlabel='step', ylabel='|rollout of gX − g rollout of X| / |change|')
        fig.suptitle('Is the update the same after rotating or mirroring the flow?')
        fig.tight_layout()
        _save(fig, out, 'symmetry.png')

    if 'nl_share' in r:
        L = r['nl_share'].shape[0]
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        for k, (name, mk) in enumerate([('smooth cells', 'o'), ('shock cells', 's')]):
            x = np.arange(L) + (k - 0.5) * 0.2
            axs[0].plot(x, r['nl_share'][:, k], mk, color=f'C{k}', label=name)
            axs[1].plot(x, r['nl_err_ratio'][:, k], mk, color=f'C{k}', label=name)
        axs[0].set(xlabel='level', ylabel='RMS nonlinear part / RMS update')
        axs[0].set_ylim(bottom=0)
        axs[1].axhline(1, color='k', lw=0.8, ls='--')
        axs[1].set_yscale('log')
        axs[1].set(xlabel='level', ylabel='one-step error: linear part / full model')
        for ax in axs:
            ax.set_xticks(range(L), [f'L{l}' for l in range(L)])
            ax.legend()
        fig.suptitle('Nonlinear part of the one-step update')
        fig.tight_layout()
        _save(fig, out, 'update_nonlinearity.png')

    if 'oe_size' in r:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for a, lab in enumerate(['grid-aligned shock', 'shock at 45°']):
            ax.plot(r['oe_size'][a], color=f'C{a}', label=lab)
        ax.axhline(1, color='k', lw=0.8, ls=':')
        ax.set_yscale('log')
        ax.set(xlabel='step', ylabel='log P change at the shock / density kick')
        ax.legend()
        fig.suptitle('Does a small kink along a moving shock grow?')
        _save(fig, out, 'odd_even.png')

    if 'jump_g' in r:
        jp = cfg['jump_probe']
        J = jp['jumps']
        fig, ax = plt.subplots(1, len(J), figsize=(4.5 * len(J), 4), sharey=True, squeeze=False)
        for a in range(len(J)):
            for c, C in enumerate(jp['courants']):
                ax[0, a].semilogx(jp['ratios'], r['jump_g'][a, :, c], ['-', '--', ':', '-.'][c % 4], marker='o',
                                  color=f'C{c}', label=f'Courant {C:g}')
            ax[0, a].axhline(1, color='grey', lw=0.8)
            ax[0, a].set(title=f'{J[a]} jump', xlabel='jump ratio')
        ax[0, 0].set_ylabel('wiggle growth per step g (> 1 grows)')
        ax[0, 0].legend()
        fig.tight_layout()
        _save(fig, out, 'jump_probe.png')


if __name__ == '__main__':
    import argparse
    import yaml
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/physics_tests.yaml')
    p.add_argument('--model', default=None, help='model config, overrides the one in --config')
    p.add_argument('--export-cases', default=None, help='write the initial states for a solver to this folder and stop')
    p.add_argument('--data', default=None, help='dataset config for the data-frame tests (symmetry, update '
                   'nonlinearity); results go to out_dir/<its folder name>/<label>/')
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.data:
        from evaluation.evaluate import data_name
        cfg = {**cfg, 'data': args.data, 'out_dir': os.path.join(cfg['out_dir'], data_name(args.data))}
    model_cfg = load_config(args.model or cfg['model'])
    ph = physics_of(model_cfg)
    if args.export_cases:
        cases = {}
        run(export_roller(args.export_cases, cases), ph, cfg)
        with open(os.path.join(args.export_cases, 'cases.yaml'), 'w') as fh:
            yaml.safe_dump({'N': ph['N'], 'L': ph['L'], 'dt': ph['dt'], 'gamma': ph['gamma'],
                            'bc': model_cfg['physics'].get('boundary_condition', 'outflow'), 'steps': cases}, fh)
        print(f'wrote {len(cases)} cases to', args.export_cases)
    else:
        import torch
        from evaluation.evaluate import load_model
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        runs = [(model_cfg['name'], model_cfg, None)] + [(e['label'], load_config(e['config']), e['dir'])
                                                          for e in cfg.get('precomputed') or []]
        for label, mc, folder in runs:
            ph_ = physics_of(mc)
            if folder is None:
                model = load_model(mc, device, cfg.get('weights'))
                r = run(model_roller(model, device, cfg.get('batch_size')), ph_, cfg, model, device)
            else:
                r = run(saved_roller(folder), ph_, cfg)
            out = os.path.join(cfg['out_dir'], label)
            os.makedirs(out, exist_ok=True)
            np.savez(os.path.join(out, 'physics.npz'), label=label, **r)
            make_figures(r, out, cfg)
            print('saved to', out)
