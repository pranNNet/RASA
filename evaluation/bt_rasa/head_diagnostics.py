'''
bt_rasa/head_diagnostics.py

Layer 4 of the evaluation suite: how the attention heads of a trained RASA v1.1 (RASA, RPA) or BT-RASA (BT-RASA, its
ablations, BT-RASA-base, LS-RASA) model do their work. BT-RASA: router heads are the folded router's, masks are
block-rounded. Conservative models: evaluation/conservative/attn_diagnostics.py, built on this file. One model step
per test frame, except the rollout tests. The effective stencil and its numbers come from
evaluation/jacobian_diagnostics.py (layer 3).

Without a level input (embed.level_input false) or with one level, the level swap of selectivity is skipped; with one
level, all of the level tests. Learned values (stencil_heads.values) get no derivatives.png.

Is the update self-similar across levels?
    scaling.png / .md      a cell's own taps told every level: does its change scale as Euler says? (1 = yes). With
                           scaling_reference: the solver's slope on the same test in each square (saved solver runs)
    selectivity.png        how much each head picks specific taps vs how much it changes with level. References:
                           a freshly initialised model of the same config (grey bands: range over its heads;
                           untrained_reference) and the heads of other seeds (faint markers; seed_runs). Head numbers
                           do not carry over between seeds, so seeds are compared by head group
    selfsim.png / .md      the same taps told every level: is 2^level x (J - I) the same operator? (transport part)
What role does each head play? (a head can do physics, numerics, both or neither)
    roles.png / .md        head groups switched off together (config knockout_groups): physics error increase and real
                           damping they add; per head and per group as a table with 90% intervals and a role label
    router_ablation.png    each router head knocked out three ways (zero, mean over cells, another cell's value:
                           resample; mean and resample folded router only), and with the later router layers frozen at
                           their clean change vs left free (the gap = later layers making up for it; McGrath et al.
                           2023). Stencil heads keep zero ablation (zero is their initial state)
    pruning.png / .md      stencil heads switched off one at a time, least important first: each Euler coefficient per
                           level and the one-step error vs heads removed; heads needed per coefficient and the effective
                           rank of the heads' stencils (Michel et al. 2019; Voita et al. 2019)
    coarse_gain.png        a head group's share of the update scaled by a gain on one level only (config coarse_gain):
                           that level's coefficient vs rollout L1 (does better coarse-level physics lower the error?)
    rollout_knockouts.png  head groups switched off for a whole rollout: L1 vs snapshot
    Models with stencil heads (RPA, BT-RASA), L0, smooth cells minus uniform ones (head_terms.py):
    terms.png                  % of each stencil head going to each Euler term (exact per-head split of the stencil)
    derivatives.png            % of each stencil head's input weight on each derivative
    terms_vs_derivatives.png   per head: top % in terms.png vs top % in derivatives.png

Results: out_dir/<model name>/heads.npz (--weights <file>: out_dir/<model name> (<file stem>)/).

Run from rasa/:  python -m evaluation.bt_rasa.head_diagnostics --config evaluation/configs/bt_rasa/head_diagnostics.yaml [--model experiments/bt_rasa/config.yaml] [--weights <file>]
'''
import os
import warnings
from contextlib import ExitStack, contextmanager

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from preprocess.data import load_config
from evaluation.evaluate import box_average, model_vars, evaluate_model
from evaluation.jacobian_diagnostics import (canonical, to_canonical, tap_grad, levels_and_masks, cell_taps, tap_offsets,
                                             ring_kernel, phase, expand, iter_frames, effective_stencil, stencil_numbers,
                                             physics_error, damping, _cat, boot, STYLE, _save, _slope,
                                             results_folder)
from evaluation import head_terms as ht
from model.stencil import CENTER, OFFSETS, gather_stencil

TYPES = ['shock', 'contact', 'smooth']
METHODS = ['zero', 'mean', 'resample']

# ------------------------------------------------ heads ------------------------------------------------
def head_groups(model):
    '''-> list of (group name, number of heads), in the order local_update returns the maps'''
    name = 'router' if hasattr(model, 'Router') else 'layer'
    g = [(f'{name} {a}', layer.mha.num_heads if hasattr(layer, 'mha') else layer.H)   # folded router: layer.H
         for a, layer in enumerate(ht.router_layers(model))]
    if hasattr(model, 'Heads'):
        g.append(('stencil', model.Heads.H))
    return g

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
        layer = ht.router_layers(model)[g]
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

def targeted_queries(Xs, n_per, high, low, rng, gather=gather_stencil):
    '''Label top-level cells shock / contact / smooth from the field, sample up to n_per of each,
    and take the nested cell under each at every finer level (2I, 2J at L1; 4I+1, 4J+1 at L0 ...).
    gather (X, M) -> (taps, (b, i, j)): the tap layout (default the 17 taps; cell_taps for the model's own)
    -> {type: (taps per level [list of [n, K, 4]], top-level velocity [n, 2])}'''
    top = len(Xs) - 1
    taps, (b, i, j) = gather(Xs[top], torch.ones_like(Xs[top][:, 0], dtype=torch.bool))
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
            tl, (bl, il, jl) = gather(Xs[l], M)                  # comes back in row-major order
            order = torch.searchsorted((bl * n + il) * n + jl, (bt * n + ii) * n + jj)
            per_level.append(tl[order])
        out[t] = (per_level, taps[pick, CENTER, 1:3])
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

def head_of(model, k):
    '''flat head index k -> (group index, group name, head index in the group)'''
    for g, (name, H) in enumerate(head_groups(model)):
        if k < H:
            return g, name, k
        k -= H
    raise IndexError(k)

@contextmanager
def router_ablation(model, k, method):
    '''Flat router head k knocked out, restored after. zero: head_off. mean / resample (folded router only): the head's
    output vector (its slice of W_O's input) replaced by its mean over the cells of the same call (one level) / by the
    output of a randomly chosen other cell, both held constant (no gradient through them)'''
    if method == 'zero':
        with head_off(model, k):
            yield
        return
    g, _, h = head_of(model, k)
    layer = ht.router_layers(model)[g]
    assert hasattr(layer, 'W_O'), 'mean and resample ablation: folded router only'
    sl = slice(h * layer.d_h, (h + 1) * layer.d_h)

    def pre(mod, args):
        v, o = args[0].clone(), args[0][:, sl].detach()
        v[:, sl] = o.mean(0, keepdim=True).expand_as(o) if method == 'mean' else o[torch.randperm(len(o), device=o.device)]
        return (v,)
    hook = layer.W_O.register_forward_pre_hook(pre)
    try:
        yield
    finally:
        hook.remove()

@contextmanager
def frozen_layers(model, first, run_clean):
    '''Router layers first, first + 1, ... keep their clean change (output - input of the layer): run_clean() is called
    once, without gradients, to record it in call order; every later call adds the recorded change to the layer's own
    input instead (replayed in the same order, so run the same calls as run_clean). Folded router only.'''
    layers = ht.router_layers(model)[first:]
    rec, pos, mode = [[] for _ in layers], [0] * len(layers), ['record']

    def make(i):
        def hook(mod, args, out):
            if mode[0] == 'record':
                rec[i].append((out[0] - args[0]).detach())
                return None
            d = rec[i][pos[i] % len(rec[i])]
            pos[i] += 1
            return (args[0] + d,) + tuple(out[1:])
        return hook
    hooks = [layer.register_forward_hook(make(i)) for i, layer in enumerate(layers)]
    try:
        with torch.no_grad():
            run_clean()
        mode[0] = 'replay'
        yield
    finally:
        for h in hooks:
            h.remove()

@contextmanager
def level_gain(model, level, idx, gain):
    '''local_update at one level returns x + (gain - 1) (x - x with heads idx off): those heads' share of the update
    scaled by gain, at that level only. For rollouts (no gradients); the stencil under a gain is
    gain J - (gain - 1) J_off (coarse_gain).'''
    orig = model.local_update

    def patched(taps, l, *a, **kw):
        x, W = orig(taps, l, *a, **kw)
        if l != level or gain == 1:
            return x, W
        with heads_off(model, idx):
            x0 = orig(taps, l, *a, **kw)[0]
        return x + (gain - 1) * (x - x0), W
    model.local_update = patched
    try:
        yield
    finally:
        del model.local_update

def smooth_cells(model, Xs, Ms, cfg, rng):
    '''-> per level: (taps, phase) of up to n_cells sampled smooth cells (None if none)'''
    out = []
    for l in range(len(Xs)):
        taps, (_, ti, tj) = cell_taps(model, Xs[l], Ms[l])
        if len(taps):
            pick = torch.as_tensor(rng.choice(len(taps), min(cfg['n_cells'], len(taps)), replace=False), device=taps.device)
            taps, ti, tj = taps[pick], ti[pick], tj[pick]
        sm = (tap_grad(taps, 0) < cfg['smooth_max']) & (tap_grad(taps, 3) < cfg['smooth_max']) if len(taps) else None
        out.append((taps[sm], phase(model, ti[sm], tj[sm])) if sm is not None and sm.any() else None)
    return out

def stencil_tools(model):
    '''-> J_of(taps, phase, level) on the offsets the numbers are taken on, num(J, taps, level)'''
    to, ker = tap_offsets(model), ring_kernel(model)
    offs = to if ker is None else ker[0]
    center = offs.tolist().index([0, 0])
    J_of = lambda t, p, l: expand(effective_stencil(model, t, l), ker, p)
    num = lambda J, t, l: stencil_numbers(J, t, l, model, offs, center, tap_center=CENTER,
                                          with_amplification=False)   # no head figure uses it
    return J_of, num

def one_step_error(model, X, true_next, R):
    '''-> error of the model's next frame vs the truth (mean |model variables|, at resolution R)'''
    g, sc = model.gamma, model.cfg['physics']['scale']
    mv_true = model_vars(box_average(true_next, R, g), sc, g)
    return np.abs(model_vars(box_average((X + model(X))[0].double().cpu().numpy(), R, g), sc, g) - mv_true).mean()

# ------------------------------------------------ router ablation, pruning ------------------------------------------------
@torch.no_grad()
def router_ablations(model, frames, cfg, ev):
    '''-> abl_physics, abl_damping, abl_importance [F, router heads, METHODS, 2 (later layers free | frozen)]: physics
    error increase, real damping the head adds (upwind units), importance (one-step error / normal - 1), smooth cells
    of all levels. NaN where not run (mean, resample and frozen: folded router only; frozen: not for the last layer).'''
    groups = [(nm, H) for nm, H in head_groups(model) if nm != 'stencil']
    nR, nL = sum(H for _, H in groups), len(groups)
    layer_of = [q for q, (_, H) in enumerate(groups) for _ in range(H)]
    folded = hasattr(ht.router_layers(model)[0], 'W_O')
    J_of, num = stencil_tools(model)
    rng = np.random.default_rng(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    out = []
    for n, f, X, true_next in frames:
        Xs, Ms = levels_and_masks(model, X)
        cells = [(t, p, l) for l, c in enumerate(smooth_cells(model, Xs, Ms, cfg, rng)) if c is not None for t, p in [c]]
        err = lambda: one_step_error(model, X, true_next, ev['score_res'])
        d0, e0 = _cat([{**num(J_of(t, p, l), t, l)} for t, p, l in cells]) if cells else None, err()
        res = np.full((3, nR, len(METHODS), 2), np.nan)
        for k in range(nR):
            for mi, meth in enumerate(METHODS):
                for fz in (0, 1):
                    if ((meth != 'zero' or fz) and not folded) or (fz and layer_of[k] == nL - 1):
                        continue

                    def ablated(run_clean, measure):
                        with ExitStack() as st:
                            if fz:
                                st.enter_context(frozen_layers(model, layer_of[k] + 1, run_clean))
                            st.enter_context(router_ablation(model, k, meth))
                            return measure()
                    if d0 is not None:
                        d = _cat([ablated(lambda: model.local_update(t, l), lambda: num(J_of(t, p, l), t, l))
                                  for t, p, l in cells])
                        res[0, k, mi, fz] = physics_error(d) - physics_error(d0)
                        res[1, k, mi, fz] = np.nanmean(damping(d0) - damping(d))
                    res[2, k, mi, fz] = ablated(lambda: model(X), err) / e0 - 1
        out.append(res)
    out = np.array(out)
    return {'abl_physics': out[:, 0], 'abl_damping': out[:, 1], 'abl_importance': out[:, 2],
            'abl_methods': np.array(METHODS)}

PRUNE_KEYS = ['transport', 'force', 'sound', 'damping']

@torch.no_grad()
def pruning(model, frames, cfg, ev, order):
    '''Stencil heads switched off one at a time in order (flat head indices, least important first) -> prune_order,
    prune_{transport, force, sound, damping} [H + 1, L] (after n heads off, per level: slope of the model's density
    advection speed vs |u|, slope of the pressure coefficient vs Euler's, median sound speed / Euler, mean real damping
    in upwind units), prune_error [H + 1] (one-step error / the full model's - 1)'''
    L = model.cfg['refine']['n_levels']
    J_of, num = stencil_tools(model)
    rng = np.random.default_rng(cfg['seed'])
    acc = [[[] for _ in range(L)] for _ in range(len(order) + 1)]
    errs = []
    for n_, f, X, true_next in frames:
        Xs, Ms = levels_and_masks(model, X)
        cells = smooth_cells(model, Xs, Ms, cfg, rng)
        row = []
        for n in range(len(order) + 1):
            with heads_off(model, order[:n]):
                for l, c in enumerate(cells):
                    if c is not None:
                        acc[n][l].append(num(J_of(c[0], c[1], l), c[0], l))
                row.append(one_step_error(model, X, true_next, ev['score_res']))
        errs.append(np.array(row) / row[0] - 1)
    r = {f'prune_{k}': np.full((len(order) + 1, L), np.nan) for k in PRUNE_KEYS}
    for n in range(len(order) + 1):
        for l in range(L):
            if acc[n][l]:
                d = _cat(acc[n][l])
                r['prune_transport'][n, l] = _slope(d['u'], d['speed_rho'])
                r['prune_force'][n, l] = _slope(d['force_true'], d['force'])
                r['prune_sound'][n, l] = np.nanmedian(d['sound_ratio'])
                r['prune_damping'][n, l] = np.nanmean(damping(d))
    r['prune_error'] = np.nanmean(errs, 0)
    r['prune_order'] = np.array(order)
    return r

# ------------------------------------------------ coarse-level gain, rollout knockouts ------------------------------------------------
def short_ev(ev, block):
    '''eval config for a short rollout: block['samples'] samples, block['steps'] snapshots, no spectra'''
    return {**ev, 'samples': block['samples'], 'steps': block['steps'], 'spectrum': None}

def rollout_l1(model, data_cfg, ev, device):
    '''-> mean L1 per snapshot [T] (over samples and variables) and its mean over the rollout'''
    l1 = np.nanmean(evaluate_model(model, model.cfg, data_cfg, ev, device)['l1'], axis=(0, 2))
    return l1, np.nanmean(l1)

def coarse_gain(model, frames, cfg, ev, ko, data_cfg, device):
    '''For each head group in cfg['coarse_gain']['groups'] (knockout_groups labels) and gain g: the group's share of the
    update scaled by g at one level. -> cg_labels [G], cg_gains [n], cg_sound, cg_damping [G, n] (median sound speed /
    Euler, mean real damping in upwind units, smooth cells of that level, stencil g J - (g - 1) J_off),
    cg_l1 [G, n] (rollout L1, mean over snapshots)'''
    cg = cfg['coarse_gain']
    lv, gains = cg['level'], cg['gains']
    labels = [lab for lab in cg['groups'] if lab in ko]
    J_of, num = stencil_tools(model)
    rng = np.random.default_rng(cfg['seed'])
    snd, dmp = np.full((len(labels), len(gains)), np.nan), np.full((len(labels), len(gains)), np.nan)
    cells = []
    for n, f, X, _ in frames:
        Xs, Ms = levels_and_masks(model, X)
        c = smooth_cells(model, Xs, Ms, cfg, rng)[lv]
        if c is not None:
            cells.append(c)
    for a, lab in enumerate(labels):
        if cells:
            Jf = [J_of(t, p, lv) for t, p in cells]
            with heads_off(model, ko[lab]):
                Jo = [J_of(t, p, lv) for t, p in cells]
            for b, g in enumerate(gains):
                d = _cat([num(g * jf - (g - 1) * jo, t, lv) for jf, jo, (t, p) in zip(Jf, Jo, cells)])
                snd[a, b], dmp[a, b] = np.nanmedian(d['sound_ratio']), np.nanmean(damping(d))
    l1 = np.full((len(labels), len(gains)), np.nan)
    for a, lab in enumerate(labels):
        for b, g in enumerate(gains):
            with level_gain(model, lv, ko[lab], g):
                l1[a, b] = rollout_l1(model, data_cfg, short_ev(ev, cg), device)[1]
    return {'cg_labels': np.array(labels), 'cg_gains': np.array(gains), 'cg_level': np.array(lv),
            'cg_sound': snd, 'cg_damping': dmp, 'cg_l1': l1}

def rollout_knockouts(model, ko, rk, data_cfg, ev, device):
    '''-> rk_labels [G + 1] ('all heads on' first), rk_l1 [G + 1, T] (mean L1 per snapshot, over samples and variables)'''
    labels = ['all heads on'] + [lab for lab in rk['groups'] if lab in ko]
    rows = []
    for lab in labels:
        with heads_off(model, ko.get(lab, [])):
            rows.append(rollout_l1(model, data_cfg, short_ev(ev, rk), device)[0])
    return {'rk_labels': np.array(labels), 'rk_l1': np.array(rows)}

def scaling_reference(path, sc, g, smooth_max):
    '''Saved solver runs for the scaling test (npz): X0 [F, 4, n, n] raw frames, X1 [F, S, 4, n, n] raw one model step
    later, run with the frame's cells taken as 2^s dx (s = 0 .. L-1). -> scaling_solver [L, L, 4]: best-fit slope of
    the change at cell size 2^l2 vs 2^(l - l2) times the change at 2^l (1 = self-similar), smooth cells'''
    d = np.load(path)
    Y0, Y1 = model_vars(d['X0'].astype(np.float64), sc, g), model_vars(d['X1'].astype(np.float64), sc, g)
    grad = lambda c: np.hypot(*np.gradient(Y0[:, c], axis=(1, 2)))
    m = ((grad(0) < smooth_max) & (grad(3) < smooth_max))[:, None]   # [F, 1, n, n]
    D = Y1 - Y0[:, None]
    L = D.shape[1]
    out = np.full((L, L, 4), np.nan)
    for l in range(L):
        for l2 in range(L):
            e, a = 2.0 ** (l - l2) * D[:, l] * m, D[:, l2] * m
            out[l, l2] = (e * a).sum((0, 2, 3)) / (e * e).sum((0, 2, 3))
    return {'scaling_solver': out}

# ------------------------------------------------ run ------------------------------------------------
@torch.no_grad()
def run(model, frames, cfg, ev, full=True, ko_groups=None):
    '''-> dict of numpy arrays. full=False: only the level dependence and selectivity.
    ko_groups: {label: flat head indices} switched off together (from knockout_indices)'''
    ko_groups = ko_groups or {}
    L = model.cfg['refine']['n_levels']
    groups = head_groups(model)
    K = sum(H for _, H in groups)
    rng = np.random.default_rng(cfg['seed'])
    pf = {k: [] for k in ['level_dependence', 'selectivity', 'importance', 'physics', 'damping', 'sound']}
    gk = {k: [] for k in ['importance', 'physics', 'damping', 'sound']}    # group knockouts [frames, groups]
    pat = {'smooth': []}
    to, ker = tap_offsets(model), ring_kernel(model)
    offs = to if ker is None else ker[0]
    center, neg = offs.tolist().index([0, 0]), neg_index(offs)
    level_input = (model.cfg.get('embed') or {}).get('level_input', True)
    J_of, num = stencil_tools(model)
    gather = lambda X_, M_: cell_taps(model, X_, M_)
    ss = selfsim_new(L, len(offs))
    split = full and ht.has_stencil_heads(model)                       # terms: models with stencil heads, L0
    h3_terms, h3_maps, h3_n, gram = 0, 0, 0, 0
    sc_num, sc_den = np.zeros((L, L, 2, 4)), np.zeros((L, L, 2, 4))   # [from level, run as, smooth|shock, var]

    for fi, (n, f, X, true_next) in enumerate(frames):
        Xs, Ms = levels_and_masks(model, X)
        ld, ld_n, sel, sel_n, on, off = np.zeros(K), 0, np.zeros(K), 0, [], [[] for _ in range(K)]
        off_g = [[] for _ in ko_groups]
        for l in range(L):
            taps, (_, ti, tj) = cell_taps(model, Xs[l], Ms[l])
            if len(taps) == 0:
                continue
            pick = torch.as_tensor(rng.choice(len(taps), min(cfg['n_cells'], len(taps)), replace=False), device=taps.device)
            taps, ph = taps[pick], phase(model, ti[pick], tj[pick])

            # attention change when the cell is told another level
            A = run_level(model, taps, l)[1]
            sel += (A - 1 / A.shape[-1]).abs().sum(-1).mean(0).cpu().numpy()   # distance from equal weights (0 = flat)
            sel_n += 1
            for l2 in range(L if level_input else 0):                  # no level input: nothing to swap
                if l2 != l:
                    ld += (run_level(model, taps, l, swap_to=l2)[1] - A).abs().sum(-1).mean(0).cpu().numpy()
                    ld_n += 1
            if not full:
                continue

            # scaling test: this level's cells, unchanged, run as every level
            sm = (tap_grad(taps, 0) < cfg['smooth_max']) & (tap_grad(taps, 3) < cfg['smooth_max'])
            n_, d_ = scaling_sums(model, taps, l, L, [sm, tap_grad(taps, 3) > ev['shock']['threshold']])
            sc_num[l] += n_
            sc_den[l] += d_

            # effective stencil of smooth cells, with all heads and with each head off
            if not sm.any():
                continue
            ts, phs = taps[sm], ph[sm]
            J0 = J_of(ts, phs, l)
            on.append(num(J0, ts, l))
            for k in range(K):
                with head_off(model, k):
                    off[k].append(num(J_of(ts, phs, l), ts, l))
            for q, idx in enumerate(ko_groups.values()):
                with heads_off(model, idx):
                    off_g[q].append(num(J_of(ts, phs, l), ts, l))

            # operator self-similarity (and terms at L0): smooth cells minus exactly uniform ones
            mv = torch.stack([tap_grad(ts, c) for c in range(4)], 1).amax(1) > cfg.get('uniform_max', 1e-6)
            if not mv.any():
                continue
            tm, phm = ts[mv], phs[mv]
            vel = tm[:, CENTER, 1:3]
            perm = canonical(vel, offs)
            selfsim_add(ss, [split_parts(change_stencil(J0[mv] if l2 == l else J_of(tm, phm, l2), l2, center), neg)
                             for l2 in range(L)], l, vel, perm)
            if split and l == 0:                                       # rings: each tap at its centroid (terms use first moments only)
                o_t = to if ker is None else ker[1].to(tm)[phm] @ ker[0].to(tm).float()
                D = ht.split_stencil(model, tm, l)
                nR = ht.n_router(model)
                h3_terms = h3_terms + ht.terms(D, tm, l, model, o_t).sum(1).cpu().numpy()
                S = D[nR:nR + model.Heads.H].flatten(1).double()       # [stencil heads, cells x 4 x K x 4]
                gram = gram + (S @ S.T).cpu().numpy()                  # effective rank of the heads' stencils
                if getattr(model, 'values', 'payload') == 'payload':   # learned values: l . d reads no fixed derivative
                    h3_maps = h3_maps + ht.to_flow_frame(ht.maps(model, tm, l)[0], vel).sum(0).cpu().numpy()
                h3_n += len(tm)
        pf['level_dependence'].append(ld / ld_n if ld_n else np.full(K, np.nan))   # NaN: one level or no level input
        pf['selectivity'].append(sel / max(sel_n, 1))
        if not full:
            continue

        if on:
            d = _cat(on)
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
        err = lambda: one_step_error(model, X, true_next, ev['score_res'])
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
        for t, (per_level, vel) in targeted_queries(Xs, cfg['n_per_type'], ev['shock']['threshold'],
                                                    cfg['smooth_max'], rng, gather).items():
            if t in pat:
                perm = canonical(vel, to)
                pat[t].append(torch.stack([to_canonical(run_level(model, tl, l)[1], perm)
                                           for l, tl in enumerate(per_level)], 1).cpu().numpy())   # [n, L, heads, taps]

    r = {'head_names': np.array([f'{nm} h{h}' for nm, H in groups for h in range(H)]),
         'head_group': np.array([q for q, (_, H) in enumerate(groups) for _ in range(H)]),
         'group_names': np.array([nm for nm, _ in groups]),
         'cell_size': np.array([2 ** l * model.Encoder.dx for l in range(L)]), 'n_taps': np.array(len(to))}
    r.update({f'pf_{k}': np.array(v) for k, v in pf.items() if v})
    if full and ko_groups:
        r['ko_labels'] = np.array(list(ko_groups))
        r.update({f'gk_{k}': np.array(v) for k, v in gk.items()})
    if full:
        if L > 1:                                                      # compares levels
            with np.errstate(invalid='ignore', divide='ignore'):
                r['scaling_slope'] = sc_num / sc_den                   # [from, run as, smooth|shock, var]
            r['scaling_den'] = sc_den
            r.update(selfsim_result(ss, offs))
        for t, v in pat.items():
            r[f'pat_{t}'] = np.concatenate(v) if v else np.zeros((0, L, K, len(to)))
        if h3_n:
            r['h3_terms'] = h3_terms / h3_n                             # [readers, 6] mean term value per reader, L0
            r['head_gram'] = gram                                      # [stencil heads, stencil heads]
            if not np.isscalar(h3_maps):
                r['h3_maps'] = h3_maps / h3_n                           # [stencil heads, 4, 12] mean r l^T, flow frame
            r['h3_n_router'] = np.array(ht.n_router(model))
    return r

def untrained_reference(model_cfg, frames, cfg, ev, device, run_fn=None):
    '''selectivity and level dependence of a freshly initialised model of the same config (seed cfg['seed'])
    -> ref_selectivity, ref_level_dependence [F, heads]. run_fn: the run to use (default this file's run)'''
    from train.trainloop import MODELS
    torch.manual_seed(cfg['seed'])
    ref = MODELS[model_cfg['type']](model_cfg).to(device).eval()
    rr = (run_fn or run)(ref, frames, cfg, ev, full=False)
    return {'ref_selectivity': rr['pf_selectivity'], 'ref_level_dependence': rr['pf_level_dependence']}

def seed_spread(folders, name='heads.npz'):
    '''results file name (heads.npz) in the result folders of other seeds of the same model -> seed_selectivity, seed_level_dependence, seed_group [heads of all
    seeds] (mean over frames). Head numbers do not carry over between seeds, so heads are compared by group only.'''
    s, d, g = [], [], []
    for f in folders:
        path = os.path.join(f, name)
        if not os.path.exists(path):
            print('seed run skipped (no file', path + ')')
            continue
        with np.load(path) as r, warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            s.append(np.nanmean(r['pf_selectivity'], 0))
            d.append(np.nanmean(r['pf_level_dependence'], 0))
            g.append(r['head_group'])
    return {'seed_selectivity': np.concatenate(s), 'seed_level_dependence': np.concatenate(d),
            'seed_group': np.concatenate(g)} if s else {}

def stencil_order(r):
    '''flat indices of the stencil heads, least important first (mean importance over frames)'''
    k = np.flatnonzero(np.array([n.startswith('stencil') for n in r['head_names']]))
    return [int(x) for x in k[np.argsort(np.nanmean(r['pf_importance'][:, k], 0))]]

# ------------------------------------------------ figures ------------------------------------------------
def make_figures(r, out, cfg, term_groups=None):
    '''term_groups: {label: short head names (S0, ...)} for the terms.png brackets (config term_groups[model name])'''
    with plt.rc_context(STYLE):
        _make_figures(r, out, cfg, term_groups)

def _make_figures(r, out, cfg, term_groups=None):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(cfg['seed'])
    names = r['head_names']
    short = np.array([short_name(n) for n in names])
    L = len(r['cell_size'])

    # ---- levels ----
    if 'scaling_slope' in r:
        with warnings.catch_warnings():                                 # levels with no cells: NaN
            warnings.simplefilter('ignore', RuntimeWarning)
            mm = np.nanmean(r['scaling_slope'][:, :, 0], -1)            # smooth cells, mean over the 4 variables
        mm[(r['scaling_den'][:, :, 0] == 0).all(-1)] = np.nan
        ss_ = r['scaling_solver'].mean(-1) if 'scaling_solver' in r else None   # mean over the 4 variables
        fig, ax = plt.subplots(figsize=(4.8, 4))
        show = mm.copy()
        np.fill_diagonal(show, np.nan)                                  # own level: 1 by definition, greyed out
        ax.set_facecolor('0.9')
        im = ax.imshow(show, cmap='RdBu_r', vmin=0, vmax=2)
        for i in range(L):
            for j in range(L):
                t = '1 (own level)' if i == j else ('no cells' if not np.isfinite(mm[i, j]) else f'{mm[i, j]:.2f}')
                if i != j and ss_ is not None:
                    t += f'\n(solver {ss_[i, j]:.2f})'
                ax.text(j, i, t, ha='center', va='center', fontsize=9, color='0.4' if i == j else 'k')
        ax.set_xticks(range(L), [f'run as L{l}' for l in range(L)])
        ax.set_yticks(range(L), [f'cells from L{l}' for l in range(L)])
        fig.colorbar(im, ax=ax, shrink=0.8, label='slope (1 = self-similar)')
        fig.suptitle('Does the update scale with cell size\nthe way Euler says? (smooth cells)')
        _save(fig, out, 'scaling.png')
        with open(os.path.join(out, 'scaling.md'), 'w') as fh:
            lines = ['# Scaling test: slope per variable (1 = self-similar)', '',
                     '| cells | from | run as | log rho | u | v | log P |', '|---|---|---|---|---|---|---|']
            for q, t in enumerate(['smooth', 'shock']):
                for i in range(L):
                    for j in range(L):
                        if i != j:
                            lines.append(f'| {t} | L{i} | L{j} | ' + ' | '.join(f'{v:.2f}' for v in
                                                                              r['scaling_slope'][i, j, q]) + ' |')
            fh.write('\n'.join(lines) + '\n')

    if 'selfsim_mean' in r:
        _selfsim_figure(r['selfsim_mean'], r['selfsim_offsets'], L, os.path.join(out, 'selfsim.png'))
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
        with open(os.path.join(out, 'selfsim.md'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')

    with warnings.catch_warnings():                                     # no level input / one level: all NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        sl, ld = np.nanmean(r['pf_selectivity'], 0), np.nanmean(r['pf_level_dependence'], 0)
    if np.isfinite(ld).any():                                           # NaN: one level or no level input
        fig, ax = plt.subplots(figsize=(5.6, 4.4))
        if 'ref_selectivity' in r:                                      # untrained model: range over its heads
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                rs, rd = np.nanmean(r['ref_selectivity'], 0), np.nanmean(r['ref_level_dependence'], 0)
            ax.axvspan(np.nanmin(rs), np.nanmax(rs), color='0.88', zorder=0, label='untrained model (range over heads)')
            if np.isfinite(rd).any():
                ax.axhspan(np.nanmin(rd), np.nanmax(rd), color='0.88', zorder=0)
        if 'seed_selectivity' in r:                                     # other seeds: heads by group only
            for g in range(len(r['group_names'])):
                k = r['seed_group'] == g
                ax.scatter(r['seed_selectivity'][k], r['seed_level_dependence'][k], color=f'C{g}', alpha=0.35, s=14,
                           lw=0, zorder=2, label='other seeds (same colours)' if g == 0 else None)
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
        nt = int(r.get('n_taps', 17))
        ax.set_xlabel(f'selectivity: how far from equal weight on all {nt} taps\n(0 = equal, {2 * (1 - 1 / nt):.1f} = all on one tap)')
        ax.set_ylabel('attention change when told another level\n(0 = none, 2 = completely different)')
        ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
        fig.suptitle('Which heads pick specific taps,\nand keep the same choice at every level?')
        _save(fig, out, 'selectivity.png')

    # ---- head roles ----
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

        # head groups switched off together (config knockout_groups): what breaks, and how damping changes
        if G is not None:
            labs, y = [str(x) for x in r['ko_labels']], np.arange(len(r['ko_labels']))
            fig, axs = plt.subplots(1, 2, figsize=(8, 0.6 * len(labs) + 1.6), sharey=True)
            for ax, k, xl in [(axs[0], 'physics', 'increase in physics error\nwhen switched off'),
                              (axs[1], 'damping', 'real damping the heads add\n(upwind units; < 0 = more damping without them)')]:
                m, lo, hi = G[k]
                ax.barh(y, m, xerr=[m - lo, hi - m], color='0.6', capsize=3)
                ax.axvline(0, color='k', lw=0.8)
                ax.set_xlabel(xl)
            axs[0].set_yticks(y, labs)
            axs[0].invert_yaxis()
            fig.suptitle('What breaks when a group of heads is switched off?')
            _save(fig, out, 'roles.png')

        lines = ['# Head roles', '',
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
        with open(os.path.join(out, 'roles.md'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')

    _terms_figures(r, out, cfg, term_groups)

    # ---- ablation method ----
    if 'abl_importance' in r:
        nR = r['abl_importance'].shape[1]
        rn = short[:nR]
        x = np.arange(nR)
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        for ax, key, lab in [(axs[0], 'abl_importance', 'one-step error / normal − 1'),
                             (axs[1], 'abl_physics', 'increase in physics error')]:
            with warnings.catch_warnings():                             # runs not made: NaN
                warnings.simplefilter('ignore', RuntimeWarning)
                v = np.nanmean(r[key], 0)                              # [heads, methods, free|frozen]
            for mi, meth in enumerate(r['abl_methods']):
                for fz, (face, ls) in enumerate([('full', '-'), ('none', ':')]):
                    if np.isfinite(v[:, mi, fz]).any():
                        ax.plot(x + (mi - 1) * 0.18, v[:, mi, fz], 'osD'[mi], ls='', color=f'C{mi}',
                                mfc=None if fz == 0 else 'none',
                                label=f'{meth}' + (', later layers frozen' if fz else ''))
            ax.axhline(0, color='k', lw=0.8)
            ax.set_xticks(x, rn)
            ax.set(xlabel='router head', ylabel=lab)
        axs[0].legend(fontsize=7)
        fig.suptitle('Router heads knocked out three ways (mean over frames)')
        fig.tight_layout()
        _save(fig, out, 'router_ablation.png')

    # ---- pruning ----
    if 'prune_order' in r:
        H = len(r['prune_order'])
        n = np.arange(H + 1)
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        for j, (key, lab) in enumerate([('transport', 'density advection speed / |u|'),
                                        ('force', 'pressure coefficient / Euler'), ('sound', 'sound speed / Euler')]):
            for l in range(L):
                axs[0].plot(n, r[f'prune_{key}'][:, l], ['-', '--', ':', '-.'][l % 4], color=f'C{j}',
                            label=lab if l == 0 else None)
        for l in range(L):
            axs[0].plot([], [], ['-', '--', ':', '-.'][l % 4], color='0.4', label=f'L{l}')
        axs[0].axhline(1, color='k', lw=0.8)
        axs[0].set(xlabel='stencil heads switched off (least important first)', ylabel='coefficient / Euler')
        axs[0].legend(fontsize=7)
        axs[1].plot(n, r['prune_error'], 'o-', color='k')
        axs[1].set(xlabel='stencil heads switched off (least important first)',
                   ylabel='one-step error / full model − 1')
        fig.suptitle('How many stencil heads does each Euler term need?')
        fig.tight_layout()
        _save(fig, out, 'pruning.png')
        tol = cfg.get('pruning', {}).get('tol', 0.1)
        lines = ['# Pruning', '', f'Heads needed: fewest stencil heads kept (least important switched off first) with the '
                 f'coefficient still within {tol:g} (relative) of the full model at every earlier step.', '',
                 '| coefficient | ' + ' | '.join(f'L{l}' for l in range(L)) + ' |', '|---|' + '---|' * L]
        for key in PRUNE_KEYS:
            v, row = r[f'prune_{key}'], []
            for l in range(L):
                ok = np.abs(v[:, l] - v[0, l]) <= tol * np.abs(v[0, l])
                row.append(str(H - (np.argmin(ok) - 1 if not ok.all() else H)) if np.isfinite(v[0, l]) else '–')
            lines.append(f'| {key} | ' + ' | '.join(row) + ' |')
        if 'head_gram' in r:
            ev_ = np.clip(np.linalg.eigvalsh(r['head_gram']), 0, None) ** 0.5   # singular values
            p = ev_ / ev_.sum()
            lines += ['', f'Effective rank of the stencil heads\' stencils (L0, exp of the entropy of the normalised '
                      f'singular values; {H} heads): {np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()):.1f}']
        with open(os.path.join(out, 'pruning.md'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')

    # ---- coarse-level gain ----
    if 'cg_l1' in r and len(r['cg_labels']):
        key = cfg['coarse_gain'].get('coefficient', 'sound')
        lab = {'sound': 'sound speed / Euler', 'damping': 'real damping (upwind units)'}[key]
        fig, ax = plt.subplots(figsize=(5, 4))
        for a, name in enumerate(r['cg_labels']):
            xv, yv = r[f'cg_{key}'][a], r['cg_l1'][a]
            ax.plot(xv, yv, 'o-', color=f'C{a}', label=str(name))
            for g, x_, y_ in zip(r['cg_gains'], xv, yv):
                ax.annotate(f'×{g:g}', (x_, y_), xytext=(3, 3), textcoords='offset points', fontsize=7)
        ax.set(xlabel=f'L{int(r["cg_level"])} {lab}', ylabel='rollout L1 (mean over snapshots)')
        ax.legend()
        fig.suptitle(f'Heads scaled on L{int(r["cg_level"])} only: does better coarse physics lower the error?')
        _save(fig, out, 'coarse_gain.png')

    # ---- rollout knockouts ----
    if 'rk_l1' in r:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        for a, name in enumerate(r['rk_labels']):
            ax.plot(np.arange(1, r['rk_l1'].shape[1] + 1), r['rk_l1'][a], '-', color='k' if a == 0 else f'C{a - 1}',
                    label=str(name))
        ax.set(xlabel='snapshot', ylabel='L1 (mean over samples and variables)')
        ax.legend()
        fig.suptitle('Heads switched off for the whole rollout')
        _save(fig, out, 'rollout_knockouts.png')

def _selfsim_figure(mean, o, L, path):
    '''mean [told, pair, n] at offsets o [n, 2] -> rows = told L0 .. L(L-1);
    columns = SELFSIM_PAIRS. Grid squares that are not taps stay blank.'''
    R = int(np.abs(o).max())
    rows = [mean[l2] for l2 in range(L)]
    labels = [f'told L{l2}' for l2 in range(L)]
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

def _terms_figures(r, out, cfg, term_groups):
    if 'h3_terms' in r:                                                 # models with stencil heads, L0
        nR = int(r['h3_n_router'])
        nS = len(r['h3_terms']) - nR - 3                                # readers: router heads, stencil heads, query, scale, centre
        maps_ = 'h3_maps' in r                                          # no maps for learned values
        with np.errstate(invalid='ignore', divide='ignore'):
            v = (r['h3_terms'] / r['h3_terms'].sum(0, keepdims=True))[nR:nR + nS]   # share of the model total, signed
            P1 = 100 * np.abs(v) / np.abs(v).sum(1, keepdims=True)
            if maps_:
                w = (r['h3_maps'] ** 2).sum(1)                          # [heads, 12] squared weight per input channel
                P2 = 100 * np.stack([w[:, idx].sum(1) for _, idx in ht.DERIVS], 1) / w.sum(1, keepdims=True)
        groups = [(lab, [int(h[1:]) for h in hs if h[1:].isdigit() and int(h[1:]) < nS])
                  for lab, hs in (term_groups or {}).items()]
        groups = [(lab, hs) for lab, hs in groups if hs]
        rest = [h for h in range(nS) if all(h not in hs for _, hs in groups)]
        groups += [('', rest)] if rest else []
        order = [h for _, hs in groups for h in hs]
        lines_on = cfg.get('h3_lines', False)
        # terms.png brackets: heads grouped by the Euler term family they contribute to most, relative to an even
        # spread over the 6 terms (> 1.5x even, a guess; else 'mixed')
        fams = [('advection', [0, 1, 2]), ('pressure force', [3]), ('compression\n(∇·u)', [4, 5])]
        ratio = np.nan_to_num(np.stack([P1[:, idx].sum(1) / (100 * len(idx) / 6) for _, idx in fams], 1))
        best, mixed = ratio.argmax(1), ratio.max(1) < 1.5
        tgroups = [(lab, [h for h in order if best[h] == k and not mixed[h]]) for k, (lab, _) in enumerate(fams)] \
            + [('mixed', [h for h in order if mixed[h]])]
        tgroups = [(lab, hs) for lab, hs in tgroups if hs]
        _per_head(P1, v >= 0, ht.TERM_LABELS, 'How much of each head goes to each Euler term?',
                  "% of the head's contribution", 100 / 6, os.path.join(out, 'terms.png'),
                  [h for _, hs in tgroups for h in hs], tgroups, lines_on)
        if not maps_:
            return
        _per_head(P2, np.ones_like(P2, bool), [d for d, _ in ht.DERIVS], 'How much of each head goes to each derivative?',
                  "% of the head's input weight", 100 / len(ht.DERIVS), os.path.join(out, 'derivatives.png'),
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
        fig.savefig(os.path.join(out, 'terms_vs_derivatives.png'), dpi=200)
        plt.close(fig)


if __name__ == '__main__':
    import argparse
    from evaluation.evaluate import load_model
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/bt_rasa/head_diagnostics.yaml')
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
    kg = cfg.get('knockout_groups') or {}
    ko = knockout_indices(model, kg.get(model_cfg['name'], kg.get('default')))   # default: runs without their own entry
    r = run(model, frames(), cfg, ev, ko_groups=ko)
    if cfg.get('untrained_reference'):
        r.update(untrained_reference(model_cfg, frames(), cfg, ev, device))
    r.update(seed_spread((cfg.get('seed_runs') or {}).get(model_cfg['name'], [])))
    if cfg.get('router_ablation'):
        r.update(router_ablations(model, frames(), cfg, ev))
    if cfg.get('pruning') and ht.has_stencil_heads(model):
        r.update(pruning(model, frames(), cfg, ev, stencil_order(r)))
    if cfg.get('coarse_gain'):
        r.update(coarse_gain(model, frames(), cfg, ev, ko, data_cfg, device))
    if cfg.get('rollout_knockouts'):
        r.update(rollout_knockouts(model, ko, cfg['rollout_knockouts'], data_cfg, ev, device))
    if cfg.get('scaling_reference'):
        r.update(scaling_reference(cfg['scaling_reference'], model_cfg['physics']['scale'], model.gamma, cfg['smooth_max']))
    out = results_folder(cfg['out_dir'], model_cfg['name'], args.weights)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'heads.npz'), **r)
    make_figures(r, out, cfg, (cfg.get('term_groups') or {}).get(model_cfg['name']))
    print('saved to', out)
