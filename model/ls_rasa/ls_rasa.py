'''
ls_rasa.py

LS-RASA: BT-RASA with
- ring stencil: 33 taps, own-level 3 x 3 plus rings of 8 at 2s, 4s, 8s read from the level averaged
  by 2, 4, 8 (context arrays), bilinear at the exact point (model/stencil.py gather_rings)
- variable step: one call covers k snapshots, dt = k * config dt (the query's Courant input sees it)
- large-step masks: each refined region grown by ceil(max Courant number) cells before rounding to blocks
- redo: per-block check and redo with substeps (inference only, redo.enabled)
- per-block subcycling (step.subcycle): level l steps 2^l dt, so one call covers 2^(M-1) k snapshots
Payload, encoder, tap lift, folded router, stencil heads, tiles and level consistency are BT-RASA's.
Ring x step ablation switches (defaults = the trained LS-RASA):
  stencil.ring_spacing   rings of 8 taps at these spacings (default [2, 4, 8]; [] = no rings)
  stencil.own_taps       own-level taps, 9 (3 x 3) or 17 (BT-RASA's stencil). Default 9
  step.grow_masks        grow refined regions by the Courant number (default true)
'''
import math

import torch

from model.bt_rasa.bt_rasa import BTRASA
from model.consistency import build_levels, level_consistency
from model.refinement import refinement_masks
from model.stencil import RING_SPACING, gather_rings, ring_offsets, ring_sources
from model.ls_rasa.check_redo import block_fail, fail_cells


def courant(X, l, dt, a_inf, dx):
    '''X [B, 4, n, n] model variables of level l -> local Courant number (|u| + c) dt / s, [B, n, n]'''
    c = torch.exp(0.5 * (X[:, 3] - X[:, 0]))
    return (torch.sqrt(X[:, 1]**2 + X[:, 2]**2) + c) * a_inf * dt / (2**l * dx)


class LSRASA(BTRASA):
    def build_network(self, cfg):
        '''BT-RASA's network with 33 taps: encoder and head offsets, router position embedding'''
        super().build_network(cfg)
        dom = cfg['physics']['domain']
        self.dt0, self.dx = dom['dt'], dom['Lx'] / dom['Nx']
        st = cfg.get('stencil') or {}
        self.rings = st.get('rings', 'averaged')
        self.spacing = tuple(st.get('ring_spacing', RING_SPACING))
        self.own_taps = st.get('own_taps', 9)
        self.set_taps(ring_offsets(self.spacing, self.own_taps))     # [33, 2] by default

    def gather(self, X, M):
        '''ring-stencil tiles: taps [Q, K, 4] (K = 33 by default), (b, i, j), keep'''
        sources = None
        if self.graphs_on(X):   # execution.cuda_graphs: the ring sources (context levels, upsampled, padded) as a graph
            sources = self.graphed(('ring_sources', tuple(X.shape)),
                                   lambda x: ring_sources(x, self.rings, self.gamma, self.spacing), X)
        return gather_rings(X, M, self.cfg['refine']['block_size'],
                         pad=self.cfg.get('execution', {}).get('block_pad', 1),
                         rings=self.rings, gamma=self.gamma, spacing=self.spacing, own=self.own_taps, sources=sources)

    def courant_max(self, Xs, dt):
        '''-> [L] max Courant number over dt per level; non-finite ones (a blown-up state) count as 0, so the NaN
        reaches the caller as in BT-RASA'''
        return torch.stack([courant(X, l, dt, self.a_inf, self.dx).nan_to_num(0., 0., 0.).max()
                            for l, X in enumerate(Xs)])

    def levels_and_courant(self, X0_raw, dt):
        '''X0_raw [B, 4, Nx, Ny] raw primitives -> Xs levels (model variables, finest first), courant_max(Xs, dt)'''
        Xs = build_levels(self.to_model_vars(X0_raw), self.cfg['refine']['n_levels'], self.gamma)
        return Xs, self.courant_max(Xs, dt)

    def masks(self, Xs, dt, cmax=None, graphs=False):
        '''
        block masks; level l's refined region grown by ceil(max Courant number over dt) cells of l (unless step.grow_masks false)
        cmax: courant_max(Xs, dt) if already computed; graphs: build the masks as a CUDA graph (one per growth)
        '''
        r = self.cfg['refine']
        extra = None    # step.grow_masks false (ablation): BT-RASA's masks
        if self.cfg.get('step', {}).get('grow_masks', True):
            cmax = self.courant_max(Xs, dt) if cmax is None else cmax
            extra = [math.ceil(c) for c in cmax.tolist()]           # one GPU -> CPU sync for all levels
        build = lambda *X: refinement_masks(list(X), r['tol'], r['dilation'], B=r['block_size'], extra=extra)
        if graphs:
            return self.graphed(('masks', tuple(Xs[0].shape), tuple(extra or ())), build, *Xs)
        return build(*Xs)

    def level_step(self, X, M, l, dt, return_attn=False):
        '''
        one step of level l. X [B, 4, n, n] level (model variables), M [B, n, n] its mask, dt its step
        ->
        X_new [B, 4, n, n], (x_new [Q, 4], (b, i, j)) of the M cells, attention maps, redo counts
        '''
        taps, (b, i, j), keep = self.gather(X, M)
        if len(b) == 0:
            return X, (X.new_zeros(0, 4), (b, i, j)), [], []

        x, W = self.chunked_update(taps, l, return_attn, dt=dt)
        k = keep.nonzero(as_tuple=True)[0]      # one GPU -> CPU sync, not one per boolean index
        Xl = X.clone()
        Xl[b[k], :, i[k], j[k]] = x[k]

        redo = []
        if self.cfg.get('redo', {}).get('enabled') and not self.training:
            Xl, redo = self.check_redo(X, Xl, M, taps, (b, i, j), keep, l, dt)

        b, i, j = b[k], i[k], j[k]
        return Xl, (Xl[b, :, i, j], (b, i, j)), [w[k] for w in W], redo

    def check_redo(self, X, Xl, M, taps, idx, keep, l, dt):
        '''
        Redo: failing blocks are redone from the old level X with each substep count in redo.substeps
        (2, then 4); what still fails after the last is accepted.
        -> Xl, counts = [failing blocks after the candidate, after each redo]
        '''
        redo, B = self.cfg['redo'], self.cfg['refine']['block_size']
        b, i, j = idx
        test = lambda Y: block_fail(taps, Y[b, :, i, j], keep, B, redo['rel'], redo['abs'])

        fail = test(Xl)
        counts = [int(fail.sum())]
        for n in redo['substeps']:
            if not fail.any():
                break
            Fm = fail_cells(fail, idx, keep, M, B)
            Xl = torch.where(Fm[:, None], self.redo(X, Xl, Fm, l, dt, n), Xl)
            fail = fail & test(Xl)
            counts.append(int(fail.sum()))
        return Xl, counts

    def redo(self, X, Xc, Fm, l, dt, n):
        '''
        n substeps of dt / n for the Fm cells, from the old level X. Cells outside Fm are read
        linearly in time between X and the candidate Xc. -> level array, valid at the Fm cells
        '''
        Y = X
        for s in range(n):
            Xw = torch.where(Fm[:, None], Y, X + (s / n) * (Xc - X))
            taps, (b, i, j), keep = self.gather(Xw, Fm)
            x, _ = self.chunked_update(taps, l, dt=dt / n)
            Y = Xw.clone()
            Y[b[keep], :, i[keep], j[keep]] = x[keep]
        return Y

    def subcycle(self, Xs, Ms, dt, return_attn=False):
        '''
        Level l steps 2^l dt, 2^(M-1-l) times per call, coarse first at each fine time.
        Before each step the level's state is rebuilt: every level is read linearly in time between
        the start and end of its current step, then level_consistency (fine averaged up, coarse filled
        down), so ghost cells and rings see the coarser levels at that time.
        Not conservative at the interfaces (fine values are averaged up, as now).
        -> X_new, levels, attn (from each level's last step), redo counts per step
        '''
        L = len(Xs)
        old, new, start = list(Xs), list(Xs), [0] * L
        levels, attn, redo = [None] * L, [None] * L, [[] for _ in range(L)]
        for m in range(2 ** (L - 1)):
            for l in reversed(range(L)):
                if m % 2 ** l:
                    continue
                S = [o + ((m - s) / 2 ** q) * (nw - o) for q, (o, nw, s) in enumerate(zip(old, new, start))]
                old[l], start[l] = level_consistency(S, Ms, self.gamma)[l], m
                new[l], levels[l], attn[l], f = self.level_step(old[l], Ms[l], l, 2 ** l * dt, return_attn)
                redo[l].append(f)
        return new, levels, attn, redo

    def forward(self, X0, return_levels=False, return_attn=False, k=1):
        '''
        X0 [B, 4, Nx, Ny] raw primitives (rho, u, v, P), k step in snapshots (dt = k * config dt on L0)
        ->
        dX0 [B, 4, Nx, Ny] over one call: k snapshots, or 2^(M-1) k with subcycling
        or (dX0, out): out as RASA, plus out['redo'][l] = redo counts for each step of level l
        '''
        L, dt = self.cfg['refine']['n_levels'], k * self.dt0
        sub = self.cfg.get('step', {}).get('subcycle', False)
        X0_raw, mdt = X0, (2 ** (L - 1) if sub else 1) * dt      # masks are built once, so they cover the whole call
        graphs = self.graphs_on(X0_raw) and not sub     # execution.cuda_graphs (subcycling stays eager)
        if graphs:
            Xs, cmax = self.graphed(('levels_courant', tuple(X0_raw.shape), mdt),
                                    lambda x: self.levels_and_courant(x, mdt), X0_raw)
        else:
            Xs, cmax = build_levels(self.to_model_vars(X0_raw), L, self.gamma), None
        Ms = self.masks(Xs, mdt, cmax, graphs)

        if sub:
            X_new, levels, attn, redo = self.subcycle(Xs, Ms, dt, return_attn)
        else:
            X_new, levels, attn, redo = [], [], [], []
            for l, (X, M) in enumerate(zip(Xs, Ms)):
                Xl, lev, W, f = self.level_step(X, M, l, dt, return_attn)
                X_new.append(Xl)
                levels.append(lev)
                attn.append(W)
                redo.append([f])

        change = lambda Xn, M, X0r: self.from_model_vars(level_consistency(list(Xn), list(M), self.gamma)[0]) - X0r
        if graphs:
            n = len(X_new)
            dX0 = self.graphed(('change', tuple(X0_raw.shape)), lambda *a: change(a[:n], a[n:2 * n], a[-1]),
                               *X_new, *Ms, X0_raw)
        else:
            dX0 = change(X_new, Ms, X0_raw)
        if not (return_levels or return_attn):
            return dX0
        out = {'levels': levels, 'masks': Ms, 'redo': redo}
        if return_attn:
            out['attn'] = attn
        return dX0, out
