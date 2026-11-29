'''
ls_rasa_c.py

LS-RASA-C: LS-RASA with RPA-C's flux update.
Each query cell sends mass, momentum and energy across its 4 faces:
  send = base (Rusanov with its dissipation part weighted by beta) + flux units * r_scale * correction
A face's flux = what one side sends minus what the other sends back, used by both cells, so totals are exact
(except where the floor fires). E7 stencil, block masks, tiles, payload, router and E2 test are LS-RASA's.

k_eff = dt / (2^l config dt), the level's Courant number relative to L0 at k = 1
(= k on every level with subcycling). Starting guesses: beta = min(1, 1 / k_eff), r_max = 2.0 * max(1, k_eff).
The heads use r_max from the config; since the correction is linear in r_max, it is scaled by max(1, k_eff).
'''
import torch
import torch.nn.functional as F

from model.ls_rasa.ls_rasa import LSRASA
from model.ls_rasa.check_redo import block_fail, fail_cells
from model.rpa.payload import payload
from model.rpa.stencil_heads import StencilHeads
from model.rpac.rpac import base_sends, ring
from model.flux.rusanov import flux_scale
from model.flux.update import with_edges, reflux, update_cells, edge_change
from model.consistency import build_levels, level_consistency, pool_mask
from model.stencil import CENTER, E7_OFFSETS, gather_e7

def to_faces(S):
    '''sends S [B, 4 dirs, 4 vars, n, n] -> interior faces Fx_int [B, 4, n-1, n], Fy_int [B, 4, n, n-1]'''
    return S[:, 0, :, :-1, :] - S[:, 1, :, 1:, :], S[:, 2, :, :, :-1] - S[:, 3, :, :, 1:]

def touching(Mk):
    '''Mk [B, n, n] bool -> faces with a cell of Mk on either side: x [B, n+1, n], y [B, n, n+1]'''
    c = Mk.float()
    cx, cy = F.pad(c, (0, 0, 1, 1)), F.pad(c, (1, 1))
    return (cx[:, :-1] + cx[:, 1:]) > 0, (cy[..., :-1] + cy[..., 1:]) > 0

class LSRASAC(LSRASA):
    def build_network(self, cfg):
        '''LS-RASA's network, with heads that output 16 sends (4 faces x 4 variables)'''
        super().build_network(cfg)
        self.Heads = StencilHeads(
            d_model = cfg['attn']['d_model'],
            N_heads = cfg['stencil_heads']['N_heads'],
            d_k = cfg['stencil_heads']['d_k'],
            N_tap = cfg['tap_lift']['F'],
            r_max = cfg['stencil_heads']['r_max'],
            N_out = cfg['stencil_heads']['N_out'],
            offsets = E7_OFFSETS
        )

    def local_update(self, taps, l, return_attn=False, dt=None):
        '''
        taps [Q, 33, 4] model variables, l level, dt this step (None = config dt)
        ->
        sends [Q, 4 dirs (E, W, N, S), 4 vars], W list (router maps, then head maps [Q, 16, 33])
        '''
        dt = self.dt0 if dt is None else dt
        ke = dt / (2 ** l * self.dt0)

        phi = payload(taps, self.Heads.offsets)          # [Q, 33, 12]
        Eq, _, feat = self.Encoder(taps, phi, l, dt)
        psi = self.Lift(feat)                            # [Q, 33, F]
        if return_attn:
            h, W = self.Router(Eq, psi, return_attn=True)
        else:
            h, W = self.Router(Eq, psi), []

        corr, alpha = self.Heads.mix(h, psi, phi)        # [Q, 16]
        if return_attn:
            W = W + [alpha]

        Rc = taps[:, CENTER]
        scale = flux_scale(Rc[:, 0].exp(), torch.exp(0.5 * (Rc[:, 3] - Rc[:, 0])))     # [Q, 4]
        base = base_sends(taps, self.gamma, beta=min(1.0, 1.0 / ke))
        return base + max(1.0, ke) * scale[:, None] * corr.view(-1, 4, 4), W

    # ---------------------------------------- pieces ----------------------------------------
    def sends(self, X, M, R, l, dt, return_attn=False):
        '''
        X [B, 4, n, n] level, M tile cells, R extra cells queried one by one (ring cells), dt
        ->
        S [B, 4, 4, n, n] (zero where not queried), (taps, (b, i, j), keep) of the tiles, W of the M cells
        '''
        S = X.new_zeros(X.shape[0], 4, 4, *X.shape[-2:])
        taps, (b, i, j), keep = self.gather(X, M)
        W = []
        if len(b) > 0:
            s, W = self.chunked_update(taps, l, return_attn, dt=dt)
            S[b[keep], :, :, i[keep], j[keep]] = s[keep]
            W = [w[keep] for w in W]
        if R.any():
            t, (rb, ri, rj), _ = gather_e7(X, R, None, rings=self.rings, gamma=self.gamma)
            S[rb, :, :, ri, rj] = self.chunked_update(t, l, dt=dt)[0]
        return S, (taps, (b, i, j), keep), W

    def level_fluxes(self, X, M, cov, l, dt, Ff=None, return_attn=False):
        '''
        faces of level l: M cells as tiles, plus the ring cells next to M (their sends give M's faces).
        cov [B, n, n] cells under finer levels.
        Ff = finer level's (Fx, Fy): faces next to covered cells take the mean of the fine faces (reflux).
        Ff = None: covered cells next to M are queried too (subcycling, corrected when the step ends).
        -> Fx [B, 4, n+1, n], Fy [B, 4, n, n+1], tile info, W
        '''
        R = ring(M, cov if Ff is not None else torch.zeros_like(cov))
        S, tiles, W = self.sends(X, M, R, l, dt, return_attn)
        Fx, Fy = with_edges(*to_faces(S), X, self.gamma)
        if Ff is not None:
            Fx, Fy = reflux(Fx, Fy, *Ff, cov)
        return Fx, Fy, tiles, W

    def apply(self, X, Fx, Fy, M, l, dt):
        '''conservative update of the M cells -> X_new, (x_new [Q, 4], (b, i, j)), floored cells'''
        f = self.cfg['flux']
        x, (b, i, j), n = update_cells(X, Fx, Fy, M, self.a_inf * dt / (2 ** l * self.dx),
                                       self.gamma, f['rho_min'], f['p_min'])
        Xl = X.clone()
        Xl[b, :, i, j] = x
        return Xl, (x, (b, i, j)), n

    def edge_term(self, faces, M, l, dt):
        '''change of the mean (over L0 cells) conserved values through the domain edges, [B, 4]'''
        k = self.a_inf * dt / (2 ** l * self.dx)
        return 4 ** l * edge_change(*faces, M, k) / self.cfg['physics']['domain']['Nx'] ** 2

    def level_step(self, X, M, cov, l, dt, Ff=None, return_attn=False):
        '''
        one step of level l
        -> X_new, (x_new, (b, i, j)) of the M cells, (Fx, Fy), W, floored cells, E2 counts
        '''
        Fx, Fy, (taps, idx, keep), W = self.level_fluxes(X, M, cov, l, dt, Ff, return_attn)
        Xl, lev, nf = self.apply(X, Fx, Fy, M, l, dt)

        e2 = []
        if self.cfg.get('e2', {}).get('enabled') and not self.training and len(idx[0]) > 0:
            Fx, Fy, e2 = self.check_redo(X, Xl, M, cov, taps, idx, keep, l, dt, Fx, Fy, Ff)
            Xl, lev, nf = self.apply(X, Fx, Fy, M, l, dt)
        return Xl, lev, (Fx, Fy), W, nf, e2

    def check_redo(self, X, Xl, M, cov, taps, idx, keep, l, dt, Fx, Fy, Ff):
        '''
        E2 in flux form. The faces of a failing block are replaced by their mean over the substeps, then
        every M cell is updated again from X. A neighbour's edge cell takes the change of the shared face
        ((dt / s) x the change, with the face's sign), so totals stay exact without redoing the neighbours.
        -> Fx, Fy, counts = [failing blocks after the candidate, after each redo]
        '''
        e2, B = self.cfg['e2'], self.cfg['refine']['block_size']
        b, i, j = idx
        test = lambda Y: block_fail(taps, Y[b, :, i, j], keep, B, e2['rel'], e2['abs'])

        fail = test(Xl)
        counts = [int(fail.sum())]
        for n in e2['substeps']:
            if not fail.any():
                break
            Fm = fail_cells(fail, idx, keep, M, B)
            Fx, Fy = self.redo(X, Xl, Fm, cov, l, dt, n, Fx, Fy, Ff)
            Xl = self.apply(X, Fx, Fy, M, l, dt)[0]
            fail = fail & test(Xl)
            counts.append(int(fail.sum()))
        return Fx, Fy, counts

    def redo(self, X, Xc, Fm, cov, l, dt, n, Fx, Fy, Ff):
        '''
        n substeps of dt / n for the Fm cells from X; outside Fm the level is read linearly in time
        between X and the candidate Xc. -> Fx, Fy with every face touching Fm replaced by its substep mean
        '''
        Y, ax, ay = X, 0, 0
        for s in range(n):
            Xw = torch.where(Fm[:, None], Y, X + (s / n) * (Xc - X))
            fx, fy, _, _ = self.level_fluxes(Xw, Fm, cov, l, dt / n, Ff)
            Y = self.apply(Xw, fx, fy, Fm, l, dt / n)[0]
            ax, ay = ax + fx / n, ay + fy / n
        mx, my = touching(Fm)
        return torch.where(mx[:, None], ax, Fx), torch.where(my[:, None], ay, Fy)

    # ---------------------------------------- steps ----------------------------------------
    def subcycle(self, Xs, Ms, covs, dt, return_attn=False):
        '''
        LS-RASA's subcycling, in flux form with refluxing in space and time (Berger-Colella):
        a level first uses its own flux on faces next to covered cells (it queries those cells).
        When its step ends, those faces take the mean over space and time of the finer faces under them,
        and its cells are updated again from the start of the step.
        -> X_new, levels, attn, floored cells per level, e2 counts, edge [B, 4]
        '''
        L, fill = len(Xs), self.cfg['flux'].get('fill', 'bilinear')
        old, new, start = list(Xs), list(Xs), [0] * L
        faces, acc, nfs = [None] * L, [None] * L, [0] * L
        levels, attn, floor, e2 = [None] * L, [None] * L, [0] * L, [[] for _ in range(L)]
        edge = Xs[0].new_zeros(Xs[0].shape[0], 4)

        for m in range(2 ** (L - 1)):
            # steps that start at m, coarse first
            for l in reversed(range(L)):
                if m % 2 ** l:
                    continue
                S = [o + ((m - s) / 2 ** q) * (nw - o) for q, (o, nw, s) in enumerate(zip(old, new, start))]
                old[l], start[l] = level_consistency(S, Ms, self.gamma, fill=fill)[l], m
                new[l], levels[l], faces[l], attn[l], nfs[l], f = self.level_step(
                    old[l], Ms[l], covs[l], l, 2 ** l * dt, None, return_attn)
                e2[l].append(f)

            # steps that end at m + 1, fine first: reflux, then pass the faces to the coarser level
            for l in range(L):
                if (m + 1) % 2 ** l:
                    continue
                dl = 2 ** l * dt
                if l > 0:
                    faces[l] = reflux(*faces[l], acc[l][0] / 2, acc[l][1] / 2, covs[l])
                    new[l], levels[l], nfs[l] = self.apply(old[l], *faces[l], Ms[l], l, dl)
                    acc[l] = None
                floor[l] += nfs[l]
                edge = edge + self.edge_term(faces[l], Ms[l], l, dl)
                if l + 1 < L:
                    acc[l + 1] = faces[l] if acc[l + 1] is None else (acc[l + 1][0] + faces[l][0],
                                                                      acc[l + 1][1] + faces[l][1])
        return new, levels, attn, floor, e2, edge

    def forward(self, X0, return_levels=False, return_attn=False, k=1):
        '''
        As LSRASA.forward, plus out['floor'] (floored cells per level) and out['edge'] [B, 4]
        (change of the mean conserved values through the domain edges, for the conservation check)
        '''
        cfg, gamma = self.cfg, self.gamma
        L, dt = cfg['refine']['n_levels'], k * self.dt0
        sub = cfg.get('step', {}).get('subcycle', False)
        X0_raw, X0 = X0, self.to_model_vars(X0)
        Xs = build_levels(X0, L, gamma)
        Ms = self.masks(Xs, (2 ** (L - 1) if sub else 1) * dt)
        covs = [torch.zeros_like(Ms[0])]
        for l in range(1, L):
            covs.append(pool_mask(Ms[l - 1] | covs[l - 1]))    # level-l cells under any finer level

        if sub:
            X_new, levels, attn, floor, e2, edge = self.subcycle(Xs, Ms, covs, dt, return_attn)
        else:
            X_new, levels, attn, floor, e2, Ff = [], [], [], [], [], None
            edge = X0.new_zeros(X0.shape[0], 4)
            for l, (X, M) in enumerate(zip(Xs, Ms)):         # fine first, so coarse faces can reflux
                Xl, lev, Ff, W, nf, f = self.level_step(X, M, covs[l], l, dt, Ff, return_attn)
                edge = edge + self.edge_term(Ff, M, l, dt)
                X_new.append(Xl)
                levels.append(lev)
                attn.append(W)
                floor.append(nf)
                e2.append([f])

        Y0 = level_consistency(X_new, Ms, gamma, fill=cfg['flux'].get('fill', 'bilinear'))[0]
        dX0 = self.from_model_vars(Y0) - X0_raw
        if not (return_levels or return_attn):
            return dX0
        out = {'levels': levels, 'masks': Ms, 'floor': floor, 'edge': edge, 'e2': e2}
        if return_attn:
            out['attn'] = attn
        return dX0, out