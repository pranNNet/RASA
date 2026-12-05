'''
bt_rasa_c.py

BT-RASA-C: conservative (flux-form) BT-RASA (investigations/rpac_analysis/bt_rasa_c_proposal.md).
Backbone as BT-RASA (payload, tap lift, folded router, stencil heads on psi, 4 x 4 block masks); the ablation
switches of bt_rasa.py still apply. Each computed cell gives a central send per axis (8 numbers) and its router
output h. A face between cells L and R (R on the + side) gets

    F = (anti_L + anti_R) - D (V_R - V_L),     D = S L L^T S

  anti: central send of a cell, in flux units (rho c, rho c^2, rho c^2, rho c^3) x
        (MLP(Mach) of its own state (RPA-C's AbsoluteSends, 8 outputs) + stencil-head output (8))
  V:    entropy variables of each cell (flux/physics.py), from that level's state before the update
  L:    4 x 4 lower-triangular per face, one MLP for both axes, in the face-normal frame: for y-faces the two
        momentum components are swapped, so component 1 is always the face-normal one, and the result is swapped
        back. MLP input (same seen from both sides): (h_L + h_R, |h_L - h_R|, m_L + m_R, |m_L - m_R|), with
        m = (normal Mach, tangential Mach) of each cell. h is not rotated, so x/y agreement is close, not exact.
  S:    sqrt(rho c) diag(1, c, c, c^2) at the face (rho, c = means of the two cells): puts D in flux units, so
        the damping is unchanged under Euler's scaling rho, P -> a rho, a P.
  D is symmetric positive semi-definite, so -dV^T D dV <= 0: the dissipation term can never create entropy.
  Cap: beta = k (largest eigenvalue of D H) <= flux.beta_max per axis (H = dV/dQ, k = a_inf dt / (2^l dx)),
       bounded with the trace t = sum_j (S l_j)^T H (S l_j), the larger of the two cells' t:
       L <- L sqrt(min(1, beta_max / (k t))).
  Domain edges (outflow, replicate padding): the edge cell's own central flux 2 anti, no dissipation.
Ring: the faces of M need the sends and h of the cells just outside M (rpac.ring). Those cells are added to the
mask before the block rounding (gather_tiles on M | ring), so whole tiles are kept.
'''
import torch
import torch.nn as nn

from model.bt_rasa.bt_rasa import BTRASA
from model.rpa.payload import payload
from model.rpa.stencil_heads import StencilHeads
from model.rpac.rpac import AbsoluteSends, units, ring
from model.flux.physics import entropy_variables, entropy_quadratic
from model.flux.update import conservative_forward
from model.stencil import OFFSETS, CENTER

TRIL = torch.tril_indices(4, 4)      # the 10 entries of a 4 x 4 lower-triangular matrix
NORMAL = ([0, 1, 2, 3], [0, 2, 1, 3])  # variable order in the face-normal frame: x-faces as is, y-faces swap u, v


class EntropyDissipation(nn.Module):
    '''
    Face dissipation -D (V_R - V_L), D = S L L^T S, with the cap. One L for both axes, in the face-normal frame,
    from a small MLP on both cells' h and normal/tangential Mach numbers.
    The last layer starts at L = eps I (weights 0), so the model starts with a small damping (dissipation_init).
    '''
    def __init__(self, d_model, N_hidden, beta_max, gamma, eps):
        super().__init__()
        self.beta_max, self.gamma = beta_max, gamma
        self.net = nn.Sequential(nn.Linear(2 * d_model + 4, N_hidden), nn.GELU(), nn.Linear(N_hidden, 10))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.copy_((TRIL[0] == TRIL[1]).float() * eps)     # L = eps I

    def matrix(self, hL, hR, mL, mR):
        '''hL, hR [F, d] router outputs, mL, mR [F, 2] (normal, tangential) Mach -> L [F, 4, 4] lower-triangular'''
        out = self.net(torch.cat([hL + hR, (hL - hR).abs(), mL + mR, (mL - mR).abs()], dim=-1))
        L = out.new_zeros(out.shape[0], 4, 4)
        L[:, TRIL[0].to(out.device), TRIL[1].to(out.device)] = out
        return L

    def factor(self, RL, RR, hL, hR, axis, k):
        '''
        RL, RR [F, 4] model variables of the two cells (R on the + side), hL, hR [F, d] router outputs,
        axis 0 (x) or 1 (y), k = a_inf dt / s
        ->
        G [F, 4, 4] = S L after the cap, in the x-y frame, so D = G G^T
        '''
        p = NORMAL[axis]
        RL, RR = RL[:, p], RR[:, p]                                   # face-normal frame: component 1 = normal
        cL, cR = torch.exp(0.5 * (RL[:, 3] - RL[:, 0])), torch.exp(0.5 * (RR[:, 3] - RR[:, 0]))
        rho, c = 0.5 * (RL[:, 0].exp() + RR[:, 0].exp()), 0.5 * (cL + cR)
        one = torch.ones_like(c)
        s = (rho * c).sqrt()[:, None] * torch.stack([one, c, c, c**2], dim=-1)     # [F, 4]

        L = self.matrix(hL, hR, RL[:, 1:3] / cL[:, None], RR[:, 1:3] / cR[:, None])
        SL = s[:, :, None] * L                                                     # [F, 4, 4], columns S l_j
        cols = SL.transpose(1, 2)                                                 # [F, 4 (j), 4]
        t = torch.maximum(entropy_quadratic(RL[:, None], cols, self.gamma).sum(-1),
                          entropy_quadratic(RR[:, None], cols, self.gamma).sum(-1))  # [F]
        G = SL * (self.beta_max / (k * t + 1e-30)).clamp(max=1).sqrt()[:, None, None]
        return G[:, p]                                                # rows back to the x-y frame

    def forward(self, RL, RR, hL, hR, axis, k):
        '''same inputs as factor -> dissipation flux -D (V_R - V_L) [F, 4] (scaled conserved units)'''
        G = self.factor(RL, RR, hL, hR, axis, k)
        dV = entropy_variables(RR, self.gamma) - entropy_variables(RL, self.gamma)   # [F, 4]
        return -(G @ (G.transpose(1, 2) @ dV[..., None]))[..., 0]


class BTRASAC(BTRASA):
    def build_network(self, cfg):
        '''BT-RASA's network, with heads that output 8 central sends (2 axes x 4 variables), A central and the dissipation'''
        super().build_network(cfg)
        fcfg, dom = cfg['flux'], cfg['physics']['domain']
        self.Heads = StencilHeads(
            d_model = cfg['attn']['d_model'],
            N_heads = cfg['stencil_heads']['N_heads'],
            d_k = cfg['stencil_heads']['d_k'],
            N_tap = cfg['tap_lift']['F'] if self.keys == 'psi' else cfg['embed']['N_tap'],
            r_max = cfg['stencil_heads']['r_max'],
            N_out = 8
        )
        if self.own_taps != 17:
            self.set_taps(OFFSETS[:self.own_taps])
        self.Absolute = AbsoluteSends(fcfg['abs_hidden'], N_out=8)

        # initial L = eps I: damping t (trace bound) = dissipation_init x beta_max at L0 for a gas at rest, rho' = P' = 1
        k0 = self.a_inf * dom['dt'] / (dom['Lx'] / dom['Nx'])
        t_ref = float(entropy_quadratic(torch.zeros(4, 4, dtype=torch.float64),
                                        torch.eye(4, dtype=torch.float64), self.gamma).sum())
        eps = (fcfg['dissipation_init'] * fcfg['beta_max'] / (k0 * t_ref)) ** 0.5
        self.Dissipation = EntropyDissipation(cfg['attn']['d_model'], fcfg['dissipation_hidden'],
                                              fcfg['beta_max'], self.gamma, eps)

    def local_update(self, taps, l, return_attn=False):
        '''
        taps [Q, K, 4] model variables, l level
        ->
        [Q, 8 + d]: central sends anti [Q, 2 axes, 4 vars] (scaled conserved, flattened), then router output h [Q, d]
        (one tensor, so chunked_update can join the chunks), W list (router maps, then head maps [Q, 16, K])
        '''
        phi = payload(taps, self.Heads.offsets)
        Eq, _, feat = self.Encoder(taps, phi, l)
        psi = self.Lift(feat)
        keys = psi if self.keys == 'psi' else feat
        vals = phi if self.values == 'payload' else self.Values(psi)

        if return_attn:
            h, W = self.Router(Eq, psi, return_attn=True)
        else:
            h, W = self.Router(Eq, psi), []
        corr, alpha = self.Heads.mix(h, keys, vals)                 # [Q, 8]
        if return_attn:
            W = W + [alpha]

        scale, mach = units(taps[:, CENTER])                        # [Q, 4], [Q, 2]
        anti = scale[:, None] * (self.Absolute(mach) + corr).view(-1, 2, 4)
        return torch.cat([anti.flatten(1), h], dim=1), W

    def level_faces(self, X, M, cov, l, return_attn=False):
        '''
        X [B, 4, n, n] level, M mask, cov cells under finer levels
        -> interior faces Fx_int [B, 4, n-1, n], Fy_int [B, 4, n, n-1], attention maps of the M cells
           (row-major, as out['levels']), edge faces (as flux/update.with_edges)
        '''
        B_, _, n, _ = X.shape
        k = self.a_inf * self.Encoder.dt / (2**l * self.Encoder.dx)
        taps, (b, i, j), keep = self.gather(X, M | ring(M, cov))    # whole tiles of M and its ring

        A = X.new_zeros(B_, 2, 4, n, n)                 # central sends [B, axis, var, n, n]
        pos = torch.full((B_, n, n), -1, dtype=torch.long, device=X.device)   # row of each cell in h
        W, h = [], X.new_zeros(0, self.cfg['attn']['d_model'])
        if keep.any():
            y, W = self.chunked_update(taps, l, return_attn)
            y, b, i, j = y[keep], b[keep], i[keep], j[keep]
            A[b, :, :, i, j] = y[:, :8].view(-1, 2, 4)
            h = y[:, 8:]
            pos[b, i, j] = torch.arange(len(b), device=X.device)
            if W:                                       # M cells only, row-major
                sel = M[b, i, j]
                order = ((b * n + i) * n + j)[sel].argsort()
                W = [w[keep][sel][order] for w in W]

        Fx_int = A[:, 0, :, :-1] + A[:, 0, :, 1:]       # [B, 4, n-1, n]
        Fy_int = A[:, 1, :, :, :-1] + A[:, 1, :, :, 1:]
        # dissipation on faces that touch an M cell and no covered cell (those are refluxed)
        for axis, Fi in ((0, Fx_int), (1, Fy_int)):
            lo = (slice(None), slice(None, -1)) if axis == 0 else (slice(None), slice(None), slice(None, -1))
            hi = (slice(None), slice(1, None)) if axis == 0 else (slice(None), slice(None), slice(1, None))
            face = (M[lo] | M[hi]) & ~(cov[lo] | cov[hi])
            fb, fi, fj = face.nonzero(as_tuple=True)
            if len(fb) == 0:
                continue
            ri, rj = (fi + 1, fj) if axis == 0 else (fi, fj + 1)
            Fi[fb, :, fi, fj] = Fi[fb, :, fi, fj] + self.Dissipation(
                X[fb, :, fi, fj], X[fb, :, ri, rj], h[pos[fb, fi, fj]], h[pos[fb, ri, rj]], axis, k)

        # domain edges (outflow, replicate ghost): the edge cell's own central flux, no dissipation (dV = 0)
        edges = (2 * A[:, 0, :, :1], 2 * A[:, 0, :, -1:], 2 * A[:, 1, :, :, :1], 2 * A[:, 1, :, :, -1:])
        return Fx_int, Fy_int, W, edges

    def forward(self, X0, return_levels=False, return_attn=False):
        '''Same as RASA.forward, plus out['floor'], out['edge'] and out['theta'] (see flux/update.py)'''
        return conservative_forward(self, X0, self.level_faces, return_levels, return_attn)
