'''
rpac.py

RPA-C: RPA with the cell update swapped for a flux update (proposal "conservative RASA").
Each query cell sends mass, momentum and energy across its 4 faces. flux.anchor picks the send:
  learned (update after the stability investigation, investigations/rpac_stability):
      send = flux units (rho c, rho c^2, rho c^2, rho c^3) * (absolute part(Mach) + difference part)
      absolute part: small MLP on the cell's Mach vector (u/c, v/c), 16 outputs. In local flux units
        Euler's flux depends only on Mach, so this part is scale-free like the differences.
      difference part: RPA's stencil heads on the payload (differences from the centre), 0 in uniform flow.
      Nothing is fixed: the network learns the whole flux, the conservative analogue of RPA / BT-RASA.
      Domain edges: a ghost copy of the edge cell (uniform surroundings, so only its absolute part) sends
      back, so uniform flow stays exactly uniform up to the edges too.
  rusanov (the trained v1 model; default when flux.anchor is missing):
      send = Rusanov split send + flux units * learned correction. Rusanov is only stable below
      Courant ~1, and the L0 steps run at ~1.3-2.5, which is what made the v1 rollouts blow up.
A face's flux = what one side sends minus what the other sends back, used by both cells,
so totals are exact. Payload, encoder and router are RPA's; the heads have 16 outputs.
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.rpa.rpa import RPA
from model.rpa.payload import payload
from model.rpa.stencil_heads import StencilHeads
from model.stencil import gather_stencil, CENTER
from model.flux.rusanov import speed, send, flux_scale
from model.flux.update import conservative_forward

# (tap index in OFFSETS, axis, sign) for the 4 sends: east (+x), west (-x), north (+y), south (-y)
DIRS = [(7, 0, 1), (1, 0, -1), (5, 1, 1), (3, 1, -1)]


def base_sends(taps, gamma, beta=1.0):
    '''
    taps [Q, K, 4] model variables -> Rusanov split sends [Q, 4 dirs, 4 vars] (scaled conserved)
    face speed = max of |u_n| + c of the cell and that neighbour, so both sides use the same one
    beta: weight on the dissipation part 1/2 lam Q (LS-RASA-C). 1 = Rusanov, 0 = central flux
    '''
    Rc = taps[:, CENTER]
    out = []
    for k, d, s in DIRS:
        lam = beta * torch.maximum(speed(Rc, d), speed(taps[:, k], d))
        out.append(send(Rc, lam, d, s, gamma))
    return torch.stack(out, dim=1)


def ring(M, cov):
    '''
    M, cov [B, n, n] bool -> cells sharing a face with M, not in M, not under a finer level
    (their sends give M's faces toward the coarser side; their own updates are thrown away)
    '''
    P = F.pad(M.float(), (1, 1, 1, 1))
    nb = P[:, :-2, 1:-1] + P[:, 2:, 1:-1] + P[:, 1:-1, :-2] + P[:, 1:-1, 2:]
    return (nb > 0) & ~M & ~cov


class AbsoluteSends(nn.Module):
    '''
    Mach (u/c, v/c) [Q, 2] -> absolute part of the 4 sends [Q, 16] (dirs E, W, N, S x 4 vars), in flux units.
    Last layer zero-init, so with the zero-init heads the model starts at no flux (delta = 0), like RPA.
    '''
    def __init__(self, N_hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, N_hidden), nn.GELU(),
                                 nn.Linear(N_hidden, N_hidden), nn.GELU(),
                                 nn.Linear(N_hidden, 16))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, mach):
        return self.net(mach)


def units(R):
    '''R [..., 4] model variables -> flux units [..., 4], Mach [..., 2]'''
    c = torch.exp(0.5 * (R[..., 3] - R[..., 0]))
    return flux_scale(R[..., 0].exp(), c), R[..., 1:3] / c[..., None]


class RPAC(RPA):
    def build_network(self, cfg):
        '''RPA's network, with heads that output 16 sends instead of a 4-value delta
        (+ the absolute-send MLP with the learned anchor)'''
        super().build_network(cfg)
        self.anchor = cfg['flux'].get('anchor', 'rusanov')
        assert self.anchor in ('rusanov', 'learned'), f'flux.anchor {self.anchor}: rusanov or learned'
        if self.anchor == 'learned':
            self.Absolute = AbsoluteSends(cfg['flux'].get('abs_hidden', 64))
        self.Heads = StencilHeads(
            d_model = cfg['attn']['d_model'],
            N_heads = cfg['stencil_heads']['N_heads'],
            d_k = cfg['stencil_heads']['d_k'],
            N_tap = cfg['embed']['N_tap'],
            r_max = cfg['stencil_heads']['r_max'],
            N_out = cfg['stencil_heads']['N_out']
        )

    def local_update(self, taps, l, return_attn=False):
        '''
        taps [Q, 17, 4] model variables, l level
        ->
        sends [Q, 4 dirs (E, W, N, S), 4 vars] (scaled conserved), W list (router maps, then head maps [Q, 16, 17])
        '''
        phi = payload(taps)                         # [Q, 17, 12]
        Eq, Et, feat = self.Encoder(taps, phi, l)

        if return_attn:
            h, W = self.Router(Eq, Et, return_attn=True)
        else:
            h, W = self.Router(Eq, Et), []

        corr, alpha = self.Heads.mix(h, feat, phi)  # [Q, 16]
        if return_attn:
            W = W + [alpha]

        scale, mach = units(taps[:, CENTER])                             # [Q, 4], [Q, 2]
        if self.anchor == 'learned':
            return scale[:, None] * (self.Absolute(mach) + corr).view(-1, 4, 4), W
        return base_sends(taps, self.gamma) + scale[:, None] * corr.view(-1, 4, 4), W

    def ghost_sends(self, X):
        '''
        X [B, 4, ...] cells -> sends [B, 4 dirs, 4 vars, ...] of a copy of each cell with uniform surroundings
        (payload 0, so the difference part is 0 and only the absolute part is left). Learned anchor only.
        '''
        R = X.movedim(1, -1)                                             # [B, ..., 4]
        scale, mach = units(R)
        S = scale[..., None, :] * self.Absolute(mach).view(*mach.shape[:-1], 4, 4)   # [B, ..., dir, var]
        return S.movedim(-2, 1).movedim(-1, 2)

    def level_faces(self, X, M, cov, l, return_attn=False):
        '''
        X [B, 4, n, n] level, M mask, cov cells under finer levels
        -> interior faces Fx_int [B, 4, n-1, n], Fy_int [B, 4, n, n-1], attention maps of the M cells
        '''
        B, _, n, _ = X.shape
        Mq = M | ring(M, cov)
        taps, (b, i, j) = gather_stencil(X, Mq)

        S = X.new_zeros(B, 4, 4, n, n)                 # [B, dir, var, n, n]
        W = []
        if len(b) > 0:
            sends, W = self.chunked_update(taps, l, return_attn)
            S[b, :, :, i, j] = sends
            keep = M[b, i, j]                          # drop ring cells from the maps
            W = [w[keep] for w in W]

        Fx_int = S[:, 0, :, :-1, :] - S[:, 1, :, 1:, :]   # east send of row k-1 minus west send of row k
        Fy_int = S[:, 2, :, :, :-1] - S[:, 3, :, :, 1:]
        if self.anchor == 'rusanov':
            return Fx_int, Fy_int, W                      # edges: physical flux (with_edges)

        # domain edges: the edge cell's own send against a ghost copy of it (outflow), so uniform flow is exact.
        # Only cells in M use them; other edge cells have S = 0 there, and their updates are not used.
        gx_lo, gx_hi = self.ghost_sends(X[:, :, :1]), self.ghost_sends(X[:, :, -1:])      # [B, 4, 4, 1, n]
        gy_lo, gy_hi = self.ghost_sends(X[..., :1]), self.ghost_sends(X[..., -1:])        # [B, 4, 4, n, 1]
        edges = (gx_lo[:, 0] - S[:, 1, :, :1], S[:, 0, :, -1:] - gx_hi[:, 1],
                 gy_lo[:, 2] - S[:, 3, :, :, :1], S[:, 2, :, :, -1:] - gy_hi[:, 3])
        return Fx_int, Fy_int, W, edges

    def forward(self, X0, return_levels=False, return_attn=False):
        '''Same as RASA.forward, plus out['floor'] (floored cells per level). See flux/update.py'''
        return conservative_forward(self, X0, self.level_faces, return_levels, return_attn)
