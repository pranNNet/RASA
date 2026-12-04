'''
rpac.py

RPA-C: RPA with the cell update swapped for a flux update (proposal "conservative RASA").
Each query cell sends mass, momentum and energy across its 4 faces. The network learns the whole flux:
  send = flux units (rho c, rho c^2, rho c^2, rho c^3) * (absolute part(Mach) + difference part)
  absolute part: small MLP on the cell's Mach vector (u/c, v/c), 16 outputs. In local flux units
    Euler's flux depends only on Mach, so this part is scale-free like the differences.
  difference part: RPA's stencil heads on the payload (differences from the centre), 0 in uniform flow.
  Domain edges (outflow): the stencil pads by replicating the edge cell, so a ghost past the edge has the
  edge cell's own stencil. The edge face is then the edge cell's own send out minus its own send in (what an
  interior face gives when nothing changes across it). Uniform flow stays exactly uniform up to the edges.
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
from model.flux.physics import flux_scale
from model.flux.update import conservative_forward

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
    def __init__(self, N_hidden=64, N_out=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, N_hidden), nn.GELU(),
                                 nn.Linear(N_hidden, N_hidden), nn.GELU(),
                                 nn.Linear(N_hidden, N_out))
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
        '''RPA's network, with heads that output 16 sends instead of a 4-value delta, plus the absolute-send MLP'''
        super().build_network(cfg)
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
        return scale[:, None] * (self.Absolute(mach) + corr).view(-1, 4, 4), W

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
        # domain edges (outflow): a replicate ghost has the edge cell's own stencil, so the edge face is the cell's
        # own send out minus its own send in. Only cells in M use them; other edge cells have S = 0 there.
        own_x, own_y = S[:, 0] - S[:, 1], S[:, 2] - S[:, 3]             # [B, 4, n, n]
        edges = (own_x[:, :, :1], own_x[:, :, -1:], own_y[..., :1], own_y[..., -1:])
        return Fx_int, Fy_int, W, edges

    def forward(self, X0, return_levels=False, return_attn=False):
        '''Same as RASA.forward, plus out['floor'] (floored cells per level). See flux/update.py'''
        return conservative_forward(self, X0, self.level_faces, return_levels, return_attn)
