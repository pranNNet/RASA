'''
rfa.py

RFA (routed flux attention): faces are the queries, the output is the face flux.
  face taps [F, 18, 4] -> payload, Encoder -> CrossAttention (router) -> StencilHeads (flux heads)
  The network learns the whole flux, like RPA-C (no Rusanov), in the face frame:
  flux = absolute part + face flux units * correction
  absolute part: RPA-C's absolute MLP on each face cell's Mach (u_n/c, u_t/c), 8 outputs (send along +n, send
    along -n): cell a's forward send minus cell b's back send, each in its own flux units. 0 at init.
  correction: flux heads on the payload (differences from the two face cells), 0 in uniform flow.
  Domain edges (outflow): edge faces are queried like the others, against a replicate ghost row,
  so they match the stencil's replicate padding.
x- and y-faces share the network (y-faces via swap). Levels, masks, refluxing, the update
and the floor are shared with RPA-C (flux/update.py). Faces between a level's cells and cells
under a finer level are not queried: they come from the finer level (refluxing).
'''
import torch
import torch.nn.functional as F

from model.rasa import RASA
from model.attention import CrossAttention
from model.rpa.stencil_heads import StencilHeads
from model.flux.update import conservative_forward
from model.rpac.rpac import AbsoluteSends, units

from model.rfa.face_stencil import FACE_OFFSETS, A, B, gather_faces, swap
from model.rfa.payload import payload
from model.rfa.embed import Encoder


class RFA(RASA):
    def build_network(self, cfg):
        self.Encoder = Encoder(
            N_tap = cfg['embed']['N_tap'],
            N_query = cfg['embed']['N_query'],
            d_model = cfg['attn']['d_model'],
            dt = cfg['physics']['domain']['dt'],
            dx = cfg['physics']['domain']['Lx']/cfg['physics']['domain']['Nx'],
            a_inf = self.a_inf,
            scales = cfg['embed']['scales']
        )

        self.Router = CrossAttention(
            d_model = cfg['attn']['d_model'],
            N_layers = cfg['attn']['N_attn_layers'],
            N_heads = cfg['attn']['N_heads'],
            N_hidden = cfg['attn']['N_hidden']
        )

        self.Heads = StencilHeads(
            d_model = cfg['attn']['d_model'],
            N_heads = cfg['stencil_heads']['N_heads'],
            d_k = cfg['stencil_heads']['d_k'],
            N_tap = cfg['embed']['N_tap'],
            r_max = cfg['stencil_heads']['r_max'],
            N_out = 4,
            N_val = 24,
            offsets = FACE_OFFSETS
        )
        self.Absolute = AbsoluteSends(cfg['flux'].get('abs_hidden', 64), N_out=8)

    def local_update(self, taps, l, return_attn=False):
        '''
        taps [F, 18, 4] face taps (face frame), l level
        ->
        flux [F, 4] in the face frame (mass, normal momentum, tangential momentum, energy),
        W list: router maps [F, 4, 18] per layer, then flux-head maps [F, 16, 18]
        '''
        phi, scale = payload(taps)
        Eq, Et, feat = self.Encoder(taps, l)

        if return_attn:
            h, W = self.Router(Eq, Et, return_attn=True)
        else:
            h, W = self.Router(Eq, Et), []

        corr, alpha = self.Heads.mix(h, feat, phi)     # [F, 4]
        if return_attn:
            W = W + [alpha]
        sa, ma = units(taps[:, A])                     # flux units, Mach of cell a [F, 4], [F, 2]
        sb, mb = units(taps[:, B])
        absolute = sa * self.Absolute(ma)[:, :4] - sb * self.Absolute(mb)[:, 4:]
        return absolute + scale * corr, W

    def axis_faces(self, X, M, cov, l, return_attn):
        '''
        all faces along rows of X (face frame), domain edges included: face f is between rows f-1 and f,
        f = 0 .. n, with a replicate ghost row past each edge (outflow) -> F_all [B, 4, n+1, n], attention maps
        query faces: touch an M cell, and neither side is under a finer level
        '''
        nb, _, n, _ = X.shape
        Xg = F.pad(X, (0, 0, 1, 1), mode='replicate')                     # [B, 4, n+2, n]
        no = M.new_zeros(nb, 1, n)
        Mg, cg = torch.cat([no, M, no], 1), torch.cat([no, cov, no], 1)    # ghost rows: not queried, not covered
        Mf = (Mg[:, :-1] | Mg[:, 1:]) & ~cg[:, :-1] & ~cg[:, 1:]           # [B, n+1, n]
        taps, (b, f, j) = gather_faces(Xg, Mf)

        F_all = X.new_zeros(nb, 4, n + 1, n)
        if len(b) == 0:
            return F_all, []
        fl, W = self.chunked_update(taps, l, return_attn)
        F_all[b, :, f, j] = fl
        return F_all, W

    def level_faces(self, X, M, cov, l, return_attn=False):
        '''
        X [B, 4, n, n] level, M mask, cov cells under finer levels
        -> interior faces Fx_int [B, 4, n-1, n], Fy_int [B, 4, n, n-1], attention maps (x-faces then y-faces),
           domain-edge faces (x_lo, x_hi, y_lo, y_hi) as flux/update.with_edges
        '''
        Fx, Wx = self.axis_faces(X, M, cov, l, return_attn)
        T = lambda m: m.transpose(-1, -2)
        FyT, Wy = self.axis_faces(swap(X), T(M), T(cov), l, return_attn)
        Fy = T(FyT[:, [0, 2, 1, 3]])                   # (mass, mom_y, mom_x, E) -> (mass, mom_x, mom_y, E)
        W = [torch.cat(w) for w in zip(Wx, Wy)]
        edges = (Fx[:, :, :1], Fx[:, :, -1:], Fy[..., :1], Fy[..., -1:])
        return Fx[:, :, 1:-1], Fy[..., 1:-1], W, edges

    def forward(self, X0, return_levels=False, return_attn=False):
        '''Same as RASA.forward, plus out['floor'] (floored cells per level). See flux/update.py'''
        return conservative_forward(self, X0, self.level_faces, return_levels, return_attn)
