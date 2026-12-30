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
  Domain edges: the ghost cell outside computes its own central send from its own stencil (shifted by one cell, so
  not the edge cell's send), and the face is built like any other. Outflow: both cells have the same state, so V_R = V_L
  and the dissipation is 0.
Ring: the faces of M need the sends and h of the cells just outside M (rpac.ring). Those cells are added to the
mask before the block rounding (gather_tiles on M | ring). Taps are gathered in whole tiles, but the network runs only
on the cells of M | ring: the rest of the tiles is dropped first, because its output would not be used. Each level is first extended by one
block of ghost cells per side, so the ring also holds the ghost cells next to M's edge cells.
With execution.cuda_graphs the same faces are computed as one CUDA graph per level (graphed_faces).
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.bt_rasa.bt_rasa import BTRASA
from model.rpa.payload import payload
from model.rpa.stencil_heads import StencilHeads
from model.rpac.rpac import AbsoluteSends, units, ring
from model.flux.physics import entropy_variables, entropy_quadratic
from model.flux.update import conservative_forward, padded_count
from model.stencil import OFFSETS, CENTER, ghost_pad

TRIL = torch.tril_indices(4, 4)      # the 10 entries of a 4 x 4 lower-triangular matrix


def swap_uv(R):
    '''R [F, 4, ...] -> variables 1 and 2 (u, v or the two momenta) swapped: a y-face to or from the face-normal frame'''
    return torch.stack([R[:, 0], R[:, 2], R[:, 1], R[:, 3]], dim=1)     # no index list: that would copy to the GPU and sync


def split_edges(Fx, Fy):
    '''all faces of a level Fx [B, 4, n+1, n], Fy [B, 4, n, n+1] -> interior faces and domain edges, as with_edges takes them'''
    return Fx[:, :, 1:-1], Fy[..., 1:-1], (Fx[:, :, :1], Fx[:, :, -1:], Fy[..., :1], Fy[..., -1:])


class EntropyDissipation(nn.Module):
    '''
    Face dissipation -D (V_R - V_L), D = S L L^T S, with the cap. One L for both axes, in the face-normal frame,
    from a small MLP on both cells' h and normal/tangential Mach numbers.
    The last layer starts at L = eps I (weights 0), so the model starts with a small damping (dissipation_init).
    '''
    def __init__(self, d_model, N_hidden, beta_max, gamma, eps):
        super().__init__()
        self.beta_max, self.gamma = beta_max, gamma
        self.register_buffer('tril', TRIL.clone(), persistent=False)     # on the GPU with the model, not in checkpoints
        self.net = nn.Sequential(nn.Linear(2 * d_model + 4, N_hidden), nn.GELU(), nn.Linear(N_hidden, 10))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.copy_((TRIL[0] == TRIL[1]).float() * eps)     # L = eps I

    def matrix(self, hL, hR, mL, mR):
        '''hL, hR [F, d] router outputs, mL, mR [F, 2] (normal, tangential) Mach -> L [F, 4, 4] lower-triangular'''
        out = self.net(torch.cat([hL + hR, (hL - hR).abs(), mL + mR, (mL - mR).abs()], dim=-1))
        L = out.new_zeros(out.shape[0], 4, 4)
        L[:, self.tril[0], self.tril[1]] = out
        return L

    def factor(self, RL, RR, hL, hR, axis, k):
        '''
        RL, RR [F, 4] model variables of the two cells (R on the + side), hL, hR [F, d] router outputs,
        axis 0 (x) or 1 (y), k = a_inf dt / s
        ->
        G [F, 4, 4] = S L after the cap, in the x-y frame, so D = G G^T
        '''
        if axis == 1:
            RL, RR = swap_uv(RL), swap_uv(RR)                         # face-normal frame: component 1 = normal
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
        return swap_uv(G) if axis == 1 else G                         # rows back to the x-y frame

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

    def dissipation_net(self):
        '''
        the face dissipation, or with execution.compile its torch.compile (as network(): on the GPU, in inference and
        training; built on first use; outputs differ from eager by rounding). Compiled, or with execution.cuda_graphs,
        hooks on Dissipation are skipped.
        '''
        if not (self.cfg.get('execution', {}).get('compile', False) and next(self.parameters()).is_cuda):
            return self.Dissipation
        if not hasattr(self, '_compiled_dissipation'):
            import os
            os.environ.setdefault('TRITON_DEFAULT_FP_FUSION', '1')   # pin Triton 3.9's default (multiply-add fusion on)
            self._compiled_dissipation = torch.compile(self.Dissipation.forward, dynamic=True)   # a new face count every call
        return self._compiled_dissipation

    def face_dissipation(self, RL, RR, hL, hR, is_y, k):
        '''
        RL, RR [F, 4] model variables, hL, hR [F, d] router outputs of the two cells, is_y [F] bool, k = a_inf dt / s
        -> dissipation flux [F, 4], x- and y-faces in one pass (each turned to the face-normal frame and back)
        '''
        normal = lambda R: torch.where(is_y[:, None], swap_uv(R), R)
        return normal(self.dissipation_net()(normal(RL), normal(RR), hL, hR, 0, k))

    def face_lists(self, M, cov):
        '''
        M, cov [B, n, n] as level_faces -> what graphed_faces computes, as index lists (the only part with varying sizes):
        cell [Q] flat index of M's cells and their ring in [B, h, w], the grid with P ghost cells per side
        tap [Q, K] flat index of their taps in the same grid with 2 more ghost cells per side
        face [E] flat index in [2 axes, B, h, w] of the faces that get dissipation, left, right [E] rows of their cells in cell
        Q and E are padded with repeats of the first entry, so few sizes occur.
        '''
        P = self.cfg['refine']['block_size']
        M, cov = F.pad(M, (P, P, P, P)), F.pad(cov, (P, P, P, P))
        h, w, size = M.shape[-2], M.shape[-1], M.numel()

        cell = (M | ring(M, cov)).flatten().nonzero()[:, 0]
        row = torch.zeros(size, dtype=torch.long, device=M.device)
        row[cell] = torch.arange(len(cell), device=M.device)
        face = self.dissipation_faces(M, cov).flatten().nonzero()[:, 0]
        cell, face = (torch.cat([t, t[:1].expand(padded_count(len(t), self.cfg) - len(t))]) for t in (cell, face))

        b, i, j = cell // (h * w), cell // w % h, cell % w
        di, dj = self.Heads.offsets.long().unbind(1)
        tap = (b[:, None] * (h + 4) + i[:, None] + 2 + di) * (w + 4) + j[:, None] + 2 + dj
        left = face % size
        return cell, tap, face, row[left], row[left + torch.where(face >= size, 1, w)]      # y-face: next column, x-face: next row

    def graphed_faces(self, X, l, lists):
        '''
        level_faces from face_lists as one CUDA graph: taps, network pass, dissipation, faces
        -> all faces of the level, Fx [B, 4, n+1, n], Fy [B, 4, n, n+1]
        '''
        P, B_ = self.cfg['refine']['block_size'], X.shape[0]
        n, w = X.shape[-2] + 2 * P, X.shape[-1] + 2 * P
        k = self.a_inf * self.Encoder.dt / (2**l * self.Encoder.dx)

        def faces(X, cell, tap, face, left, right):
            taps = ghost_pad(ghost_pad(X, P, self.bc), 2, self.bc).permute(0, 2, 3, 1).reshape(-1, 4)[tap]   # [Q, K, 4]
            y = self.network()(taps, l)[0]
            x, h = taps[:, CENTER], y[:, 8:]
            A, D = X.new_zeros(8, B_ * n * w), X.new_zeros(4, 2 * B_ * n * w)
            A[:, cell] = y[:, :8].T
            D[:, face] = self.face_dissipation(x[left], x[right], h[left], h[right], face >= B_ * n * w, k).T
            A, D = A.view(2, 4, B_, n, w).transpose(1, 2), D.view(4, 2, B_, n, w).permute(1, 2, 0, 3, 4)     # [axis, B, var, n, w]
            Fx = A[0, :, :, :-1] + A[0, :, :, 1:] + D[0, :, :, :-1]
            Fy = A[1, ..., :-1] + A[1, ..., 1:] + D[1, ..., :-1]
            return Fx[:, :, P - 1:n - P, P:w - P], Fy[:, :, P:n - P, P - 1:w - P]

        key = ('level_faces', l, tuple(X.shape), len(lists[0]), len(lists[2]), k, self.Dissipation.beta_max,
               self.dissipation_net() is not self.Dissipation)
        return self.graphed(key, faces, X, *lists)

    def dissipation_faces(self, M, cov):
        '''-> [2 axes, B, n, n] bool: face between a cell and its + neighbour touches an M cell and no covered cell (those are refluxed)'''
        touch = lambda m: torch.stack([F.pad(m[:, :-1] | m[:, 1:], (0, 0, 0, 1)), F.pad(m[:, :, :-1] | m[:, :, 1:], (0, 1))])
        return touch(M) & ~touch(cov)

    def level_faces(self, X, M, cov, l, return_attn=False):
        '''
        X [B, 4, n, n] level, M mask, cov cells under finer levels
        -> interior faces Fx_int [B, 4, n-1, n], Fy_int [B, 4, n, n-1], attention maps of the M cells
           (row-major, as out['levels']), edge faces (as flux/update.with_edges)
        '''
        if self.graphs_on(X) and not return_attn:
            lists = self.face_lists(M, cov)
            if 0 < len(lists[0]) <= (self.cfg['execution'].get('chunk_size') or len(lists[0])):     # one chunk: one graph
                Fx_int, Fy_int, edges = split_edges(*self.graphed_faces(X, l, lists))
                return Fx_int, Fy_int, [], edges

        # one block of ghost cells per side (keeps the tiles aligned); all arrays below are on this larger grid
        P = self.cfg['refine']['block_size']
        X = ghost_pad(X, P, self.bc)
        M, cov = F.pad(M, (P, P, P, P)), F.pad(cov, (P, P, P, P))       # ghost cells: False

        B_, _, n, w = X.shape
        k = self.a_inf * self.Encoder.dt / (2**l * self.Encoder.dx)
        taps, (b, i, j), keep = self.gather(X, M | ring(M, cov))    # whole tiles of M and its ring (ghosts too)

        A = X.new_zeros(B_, 2, 4, n, w)                 # central sends [B, axis, var, n, w]
        pos = torch.full((B_, n, w), -1, dtype=torch.long, device=X.device)   # row of each cell in h
        W, h = [], X.new_zeros(0, self.cfg['attn']['d_model'])
        on = keep.nonzero(as_tuple=True)[0]             # one GPU -> CPU sync, not one per boolean index
        if len(on):
            # needed cells only, padded with repeats of the first one (dropped again), so few sizes occur
            nq = len(on)
            pick = torch.cat([on, on[:1].expand(padded_count(nq, self.cfg) - nq)])
            y, W = self.chunked_update(taps[pick], l, return_attn)
            y, b, i, j = y[:nq], b[on], i[on], j[on]
            A[b, :, :, i, j] = y[:, :8].view(-1, 2, 4)
            h = y[:, 8:]
            pos[b, i, j] = torch.arange(len(b), device=X.device)
            if W:                                       # M cells only, row-major
                sel = M[b, i, j]
                order = ((b * n + i) * w + j)[sel].argsort()
                W = [w[:nq][sel][order] for w in W]

        # dissipation, x- and y-faces in one pass
        face = self.dissipation_faces(M, cov)
        D = X.new_zeros(2, B_, 4, n, w)
        axis, fb, fi, fj = face.nonzero(as_tuple=True)
        nf = len(fb)
        if nf:
            # pad with repeats of the first face (dropped again), also without graphs, so both give the same numbers
            n_pad = padded_count(nf, self.cfg) - nf
            axis, fb, fi, fj = (torch.cat([t, t[:1].expand(n_pad)]) for t in (axis, fb, fi, fj))
            is_y = axis == 1
            ri, rj = fi + ~is_y, fj + is_y                                    # the cell on the + side
            flux = self.face_dissipation(X[fb, :, fi, fj], X[fb, :, ri, rj], h[pos[fb, fi, fj]], h[pos[fb, ri, rj]], is_y, k)
            D[axis[:nf], fb[:nf], :, fi[:nf], fj[:nf]] = flux[:nf]

        Fx_int = A[:, 0, :, :-1] + A[:, 0, :, 1:] + D[0, :, :, :-1]           # [B, 4, n-1, n]
        Fy_int = A[:, 1, :, :, :-1] + A[:, 1, :, :, 1:] + D[1, :, :, :, :-1]

        # cut the ghost cells off again: the first and last face left are the domain edges
        Fx_int, Fy_int, edges = split_edges(Fx_int[:, :, P - 1:n - P, P:w - P], Fy_int[:, :, P:n - P, P - 1:w - P])
        return Fx_int, Fy_int, W, edges

    def forward(self, X0, return_levels=False, return_attn=False):
        '''Same as RASA.forward, plus out['floor'], out['edge'] and out['theta'] (see flux/update.py)'''
        return conservative_forward(self, X0, self.level_faces, return_levels, return_attn)
