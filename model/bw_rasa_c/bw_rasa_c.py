'''
bw_rasa_c.py

BW-RASA-C: conservative BW-RASA. A small conv network predicts the flux through the faces of every active B x B block.
tile (block + 2 ghost cells) -> 3 x 3 conv -> the two cells of each face -> N gains per face (and softmax weights)
Same weights at every place and on every level. y-faces: the tile is turned and u, v are swapped, so one network does both axes.
Blocks that share a face compute the same flux from the same cells; it is written once.

What each face reads: 12 cells, 2 to each side and 3 along it. n = across the face, t = along it.
face_flux.output:
  face_values  velocity w and pressure p on the face: mean of its two cells + sum_n gain_n * (stencil_n applied to the 12 cells);
               density, velocities and pressure of the gas that passes: softmax averages of the 12 cells. Euler's formula gives the flux.
  fluxes       the 4 fluxes directly: flux units * (MLP(Mach of the face) + sum_n gain_n * (stencil_n applied to the 12 cells))
Refluxing, positivity limiter, update and level consistency are BT-RASA-C's (flux/update.py).
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model.rasa import RASA
from model.bt_rasa_c.bt_rasa_c import split_edges, swap_uv
from model.flux.physics import flux_scale
from model.flux.update import conservative_forward
from model.rpac.rpac import AbsoluteSends
from model.stencil import OFFSETS, CENTER, active_blocks, ghost_pad

NEAR = [o for k, o in enumerate(OFFSETS[:9].tolist()) if k != CENTER]       # the 8 neighbours of a cell
CELLS = [(i, j) for i in range(4) for j in range(3)]                       # a face's 12 cells: i across it, j along it
LEFT, RIGHT = CELLS.index((1, 1)), CELLS.index((2, 1))                     # the two cells that share the face


def scales(x):
    '''x [..., 4] model variables -> (1, c', c', 1) [..., 4], c' = sqrt(P'/rho')'''
    c = torch.exp(0.5 * (x[..., 3] - x[..., 0]))
    one = torch.ones_like(c)
    return torch.stack([one, c, c, one], dim=-1)


class BWRASAC(RASA):
    def build_network(self, cfg):
        f, dom = cfg['face_flux'], cfg['physics']['domain']
        assert f['output'] in ('face_values', 'fluxes'), f"unknown face_flux.output {f['output']}"
        self.values, self.N, self.r_max = f['output'] == 'face_values', f['N_stencils'], f['r_max']
        self.B, self.dt, self.dx = cfg['refine']['block_size'], dom['dt'], dom['Lx'] / dom['Nx']
        d, K = f['N_channels'], len(CELLS)

        self.cell = nn.Linear(4 * len(NEAR) + 3, d)                         # differences to the neighbours, Mach vector, Courant number
        self.face = nn.Linear(2 * d, d)
        self.out = nn.Linear(d, self.N + (4 * K if self.values else 0))     # gains, softmax weights
        self.stencils = nn.Parameter(torch.randn(4 * K, self.N, 2 if self.values else 4) / (4 * K) ** 0.5)
        if not self.values:
            self.Absolute = AbsoluteSends(f['abs_hidden'], N_out=4)         # starts at 0

        # start: gains 0, softmax weights mostly on the two cells of the face
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if self.values:
            far = torch.tensor([-2. * (i in (0, 3)) - 2. * (j in (0, 2)) for i, j in CELLS])
            with torch.no_grad():
                self.out.bias[self.N:] = far.repeat(4)

    def local_update(self, tiles, l, return_attn=False):
        '''
        tiles [nb, 4, B+4, B+4] model variables, l level
        -> fluxes [nb, 2 axes, B+1, B, 4] (scaled conserved): face k across the block, position along the face; [] (no attention maps)
        '''
        B, h = self.B, 2**l * self.dx
        T = torch.cat([tiles, swap_uv(tiles.transpose(2, 3))]).permute(0, 2, 3, 1)      # [2 nb, B+4, B+4, 4], faces across dim 1

        # features of the block's cells and one more on each side of the faces
        x = T[:, 1:B + 3, 2:B + 2]                                                      # [2 nb, B+2, B, 4]
        s = scales(x)
        near = torch.stack([T[:, 1 + i:B + 3 + i, 2 + j:B + 2 + j] for i, j in NEAR], dim=-2)
        diff = torch.asinh((near - x[..., None, :]) / s[..., None, :] / h).flatten(-2)
        mach = x[..., 1:3] / s[..., 1:3]
        cfl = s[..., 1:2] * (1 + mach.norm(dim=-1, keepdim=True)) * self.a_inf * self.dt / h
        a = F.gelu(self.cell(torch.cat([diff, mach, cfl], dim=-1)))
        out = self.out(F.gelu(self.face(torch.cat([a[:, :-1], a[:, 1:]], dim=-1))))     # [2 nb, B+1, B, outputs]

        # the 12 cells of each face, as differences to the mean of its two cells, through the shared stencils
        cells = torch.stack([T[:, i:i + B + 1, 1 + j:1 + j + B] for i, j in CELLS], dim=-2)     # [2 nb, B+1, B, 12, 4]
        x0 = 0.5 * (cells[..., LEFT, :] + cells[..., RIGHT, :])
        s0 = scales(x0)
        d = ((cells - x0[..., None, :]) / s0[..., None, :]).flatten(-2)
        y = (d @ self.stencils.flatten(1)).view(*d.shape[:-1], self.N, -1)
        y = ((self.r_max * torch.tanh(out[..., :self.N]))[..., None] * y).sum(dim=-2)

        if self.values:
            w = x0[..., 1] + s0[..., 1] * y[..., 0]
            p = torch.exp(x0[..., 3] + y[..., 1].clamp(-3, 3))
            weights = torch.softmax(out[..., self.N:].view(*d.shape[:-1], 4, len(CELLS)), dim=-1)
            rho, u, t, q = (weights * cells.transpose(-1, -2)).sum(dim=-1).unbind(-1)   # log rho', u', v', log P' of the gas that passes
            rho, q, g = rho.exp(), q.exp(), self.gamma
            mass = w * rho
            flux = torch.stack([mass, mass * u + p / g, mass * t,
                                w * (q / (g - 1) + p) + 0.5 * g * mass * (u**2 + t**2)], dim=-1)
        else:
            flux = flux_scale(x0[..., 0].exp(), s0[..., 1]) * (self.Absolute(x0[..., 1:3] / s0[..., 1:3]) + y)

        fx, fy = flux.chunk(2)
        return torch.stack([fx, torch.stack([fy[..., 0], fy[..., 2], fy[..., 1], fy[..., 3]], dim=-1)], dim=1), []

    def block_faces(self, X, l, s, bi, bj, real):
        '''
        X [Bt, 4, n, m] level, its block list (stencil.active_blocks) -> all faces Fx [Bt, 4, n+1, m], Fy [Bt, 4, n, m+1],
        0 where no block computes them. Fixed shapes, no GPU -> CPU sync.
        '''
        B, (Bt, _, n, m) = self.B, X.shape
        tiles = ghost_pad(X, 2, self.bc).unfold(2, B + 4, B).unfold(3, B + 4, B)[s, :, bi, bj]

        ex = self.cfg.get('execution', {})
        net, size = self.network(), (ex.get('chunk_size') or len(s) * B * B) // B**2
        if ex.get('checkpoint', False) and torch.is_grad_enabled():
            net = lambda t, l: checkpoint(self.local_update, t, l, use_reentrant=False)
        flux = torch.cat([net(t, l)[0] for t in tiles.split(size)])                     # [nb, 2, B+1, B, 4]

        # the last face of a block is also the first of the next block: written by the next one if that is active
        act = torch.zeros(Bt, n // B + 1, m // B + 1, dtype=torch.bool, device=X.device)
        act[s, bi, bj] = True
        r = torch.arange(B + 1, device=X.device)[:, None]
        c = torch.arange(B, device=X.device)
        faces = []
        for axis, (a, b, na, nb, after) in enumerate([(bi, bj, n, m, act[s, bi + 1, bj]), (bj, bi, m, n, act[s, bi, bj + 1])]):
            at = ((s * (na + 1) + a * B)[:, None, None] + r) * nb + b[:, None, None] * B + c     # [blocks, B+1, B]
            keep = real[:, None, None] & ((r < B) | ~after[:, None, None])
            flat = X.new_zeros(Bt * (na + 1) * nb + 1, 4)                               # last row: faces that are not kept
            flat[torch.where(keep, at, len(flat) - 1)] = flux[:, axis]
            faces.append(flat[:-1].view(Bt, na + 1, nb, 4))
        return faces[0].permute(0, 3, 1, 2), faces[1].permute(0, 3, 2, 1)

    def level_faces(self, X, M, cov, l, return_attn=False):
        '''as BTRASAC.level_faces: -> interior faces, [] (no attention maps), domain-edge faces'''
        blocks = active_blocks(M, self.B, self.cfg.get('execution', {}).get('block_pad', 1))
        fn = lambda X, *blocks: self.block_faces(X, l, *blocks)
        if len(blocks[0]) == 0:
            Bt, _, n, m = X.shape
            Fx, Fy = X.new_zeros(Bt, 4, n + 1, m), X.new_zeros(Bt, 4, n, m + 1)
        elif self.graphs_on(X):
            key = ('level_faces', l, tuple(X.shape), len(blocks[0]), self.network() is getattr(self, '_compiled', None))
            Fx, Fy = self.graphed(key, fn, X, *blocks)
        else:
            Fx, Fy = fn(X, *blocks)
        Fx_int, Fy_int, edges = split_edges(Fx, Fy)
        return Fx_int, Fy_int, [], edges

    def forward(self, X0, return_levels=False, return_attn=False):
        '''Same as BTRASAC.forward (flux/update.py)'''
        return conservative_forward(self, X0, self.level_faces, return_levels, return_attn)
