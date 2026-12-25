'''
bw_rasa.py

BW-RASA (block-write): RASA with one network pass per B x B block instead of one per cell.
tile (block + 2 ghost cells) -> MLP -> N gains for each cell of the block
each cell: x_new = centre + sum_n gain_n * (stencil_n applied to the cell's own 17 tap differences)
The N stencils (17 taps x 4 variables -> 4) are learned and shared by all cells and levels.
Block masks and tiles are BT-RASA's; levels and level consistency are RASA's. No attention.
'''
import torch
import torch.nn as nn

from model.rasa import RASA
from model.stencil import OFFSETS, CENTER, gather_tiles, active_blocks


def velocity_scale(x):
    '''
    x [Q, 4] model variables -> [Q, 4]: (1, c', c', 1), c' = sqrt(P'/rho') sound speed in units of a_inf
    '''
    c = torch.exp(0.5 * (x[:, 3] - x[:, 0]))
    one = torch.ones_like(c)
    return torch.stack([one, c, c, one], dim=-1)


class BWRASA(RASA):
    def build_network(self, cfg):
        N, d = cfg['block_write']['N_stencils'], cfg['block_write']['N_hidden']
        self.r_max = cfg['block_write']['r_max']
        self.B = cfg['refine']['block_size']
        self.dt = cfg['physics']['domain']['dt']
        self.dx = cfg['physics']['domain']['Lx'] / cfg['physics']['domain']['Nx']

        # where each tile cell sits among the block's B * B * 17 taps
        B, T, K = self.B, self.B + 4, len(OFFSETS)
        at = {(q // B + di, q % B + dj): K * q + k for q in range(B * B) for k, (di, dj) in enumerate(OFFSETS.tolist())}
        self.register_buffer('tile', torch.tensor([at[i, j] for i in range(-2, B + 2) for j in range(-2, B + 2)]))

        self.net = nn.Sequential(
            nn.Linear(4 * T * T + 3, d),        # tile, Mach vector, Courant number
            nn.GELU(),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, B * B * N)
        )
        self.stencils = nn.Parameter(torch.randn(4 * K, N, 4) / (4 * K) ** 0.5)

        # zero-init the last layer so all gains = 0, and starts at delta = 0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def blocks(self, M):
        '''active-block list of a level (RASA.blocks)'''
        return active_blocks(M, self.B, self.cfg.get('execution', {}).get('block_pad', 1))

    def gather(self, X, M, blocks=None):
        '''
        tiles, as BT-RASA: every cell of every active block is computed, keep marks the ones written back.
        blocks: self.blocks(M) if already built
        '''
        return gather_tiles(X, M, self.B, pad=self.cfg.get('execution', {}).get('block_pad', 1), bc=self.bc, blocks=blocks)

    def local_update(self, taps, l, return_attn=False):
        '''
        taps [Q, 17, 4] model variables of whole blocks (Q = blocks * B * B, block by block), l level
        ->
        x_new [Q, 4], [] (no attention maps)
        '''
        # network input: the tile as differences from its mean, and the mean state's Mach vector and Courant number
        tile = taps.reshape(-1, self.B ** 2 * taps.shape[1], 4)[:, self.tile]   # [blocks, T * T, 4]
        mean = tile.mean(dim=1)                                                 # [blocks, 4]
        s = velocity_scale(mean)
        h = 2**l * self.dx
        diff = torch.asinh((tile - mean[:, None]) / s[:, None] / h)
        mach = mean[:, 1:3] / s[:, 1:3]
        cfl = s[:, 1:2] * (1 + mach.norm(dim=-1, keepdim=True)) * self.a_inf * self.dt / h

        gain = self.r_max * torch.tanh(self.net(torch.cat([diff.flatten(1), mach, cfl], dim=-1)))
        gain = gain.reshape(len(taps), -1)                                      # [Q, N]

        # every cell: its own tap differences through the shared stencils, mixed by its gains
        x_c = taps[:, CENTER]
        s = velocity_scale(x_c)
        d = ((taps - x_c[:, None]) / s[:, None]).flatten(1)                     # [Q, 68]
        out = (d @ self.stencils.flatten(1)).view(len(taps), -1, 4)             # [Q, N, 4]
        return x_c + (gain[..., None] * out).sum(dim=1) * s, []
