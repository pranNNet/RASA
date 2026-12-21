'''
far_field.py (FR-RASA)

Far-field operators: map the L1 state to a predicted change over the step, on the same grid.
Input [B, 5, n, n]: 4 model variables (log rho, u, v, log P) + a constant step channel k dt0 / dx.
Output [B, 4, n, n]: predicted change of the 4 model variables. Last layer zero-initialised, so an untrained
operator predicts no change (FR-RASA then starts as the bare base).
UNet: far_field_operator.type unet. WindowedAttention: far_field_operator.type windowed_attention (ablation).
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.stencil import ghost_pad


class Conv(nn.Module):
    '''3 x 3 conv with ghost cells from the boundary condition (outflow: replicate, periodic: wrapped)'''
    def __init__(self, c_in, c_out, bc):
        super().__init__()
        self.conv, self.bc = nn.Conv2d(c_in, c_out, 3), bc

    def forward(self, x):
        return self.conv(ghost_pad(x, 1, self.bc))


class UNet(nn.Module):
    '''
    U-Net, one resolution per entry of widths (n, n/2, n/4, ... ), two 3 x 3 convs + GELU per resolution,
    average pool down, bilinear up then concatenated with the skip, no normalisation, 1 x 1 output conv
    '''
    def __init__(self, c_in=5, c_out=4, widths=(16, 32, 48), bc='outflow'):
        super().__init__()
        block = lambda a, b: nn.Sequential(Conv(a, b, bc), nn.GELU(), Conv(b, b, bc), nn.GELU())
        self.down = nn.ModuleList([block(c_in if i == 0 else widths[i - 1], w) for i, w in enumerate(widths)])
        self.up = nn.ModuleList([block(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(len(widths) - 1))])
        self.out = nn.Conv2d(widths[0], c_out, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        for blk, s in zip(self.up, reversed(skips[:-1])):
            x = blk(torch.cat([F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False), s], 1))
        return self.out(x)


class WindowLayer(nn.Module):
    '''
    pre-norm transformer layer, attention inside w x w windows (Swin style), learned relative position bias per head.
    shift > 0: windows shifted by shift cells. Periodic: plain cyclic shift. Outflow: cyclic shift with Swin's mask,
    so no cell attends across the domain edge.
    '''
    def __init__(self, d, heads, hidden, w, shift, bc):
        super().__init__()
        self.h, self.w, self.shift, self.bc = heads, w, shift, bc
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.bias = nn.Parameter(torch.zeros(heads, (2 * w - 1) ** 2))
        r = torch.arange(w)
        pos = torch.stack(torch.meshgrid(r, r, indexing='ij')).flatten(1)          # [2, w*w]
        rel = (pos[:, :, None] - pos[:, None, :]) + (w - 1)                         # [2, w*w, w*w]
        self.register_buffer('rel_idx', rel[0] * (2 * w - 1) + rel[1], persistent=False)

    def windows(self, x):
        '''[B, n, n, d] -> [B * nw, w*w, d]'''
        B, n, _, d = x.shape
        w = self.w
        return x.view(B, n // w, w, n // w, w, d).permute(0, 1, 3, 2, 4, 5).reshape(-1, w * w, d)

    def edge_mask(self, n, device):
        '''[nw, w*w, w*w] additive mask: -inf between cells that came from different sides of the domain edge'''
        lab = torch.zeros(n, n, device=device)
        cuts = (slice(0, n - self.w), slice(n - self.w, n - self.shift), slice(n - self.shift, n))
        for a, si in enumerate(cuts):
            for b, sj in enumerate(cuts):
                lab[si, sj] = 3 * a + b
        lab = self.windows(lab[None, :, :, None])[..., 0]                           # [nw, w*w]
        return torch.zeros_like(lab[:, :, None] - lab[:, None]).masked_fill(lab[:, :, None] != lab[:, None], float('-inf'))

    def forward(self, x):
        '''x [B, n, n, d] -> [B, n, n, d]'''
        B, n, _, d = x.shape
        y = self.norm1(x)
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), (1, 2))
        t = self.windows(y)                                                         # [B*nw, w*w, d]
        q, k, v = self.qkv(t).view(t.shape[0], -1, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        mask = self.bias[:, self.rel_idx]                                           # [h, w*w, w*w]
        if self.shift and self.bc != 'periodic':
            mask = (mask[None] + self.edge_mask(n, x.device)[:, None]).repeat(B, 1, 1, 1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)                # [B*nw, h, w*w, d_h]
        o = self.proj(o.transpose(1, 2).reshape(t.shape[0], -1, d))
        w = self.w
        o = o.view(B, n // w, n // w, w, w, d).permute(0, 1, 3, 2, 4, 5).reshape(B, n, n, d)
        if self.shift:
            o = torch.roll(o, (self.shift, self.shift), (1, 2))
        x = x + o
        return x + self.mlp(self.norm2(x))


class WindowedAttention(nn.Module):
    '''
    one token per cell (5 inputs -> d), N_layers window layers (every second one shifted by w / 2),
    LayerNorm + linear head to 4 (zero-initialised)
    '''
    def __init__(self, c_in=5, c_out=4, d=64, N_layers=2, N_heads=4, N_hidden=128, window=8, bc='outflow'):
        super().__init__()
        self.embed = nn.Linear(c_in, d)
        self.layers = nn.ModuleList([WindowLayer(d, N_heads, N_hidden, window, (window // 2) * (i % 2), bc)
                                     for i in range(N_layers)])
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, c_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x = self.embed(x.permute(0, 2, 3, 1))
        for layer in self.layers:
            x = layer(x)
        return self.out(self.norm(x)).permute(0, 3, 1, 2)


def build_operator(cfg, bc):
    '''far_field_operator config section -> operator module'''
    kind = cfg.get('type', 'unet')
    if kind == 'unet':
        return UNet(widths=tuple(cfg.get('widths', (16, 32, 48))), bc=bc)
    if kind == 'windowed_attention':
        return WindowedAttention(d=cfg.get('d_model', 64), N_layers=cfg.get('N_layers', 2),
                                 N_heads=cfg.get('N_heads', 4), N_hidden=cfg.get('N_hidden', 128),
                                 window=cfg.get('window', 8), bc=bc)
    raise ValueError(f'far_field_operator.type must be unet or windowed_attention, not {kind}')
