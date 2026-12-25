'''
stencil.py

gathers the 17 taps per query cell, one level at a time 
'''
import torch
import torch.nn.functional as F

# (di, dj) in index units of level being gathered 
OFFSETS = torch.tensor(
    [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)] 
    + [(-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (-2, 2), (2, -2), (2, 2)] #second ring: distance-2 axis and diagonal taps
)
RING = torch.tensor([0] * 9 + [1] * 8) 
CENTER = 4 # row 4 of query is (0, 0)
PAD_MODE = {'outflow': 'replicate', 'periodic': 'circular'}   # physics.boundary_condition -> F.pad mode


def ghost_pad(X, g, bc='outflow'):
    '''
    X [B, C, n, m] -> [B, C, n + 2g, m + 2g]: g ghost cells on every side (physics.boundary_condition)
    - outflow: each ghost cell copies the nearest edge cell (zero gradient)
    - periodic: ghost cells are the cells from the opposite side (the domain wraps)
    '''
    return F.pad(X, (g, g, g, g), mode=PAD_MODE[bc])


def gather_stencil(X, M, bc='outflow'):
    '''
    X [B, C, n, n] level values, M [B, n, n] bool mask, bc boundary condition (ghost_pad)
    ->
    taps [Q, 17, C], (b, i, j) each [Q]

    - Q = number of 'True' cells in M, in row-major order (same as M.nonzero)
    - dense build: pad once by 2 with edge values, take 17 shifted slices, then keep the masked cells.
      Edge padding (outflow) = the old index clamp (cells past the edge read the nearest edge cell).
    '''
    b, i, j = M.nonzero(as_tuple=True)      # [Q] each
    nx, ny = X.shape[-2:]

    Xp = ghost_pad(X, 2, bc).permute(0, 2, 3, 1)                       # [B, nx+4, ny+4, C]
    dense = torch.stack([Xp[:, 2 + di: 2 + di + nx, 2 + dj: 2 + dj + ny]
                         for di, dj in OFFSETS.tolist()], dim=-2)       # [B, nx, ny, 17, C]
    return dense[M], (b, i, j)




def active_blocks(M, B, pad=1):
    '''
    gather_tiles' block list. M [Bt, n, n] bool mask, B block size, pad as gather_tiles
    -> s, bi, bj [nb padded] sample and block row / column of each active block (padding repeats block 0),
       real [nb padded] bool (not padding). One GPU -> CPU sync (nonzero); the rest of gather_tiles has none.
    '''
    act = F.max_pool2d(M.float()[:, None], B)[:, 0].bool()     # [Bt, n/B, n/B]
    s, bi, bj = act.nonzero(as_tuple=True)                     # [nb] each
    nb = len(s)
    n_pad = -(-nb // pad) * pad - nb
    real = torch.arange(nb + n_pad, device=M.device) < nb
    s, bi, bj = (torch.cat([t, t[:1].expand(n_pad)]) for t in (s, bi, bj))
    return s, bi, bj, real


def gather_tiles(X, M, B, pad=1, g=2, bc='outflow', offsets=OFFSETS, blocks=None):
    '''
    BT-RASA: gather every active B x B block of a level as one tile with g ghost cells.
    X [Bt, C, n, n] level values, M [Bt, n, n] bool mask, B block size,
    pad: block count rounded up to a multiple of pad (fixed shapes), g ghost cells (2 for 17 taps),
    bc boundary condition (ghost_pad), offsets [K, 2] tap offsets (default the 17 taps; |offset| <= g),
    blocks: active_blocks(M, B, pad) if already built (then no GPU -> CPU sync here)
    ->
    taps [nb * B * B, K, C], (b, i, j) each [nb * B * B], keep [nb * B * B] bool

    - active block = any cell of M in it. Every cell of an active block is computed.
    - keep: cell is in M and its block is not padding (only these are written back / in the loss)
    - padded blocks repeat block 0 and are never kept
    - edge padding as gather_stencil, so kept cells get exactly gather_stencil's taps
    - order: block, then row, then column inside the block (whole tiles stay together in chunks)
    '''
    C, T = X.shape[1], B + 2 * g

    s, bi, bj, real = active_blocks(M, B, pad) if blocks is None else blocks

    # pad once, then one strided view: tile (p, q) covers cells pB - g ... pB + B + g - 1
    Xp = ghost_pad(X, g, bc)
    tiles = Xp.unfold(2, T, B).unfold(3, T, B)[s, :, bi, bj]   # [nb, C, T, T]

    # K shifted B x B views of each tile
    taps = torch.stack([tiles[:, :, g + di: g + di + B, g + dj: g + dj + B]
                        for di, dj in offsets.tolist()], dim=1)    # [nb, K, C, B, B]
    taps = taps.permute(0, 3, 4, 1, 2).reshape(-1, len(offsets), C)   # [nb*B*B, K, C]

    # cell coordinates
    r = torch.arange(B, device=X.device)
    i = (bi[:, None, None] * B + r[None, :, None]).expand(-1, B, B).reshape(-1)
    j = (bj[:, None, None] * B + r[None, None, :]).expand(-1, B, B).reshape(-1)
    b = s[:, None, None].expand(-1, B, B).reshape(-1)

    keep = M[b, i, j] & real[:, None].expand(-1, B * B).reshape(-1)     # = real.repeat_interleave(B * B)
    return taps, (b, i, j), keep



# ---------------------------------- LS-RASA: ring stencil ----------------------------------
# 8 directions of a ring, same order as OFFSETS[9:] (axis taps, then diagonals)
RING8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
RING_SPACING = (2, 4, 8)
# 33 taps: own-level 3 x 3 (same order as OFFSETS[:9], so CENTER = 4 and rpac.DIRS still apply),
# then rings of 8 at 2, 4, 8 cells, in units of the level's spacing s
RING_OFFSETS = torch.tensor(OFFSETS[:9].tolist() + [(D * a, D * b) for D in RING_SPACING for a, b in RING8])   # LS-RASA default (ring_offsets())


_RING8_ON = {}
def _ring8(device):
    '''RING8 as a [8, 2] tensor on device, copied there once (a host -> GPU copy each call would stall the CPU)'''
    if device not in _RING8_ON:
        _RING8_ON[device] = torch.tensor(RING8, device=device)
    return _RING8_ON[device]


def gather_rings(X, M, B=None, pad=1, rings='averaged', gamma=1.4, spacing=RING_SPACING, own=9, sources=None):
    '''
    X [Bt, C, n, n] one level (model variables), M [Bt, n, n] bool,
    B block size (tiles as gather_tiles) or None (per cell, as gather_stencil)
    spacing: ring distances in units of the level's spacing (powers of 2), own: own-level taps kept (9 or 17)
    sources: ring_sources(X, rings, gamma, spacing), if already built (LS-RASA builds them as a CUDA graph)
    ->
    taps [Q, own + 8 * len(spacing), C], (b, i, j) each [Q], keep [Q] bool (None if B is None)

    - taps 0 to own-1: the cell's own-level taps (OFFSETS order: 3 x 3, then the distance-2 taps)
    - then rings of 8 at each spacing D (default 2s, 4s, 8s: 33 taps).
        'averaged': the level averaged by D (conserved averaging, as build_levels = context
                    arrays l+1 to l+3), bilinear-interpolated to the exact tap point
        'dilated':  own-level cell at that offset (comparison with averaged rings)
    - domain edges: replicate. Bilinear with align_corners=False holds the edge value past the last
      coarse centre, which is the same as replicate padding the coarse array.
    '''
    if B:
        taps, (b, i, j), keep = gather_tiles(X, M, B, pad)
    else:
        (taps, (b, i, j)), keep = gather_stencil(X, M), None

    if sources is None:
        sources = ring_sources(X, rings, gamma, spacing)
    out = [taps[:, :own]]
    ring = _ring8(X.device)                                             # [8, 2]
    for D, Up in zip(spacing, sources):
        # all 8 ring taps in one indexed lookup
        out.append(Up[b[:, None], i[:, None] + D + D * ring[:, 0], j[:, None] + D + D * ring[:, 1]])   # [Q, 8, C]
    return torch.cat(out, dim=1), (b, i, j), keep


def ring_sources(X, rings='averaged', gamma=1.4, spacing=RING_SPACING):
    '''
    X [Bt, C, n, n] one level -> per spacing D, the ring source at every cell centre of the level, replicate-padded
    by D, channels last [Bt, n + 2D, n + 2D, C] (gather_rings reads the ring taps from these). Fixed shapes, no sync.
    '''
    from model.consistency import build_levels   # here, so stencil.py has no import at load time
    # context array r = the level averaged by 2^r
    ctx = build_levels(X, max(spacing).bit_length(), gamma) if rings == 'averaged' and spacing else None
    out = []
    for D in spacing:
        U = X if ctx is None else F.interpolate(ctx[D.bit_length() - 1], scale_factor=D, mode='bilinear', align_corners=False)
        out.append(F.pad(U, (D, D, D, D), mode='replicate').permute(0, 2, 3, 1))
    return out


def ring_offsets(spacing=RING_SPACING, own=9):
    '''tap offsets [own + 8 * len(spacing), 2] of gather_rings, in units of the level's spacing'''
    return torch.tensor(OFFSETS[:own].tolist() + [(D * a, D * b) for D in spacing for a, b in RING8])
