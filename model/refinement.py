'''
refinement.py

refinement indicator calculations and masking for levels

assignments refinements level to each part of domain
'''
import torch
import torch.nn.functional as F

from model.stencil import ghost_pad

def grad_indicator(W, bc='outflow'):
    '''
    W [B, 4, n, n] primatives (log(rho), u, v, log(P)), bc boundary condition (ghost_pad)
    ->
    g [B, n, n] |grad log

    Central Diff. with ghost cells (outflow: replicate padding, periodic: wrapped)
    - grid spacing independent
    '''

    f = ghost_pad(W[:, 0::3], 1, bc) # [B, 2, n+2, n+2] channels 0 and 3 (a slice: no index copy to the GPU, no sync)

    dx = (f[..., 2:, 1:-1] - f[..., :-2, 1:-1]) / 2 # [B, 2, n, n]
    dy = (f[..., 1:-1, 2:] - f[..., 1:-1, :-2]) / 2  # y along columns (dim 3, j)

    return torch.sqrt(dx**2 + dy**2).sum(dim=1)

# -------------------------------------- HELPERS --------------------------------------
# Masks are bool [B, n, n]

def dilate(r, k, bc='outflow'):
   '''
   grow True regions by k//2 cells on every side
   - cell is true if any cell in k x k window is True
   - periodic: the window wraps around the domain edges
   '''  
   if bc == 'periodic':
       return F.max_pool2d(ghost_pad(r.float()[:, None], k//2, bc), k, stride=1)[:, 0].bool()
   return F.max_pool2d(r.float()[:, None], k, stride=1, padding=k//2)[:, 0].bool()

def up(r, s=2):
    '''
    Raise resolution by s: copy cells into s x s block
    '''
    return r.repeat_interleave(s, dim=1).repeat_interleave(s, dim=2) 

def down(r):
    '''
    Halve resolution: coarse cell is True if ANY of its 2 x 2 fine cells is
    '''
    return F.max_pool2d(r.float()[:, None], 2)[:, 0].bool()

def round_up(r, B):
    '''
    Round a region up to whole B x B blocks: a block is True if ANY of its cells is
    '''
    return up(F.max_pool2d(r.float()[:, None], B)[:, 0].bool(), B)

def block_waste(cell_masks, block_masks, B):
    '''
    w = cells computed with blocks / cells computed with per-cell masks
    - with blocks, every block holding a cell of M_l is computed whole (B x B cells of level l)
    '''
    blocks = sum(int(F.max_pool2d(M.float()[:, None], B).sum()) for M in block_masks)
    cells = sum(int(M.sum()) for M in cell_masks)
    return blocks * B * B / cells

def refinement_masks(levels, tol, w, indicator = 'lvf', B = None, extra = None, bc = 'outflow'):
    '''
    levels: list of M primative arrays (fine -> coarse)
        - levels[l] : [B, 4, N/2^l, N/2^l]
    tol: refine a cell if g > tol
    w: dilation, in cells
    B: block size (BT-RASA). None = per-cell masks (v1.1). If set, each level's region is
       rounded up to whole B x B blocks of that level before the coarser level is built from it
    extra: LS-RASA large steps. List, one int per level: grow level l's refined region by extra[l]
       cells of level l (then 2 x 2 aligned) before rounding to blocks. None = v1.1 / BT-RASA
    bc: boundary condition (outflow | periodic) for the indicator and every dilation
    ->
    masks: list of M bool arrays (fine -> coarse)
        - masks[l] : [B, N/2^l, N/2^l]
        - True where l is used
    '''
    M = len(levels)

    # region[l] = cells on level l or finer (on l's grid)
    region = [None] * M
    region[M - 1] = torch.ones_like(grad_indicator(levels[M - 1]), dtype=torch.bool)

    # Pass 1: refine cells 
    for l in range(M - 1, 0, -1):
        g = grad_indicator(levels[l], bc)

        # only cells in this level's region can be refined
        mark = (g > tol) & region[l]
        # dilate as needed
        mark = dilate(mark, 2 * w + 1, bc)
        # one level-l cell = 2x2 cells of level l-1
        region[l - 1] = up(mark)

    # Large steps: grow each refined region by extra[l] cells, keep it 2 x 2 aligned
    if extra:
        for l in range(M - 1):
            if extra[l] > 0:
                region[l] = up(down(dilate(region[l], 2 * extra[l] + 1, bc)))

    # Pass 2: coursen as needed
    for l in range(M - 1):
        if B:
            region[l] = round_up(region[l], B)
        child = down(region[l]) # child region on parent's grid
        region[l + 1] = region[l + 1] | dilate(child, 3, bc) # cover child + 1-cell ring

        if l + 1 < M - 1:
            # each cell of level must be whole cell of level above it
            region[l + 1] = up(down(region[l + 1]))

    # Final masks: level l = region minus finer parts
    masks = [region[0]]
    for l in range(1, M):
        masks.append(region[l] & ~down(region[l - 1]))
    return masks