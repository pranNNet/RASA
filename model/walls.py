'''
walls.py

Slip walls: domain edges that are walls, and solid rectangles inside the domain (e.g. a step). Works for every model
without changing its update: hooks around forward add mirrored ghost cells behind each wall, the model runs on that
larger grid as usual, and the ghost cells are cut off its outputs. Nothing is learned.
Used when physics.boundary_condition is a mapping (a plain string is the old single setting and adds no hooks):

  boundary_condition:
    x_lo: outflow                       # outflow | slip_wall, per side
    x_hi: outflow
    y_lo: slip_wall
    y_hi: outflow
    solid_blocks: [[0, 0.25, 0, 0.25]]  # [x0, x1, y0, y1] each, in units of Lx, Ly. Optional

Slip wall: a ghost cell copies the cell at the same distance on the other side of the wall, normal velocity negated.
Outflow sides get no ghost cells here: the model treats them as before.
Solid blocks: a cell beside a block needs it filled by mirroring along x, a cell above or below it by mirroring along y.
At a corner the two differ, so the model runs on both fillings (batch doubled) and each cell takes its own.
Conservative models (BT-RASA-C): at a wall face the mass, energy and tangential momentum fluxes are set to 0 and the
normal momentum flux (the pressure push) stays the learned one (close_walls, called by flux/update.py). Domain walls
then conserve mass and energy exactly. Beside a solid block's corner the two fillings can still give a face two
different fluxes, so totals are not exact there. out['edge'] is dropped (it would be the edge of the larger grid).
out['floor'] and out['theta'] also count ghost cells.
'''
import torch

SIDES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')


def flip_normal(X, axis):
    '''X [B, 4, ...] raw (rho, u, v, P) -> the same with the velocity along axis (0 = x, 1 = y) negated'''
    return torch.stack([-X[:, c] if c == 1 + axis else X[:, c] for c in range(4)], dim=1)


def pad_walls(X, pads):
    '''X [B, 4, n, m] raw, pads: ghost cells per side in the order of SIDES (0: no wall) -> X with the mirrored ghost cells'''
    for axis in (0, 1):
        d, n, (lo, hi) = 2 + axis, X.shape[2 + axis], pads[2 * axis: 2 * axis + 2]
        ghosts = lambda first, p: flip_normal(X.narrow(d, first, p).flip(d), axis)
        X = torch.cat([ghosts(0, lo), X, ghosts(n - hi, hi)], dim=d)
    return X


def fill_blocks(X, blocks, axis):
    '''
    X [B, 4, n, m] raw, blocks [(i0, i1, j0, j1)] in cells -> X with every block filled by mirroring the fluid along axis
    about the nearer of its two faces (a face on the domain edge doesn't count). A block that spans the domain along axis
    has no fluid on that side, so it is mirrored along the other axis
    '''
    X, along = X.clone(), axis
    for i0, i1, j0, j1 in blocks:
        spans = (i0, i1) == (0, X.shape[2]), (j0, j1) == (0, X.shape[3])
        axis = 1 - along if spans[along] else along
        d, n, (a, b) = 2 + axis, X.shape[2 + axis], ((i0, i1), (j0, j1))[axis]
        k = torch.arange(a, b, device=X.device)
        from_lo, from_hi = 2 * a - 1 - k, 2 * b - 1 - k
        src = from_hi if a == 0 else from_lo if b == n else torch.where(k - a < b - 1 - k, from_lo, from_hi)
        strip = X[:, :, :, j0:j1] if axis == 0 else X[:, :, i0:i1]
        X[:, :, i0:i1, j0:j1] = flip_normal(strip.index_select(d, src.clamp(0, n - 1)), axis)
    return X


def add_walls(model, walls):
    '''model: a RASA model, walls: the physics.boundary_condition mapping -> hooks on the model's forward'''
    dom, refine = model.cfg['physics']['domain'], model.cfg['refine']
    assert set(walls) <= {*SIDES, 'solid_blocks'}, f'unknown boundary_condition keys {set(walls)}'
    sides = [walls.get(s, 'outflow') for s in SIDES]
    assert set(sides) <= {'outflow', 'slip_wall'}, f'sides must be outflow or slip_wall, not {sides}'

    coarse = 2 ** (refine['n_levels'] - 1)                  # fine cells per coarsest cell
    p = 2 * (refine.get('block_size') or 4) * coarse        # ghost cells per wall: 2 blocks of the coarsest level
    pads = [p if s == 'slip_wall' else 0 for s in sides]
    blocks = []
    for b in walls.get('solid_blocks') or []:
        cells = [x * dom[N] / dom[L] for x, N, L in zip(b, ('Nx', 'Nx', 'Ny', 'Ny'), ('Lx', 'Lx', 'Ly', 'Ly'))]
        blocks.append(tuple(round(c) for c in cells))
        assert all(abs(c - r) < 1e-6 and r % coarse == 0 for c, r in zip(cells, blocks[-1])), \
            f'solid block {b}: every face must lie on a cell face of the coarsest level ({coarse} fine cells)'

    def used_cells(n, m, device):
        '''-> [copies, n, m] bool: the fluid cells that each copy of the batch gives'''
        if not blocks:
            return torch.ones(1, n, m, dtype=torch.bool, device=device)
        solid, beside = torch.zeros(2, n, m, dtype=torch.bool, device=device).unbind(0)
        for i0, i1, j0, j1 in blocks:
            solid[i0:i1, j0:j1] = True
            beside[:, j0:j1] = True
        return torch.stack([beside & ~solid, ~beside & ~solid])     # filled along x, filled along y

    def close_walls(Fx, Fy, l):
        '''
        Fx [B, 4, n-1, m], Fy [B, 4, n, m-1] interior faces of level l on the larger grid (index k: between cells k and k + 1)
        -> the same with only the normal momentum flux left at wall and block faces
        '''
        n, m, s = Fy.shape[2], Fx.shape[3], 2**l
        x0, x1, y0, y1 = pads[0] // s, n - pads[1] // s, pads[2] // s, m - pads[3] // s     # the domain on this grid
        rows, cols = slice(None), slice(None)
        at_x = [(x, cols) for x, q in ((x0, pads[0]), (x1, pads[1])) if q]
        at_y = [(rows, y) for y, q in ((y0, pads[2]), (y1, pads[3])) if q]
        for i0, i1, j0, j1 in blocks:
            i0, i1, j0, j1 = x0 + i0 // s, x0 + i1 // s, y0 + j0 // s, y0 + j1 // s
            at_x += [(x, slice(j0, j1)) for x in (i0, i1) if 0 < x < n]
            at_y += [(slice(i0, i1), y) for y in (j0, j1) if 0 < y < m]
        keep_x, keep_y = torch.ones_like(Fx[0]), torch.ones_like(Fy[0])                     # [4, faces]
        for c in range(4):
            for x, c_ in at_x if c != 1 else []:
                keep_x[c, x - 1, c_] = 0
            for r, y in at_y if c != 2 else []:
                keep_y[c, r, y - 1] = 0
        return Fx * keep_x, Fy * keep_y

    def before(model, args):
        X = args[0]
        copies = [fill_blocks(X, blocks, axis) for axis in (0, 1)] if blocks else [X]
        return (pad_walls(torch.cat(copies), pads), *args[1:])

    def after(model, args, output):
        dZ, out = output if isinstance(output, tuple) else (output, None)
        cut = lambda A, s=1: A[..., pads[0] // s: A.shape[-2] - pads[1] // s, pads[2] // s: A.shape[-1] - pads[3] // s]
        dZ = cut(dZ)
        use = used_cells(*dZ.shape[-2:], dZ.device)
        C = len(use)
        B = len(dZ) // C
        # each cell from its copy, 0 in solids
        merge = lambda A, u: torch.where(u, A.reshape(C, B, *A.shape[1:]), torch.zeros_like(A[:1])).sum(0)
        dX = merge(dZ, use[:, None, None])
        if out is None:
            return dX

        out = {k: v for k, v in out.items() if k != 'edge'}
        masks, levels, attn = [], [], []
        for l, (M, (x, (b, i, j))) in enumerate(zip(out['masks'], out['levels'])):
            s = 2**l
            u = use[:, ::s, ::s]
            masks.append(merge(cut(M, s), u[:, None]) > 0)
            i, j, (n, m) = i - pads[0] // s, j - pads[2] // s, u.shape[1:]
            keep = (i >= 0) & (i < n) & (j >= 0) & (j < m) & u[b // B, i.clamp(0, n - 1), j.clamp(0, m - 1)]
            levels.append((x[keep], (b[keep] % B, i[keep], j[keep])))
            if 'attn' in out:
                attn.append([w[keep] for w in out['attn'][l]])
        out.update(masks=masks, levels=levels, **({'attn': attn} if attn else {}))
        return dX, out

    model.close_walls = close_walls
    model.register_forward_pre_hook(before)
    model.register_forward_hook(after)
