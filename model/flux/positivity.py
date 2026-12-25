'''
positivity.py

Floor on rho' and P' after the conservative update, with a count of floored cells.
This is the only step that breaks exact conservation.
parametrized_limit (BT-RASA-C, flux.limiter: parametrized): scales the face fluxes of cells that the update would
otherwise leave with too low density or pressure, so every cell stays positive and conservation stays exact. The floor
then stays only as a last resort.
'''
import torch
import torch.nn.functional as F

from model.stencil import ghost_pad

def floor_to_model(U, gamma, rho_min, p_min):
    '''
    U [Q, 4] scaled conserved (rho', rho'u', rho'v', E')
    ->
    R [Q, 4] model variables (log rho', u', v', log P') after the floor, n number of floored cells (0-d tensor)
    '''
    rho = U[:, 0]
    bad = rho < rho_min
    rho = rho.clamp(min=rho_min)
    u, v = U[:, 1] / rho, U[:, 2] / rho
    P = (gamma - 1) * (U[:, 3] - 0.5 * gamma * rho * (u**2 + v**2))
    bad = bad | (P < p_min)
    P = P.clamp(min=p_min)
    return torch.stack([rho.log(), u, v, P.log()], dim=-1), bad.sum()


def _pressure(U, gamma):
    '''U [B, 4, ...] scaled conserved -> P' [B, ...]'''
    return (gamma - 1) * (U[:, 3] - 0.5 * gamma * (U[:, 1]**2 + U[:, 2]**2) / U[:, 0])


def corners_ok(s, lam, U, g, k, gamma, eps):
    '''factors s * lam (s [Q], lam [4 faces, Q]), U [4, Q], g [4 faces, 4, Q] -> [Q] bool: all 15 corners keep rho', P' >= eps'''
    V = U[None]
    for f in range(4):                               # every corner so far, without and with face f: 1 -> 16
        V = torch.cat([V, V - k * (s * lam[f]) * g[f]])
    V = V[1:]                                        # [15, 4, Q] (corner 0 = no flux)
    return ((V[:, 0] >= eps) & (_pressure(V, gamma) >= eps)).all(0)


def cell_factors(U, Fx, Fy, M, k, gamma, eps, steps=10, graphed=None, pad=None):
    '''
    Per-cell face factors of the parametrized flux limiter, blending toward zero flux.
    U [B, 4, n, n] scaled conserved, Fx [B, 4, n+1, n], Fy [B, 4, n, n+1] (update.py layout), M [B, n, n] bool, k
    ->
    lam [B, 4 faces (E, W, N, S), n, n]: largest factors keeping rho', P' >= eps for any scaling of each face below its
    factor (1 outside M)
    density: the outgoing faces (mass flux out > 0) share min(1, (rho' - eps) / (k * total outgoing mass flux)); incoming
             faces 1 (the neighbour may cut them to 0, so inflow is not counted on)
    pressure: P' is concave and the update linear in the factors, so the 15 corners (each face at 0 or its factor) cover
             every choice below them; if a corner fails, all four factors shrink by one common s (bisection)
    Only the Q cells of M are checked, all corners in one batch, and only the cells that fail are bisected.
    graphed, pad (execution.cuda_graphs): RASA.graphed and Q -> padded Q. The first check then runs on a padded cell list
    (repeats of the first cell, dropped again), so few shapes occur, and is replayed as a CUDA graph. Same numbers.
    '''
    mass = torch.stack([Fx[:, 0, 1:], -Fx[:, 0, :-1], Fy[:, 0, :, 1:], -Fy[:, 0, :, :-1]], dim=1)   # [B, 4 faces, n, n], out of the cell
    out = k * mass.clamp(min=0).sum(1)                                                   # [B, n, n] mass leaving
    b, i, j = M.nonzero(as_tuple=True)
    Q = len(b)
    graphed = graphed if Q else None
    if graphed:
        b, i, j = (torch.cat([t, t[:1].expand(pad(Q) - Q)]) for t in (b, i, j))
    out, U = out[b, i, j], U[b, :, i, j].T                                               # [Q], [4, Q]
    g = torch.stack([Fx[b, :, i + 1, j], -Fx[b, :, i, j], Fy[b, :, i, j + 1], -Fy[b, :, i, j]]).transpose(1, 2)   # [4 faces, 4, Q]

    def first_check(out, U, g):
        '''-> density factors lam [4 faces, Q], cells whose corners all pass with them [Q]'''
        one = torch.ones_like(out)
        lam_out = torch.where(out > 0, ((U[0] - eps) / out.clamp(min=1e-30)).clamp(0, 1), one)
        lam = torch.where(g[:, 0] > 0, lam_out, torch.ones_like(g[:, 0]))
        return lam, corners_ok(one, lam, U, g, k, gamma, eps)

    if graphed:
        lam, good = graphed(('limiter_check', len(b), k, eps), first_check, out, U, g)
        b, i, j, out, U, g, lam, good = b[:Q], i[:Q], j[:Q], out[:Q], U[:, :Q], g[:, :, :Q], lam[:, :Q], good[:Q]
    else:
        lam, good = first_check(out, U, g)

    s = torch.ones_like(out)
    bad = (~good).nonzero(as_tuple=True)[0]
    if len(bad):
        lam_b, U_b, g_b = lam[:, bad], U[:, bad], g[:, :, bad]
        lo, hi = torch.zeros_like(s[bad]), torch.ones_like(s[bad])
        for _ in range(steps):
            mid = (lo + hi) / 2
            o = corners_ok(mid, lam_b, U_b, g_b, k, gamma, eps)
            lo, hi = torch.where(o, mid, lo), torch.where(o, hi, mid)
        s[bad] = lo
    full = torch.ones_like(mass)
    full[b, :, i, j] = (s * lam).T
    return full


def face_theta(lam):
    '''lam [B, 4 (E, W, N, S), n, n] -> tx [B, n+1, n], ty [B, n, n+1]: each face the smaller factor of its two cells'''
    tE, tW, tN, tS = lam.unbind(1)
    tx = torch.minimum(F.pad(tE, (0, 0, 1, 0), value=1.0), F.pad(tW, (0, 0, 0, 1), value=1.0))
    ty = torch.minimum(F.pad(tN, (1, 0), value=1.0), F.pad(tS, (0, 1), value=1.0))
    return tx, ty


def share_theta(lams, Ms, covs):
    '''
    lams cell_factors per level, Ms cells updated per level, covs cells covered by finer levels
    -> theta [(tx, ty)] per level, with the two fine faces under a refluxed coarse face and that face sharing one value
    (see parametrized_limit), faces with theta < 1 per level (0-d tensors). Fixed shapes, no sync.
    '''
    th = [face_theta(lam) for lam in lams]
    for l in range(1, len(lams)):
        (fx, fy), (cx, cy) = th[l - 1], th[l]
        c, m = covs[l].float(), Ms[l].float()
        mx = ((F.pad(c, (0, 0, 1, 0)) + F.pad(c, (0, 0, 0, 1))) > 0) & ((F.pad(m, (0, 0, 1, 0)) + F.pad(m, (0, 0, 0, 1))) > 0)
        my = ((F.pad(c, (1, 0)) + F.pad(c, (0, 1))) > 0) & ((F.pad(m, (1, 0)) + F.pad(m, (0, 1))) > 0)
        px = torch.minimum(cx, torch.minimum(fx[:, ::2, 0::2], fx[:, ::2, 1::2]))
        py = torch.minimum(cy, torch.minimum(fy[:, 0::2, ::2], fy[:, 1::2, ::2]))
        for sl in ((slice(None), slice(None, None, 2), slice(0, None, 2)), (slice(None), slice(None, None, 2), slice(1, None, 2))):
            fx[sl] = torch.where(mx, px, fx[sl])
        for sl in ((slice(None), slice(0, None, 2), slice(None, None, 2)), (slice(None), slice(1, None, 2), slice(None, None, 2))):
            fy[sl] = torch.where(my, py, fy[sl])
        th[l] = (torch.where(mx, px, cx), torch.where(my, py, cy))
    return th, [(tx < 1).sum() + (ty < 1).sum() for tx, ty in th]


def too_low(U, Fx, Fy, M, k, gamma, eps):
    '''the update of update.py, U - k * net flux out -> [B, n, n] bool: cells of M whose new rho' or P' is below eps (or NaN)'''
    V = U - k * ((Fx[:, :, 1:] - Fx[:, :, :-1]) + (Fy[..., 1:] - Fy[..., :-1]))
    return M & ~((V[:, 0] >= eps) & (_pressure(V, gamma) >= eps))


def ghost_strip(Us, Ms, covs, Fxs, Fys, bc):
    '''
    parametrized_limit's arrays per level -> the same with ghost cells on every side, one cell of the coarsest level wide
    (2^(L-1-l) cells on level l). States, masks and face fluxes are copied from the edge (outflow, so both faces of a ghost
    cell across the edge carry the edge face's flux) or taken from the opposite side (periodic).
    '''
    P = [2**(len(Us) - 1 - l) for l in range(len(Us))]
    cells = lambda A, p: ghost_pad(A, p, bc)
    mask = lambda M, p: cells(M[:, None].float(), p)[:, 0] > 0

    def x_faces(Fx, p):
        if bc != 'periodic':
            return cells(Fx, p)
        A = cells(Fx[:, :, :-1], p)                      # the last face is the first one again
        return torch.cat([A, A[:, :, 2 * p:2 * p + 1]], dim=2)
    return ([cells(U, p) for U, p in zip(Us, P)], [mask(M, p) for M, p in zip(Ms, P)], [mask(c, p) for c, p in zip(covs, P)],
            [x_faces(Fx, p) for Fx, p in zip(Fxs, P)],
            [x_faces(Fy.transpose(2, 3), p).transpose(2, 3) for Fy, p in zip(Fys, P)])


def parametrized_limit(Us, faces, Ms, covs, ks, gamma, eps, graphed=None, pad=None, bc='outflow'):
    '''
    Parametrized flux limiter (Xiong, Qiu and Xu 2014) over all levels at once, used only for the cells that need it.
    Us [B, 4, n_l, n_l] scaled conserved per level (start of the step), faces [(Fx, Fy)] per level with the coarse faces
    already refluxed from the raw fine faces, Ms cells updated per level, covs cells covered by finer levels, ks k per level
    ->
    limited faces [(Fx, Fy)] per level, faces with theta < 1 per level (0-d tensors)

    1. Update with the fluxes as they are. Cells whose new rho' or P' is below eps are marked.
    2. Marked cells take their cell_factors, all others 1. Update again with the scaled fluxes: this can take inflow from
       a neighbour, so more cells may be marked. Repeat until no unmarked cell is too low.
    Every cell then keeps rho', P' >= eps: an unmarked cell passed the check with the final fluxes, and cell_factors holds
    for any smaller factors. Cells stay marked, so this ends (at worst with all cells marked).
    Checking the update itself, not each cell's worst case, leaves correct fluxes alone at any CFL number.
    All this runs with a strip of ghost cells around the domain (ghost_strip, bc = boundary condition), so a domain-edge
    face takes the smaller factor of two cells like any other face.

    A face takes the smallest factor of the cells it actually updates. A fine face between A in M_l and B outside M_l
    changes B's parent C on level l+1 through C's refluxed face (B's own level-l update is thrown away). So the two fine
    faces under a refluxed coarse face that touches an M_{l+1} cell share one theta = min(their own, C's), and the coarse
    face takes it too: fine and coarse still exchange the same amounts. refinement_masks' one-cell ring of coarser cells
    around each finer region makes C an M_{l+1} cell and keeps a refluxed fine face from being refluxed again.
    theta is a constant in the backward pass.
    graphed, pad: as cell_factors (execution.cuda_graphs); the check and share_theta are then replayed as CUDA graphs too.
    '''
    L, shape = len(Us), tuple(Us[0].shape)
    run = lambda key, fn, *a: graphed((key, shape, tuple(ks), eps, bc), fn, *a) if graphed else fn(*a)
    per_level = lambda a: [a[i:i + L] for i in range(0, len(a), L)]

    def check(*a):
        '''Us, unmarked cells, Fx, Fy per level -> too-low cells per level, any of them (0-d)'''
        low = [too_low(U, Fx, Fy, M, k, gamma, eps) for U, M, Fx, Fy, k in zip(*per_level(a), ks)]
        return low, torch.stack([m.any() for m in low]).any()

    def first_check(*a):
        Us, Ms, _, Fxs, Fys = ghost_strip(*per_level(a), bc)
        return check(*Us, *Ms, *Fxs, *Fys)

    with torch.no_grad():
        inputs = (Us, Ms, covs, *zip(*faces))
        low, found = run('limiter_first', first_check, *(x for group in inputs for x in group))
        if not found:                                                          # the one GPU -> CPU sync of a step without cuts
            return faces, [torch.zeros_like(M[0, 0, 0], dtype=torch.long) for M in Ms]
        U, unmarked, cov, Fx, Fy = ghost_strip(*inputs, bc)
        M, lams = unmarked, [torch.ones_like(u) for u in U]                    # lams [B, 4 faces, n, n]
        while found:
            unmarked = [m & ~x for m, x in zip(unmarked, low)]
            lams = [torch.minimum(lam, cell_factors(u, fx, fy, x, k, gamma, eps, graphed=graphed, pad=pad))
                    for lam, u, fx, fy, x, k in zip(lams, U, Fx, Fy, low, ks)]
            th, _ = run('limiter_theta', lambda *a: share_theta(*per_level(a)), *lams, *M, *cov)
            low, found = run('limiter_update', check, *U, *unmarked, *(fx * tx[:, None] for fx, (tx, _) in zip(Fx, th)),
                             *(fy * ty[:, None] for fy, (_, ty) in zip(Fy, th)))
        th = [tuple(t[:, p:-p, p:-p] for t in txy) for txy, p in zip(th, [2**(L - 1 - l) for l in range(L)])]   # strip off
        n = [(tx < 1).sum() + (ty < 1).sum() for tx, ty in th]
    return [(Fx * tx[:, None], Fy * ty[:, None]) for (Fx, Fy), (tx, ty) in zip(faces, th)], n
