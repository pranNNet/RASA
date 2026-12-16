'''
positivity.py

Floor on rho' and P' after the conservative update, with a count of floored cells.
This is the only step that breaks exact conservation.
parametrized_limit (BT-RASA-C, flux.limiter: parametrized): scales face fluxes before the update so every cell stays
positive and conservation stays exact. The floor then stays only as a last resort.
'''
import torch
import torch.nn.functional as F

def floor_to_model(U, gamma, rho_min, p_min):
    '''
    U [Q, 4] scaled conserved (rho', rho'u', rho'v', E')
    ->
    R [Q, 4] model variables (log rho', u', v', log P') after the floor, n number of floored cells
    '''
    rho = U[:, 0]
    bad = rho < rho_min
    rho = rho.clamp(min=rho_min)
    u, v = U[:, 1] / rho, U[:, 2] / rho
    P = (gamma - 1) * (U[:, 3] - 0.5 * gamma * rho * (u**2 + v**2))
    bad = bad | (P < p_min)
    P = P.clamp(min=p_min)
    return torch.stack([rho.log(), u, v, P.log()], dim=-1), int(bad.sum())


def _pressure(U, gamma):
    '''U [B, 4, ...] scaled conserved -> P' [B, ...]'''
    return (gamma - 1) * (U[:, 3] - 0.5 * gamma * (U[:, 1]**2 + U[:, 2]**2) / U[:, 0])


def cell_factors(U, Fx, Fy, M, k, gamma, eps, steps=10):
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
    '''
    g = torch.stack([Fx[:, :, 1:], -Fx[:, :, :-1], Fy[..., 1:], -Fy[..., :-1]], dim=1)   # [B, 4 faces, 4, n, n], out of the cell
    out = k * g[:, :, 0].clamp(min=0).sum(1)                                             # [B, n, n] mass leaving
    lam_out = torch.where(out > 0, ((U[:, 0] - eps) / out.clamp(min=1e-30)).clamp(0, 1), torch.ones_like(out))
    lam = torch.where(g[:, :, 0] > 0, lam_out[:, None], torch.ones_like(g[:, :, 0]))

    def ok(s):
        good = torch.ones_like(M)
        for c in range(1, 16):
            V = U
            for f in range(4):
                if (c >> f) & 1:
                    V = V - k * (s * lam[:, f])[:, None] * g[:, f]
            good = good & (V[:, 0] >= eps) & (_pressure(V, gamma) >= eps)
        return good

    one = torch.ones_like(out)
    good = ok(one) | ~M
    s = one
    if not good.all():
        lo, hi = torch.zeros_like(out), one
        for _ in range(steps):
            mid = (lo + hi) / 2
            o = ok(mid)
            lo, hi = torch.where(o, mid, lo), torch.where(o, hi, mid)
        s = torch.where(good, one, lo)
    return torch.where(M[:, None], s[:, None] * lam, torch.ones_like(lam))


def face_theta(lam):
    '''lam [B, 4 (E, W, N, S), n, n] -> tx [B, n+1, n], ty [B, n, n+1]: each face the smaller factor of its two cells'''
    tE, tW, tN, tS = lam.unbind(1)
    tx = torch.minimum(F.pad(tE, (0, 0, 1, 0), value=1.0), F.pad(tW, (0, 0, 0, 1), value=1.0))
    ty = torch.minimum(F.pad(tN, (1, 0), value=1.0), F.pad(tS, (0, 1), value=1.0))
    return tx, ty


def parametrized_limit(Us, faces, Ms, covs, ks, gamma, eps):
    '''
    Parametrized flux limiter (Xiong, Qiu and Xu 2014) over all levels at once, finest first.
    Us [B, 4, n_l, n_l] scaled conserved per level (start of the step), faces [(Fx, Fy)] per level with the coarse faces
    already refluxed from the raw fine faces, Ms cells updated per level, covs cells covered by finer levels, ks k per level
    ->
    limited faces [(Fx, Fy)] per level, faces with theta < 1 per level

    A face takes the smallest factor of the cells it actually updates. A fine face between A in M_l and B outside M_l
    changes B's parent C on level l+1 through C's refluxed face (B's own level-l update is thrown away). So the two fine
    faces under a refluxed coarse face that touches an M_{l+1} cell share one theta = min(their own, C's), and the coarse
    face takes it too: fine and coarse still exchange the same amounts. refinement_masks' one-cell ring of coarser cells
    around each finer region makes C an M_{l+1} cell and keeps a refluxed fine face from being refluxed again.
    theta is a constant in the backward pass.
    '''
    with torch.no_grad():
        th = [face_theta(cell_factors(U, Fx, Fy, M, k, gamma, eps)) for U, (Fx, Fy), M, k in zip(Us, faces, Ms, ks)]
        for l in range(1, len(Us)):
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
        n = [int((tx < 1).sum() + (ty < 1).sum()) for tx, ty in th]
    return [(Fx * tx[:, None], Fy * ty[:, None]) for (Fx, Fy), (tx, ty) in zip(faces, th)], n
