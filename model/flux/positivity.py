'''
positivity.py

Floor on rho' and P' after the conservative update, with a count of floored cells.
This is the only step that breaks exact conservation.
theta_limit (BT-RASA-C, flux.limiter: theta): scales face fluxes before the update so every cell stays positive
and conservation stays exact. The floor then stays only as a last resort.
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


def _part_theta(U, w, gamma, eps, steps=10):
    '''
    Largest theta in [0, 1] with rho' >= eps and P' >= eps at U - theta w.
    U, w [B, 4, n, n] -> theta [B, n, n]
    rho' is linear in theta (closed form). P' is concave in U, so its safe set is one interval [0, theta*]: bisection.
    '''
    th_r = torch.where(w[:, 0] > 0, ((U[:, 0] - eps) / w[:, 0]).clamp(0, 1), torch.ones_like(U[:, 0]))

    def ok(th):
        V = U - th[:, None] * w
        return (V[:, 0] >= eps) & (_pressure(V, gamma) >= eps)

    good = ok(th_r)
    lo, hi = torch.zeros_like(th_r), th_r
    for _ in range(steps):
        mid = (lo + hi) / 2
        o = ok(mid)
        lo, hi = torch.where(o, mid, lo), torch.where(o, hi, mid)
    return torch.where(good, th_r, lo)


def theta_limit(U, Fx, Fy, M, fixed, k, gamma, eps):
    '''
    U [B, 4, n, n] scaled conserved of the level, faces Fx [B, 4, n+1, n], Fy [B, 4, n, n+1] (flux/update.py layout),
    M [B, n, n] bool cells being updated, fixed = (mx [B, n+1, n], my [B, n, n+1]) faces left alone (refluxed),
    k = a_inf dt / s
    ->
    Fx, Fy scaled by theta per face, number of faces with theta < 1

    Per cell, U - k sum_f g_f = (1/4) sum_f (U - 4k theta_f g_f) (Hu, Adams and Shu 2013), g_f = the face's flux
    signed out of the cell. Each part gets the largest theta_f in [0, 1] keeping rho', P' >= eps. A face takes the
    min theta of its two cells (cells outside M: 1), so every M cell stays positive and conservation stays exact.
    theta is a constant in the backward pass.
    '''
    with torch.no_grad():
        g = (Fx[:, :, 1:], -Fx[:, :, :-1], Fy[..., 1:], -Fy[..., :-1])          # E, W, N, S, each [B, 4, n, n]
        one = torch.ones_like(U[:, 0])
        tE, tW, tN, tS = (torch.where(M, _part_theta(U, 4 * k * gf, gamma, eps), one) for gf in g)
        tx = torch.minimum(F.pad(tE, (0, 0, 1, 0), value=1.0), F.pad(tW, (0, 0, 0, 1), value=1.0))   # [B, n+1, n]
        ty = torch.minimum(F.pad(tN, (1, 0), value=1.0), F.pad(tS, (0, 1), value=1.0))             # [B, n, n+1]
        tx = torch.where(fixed[0], torch.ones_like(tx), tx)
        ty = torch.where(fixed[1], torch.ones_like(ty), ty)
        n = int((tx < 1).sum() + (ty < 1).sum())
    return Fx * tx[:, None], Fy * ty[:, None], n
