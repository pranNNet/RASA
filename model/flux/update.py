'''
update.py

Shared step after the network for RPA-C, RFA and BT-RASA-C: domain-edge faces, refluxing,
the parametrized flux limiter (flux.limiter: parametrized), the conservative update and the floor.
conservative_forward is the forward pass all three call.

Face arrays on a level with n x n cells:
  Fx [B, 4, n+1, n]: Fx[:, :, k, j] is the face between rows k-1 and k (k = 0 and n are domain edges)
  Fy [B, 4, n, n+1]: same along columns
'''
import torch
import torch.nn.functional as F

from model.consistency import build_levels, level_consistency, pool_mask, to_conservative
from model.refinement import refinement_masks
from model.flux.positivity import floor_to_model, parametrized_limit


def with_edges(Fx_int, Fy_int, edges):
    '''
    interior faces Fx_int [B, 4, n-1, n], Fy_int [B, 4, n, n-1] and the model's domain-edge faces
    edges = (x_lo [B, 4, 1, n], x_hi, y_lo [B, 4, n, 1], y_hi) -> Fx [B, 4, n+1, n], Fy [B, 4, n, n+1].
    Edges are outflow: each model builds them consistently with the stencil's replicate padding.
    '''
    x_lo, x_hi, y_lo, y_hi = edges
    return torch.cat([x_lo, Fx_int, x_hi], dim=2), torch.cat([y_lo, Fy_int, y_hi], dim=3)


def covered_faces(cov):
    '''
    cov [B, n, n] bool cells covered by the finer level
    -> mx [B, n+1, n], my [B, n, n+1] bool: faces touching a covered cell (the faces reflux replaces)
    '''
    c = cov.float()
    cx = F.pad(c, (0, 0, 1, 1))                                       # [B, n+2, n]
    cy = F.pad(c, (1, 1))                                             # [B, n, n+2]
    return (cx[:, :-1] + cx[:, 1:]) > 0, (cy[..., :-1] + cy[..., 1:]) > 0


def reflux(Fx, Fy, Fx_fine, Fy_fine, cov):
    '''
    Coarse faces next to a cell covered by the finer level take the mean of the two fine faces under them.
    Fx, Fy coarse faces, Fx_fine [B, 4, 2n+1, 2n], Fy_fine [B, 4, 2n, 2n+1], cov [B, n, n] bool
    -> Fx, Fy
    '''
    Rx = (Fx_fine[:, :, ::2, 0::2] + Fx_fine[:, :, ::2, 1::2]) / 2     # [B, 4, n+1, n]
    Ry = (Fy_fine[:, :, 0::2, ::2] + Fy_fine[:, :, 1::2, ::2]) / 2     # [B, 4, n, n+1]

    mx, my = covered_faces(cov)
    return torch.where(mx[:, None], Rx, Fx), torch.where(my[:, None], Ry, Fy)


def update_cells(X, Fx, Fy, M, k, gamma, rho_min, p_min):
    '''
    X [B, 4, n, n] model variables, faces Fx, Fy, M [B, n, n] bool, k = a_inf dt / s
    ->
    x_new [Q, 4] model variables of the M cells, (b, i, j), number of floored cells
    Q_new = Q - k (F_E - F_W + F_N - F_S), only at the M cells.
    '''
    b, i, j = M.nonzero(as_tuple=True)
    div = (Fx[:, :, 1:] - Fx[:, :, :-1]) + (Fy[..., 1:] - Fy[..., :-1])  # [B, 4, n, n]
    U = to_conservative(X, gamma)[b, :, i, j] - k * div[b, :, i, j]     # [Q, 4]
    x_new, n = floor_to_model(U, gamma, rho_min, p_min)
    return x_new, (b, i, j), n


def edge_change(Fx, Fy, M, k):
    '''
    Change in a level's total conserved values from the domain-edge faces of its M cells (evaluation).
    Fx, Fy faces, M [B, n, n] bool, k as update_cells -> [B, 4], summed over cells
    '''
    m = M.float()[:, None]
    out = (Fx[:, :, -1] * m[:, :, -1] - Fx[:, :, 0] * m[:, :, 0]).sum(-1) \
        + (Fy[..., -1] * m[..., -1] - Fy[..., 0] * m[..., 0]).sum(-1)
    return -k * out


def conservative_forward(model, X0_raw, level_faces, return_levels=False, return_attn=False):
    '''
    Same inputs and outputs as RASA.forward, plus out['floor'] = floored cells per level,
    out['theta'] = faces with theta < 1 per level (only with flux.limiter: parametrized) and
    out['edge'] [B, 4] = change of the mean (over L0 cells) scaled conserved values that came through
    the domain edges this step (for the conservation check in evaluation).
    level_faces(X, M, cov, l, return_attn) -> interior Fx_int, Fy_int, attention list, edge faces (as with_edges)
      (cov [B, n, n] = cells of level l covered by finer levels)
    '''
    cfg, gamma = model.cfg, model.gamma
    dom, fcfg = cfg['physics']['domain'], cfg['flux']
    dx = dom['Lx'] / dom['Nx']

    X0 = model.to_model_vars(X0_raw)
    Xs = build_levels(X0, cfg['refine']['n_levels'], gamma)
    Ms = refinement_masks(levels=Xs, tol=cfg['refine']['tol'], w=cfg['refine']['dilation'],
                          B=cfg['refine'].get('block_size'))     # BT-RASA-C: block masks; RPA-C, RFA: None

    assert fcfg.get('limiter') in (None, 'parametrized'), f"unknown flux.limiter {fcfg.get('limiter')}"

    # 1. faces of every level (they depend only on the start-of-step states), coarse faces refluxed from raw fine faces
    faces, covs, attn = [], [], []
    cov = torch.zeros_like(Ms[0])
    for l, (X, M) in enumerate(zip(Xs, Ms)):
        if l > 0:
            cov = pool_mask(Ms[l - 1] | cov)       # level-l cells under any finer level
        Fx_int, Fy_int, W, edges = level_faces(X, M, cov, l, return_attn)
        Fx, Fy = with_edges(Fx_int, Fy_int, edges)
        if l > 0:
            Fx, Fy = reflux(Fx, Fy, *faces[l - 1], cov)
        faces.append((Fx, Fy))
        covs.append(cov)
        attn.append(W)
    ks = [model.a_inf * dom['dt'] / (2**l * dx) for l in range(len(Xs))]

    # 2. limiter over all levels at once (a refluxed pair of fine faces and its coarse face share one theta)
    if fcfg.get('limiter') == 'parametrized':
        faces, theta = parametrized_limit([to_conservative(X, gamma) for X in Xs], faces, Ms, covs, ks, gamma,
                                          fcfg['theta_eps'])

    # 3. update
    X_new, levels, floor = [], [], []
    edge = X0.new_zeros(X0.shape[0], 4)
    for l, (X, M, (Fx, Fy), k) in enumerate(zip(Xs, Ms, faces, ks)):
        x_new, (b, i, j), n = update_cells(X, Fx, Fy, M, k, gamma, fcfg['rho_min'], fcfg['p_min'])
        edge = edge + 4**l * edge_change(Fx, Fy, M, k) / dom['Nx']**2   # a level-l cell = 4^l L0 cells
        Xl = X.clone()
        Xl[b, :, i, j] = x_new

        X_new.append(Xl)
        levels.append((x_new, (b, i, j)))
        floor.append(n)

    Y0 = level_consistency(X_new, Ms, gamma, fill=fcfg.get('fill', 'bilinear'))[0]
    dX0 = model.from_model_vars(Y0) - X0_raw
    if not (return_levels or return_attn):
        return dX0
    out = {'levels': levels, 'masks': Ms, 'floor': floor, 'edge': edge}
    if fcfg.get('limiter') == 'parametrized':
        out['theta'] = theta
    if return_attn:
        out['attn'] = attn
    return dX0, out
