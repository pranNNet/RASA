'''
update.py

Shared step after the network for RPA-C, RFA and BT-RASA-C: domain-edge faces, refluxing,
the parametrized flux limiter (flux.limiter: parametrized), the conservative update and the floor.
conservative_forward is the forward pass all of them call (BW-RASA-C too).
With a damping block in the config, the new state goes through damping.conserving_filter, in eval mode only.

Face arrays on a level with n x n cells:
  Fx [B, 4, n+1, n]: Fx[:, :, k, j] is the face between rows k-1 and k (k = 0 and n are domain edges)
  Fy [B, 4, n, n+1]: same along columns
'''
import torch
import torch.nn.functional as F

from model.consistency import level_consistency, pool_mask, to_conservative
from model.damping import conserving_filter
from model.flux.positivity import floor_to_model, ghost_strip, parametrized_limit, too_low


def padded_count(n, cfg):
    '''
    n cells or faces -> n rounded up so that few different sizes occur (each size is one CUDA graph): to a multiple of
    block_pad * block_size^2 (as many cells as the block padding), and of 1/4 of the largest power of two <= n
    (at most 25% extra once that is the larger one)
    '''
    step = max(cfg.get('execution', {}).get('block_pad', 1) * cfg['refine']['block_size']**2, 2**n.bit_length() // 8)
    return -(-n // step) * step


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
    x_new [Q, 4] model variables of the M cells, (b, i, j), number of floored cells (0-d tensor)
    Q_new = Q - k (F_E - F_W + F_N - F_S), only at the M cells.
    '''
    b, i, j = M.nonzero(as_tuple=True)
    div = (Fx[:, :, 1:] - Fx[:, :, :-1]) + (Fy[..., 1:] - Fy[..., :-1])  # [B, 4, n, n]
    U = to_conservative(X, gamma)[b, :, i, j] - k * div[b, :, i, j]     # [Q, 4]
    x_new, n = floor_to_model(U, gamma, rho_min, p_min)
    return x_new, (b, i, j), n


def update_grid(X, Fx, Fy, M, k, gamma, rho_min, p_min):
    '''
    update_cells on every cell of the level, kept only at the M cells: same numbers, but a fixed shape (CUDA graphs)
    -> new level [B, 4, n, n] model variables, X outside M
    '''
    div = (Fx[:, :, 1:] - Fx[:, :, :-1]) + (Fy[..., 1:] - Fy[..., :-1])  # [B, 4, n, n]
    U = to_conservative(X, gamma) - k * div
    B, _, n, m = X.shape
    x_new, _ = floor_to_model(U.permute(0, 2, 3, 1).reshape(-1, 4), gamma, rho_min, p_min)
    return torch.where(M[:, None], x_new.view(B, n, m, 4).permute(0, 3, 1, 2), X)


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
    execution.cuda_graphs: levels + masks, refluxing, the limiter's fixed-shape parts and the end of the call are replayed as
      CUDA graphs (RASA.graphed). When only dX0 is asked for, the end is update + level consistency, with the limiter also the
      refluxing and its first check (one graph; the limiter itself runs only if that check finds a too-low cell). Otherwise the
      update runs eagerly (its outputs are per cell) and only the level consistency is replayed.
    '''
    cfg, gamma = model.cfg, model.gamma
    dom, fcfg = cfg['physics']['domain'], cfg['flux']
    dx = dom['Lx'] / dom['Nx']

    graphs, shape = model.graphs_on(X0_raw), tuple(X0_raw.shape)
    limited = fcfg.get('limiter') == 'parametrized'
    with_out = return_levels or return_attn
    damping = None if model.training else model.damping
    merged = graphs and limited and not with_out        # everything after the faces as one graph

    def start(X0_raw):
        '''-> levels, masks, covs[l] = level-l cells under any finer level, scaled conserved levels (for the limiter)'''
        Xs, Ms = model.levels_and_masks(X0_raw)                  # BT-RASA-C: block masks; RPA-C, RFA: per cell
        covs = [torch.zeros_like(Ms[0])]
        for M in Ms[:-1]:
            covs.append(pool_mask(M | covs[-1]))
        return Xs, Ms, covs, [to_conservative(X, gamma) for X in Xs] if limited and not merged else []

    Xs, Ms, covs, Us = model.graphed(('levels_masks', shape, limited and not merged), start, X0_raw) if graphs else start(X0_raw)
    L = len(Xs)
    ks = [model.a_inf * dom['dt'] / (2**l * dx) for l in range(L)]

    assert fcfg.get('limiter') in (None, 'parametrized'), f"unknown flux.limiter {fcfg.get('limiter')}"

    # 1. faces of every level (they depend only on the start-of-step states), coarse faces refluxed from raw fine faces
    raw, attn = [], []
    for l, (X, M, cov) in enumerate(zip(Xs, Ms, covs)):
        Fx_int, Fy_int, W, edges = level_faces(X, M, cov, l, return_attn)
        if hasattr(model, 'close_walls'):                       # model/walls.py: only a pressure push through walls
            Fx_int, Fy_int = model.close_walls(Fx_int, Fy_int, l)
        raw += [Fx_int, Fy_int, *edges]
        attn.append(W)

    floors = fcfg['rho_min'], fcfg['p_min']

    def change(*a):
        '''new levels, masks, raw input -> change of the finest grid (filtered if damping is on)'''
        Y0 = level_consistency(list(a[:L]), list(a[L:2 * L]), gamma, fill=fcfg.get('fill', 'bilinear'), bc=model.bc)[0]
        if damping:
            Y0 = conserving_filter(Y0, model.bc, gamma, **damping, close_walls=getattr(model, 'close_walls', None))
        return model.from_model_vars(Y0) - a[-1]

    def update_and_change(*a):
        '''levels, masks, Fx, Fy per level, raw input -> change of the finest grid'''
        new = [update_grid(X, Fx, Fy, M, k, gamma, *floors)
               for X, M, Fx, Fy, k in zip(a[:L], a[L:2 * L], a[2 * L:3 * L], a[3 * L:4 * L], ks)]
        return change(*new, *a[L:2 * L], a[-1])

    def join(*a):
        '''raw (6 arrays per level), then covs -> [(Fx, Fy)] per level with edges, refluxed finest first'''
        faces = []
        for l in range(L):
            Fx_int, Fy_int, *edges = a[6 * l:6 * l + 6]
            Fx, Fy = with_edges(Fx_int, Fy_int, edges)
            faces.append(reflux(Fx, Fy, *faces[l - 1], a[6 * L + l]) if l > 0 else (Fx, Fy))
        return faces

    def finish(*a):
        '''levels, masks, covs, raw, raw input -> change of the finest grid without the limiter, does a cell need it, faces'''
        Xs, Ms, covs, raw = a[:L], a[L:2 * L], a[2 * L:3 * L], a[3 * L:-1]
        faces = join(*raw, *covs)
        Fxs, Fys = zip(*faces)
        U, M, _, fx, fy = ghost_strip([to_conservative(X, gamma) for X in Xs], Ms, covs, Fxs, Fys, model.bc)
        low = [too_low(*u, k, gamma, fcfg['theta_eps']).any() for *u, k in zip(U, fx, fy, M, ks)]
        return update_and_change(*Xs, *Ms, *Fxs, *Fys, a[-1]), torch.stack(low).any(), faces

    if merged:
        dX0, low, faces = model.graphed(('finish', shape, tuple(ks), floors, fcfg['theta_eps'], str(damping)), finish, *Xs, *Ms, *covs, *raw, X0_raw)
        if not low:                                     # the one GPU -> CPU sync here
            return dX0
        Us = [to_conservative(X, gamma) for X in Xs]
    else:
        faces = model.graphed(('reflux', shape), join, *raw, *covs) if graphs else join(*raw, *covs)

    # 2. limiter over all levels at once (a refluxed pair of fine faces and its coarse face share one theta)
    if limited:
        faces, theta = parametrized_limit(Us, faces, Ms, covs, ks, gamma,
                                          fcfg['theta_eps'], bc=model.bc,
                                          **({'graphed': model.graphed, 'pad': lambda n: padded_count(n, cfg)} if graphs else {}))

    # 3. update, 4. level consistency
    if graphs and not with_out:
        Fxs, Fys = zip(*faces)
        return model.graphed(('update', shape, tuple(ks), floors, str(damping)), update_and_change, *Xs, *Ms, *Fxs, *Fys, X0_raw)

    X_new, levels, floor = [], [], []
    edge = X0_raw.new_zeros(X0_raw.shape[0], 4)
    for l, (X, M, (Fx, Fy), k) in enumerate(zip(Xs, Ms, faces, ks)):
        x_new, (b, i, j), n = update_cells(X, Fx, Fy, M, k, gamma, *floors)
        if with_out:
            edge = edge + 4**l * edge_change(Fx, Fy, M, k) / dom['Nx']**2   # a level-l cell = 4^l L0 cells
        Xl = X.clone()
        Xl[b, :, i, j] = x_new

        X_new.append(Xl)
        levels.append((x_new, (b, i, j)))
        floor.append(n)

    inputs = (*X_new, *Ms, X0_raw)
    dX0 = model.graphed(('change', shape, str(damping)), change, *inputs) if graphs else change(*inputs)
    if not with_out:
        return dX0
    counts = torch.stack(floor + (theta if limited else [])).tolist()     # one GPU -> CPU sync for all counts
    out = {'levels': levels, 'masks': Ms, 'floor': counts[:L], 'edge': edge}
    if limited:
        out['theta'] = counts[L:]
    if return_attn:
        out['attn'] = attn
    return dX0, out
