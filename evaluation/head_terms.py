'''
head_terms.py

Per-head split of the update, for models with stencil heads (RPA v1.1, BT-RASA and its ablation switches:
attn.router, stencil_heads.keys, stencil_heads.values). Used by bt_rasa/head_diagnostics.py
(h3_terms, h3_derivatives, h3_terms_vs_derivatives). From investigations/head_terms (head_compare.py,
head_terms.py, head_reads.py), unchanged in maths.

Euler terms: the effective stencil (change part, J - I) is split exactly into one piece per reader of the taps:
every place the network reads the taps gets its own copy of them, and the gradient through each copy is that
reader's piece (chain rule: the pieces add up to the whole). Readers: each router head (everything after it is
carried along), each stencil head, and 'query', 'scale', 'centre'. Each piece is read as the 6 Euler terms
(see notes/bt_rasa_narrative.md, "How H1 is measured"); all are linear in the piece, so the heads add up to
the model's total.
  adv_rho, adv_P   advection speed of log rho', log P' (-m1 . flow dx_l / dt)       Euler |u|
  adv_u            velocity advection, mean of u' -> u' and v' -> v'                Euler |u|
  force            -gamma dx_l / (a_inf dt) mean(m1_x of log P' -> u', m1_y of log P' -> v')   Euler c'^2
  comp_rho         -dx_l / (a_inf dt) mean(m1_x of u' -> log rho', m1_y of v' -> log rho')      Euler 1
  comp_P           same from u', v' -> log P'                                       Euler gamma

Derivatives: each stencil head adds r (l . d) to the update; d [12] = its attention mix of the payload
(differences from the centre of log rho', u', v', log P', then the same times the tap's x offset, then y offset).
Its read/write map A = r l^T [4 x 12] in the flow-aligned frame (x along the flow) says which derivative it reads.
'''
import torch

from model.rpa.payload import payload
from model.stencil import CENTER, OFFSETS

TERMS = ['adv_rho', 'adv_P', 'adv_u', 'force', 'comp_rho', 'comp_P']
TERM_LABELS = ['u·∇log ρ′', 'u·∇log P′', '(u·∇)u′', '(a∞/γ)c′²∇log P′', '∇·u (density eq.)', 'γ∇·u (pressure eq.)']
# payload channel = group * 4 + variable; groups: difference, x (along the flow), y (across); vars: log rho', u', v', log P'
DERIVS = [('∇·u', [5, 10]), ('∇log P′', [7, 11]), ('∇log ρ′', [4, 8]), ('log P′ difference\nfrom neighbours', [3]),
          ('other', [0, 1, 2, 6, 9])]


def has_stencil_heads(model):
    return hasattr(model, 'Heads') and hasattr(model, 'Router')


def router_layers(model):
    '''attention layers of the router: folded router, standard router (model/attention.py inside it) or RASA's attention'''
    att = model.Router if hasattr(model, 'Router') else model.Attention
    return (att.attn if hasattr(att, 'attn') else att).layers


def inputs(model, t, l):
    '''tap copy t -> (query Eq, router input (as model.Router takes it), stencil-head keys, stencil-head values)'''
    phi = payload(t, model.Heads.offsets)
    Eq, Et, feat = model.Encoder(t, phi, l)
    if hasattr(model, 'Lift'):                     # BT-RASA: tap tokens psi (switches: keys, values)
        psi = model.Lift(feat)
        keys = feat if getattr(model, 'keys', 'psi') == 'features' else psi
        vals = model.Values(psi) if getattr(model, 'values', 'payload') == 'learned' else phi
        return Eq, psi, keys, vals
    return Eq, Et, feat, phi                       # RPA: 64-wide tokens for the router, raw features for heads


def router_keys(model, x):
    '''router input -> what each attention layer reads (the standard router first maps psi to d_model)'''
    return model.Router.proj(x) if hasattr(model.Router, 'proj') else x


def router_head(layer, Eq, keys, k):
    '''output of router head k of one layer [Q, d_h], from its own keys'''
    if hasattr(layer, 'mha'):                      # standard attention (RPA)
        mha, d = layer.mha, layer.mha.embed_dim
        dh = d // mha.num_heads
        W, b = mha.in_proj_weight, mha.in_proj_bias
        s = slice(k * dh, (k + 1) * dh)
        q = layer.norm_Eq(Eq) @ W[:d][s].T + b[:d][s]
        Et = layer.norm_Et(keys)
        K = Et @ W[d:2 * d][s].T + b[d:2 * d][s]
        V = Et @ W[2 * d:][s].T + b[2 * d:][s]
        a = ((K @ q[..., None])[..., 0] / dh ** 0.5).softmax(-1)
        return (a[:, None] @ V)[:, 0]
    q = layer.W_Q(layer.norm_Eq(Eq)).view(len(Eq), layer.H, layer.d_h)[:, k]   # folded (BT-RASA)
    s = ((keys @ (q @ layer.W_K[k])[..., None])[..., 0] + q @ layer.P[k].T) / layer.d_h ** 0.5
    return (s.softmax(-1)[:, None] @ keys)[:, 0] @ layer.W_V[k].T + layer.b_V[k]


def router_layer_end(layer, Eq, heads):
    '''residual + out projection + MLP'''
    v = torch.cat(heads, -1)
    Eq = Eq + (layer.mha.out_proj(v) if hasattr(layer, 'mha') else layer.W_O(v))
    return Eq + layer.mlp(layer.norm_mlp(Eq))


def n_router(model):
    return sum((layer.mha.num_heads if hasattr(layer, 'mha') else layer.H) for layer in router_layers(model))


def stencil_head(H, h, keys, phi, i):
    '''stencil head i -> its r [Q, 4], l [Q, 12], d [Q, 12]'''
    q = H.W_Q(h).view(len(h), H.H, H.d_k)[:, i]
    alpha = ((keys @ (q @ H.W_K[i])[..., None])[..., 0] / H.d_k ** 0.5).softmax(-1)
    d, dbar = (alpha[:, None] @ phi)[:, 0], alpha @ H.offsets.to(h)
    coef = torch.cat([h, dbar], -1) @ H.W_C[i] + H.b_C[i]
    a, b = coef[:, :H.N_val], coef[:, H.N_val:]
    return H.r_max * torch.tanh(b), a / torch.sqrt((a ** 2).sum(-1, keepdim=True) + 1e-6), d


def split_update(model, T, l):
    '''T: one tap copy per reader (router heads, stencil heads, query, scale, centre) -> x_new [Q, 4]'''
    nR, nS = n_router(model), model.Heads.H
    tq, tscale, tcentre = T[nR + nS:]
    Eq, r = inputs(model, tq, l)[0], 0
    for layer in router_layers(model):
        heads = []
        for k in range(layer.mha.num_heads if hasattr(layer, 'mha') else layer.H):
            heads.append(router_head(layer, Eq, router_keys(model, inputs(model, T[r], l)[1]), k))
            r += 1
        Eq = router_layer_end(layer, Eq, heads)
    dR = 0
    for i in range(nS):
        _, _, keys, vals = inputs(model, T[nR + i], l)
        rr, lv, d = stencil_head(model.Heads, Eq, keys, vals, i)
        dR = dR + rr * (lv * d).sum(-1, keepdim=True)
    xc = tscale[:, CENTER]
    c = torch.exp(0.5 * (xc[:, 3] - xc[:, 0]))
    one = torch.ones_like(c)
    return tcentre[:, CENTER] + dR * torch.stack([one, c, c, one], -1)


def split_stencil(model, taps, l):
    '''taps [Q, K, 4] -> D [n_readers, Q, 4, K, 4]: each reader's piece of the change stencil (J - I)'''
    n = n_router(model) + model.Heads.H + 3
    with torch.enable_grad():
        T = [taps.detach().clone().requires_grad_(True) for _ in range(n)]
        x = split_update(model, T, l)
        G = [torch.autograd.grad(x[:, a].sum(), T, retain_graph=a < 3, allow_unused=True) for a in range(4)]
    D = torch.stack([torch.stack([torch.zeros_like(taps) if g is None else g for g in gs], 1) for gs in zip(*G)])
    D[-1, :, range(4), CENTER, range(4)] -= 1                            # identity out of 'centre'
    return D


def terms(D, taps, l, model, offsets=None):
    '''D [n, Q, 4, K, 4] pieces -> [n, Q, 6] Euler term values per reader (sum over readers = model total).
    offsets: tap offsets [K, 2] or per cell [Q, K, 2] (default the 17 taps). Only first moments are used, so a tap
    that averages several cells (LS-RASA rings) enters exactly through its centroid.'''
    o = (OFFSETS if offsets is None else offsets).to(D).float()
    o = o.expand(D.shape[1], *o.shape[-2:])                              # [Q, K, 2]
    dxl, dt, ainf, g = 2 ** l * model.Encoder.dx, model.Encoder.dt, model.a_inf, model.gamma
    vel = taps[:, CENTER, 1:3]
    f = vel / vel.norm(dim=1, keepdim=True).clamp_min(1e-12)             # flow direction [Q, 2]
    m1 = lambda a, b: torch.einsum('nqk,qkd->nqd', D[:, :, a, :, b], o)  # [n, Q, 2]
    adv = lambda a: -(m1(a, a) * f).sum(-1) * dxl / dt
    out = {'adv_rho': adv(0), 'adv_P': adv(3), 'adv_u': 0.5 * (adv(1) + adv(2)),
           'force': -g * dxl / (2 * ainf * dt) * (m1(1, 3)[..., 0] + m1(2, 3)[..., 1]),
           'comp_rho': -dxl / (2 * ainf * dt) * (m1(0, 1)[..., 0] + m1(0, 2)[..., 1]),
           'comp_P': -dxl / (2 * ainf * dt) * (m1(3, 1)[..., 0] + m1(3, 2)[..., 1])}
    return torch.stack([out[t] for t in TERMS], -1)


def maps(model, taps, l):
    '''-> A [Q, H, 4, 12] = r l^T per stencil head, d [Q, H, 12]'''
    Eq, kr, ks, vals = inputs(model, taps, l)
    h = model.Router(Eq, kr)
    out = [stencil_head(model.Heads, h, ks, vals, i) for i in range(model.Heads.H)]
    A = torch.stack([rr[:, :, None] * lv[:, None, :] for rr, lv, _ in out], 1)
    return A, torch.stack([d for _, _, d in out], 1)


def to_flow_frame(A, vel):
    '''A [Q, H, 4, 12], vel [Q, 2] -> same maps with the flow along +x (flip x if u < 0, y if v < 0, swap if |v| > |u|)'''
    sx, sy = 1 - 2 * (vel[:, 0] < 0).float(), 1 - 2 * (vel[:, 1] < 0).float()
    one = torch.ones_like(sx)
    s4 = torch.stack([one, sx, sy, one], -1)                             # outputs and variables
    s3 = torch.stack([one, sx, sy], -1)                                  # channel groups (1, x, y)
    A = A.view(*A.shape[:3], 3, 4)                                       # [Q, H, out, group, var]
    A = A * s4[:, None, :, None, None] * s3[:, None, None, :, None] * s4[:, None, None, None, :]
    swap = (vel[:, 1].abs() > vel[:, 0].abs())[:, None, None, None, None]
    As = A[:, :, [0, 2, 1, 3]][:, :, :, [0, 2, 1]][..., [0, 2, 1, 3]]
    return torch.where(swap, As, A).flatten(3)
