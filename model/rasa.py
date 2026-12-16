'''
rasa.py

Full RASAv1 model

'''
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from model.embed import Encoder
from model.attention import CrossAttention
from model.decode import Decoder

from model.consistency import build_levels, level_consistency
from model.refinement import refinement_masks
from model.stencil import gather_stencil, CENTER



class RASA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        self.cfg = cfg
        self.gamma = cfg['physics']['gamma']
        self.rho_inf = cfg['physics']['scale']['rho_inf']
        self.P_inf = cfg['physics']['scale']['P_inf']
        self.a_inf = (self.gamma * self.P_inf / self.rho_inf) ** 0.5
        self.bc = cfg['physics'].get('boundary_condition', 'outflow')   # ghost cells: outflow | periodic
        self.out_scale = self.a_inf * cfg['physics']['domain']['dt'] / min(cfg['physics']['domain']['Ly'], cfg['physics']['domain']['Lx'])

        self.build_network(cfg)


    def build_network(self, cfg):
        '''
        per-level network (encoder, attention, decoder). used to make RPA implementation better
        '''

        self.Encoder = Encoder(
            N_tap = cfg['embed']['N_tap'],
            N_query = cfg['embed']['N_query'],
            d_model = cfg['attn']['d_model'],
            dt = cfg['physics']['domain']['dt'],
            dx = cfg['physics']['domain']['Lx']/cfg['physics']['domain']['Nx'],
            a_inf = self.a_inf
        )

        self.Attention = CrossAttention(
            d_model = cfg['attn']['d_model'],
            N_layers = cfg['attn']['N_attn_layers'],
            N_heads = cfg['attn']['N_heads'],
            N_hidden = cfg['attn']['N_hidden']
        )

        self.Decoder = Decoder(
            d_model = cfg['attn']['d_model'],
            N_hidden = cfg['decoder']['N_hidden'],
            N_out = cfg['decoder']['N_out']
        )

    def to_model_vars(self, X):
        return torch.stack([(X[:, 0] / self.rho_inf).log(),
                            X[:, 1] / self.a_inf,
                            X[:, 2] / self.a_inf,
                            (X[:, 3] / self.P_inf).log()], dim=1)

    def from_model_vars(self, Y):
        return torch.stack([Y[:, 0].exp() * self.rho_inf,
                            Y[:, 1] * self.a_inf,
                            Y[:, 2] * self.a_inf,
                            Y[:, 3].exp() * self.P_inf], dim=1)

    def local_update(self, taps, l, return_attn=False):
        '''
        taps [Q, 17, 4] model variables, l level
        ->
        x_new [Q, 4] new model-variable values of the query cells,
        W list of attention maps (empty if not return_attn). RPA overrides this.
        '''
        # Encoder
        Eq, Et = self.Encoder(taps, l)      # [Q, d], [Q, 17, d]

        # Attention Pass
        if return_attn:
            Eq, W = self.Attention(Eq, Et, return_attn = True)
        else:
            Eq, W = self.Attention(Eq, Et, return_attn = False), []

        # Decoder predicts change
        delta = self.Decoder(Eq)     # [Q, 4]

        # Residual update: x_new = x_center + out_scale * delta
        return taps[:, CENTER] + self.out_scale * delta, W

    def gather(self, X, M):
        '''
        X [B, C, n, n], M [B, n, n] -> taps [Q, 17, C], (b, i, j), keep [Q] bool or None
        keep: which computed cells are written back (None = all). BT-RASA overrides this with tiles.
        '''
        taps, idx = gather_stencil(X, M, self.bc)
        return taps, idx, None

    def chunked_update(self, taps, l, return_attn=False, dt=None):
        '''
        local_update in chunks of execution.chunk_size cells (none set = one chunk).
        With execution.checkpoint and grad on, each chunk keeps only its inputs and
        redoes its forward pass during backward. Same outputs as local_update.
        dt: step passed to local_update (LS-RASA). None = not passed, so other models are unchanged.
        '''
        ex = self.cfg.get('execution', {})
        size = ex.get('chunk_size') or len(taps)
        ckpt = ex.get('checkpoint', False) and torch.is_grad_enabled() and not return_attn
        kw = {} if dt is None else {'dt': dt}

        xs, Ws = [], []
        for t in taps.split(size):
            if ckpt:
                x, W = checkpoint(self.local_update, t, l, use_reentrant=False, **kw)
            else:
                x, W = self.local_update(t, l, return_attn, **kw)
            xs.append(x)
            Ws.append(W)

        # attention maps: one list per chunk -> one tensor per layer
        W = [torch.cat(w) for w in zip(*Ws)]
        return torch.cat(xs), W


    def forward(self, X0, return_levels=False, return_attn=False):
        '''
        X0 [B, 4, Nx, Ny] primatives U (rho, u, v, P) on finest
        ->
        dX0 [B, 4, Nx, Ny] delta U

        or
        (dX0, out) (if return_levels or return_attn = True)
        out["levels"][l] = (x_new [Q_l, 4], (b, i, j))  new values of the
                            query cells of level l and where they sit
                            (for per-level training targets later)
        out["masks"]     = list of M masks Ms[l], finest first
        out["attn"][l]   = list of n_layers tensors [Q_l, heads, 17]
                            (only if return_attn)

        '''
        #convert primatives to log: U (log(rho), u, v, log(P))
        X0_raw = X0
        X0 = self.to_model_vars(X0_raw)
        
        # ---- Build the coarse levels ----
        Xs = build_levels(X0, self.cfg['refine']['n_levels'], self.gamma) # Xs[l] [B, 4, n/2^l, n/2^l]

        # ---- Build refinement masks ----
        Ms = refinement_masks(
            levels = Xs,
            tol = self.cfg['refine']['tol'],
            w = self.cfg['refine']['dilation'],
            B = self.cfg['refine'].get('block_size'),    # BT-RASA: None = per-cell masks
            bc = self.bc
        )


        # ---- one network pass per level ----
        X_new, levels, attn = [], [], []
        for l, (X, M) in enumerate(zip(Xs, Ms)):
            #17 taps of every query cell at curr level, read from curr state
            taps, (b, i, j), keep = self.gather(X, M) # [Q, 17, 4], [Q] x3, [Q] or None

            if len(b) == 0:
                #edge case where no query cells at curr level
                X_new.append(X)
                levels.append((taps[:, CENTER], (b, i, j)))
                attn.append([])
                continue

            # network step: new values of the query cells
            # x_new, W = self.local_update(taps, l, return_attn)     # [Q, 4]
            x_new, W = self.chunked_update(taps, l, return_attn)     # [Q, 4]
            if keep is not None:    # drop computed cells that are not this level's (tiles)
                x_new, b, i, j = x_new[keep], b[keep], i[keep], j[keep]
                W = [w[keep] for w in W]
            Xl = X.clone()
            Xl[b, :, i, j] = x_new

            X_new.append(Xl)
            levels.append((x_new,(b, i, j)))
            attn.append(W)


        # ---- Make the levels agree ----
        Y0 = level_consistency(X_new, Ms, self.gamma, bc=self.bc)[0]

        # ---- Return change of finest grid ----
        Y0_raw = self.from_model_vars(Y0)
        dX0 = Y0_raw - X0_raw
        if not (return_levels or return_attn):
            return dX0
        out = {'levels': levels, 'masks': Ms}
        if return_attn:
            out['attn'] = attn
        return dX0, out


