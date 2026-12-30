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
from model.damping import damp_oscillations
from model.walls import add_walls



class RASA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        self.cfg = cfg
        self.gamma = cfg['physics']['gamma']
        self.rho_inf = cfg['physics']['scale']['rho_inf']
        self.P_inf = cfg['physics']['scale']['P_inf']
        self.a_inf = (self.gamma * self.P_inf / self.rho_inf) ** 0.5
        self.bc = cfg['physics'].get('boundary_condition', 'outflow')   # ghost cells: outflow | periodic
        if isinstance(self.bc, dict):       # walls, per side, and solid blocks (model/walls.py)
            add_walls(self, self.bc)
            self.bc = 'outflow'             # what the network code sees; walls are added around forward
        self.damping = cfg.get('damping')   # settings of model/damping.py, None = off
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

    def blocks(self, M):
        '''
        tile models (BT-RASA, BW-RASA): the active-block list of mask M (stencil.active_blocks, one GPU -> CPU sync),
        which gather(X, M, blocks) then uses without a sync. None: per-cell gather, so no level graphs (level_update).
        '''
        return None

    def level_update(self, l, X, M, *blocks):
        '''
        one level of a tile model as the body of one CUDA graph: gather from the block list, the network pass (in
        chunks, as chunked_update) and the write-back. X [Bt, C, nx, ny] level, M its mask, blocks = self.blocks(M)
        -> new level [Bt, C, nx, ny]. Computed cells that are not kept are written to a spare row that is then dropped,
        so no sync is needed to list the kept cells, and the kept values are exactly the network's.
        '''
        taps, (b, i, j), keep = self.gather(X, M, blocks)
        net, size = self.network(), self.cfg.get('execution', {}).get('chunk_size') or len(taps)
        x_new = torch.cat([net(t, l)[0] for t in taps.split(size)])
        Bt, C, nx, ny = X.shape
        flat = X.permute(0, 2, 3, 1).reshape(-1, C)
        flat = torch.cat([flat, flat[:1]])                              # spare row
        flat[torch.where(keep, (b * nx + i) * ny + j, len(flat) - 1)] = x_new
        return flat[:-1].view(Bt, nx, ny, C).permute(0, 3, 1, 2).contiguous()

    def graphs_on(self, X):
        '''
        execution.cuda_graphs: replay fixed-shape parts of an inference call as CUDA graphs (one launch instead of
        hundreds). Only in eval mode, without gradients, on the GPU. Same kernels as eager, so the same numbers.
        Tile models on plain calls (no return_levels / return_attn): each level is one graph (level_update).
        Graphs read the weights where they sit: load_state_dict is fine, but move the model (.to) before the first call.
        '''
        return (self.cfg.get('execution', {}).get('cuda_graphs', False) and X.is_cuda
                and not self.training and not torch.is_grad_enabled())

    def graphed(self, key, fn, *inputs):
        '''
        fn(*inputs) replayed from a CUDA graph, captured on the first call with this key.
        key must fix everything fn depends on besides the inputs (shapes, level, dt).
        inputs: tensors, copied into the graph's own input tensors on every call.
        -> fn's output (tensor or nested lists / tuples of tensors), cloned so the next replay cannot overwrite it
        '''
        if not hasattr(self, '_graphs'):
            self._graphs, self._graph_pool = {}, torch.cuda.graph_pool_handle()   # one memory pool for all graphs
        if key not in self._graphs:
            static = [x.clone() for x in inputs]
            side = torch.cuda.Stream()                          # warm-up off the main stream, as capture requires
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    fn(*static)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool):
                out = fn(*static)
            self._graphs[key] = (g, static, out)
        g, static, out = self._graphs[key]
        for s, x in zip(static, inputs):
            s.copy_(x)
        g.replay()
        clone = lambda o: o.clone() if torch.is_tensor(o) else type(o)(clone(v) for v in o)
        return clone(out)

    def network(self, return_attn=False):
        '''
        the per-cell network pass: local_update, or with execution.compile its torch.compile (dynamic shapes, one
        compile for every cell count; built on first use). On the GPU, in inference and training (forward and
        backward); attention-map calls and execution.checkpoint chunks stay eager. It fuses kernels, so outputs and
        gradients differ from eager by rounding (about 1e-6 relative per call).
        '''
        if not (self.cfg.get('execution', {}).get('compile', False) and not return_attn
                and next(self.parameters()).is_cuda):
            return self.local_update
        if not hasattr(self, '_compiled'):
            import os
            os.environ.setdefault('TRITON_DEFAULT_FP_FUSION', '1')   # pin Triton 3.9's default (multiply-add fusion on)
            self._compiled = torch.compile(self.local_update, dynamic=True)
        return self._compiled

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

        graphs = self.graphs_on(taps) and not return_attn
        net = self.network(return_attn)

        xs, Ws = [], []
        for t in taps.split(size):
            if ckpt:
                x, W = checkpoint(self.local_update, t, l, use_reentrant=False, **kw)
            elif graphs:    # one graph per level, chunk shape and dt
                x, W = self.graphed(('local_update', l, tuple(t.shape), dt, net is getattr(self, '_compiled', None)),
                                    lambda t_: net(t_, l, **kw)[0], t), []
            else:
                x, W = net(t, l, return_attn, **kw)
            xs.append(x)
            Ws.append(W)

        # attention maps: one list per chunk -> one tensor per layer
        W = [torch.cat(w) for w in zip(*Ws)]
        return torch.cat(xs), W


    def levels_and_masks(self, X0_raw):
        '''
        X0_raw [B, 4, Nx, Ny] raw primitives -> Xs levels (model variables, finest first), Ms refinement masks
        '''
        # convert primatives to log: U (log(rho), u, v, log(P)), then the coarse levels Xs[l] [B, 4, n/2^l, n/2^l]
        Xs = build_levels(self.to_model_vars(X0_raw), self.cfg['refine']['n_levels'], self.gamma)
        Ms = refinement_masks(
            levels = Xs,
            tol = self.cfg['refine']['tol'],
            w = self.cfg['refine']['dilation'],
            B = self.cfg['refine'].get('block_size'),    # BT-RASA: None = per-cell masks
            bc = self.bc
        )
        return Xs, Ms

    def change(self, X_new, Ms, X0_raw):
        '''
        X_new updated levels, Ms masks, X0_raw input -> dX0 [B, 4, Nx, Ny]: level consistency, then the change of
        the finest grid in raw primitives. With a damping block in the config, the new state is damped first
        '''
        Y0 = level_consistency(list(X_new), list(Ms), self.gamma, bc=self.bc)[0]
        if self.damping:
            Y0 = damp_oscillations(Y0, self.bc, **self.damping)
        return self.from_model_vars(Y0) - X0_raw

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
        X0_raw = X0
        graphs = self.graphs_on(X0_raw)     # execution.cuda_graphs: levels + masks and the end of the call as graphs
        if graphs:
            Xs, Ms = self.graphed(('levels_masks', tuple(X0_raw.shape)), self.levels_and_masks, X0_raw)
        else:
            Xs, Ms = self.levels_and_masks(X0_raw)


        # ---- one network pass per level ----
        X_new, levels, attn = [], [], []
        merged = graphs and not (return_levels or return_attn)
        for l, (X, M) in enumerate(zip(Xs, Ms)):
            blocks = self.blocks(M) if merged else None
            if blocks is not None:  # tile model: gather, network and write-back as one graph per level and block count
                X_new.append(X if len(blocks[0]) == 0 else self.graphed(
                    ('level_update', l, len(blocks[0]), self.network() is getattr(self, '_compiled', None)),
                    lambda *a, l=l: self.level_update(l, *a), X, M, *blocks))
                continue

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
                k = keep.nonzero(as_tuple=True)[0]      # one GPU -> CPU sync, not one per boolean index
                x_new, b, i, j = x_new[k], b[k], i[k], j[k]
                W = [w[k] for w in W]
            Xl = X.clone()
            Xl[b, :, i, j] = x_new

            X_new.append(Xl)
            levels.append((x_new,(b, i, j)))
            attn.append(W)


        # ---- Make the levels agree, return the change of the finest grid ----
        if graphs:
            n = len(X_new)
            dX0 = self.graphed(('change', tuple(X0_raw.shape)), lambda *a: self.change(a[:n], a[n:2 * n], a[-1]),
                               *X_new, *Ms, X0_raw)
        else:
            dX0 = self.change(X_new, Ms, X0_raw)
        if not (return_levels or return_attn):
            return dX0
        out = {'levels': levels, 'masks': Ms}
        if return_attn:
            out['attn'] = attn
        return dX0, out


