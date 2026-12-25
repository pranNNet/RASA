'''
fr_rasa.py

FR-RASA (far reach): BT-RASA run at a large step. One call covers k snapshots (dt = k * config dt); the step enters
only through the query's Courant input. Masks are BT-RASA's start masks. Reach arms are config switches (all off =
the bare base, so the reference and the arms share one code path):
  arms.wider_core          dense 9 x 9 state taps (81, 4 ghost cells per tile). Taps past the 17 base taps (distance d,
                           Euclidean, level cells): payload [dR, (i/d) dR, (j/d) dR] / d, router features asinh(dR / (d h))
  arms.cascade             coarsest level first, every level but the finest on all its cells (also under finer levels);
                           each finer level reads the next coarser level's change over the step (new - old) as 9 extra
                           taps (parent cell and its 8 neighbours). Zero at the coarsest level. Options (cascade section):
                           stop_gradient   the finer level's loss does not train the coarser pass through this change
                           forecast_above  level l reads it only when k / 2^l > forecast_above (0: always); a coarser
                                           level steps under the finer ones only when some level reads
                           3 levels: where only L2 covers L1's grid, L1's change is L2's, brought up (upsample)
                           read_as         taps | two_times: no extra taps; the change, brought to the finer grid with
                                           level consistency's upsample, is read at the 17 own taps as a second set of
                                           values with its own coefficients (predictor-corrector)
  arms.far_field_operator  an operator (far_field_operator.type: unet | windowed_attention) predicts the change of the
                           L1 state over the step. read_as predicted_state: taps read start + predicted change (up to
                           L0 with level consistency's upsample: bilinear, each 2 x 2 block shifted to average back)
                           and the update corrects it. read_as taps: taps read the start state, the predicted change is
                           9 extra taps (L0: parent and neighbours; L1: own cell and neighbours)
  arms.multi_stage         BT-RASA as the rate in a fixed Runge-Kutta scheme (multi_stage.scheme: rk2 midpoint | rk4).
                           Each pass is a full call at its stage step; multi_stage.masks: per_stage | start
  masks                    start | start_and_l1_end (coarser levels step first; each finer level's region = its start
                           region union the refinement indicator on the next coarser level's new state)
Extra taps (cascade, operator read as taps): payload [dC, a dC, b dC], dC the change (velocity parts / local c, as dR),
(a, b) the offset in cells of the coarser field. Router features asinh(dC / h). Network, levels, level consistency: BT-RASA's.
Two times: payload [dR, i dR, j dR, dP, i dP, j dP], dP the predicted change at the tap (scaled as dR); router features
[asinh(dR / h), (i, j), asinh(dP / h)] (embed.N_tap 10). dP = 0 when no forecast is read. dP's weights
start at zero, so an untrained forecast changes nothing.
'''
import torch
import torch.nn.functional as F

from model.bt_rasa.bt_rasa import BTRASA
from model.rpa.stencil_heads import StencilHeads
from model.rpa.payload import payload
from model.consistency import build_levels, level_consistency, upsample
from model.refinement import refinement_masks, down
from model.stencil import OFFSETS, CENTER, gather_tiles, ghost_pad
from model.fr_rasa.far_field import build_operator

REACH = 4   # wider core: every cell within Chebyshev distance 4
_base = set(map(tuple, OFFSETS.tolist()))
WIDE_OFFSETS = torch.tensor(OFFSETS.tolist() + sorted(
    [(i, j) for i in range(-REACH, REACH + 1) for j in range(-REACH, REACH + 1) if (i, j) not in _base],
    key=lambda o: (max(abs(o[0]), abs(o[1])), o[0] ** 2 + o[1] ** 2, o)))     # [81, 2]: the 17 base taps first
COARSE_OFFSETS = OFFSETS[:9]   # extra taps: 3 x 3 of the coarser field around the parent (or own) cell

# Runge-Kutta schemes: A (stage coefficients), b (weights), tau (each pass's step, as a fraction of the call's step h).
# Pass s reads Y_s = Y + sum_j A[s][j] f_j, f_j = (change of pass j) / tau_j; result Y + sum_s b_s f_s.
SCHEMES = {
    'rk2': ([[], [0.5]], [0., 1.], [0.5, 1.]),                                    # midpoint
    'rk4': ([[], [0.5], [0., 0.5], [0., 0., 1.]], [1 / 6, 1 / 3, 1 / 3, 1 / 6], [0.5, 0.5, 1., 1.]),
}


class FRRASA(BTRASA):
    def build_network(self, cfg):
        super().build_network(cfg)
        dom = cfg['physics']['domain']
        self.dt0, self.dx = dom['dt'], dom['Lx'] / dom['Nx']
        arms = cfg.get('arms') or {}
        self.wider_core = arms.get('wider_core', False)
        self.cascade = arms.get('cascade', False)
        cas = cfg.get('cascade') or {}
        self.stop_gradient, self.forecast_above = cas.get('stop_gradient', False), cas.get('forecast_above', 0)
        self.two_times = self.cascade and cas.get('read_as', 'taps') == 'two_times'
        self.operator_on = arms.get('far_field_operator', False)
        self.multi_stage = arms.get('multi_stage', False)
        assert not (self.multi_stage and self.damping), 'multi_stage does not end in RASA.change, so it cannot use damping'
        ffo = cfg.get('far_field_operator') or {}
        self.read_as = ffo.get('read_as', 'predicted_state')
        ms = cfg.get('multi_stage') or {}
        self.scheme, self.stage_masks = ms.get('scheme', 'rk2'), ms.get('masks', 'per_stage')
        self.mask_rule = cfg.get('masks', 'start')
        if self.mask_rule == 'start_and_l1_end':
            assert cfg['refine']['block_size'] % 2 ** (cfg['refine']['n_levels'] - 1) == 0, \
                'masks start_and_l1_end: an L0 block must be whole cells of the coarsest level'

        self.extra_taps = (self.cascade and not self.two_times) or (self.operator_on and self.read_as == 'taps')
        assert not (self.cascade and self.operator_on and self.read_as == 'taps'), 'one set of extra taps only'

        own = WIDE_OFFSETS if self.wider_core else OFFSETS
        self.own, self.n_own, self.g = own, len(own), (REACH if self.wider_core else 2)   # CPU copy for the gather
        self.set_taps(torch.cat([own, COARSE_OFFSETS]) if self.extra_taps else own)
        if self.two_times:
            assert not self.wider_core and self.keys == 'psi' and cfg['embed']['N_tap'] == 10, \
                'two_times: 17 own taps, head keys psi, embed.N_tap 10'
            sh = cfg['stencil_heads']
            self.Heads = StencilHeads(d_model=cfg['attn']['d_model'], N_heads=sh['N_heads'], d_k=sh['d_k'],
                                      N_tap=cfg['tap_lift']['F'], r_max=sh['r_max'], N_val=24)
            with torch.no_grad():   # the forecast's own weights start at zero: training first reads one when k > forecast_above
                self.Heads.W_C[..., 12:24] = 0
                self.Lift.net[0].weight[:, 6:] = 0
        d = own.float().norm(dim=1)
        s = torch.ones(len(own))
        s[17:] = 1 / d[17:]
        self.register_buffer('tap_scale', s[:, None], persistent=False)            # [n_own, 1]
        self.register_buffer('own_offsets', own.float(), persistent=False)
        self.register_buffer('coarse_offsets', COARSE_OFFSETS.clone(), persistent=False)
        if self.operator_on:
            self.Operator = build_operator(ffo, self.bc)

    # ---------------------------------------- per-cell network ----------------------------------------
    def tap_payload(self, taps):
        '''
        taps [Q, n_own (+ 9 or 17), 4]: state taps (model variables), then the extra taps' (two_times: the own taps') change
        -> phi [Q, K, 12 (two_times: 24)], state taps [Q, n_own, 4]
        '''
        own, s = taps[:, :self.n_own], self.tap_scale
        phi = payload(own, self.own_offsets * s) * s        # base taps: s = 1, BT-RASA's payload
        if self.extra_taps or self.two_times:
            x_c = own[:, CENTER]
            c = torch.exp(0.5 * (x_c[:, 3] - x_c[:, 0]))
            one = torch.ones_like(c)
            dC = taps[:, self.n_own:] * torch.stack([one, 1 / c, 1 / c, one], -1)[:, None]     # [Q, 9 or 17, 4]
            off = (self.own_offsets if self.two_times else self.coarse_offsets).to(dC)
            phi = torch.cat([phi, torch.cat([dC, off[:, 0, None] * dC, off[:, 1, None] * dC], -1)],
                            -1 if self.two_times else 1)        # same taps, more values | more taps
        return phi, own

    def gather(self, X, M, C=None, r=2, blocks=None):
        '''
        X [B, 4, n, n] level, M [B, n, n] cells to compute (whole blocks are computed, keep marks M)
        C [B, 4, n/r, n/r] coarser field for the extra taps (None: zeros), r 2 (parent) or 1 (own cell)
        blocks: self.blocks(M) if already built (then no GPU -> CPU sync here)
        -> taps [Q, K, 4], (b, i, j), keep
        '''
        taps, (b, i, j), keep = gather_tiles(X, M, self.cfg['refine']['block_size'],
                                             pad=self.cfg.get('execution', {}).get('block_pad', 1),
                                             g=self.g, bc=self.bc, offsets=self.own, blocks=blocks)
        if self.extra_taps:
            if C is None:
                ext = taps.new_zeros(len(b), 9, taps.shape[-1])
            else:
                Cp = ghost_pad(C, 1, self.bc).permute(0, 2, 3, 1)                  # [B, n/r + 2, n/r + 2, 4]
                o = self.coarse_offsets
                ext = Cp[b[:, None], i[:, None] // r + 1 + o[:, 0], j[:, None] // r + 1 + o[:, 1]]   # [Q, 9, 4]
            taps = torch.cat([taps, ext], 1)
        if self.two_times:      # the coarser change on this level's grid, at the same taps (blocks: same M)
            P = torch.zeros_like(taps) if C is None else gather_tiles(
                upsample(C, self.bc), M, self.cfg['refine']['block_size'],
                pad=self.cfg.get('execution', {}).get('block_pad', 1), g=self.g, bc=self.bc, offsets=self.own,
                blocks=blocks)[0]
            taps = torch.cat([taps, P], 1)                                           # [Q, 34, 4]
        return taps, (b, i, j), keep

    def level_step(self, X, M, l, dt, C=None, r=2, return_attn=False):
        '''
        one network pass of level l on the cells of M -> X_new [B, 4, n, n], (x_new [Q, 4], (b, i, j)), maps
        '''
        taps, (b, i, j), keep = self.gather(X, M, C, r)
        if len(b) == 0:
            return X, (X.new_zeros(0, 4), (b, i, j)), []
        x, W = self.chunked_update(taps, l, return_attn, dt=dt)
        k = keep.nonzero(as_tuple=True)[0]      # one GPU -> CPU sync
        b, i, j, x = b[k], i[k], j[k], x[k]
        Xl = X.clone()
        Xl[b, :, i, j] = x
        return Xl, (x, (b, i, j)), [w[k] for w in W]

    def level_update(self, l, X, M, *blocks, dt, C=None, r=2):
        '''
        RASA.level_update (one level as the body of one CUDA graph) with the step dt and the coarser field C, r (gather)
        -> new level [B, 4, n, n], the same values as level_step
        '''
        taps, (b, i, j), keep = self.gather(X, M, C, r, blocks)
        net, size = self.network(), self.cfg.get('execution', {}).get('chunk_size') or len(taps)
        x = torch.cat([net(t, l, dt=dt)[0] for t in taps.split(size)])
        B, c, n, _ = X.shape
        flat = X.permute(0, 2, 3, 1).reshape(-1, c)
        flat = torch.cat([flat, flat[:1]])                              # spare row: cells that are not kept
        flat[torch.where(keep, (b * n + i) * n + j, len(flat) - 1)] = x
        return flat[:-1].view(B, n, n, c).permute(0, 3, 1, 2).contiguous()

    def merged_level_step(self, X, M, l, dt, C=None, r=2, whole=False):
        '''
        level_step on plain inference calls with execution.cuda_graphs: level_update as one graph per level, block count
        and dt. whole: M is the whole grid, so its block list is built once and reused (no sync) -> X_new
        '''
        if whole:
            if not hasattr(self, '_whole_blocks'):
                self._whole_blocks = {}
            if M.shape not in self._whole_blocks:
                self._whole_blocks[M.shape] = self.blocks(torch.ones_like(M))
            blocks = self._whole_blocks[M.shape]
        else:
            blocks = self.blocks(M)
        if len(blocks[0]) == 0:
            return X
        coarse = [] if C is None else [C]
        key = ('level_update', l, tuple(X.shape), len(blocks[0]), dt, len(coarse), r,
               self.network() is getattr(self, '_compiled', None))
        return self.graphed(key, lambda X, M, s, bi, bj, real, *C: self.level_update(
            l, X, M, s, bi, bj, real, dt=dt, C=C[0] if C else None, r=r), X, M, *blocks, *coarse)

    # ---------------------------------------- one pass ----------------------------------------
    def end_region(self, X, R, Xc_new):
        '''
        masks start_and_l1_end, one level: X [B, 4, 2n, 2n] and R [B, 2n, 2n] its state and start region (cells on this
        level or finer), Xc_new [B, 4, n, n] the coarser level's new state -> R | indicator on Xc_new (blocks)
        '''
        r = self.cfg['refine']
        return R | refinement_masks([X, Xc_new], r['tol'], r['dilation'], B=r.get('block_size'), bc=self.bc)[0]

    def whole_grid(self, X_new, X, R, dC):
        '''
        X_new, X [B, 4, n, n] a level after and before its step, R [B, n, n] the cells it stepped, dC [B, 4, n/2, n/2]
        the coarser level's change -> X_new with the other cells moved by dC, brought up with upsample
        '''
        return torch.where(R[:, None], X_new, X + upsample(dC, self.bc))

    def operator_change(self, X1, dt):
        '''
        X1 [B, 4, n, n] L1 model variables -> predicted change over dt [B, 4, n, n], and it brought up to L0
        (level consistency's upsample) [B, 4, 2n, 2n]
        '''
        step = X1.new_full((X1.shape[0], 1) + X1.shape[2:], dt / self.dx)     # k dt0 / dx
        P = self.operator_net()(torch.cat([X1, step], 1))
        return P, upsample(P, self.bc)

    def operator_net(self):
        '''
        the far-field operator, or with execution.compile its torch.compile (as network(): on the GPU, in inference
        and training; built on first use; outputs differ from eager by rounding)
        '''
        if not (self.cfg.get('execution', {}).get('compile', False) and next(self.parameters()).is_cuda):
            return self.Operator
        if not hasattr(self, '_compiled_operator'):
            import os
            os.environ.setdefault('TRITON_DEFAULT_FP_FUSION', '1')   # pin Triton 3.9's default (multiply-add fusion on)
            self._compiled_operator = torch.compile(self.Operator.forward)   # a function, so not a registered module
        return self._compiled_operator

    def one_pass(self, X0_raw, dt, Ms=None, return_attn=False, return_levels=True):
        '''
        X0_raw [B, 4, N, N] raw primitives, dt step, Ms masks (None: start masks of X0_raw)
        return_levels False (plain calls): levels may be empty; with execution.cuda_graphs each level is then one graph
        -> X_new (levels after the pass, before level consistency), Ms (masks used), levels, attn
        '''
        L = self.cfg['refine']['n_levels']
        graphs = self.graphs_on(X0_raw)     # execution.cuda_graphs: levels, masks, operator, end masks as graphs
        if Ms is not None:
            levels_of = lambda x: build_levels(self.to_model_vars(x), L, self.gamma)
            Xs = self.graphed(('levels', tuple(X0_raw.shape)), levels_of, X0_raw) if graphs else levels_of(X0_raw)
        elif graphs:
            Xs, Ms = self.graphed(('levels_masks', tuple(X0_raw.shape)), self.levels_and_masks, X0_raw)
        else:
            Xs, Ms = self.levels_and_masks(X0_raw)
        Ms = list(Ms)

        # what the state taps read (Xr), and the extra taps' field per level (C, r)
        Xr, ext = list(Xs), [(None, 2)] * L
        if self.operator_on:
            op = lambda x: self.operator_change(x, dt)
            key = ('operator', tuple(Xs[1].shape), dt, self.operator_net() is not self.Operator)
            P, P0 = self.graphed(key, op, Xs[1]) if graphs else op(Xs[1])
            at = lambda l: P0 if l == 0 else P if l == 1 else F.avg_pool2d(P, 2 ** (l - 1))
            if self.read_as == 'taps':
                ext = [(P, 2) if l == 0 else (at(l), 1) for l in range(L)]
            else:
                Xr = [X + at(l) for l, X in enumerate(Xs)]

        # reads: cascade levels that read the coarser one's change. coarse_first: the coarser levels step before the
        # finer ones, also under them
        reads = [self.cascade and l < L - 1 and dt / (self.dt0 * 2 ** l) > self.forecast_above for l in range(L)]
        coarse_first = any(reads) or self.mask_rule == 'start_and_l1_end'
        region = list(Ms)                   # cells of level l or finer, on l's grid
        for l in range(1, L):
            region[l] = Ms[l] | down(region[l - 1])

        merged = graphs and not (return_levels or return_attn)
        X_new, levels, attn = [None] * L, [None] * L, [None] * L
        Xc = dC = None                      # the coarser level's new state and change, on its whole grid
        for l in (reversed(range(L)) if coarse_first else range(L)):
            if l < L - 1 and self.mask_rule == 'start_and_l1_end':
                inp = (Xs[l], region[l], Xc)
                region[l] = (self.graphed(('end_region', tuple(Xs[l].shape)), self.end_region, *inp) if graphs
                             else self.end_region(*inp))
            if reads[l]:
                ext[l] = (dC.detach() if self.stop_gradient else dC, 2)
            M = region[l] if coarse_first else Ms[l]
            if merged:                      # with coarse_first the coarsest level steps its whole grid
                X_new[l] = self.merged_level_step(Xr[l], M, l, dt, *ext[l], whole=coarse_first and l == L - 1)
            else:
                X_new[l], levels[l], attn[l] = self.level_step(Xr[l], M, l, dt, *ext[l], return_attn)
            if coarse_first and l > 0:      # for level l - 1
                Xc = X_new[l] if l == L - 1 else self.whole_grid(X_new[l], Xr[l], region[l], dC)
                dC = Xc - Xr[l]

        if self.mask_rule == 'start_and_l1_end':
            for l in range(1, L):
                region[l] = region[l] | down(region[l - 1])
            Ms = [region[0]] + [region[l] & ~down(region[l - 1]) for l in range(1, L)]

        if coarse_first and not merged:     # score only each level's own cells (no loss under finer levels)
            for l in range(1, L):
                x, (b, i, j) = levels[l]
                k = Ms[l][b, i, j].nonzero(as_tuple=True)[0]
                levels[l] = (x[k], (b[k], i[k], j[k]))
                attn[l] = [w[k] for w in attn[l]]
        return X_new, Ms, levels, attn

    # ---------------------------------------- call ----------------------------------------
    def stage_pass(self, X_raw, dt, Ms=None, return_attn=False):
        '''one_pass, then level consistency -> new L0 model variables [B, 4, N, N], masks, attn'''
        X_new, Ms, _, W = self.one_pass(X_raw, dt, Ms, return_attn)
        n = len(X_new)
        l0 = lambda *a: level_consistency(list(a[:n]), list(a[n:]), self.gamma, bc=self.bc)[0]
        if self.graphs_on(X_raw):
            return self.graphed(('l0', tuple(X_raw.shape)), l0, *X_new, *Ms), Ms, W
        return l0(*X_new, *Ms), Ms, W

    def multi_stage_call(self, X0_raw, h, return_attn=False):
        '''
        fixed Runge-Kutta scheme (multi_stage.scheme) with one_pass as the rate; stage states and the combination in
        L0 model variables. -> Y_new [B, 4, N, N] model variables, out (loss cells: the first pass's masks, on the end
        state's levels; attn: the first pass's maps)
        '''
        A, w, tau = SCHEMES[self.scheme]
        Y, f, M0 = self.to_model_vars(X0_raw), [], None
        for s in range(len(tau)):
            Ys = Y + sum(a * fj for a, fj in zip(A[s], f) if a) if s else Y
            Yn, Ms, W = self.stage_pass(self.from_model_vars(Ys) if s else X0_raw, tau[s] * h,
                                        None if (s == 0 or self.stage_masks == 'per_stage') else M0, return_attn)
            f.append((Yn - Ys) / tau[s])
            if s == 0:
                M0, attn = Ms, W
        Y_new = Y + sum(b * fs for b, fs in zip(w, f) if b)

        lv = build_levels(Y_new, len(M0), self.gamma)
        levels = []
        for X, M in zip(lv, M0):
            b, i, j = M.nonzero(as_tuple=True)
            levels.append((X[b, :, i, j], (b, i, j)))
        return Y_new, {'levels': levels, 'masks': M0, 'attn': attn}

    def forward(self, X0, return_levels=False, return_attn=False, k=1):
        '''
        X0 [B, 4, Nx, Ny] raw primitives (rho, u, v, P), k step in snapshots (dt = k * config dt)
        ->
        dX0 [B, 4, Nx, Ny] change over k snapshots, or (dX0, out) as RASA
        '''
        h = k * self.dt0
        if self.multi_stage:
            Y_new, out = self.multi_stage_call(X0, h, return_attn)
            dX0 = self.from_model_vars(Y_new) - X0
        else:
            X_new, Ms, levels, attn = self.one_pass(X0, h, None, return_attn, return_levels)
            if self.graphs_on(X0):
                n = len(X_new)
                dX0 = self.graphed(('change', tuple(X0.shape)), lambda *a: self.change(a[:n], a[n:2 * n], a[-1]),
                                   *X_new, *Ms, X0)
            else:
                dX0 = self.change(X_new, Ms, X0)
            out = {'levels': levels, 'masks': Ms, 'attn': attn}
        if not (return_levels or return_attn):
            return dX0
        if not return_attn:
            out.pop('attn')
        return dX0, out
