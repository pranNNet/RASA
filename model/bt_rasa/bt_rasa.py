'''
bt_rasa.py

BT-RASA (v2): RPA with narrow tap tokens and a folded router.
RPA:     payload -> Encoder -> CrossAttention (64-wide taps) -> StencilHeads (keys: 6 raw features)
BT-RASA: payload -> Encoder (query + features) -> TapLift (psi, F wide)
                 -> FoldedRouter (psi) -> StencilHeads (keys: psi)
Masks are rounded to blocks (refine.block_size); each active block is gathered as one tile with ghost cells.
Levels and level consistency are RASA's.
BTRASABase (bottom): the same on base RASA's path, MLP decoder instead of payload + stencil heads.

Ablation switches (BT-RASA only; defaults = the trained model):
  attn.router            folded | standard  (StandardRouter: psi -> d_model, then model/attention.py)
  tap_lift.layer_norm    true | false       (LayerNorm at the end of the tap lift)
  stencil_heads.keys     psi | features     (head keys: tap tokens psi, or the 6 raw tap features)
  stencil_heads.values   payload | learned  (head values: fixed payload phi, or Linear(psi) -> 12, shared by heads)
  embed.level_input      true | false       (level index in the query; set N_query 3 when false)
  stencil.own_taps       17 | 9             (9 = the 3 x 3 only)
'''
import torch
import torch.nn as nn

from model.rpa.rpa import RPA
from model.rpa.payload import payload
from model.rpa.embed import Encoder
from model.bt_rasa.folded_router import TapLift, FoldedRouter, StandardRouter
from model.rpa.stencil_heads import StencilHeads
from model.embed import Encoder as BaseEncoder
from model.decode import Decoder
from model.stencil import OFFSETS, CENTER, gather_tiles, active_blocks

class BTRASA(RPA):
    own_taps = 17   # stencil.own_taps; BTRASABase keeps 17

    def build_network(self, cfg):
        F = cfg['tap_lift']['F']
        self.keys = cfg['stencil_heads'].get('keys', 'psi')
        self.values = cfg['stencil_heads'].get('values', 'payload')
        self.own_taps = (cfg.get('stencil') or {}).get('own_taps', 17)

        self.Encoder = Encoder(
            N_tap = cfg['embed']['N_tap'],
            N_query = cfg['embed']['N_query'],
            d_model = cfg['attn']['d_model'],
            dt = cfg['physics']['domain']['dt'],
            dx = cfg['physics']['domain']['Lx']/cfg['physics']['domain']['Nx'],
            a_inf = self.a_inf,
            level_input = cfg['embed'].get('level_input', True)
        )
        # the 6 -> 64 tap embedding is replaced by TapLift; Identity keeps it free and parameter-less
        self.Encoder.proj_tap = nn.Identity()

        self.Lift = TapLift(
            N_tap = cfg['embed']['N_tap'],
            N_lift = cfg['tap_lift']['N_lift'],
            F = F,
            layer_norm = cfg['tap_lift'].get('layer_norm', True)
        )

        router = {'folded': FoldedRouter, 'standard': StandardRouter}[cfg['attn'].get('router', 'folded')]
        self.Router = router(
            d_model = cfg['attn']['d_model'],
            N_layers = cfg['attn']['N_attn_layers'],
            N_heads = cfg['attn']['N_heads'],
            N_hidden = cfg['attn']['N_hidden'],
            F = F
        )

        self.Heads = StencilHeads(
            d_model = cfg['attn']['d_model'],
            N_heads = cfg['stencil_heads']['N_heads'],
            d_k = cfg['stencil_heads']['d_k'],
            N_tap = F if self.keys == 'psi' else cfg['embed']['N_tap'],    # keys: psi or raw tap features
            r_max = cfg['stencil_heads']['r_max']
        )

        if self.values == 'learned':    # ablation: learned values replace the payload, one map for all heads
            self.Values = nn.Linear(F, self.Heads.N_val)

        if self.own_taps != 17:
            self.set_taps(OFFSETS[:self.own_taps])

    def set_taps(self, offsets):
        '''
        offsets [K, 2]: tap offsets of the stencil (encoder positions, head offsets, router position embedding)
        '''
        self.Encoder.offsets = offsets.float()
        self.Heads.offsets = offsets.float()
        for layer in getattr(self.Router, 'layers', []):     # folded router only (standard has no P)
            layer.P = nn.Parameter(torch.zeros(layer.H, len(offsets), layer.d_h))

    def local_update(self, taps, l, return_attn=False, dt=None):
        '''
        taps [Q, K, 4] model variables (K = 17, 9, or LS-RASA's ring stencil), l level, dt step (None = config dt)
        ->
        x_new [Q, 4], W list: router maps [Q, 4, K] per layer, then stencil-head maps [Q, H, K]
        '''
        phi, taps = self.tap_payload(taps)          # [Q, K, 12], state taps
        Eq, _, feat = self.Encoder(taps, phi, l, dt)    # [Q, d], -, [Q, K, 6]
        psi = self.Lift(feat)                       # [Q, K, F]
        keys = psi if self.keys == 'psi' else feat
        vals = phi if self.values == 'payload' else self.Values(psi)    # [Q, K, 12]

        if return_attn:
            h, W = self.Router(Eq, psi, return_attn=True)
            delta, alpha = self.Heads(h, keys, vals, taps[:, CENTER], return_attn=True)
            W = W + [alpha]
        else:
            h, W = self.Router(Eq, psi), []
            delta = self.Heads(h, keys, vals, taps[:, CENTER])

        return taps[:, CENTER] + delta, W

    def tap_payload(self, taps):
        '''
        taps [Q, K, 4] -> payload phi [Q, K, 12], the state taps (all K here; FR-RASA appends non-state taps)
        '''
        return payload(taps, self.Heads.offsets), taps

    def blocks(self, M):
        '''active-block list of a level (RASA.blocks)'''
        return active_blocks(M, self.cfg['refine']['block_size'], self.cfg.get('execution', {}).get('block_pad', 1))

    def gather(self, X, M, blocks=None):
        '''
        tiles: every cell of every active block is computed, keep marks the ones written back
        own_taps 9: the first 9 taps (the 3 x 3). blocks: self.blocks(M) if already built
        '''
        taps, idx, keep = gather_tiles(X, M, self.cfg['refine']['block_size'],
                                       pad=self.cfg.get('execution', {}).get('block_pad', 1), bc=self.bc, blocks=blocks)
        return taps[:, :self.own_taps], idx, keep

class BTRASABase(BTRASA):
    '''
    BT-RASA on base RASA's path (MLP decoder instead of payload + stencil heads).
    Encoder (model/embed.py) -> TapLift (psi) -> FoldedRouter -> Decoder -> x_new = centre + out_scale * delta
    Block masks and tiles as BTRASA (inherits gather).
    '''
    def build_network(self, cfg):
        F = cfg['tap_lift']['F']

        self.Encoder = BaseEncoder(
            N_tap = cfg['embed']['N_tap'],
            N_query = cfg['embed']['N_query'],
            d_model = cfg['attn']['d_model'],
            dt = cfg['physics']['domain']['dt'],
            dx = cfg['physics']['domain']['Lx']/cfg['physics']['domain']['Nx'],
            a_inf = self.a_inf
        )
        # tap embedding replaced by TapLift: Encoder now returns the raw tap features [Q, 17, 6]
        self.Encoder.proj_tap = nn.Identity()

        self.Lift = TapLift(N_tap = cfg['embed']['N_tap'], N_lift = cfg['tap_lift']['N_lift'], F = F)

        self.Router = FoldedRouter(
            d_model = cfg['attn']['d_model'],
            N_layers = cfg['attn']['N_attn_layers'],
            N_heads = cfg['attn']['N_heads'],
            N_hidden = cfg['attn']['N_hidden'],
            F = F
        )

        self.Decoder = Decoder(
            d_model = cfg['attn']['d_model'],
            N_hidden = cfg['decoder']['N_hidden'],
            N_out = cfg['decoder']['N_out']
        )

    def local_update(self, taps, l, return_attn=False):
        '''
        taps [Q, 17, 4] model variables, l level
        ->
        x_new [Q, 4], W list: router maps [Q, 4, 17] per layer (empty if not return_attn)
        '''
        Eq, feat = self.Encoder(taps, l)        # [Q, d], [Q, 17, 6]
        psi = self.Lift(feat)                   # [Q, 17, F]

        if return_attn:
            h, W = self.Router(Eq, psi, return_attn=True)
        else:
            h, W = self.Router(Eq, psi), []

        return taps[:, CENTER] + self.out_scale * self.Decoder(h), W