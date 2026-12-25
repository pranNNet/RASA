'''
embed.py (RPA)

router tokens. Same as v1's model/embed.py, except:
- tap diffs are dR from the payload (u, v divided by the local c_i, not a_inf)
- query uses the Mach vector instead of the absolute centre state (keeps Euler scaling exact)
- also returns the tap features, which the wave heads use as keys
- 24 payload values (FR-RASA two_times): 4 more tap features, the predicted change at the tap
- level_input False (BT-RASA ablation): the level index is left out of the query (N_query 3)
'''
import torch
import torch.nn as nn

from model.stencil import OFFSETS, CENTER

class Encoder(nn.Module):
    def __init__(self, N_tap, N_query, d_model,
                 dt, dx, a_inf, level_input=True):
        super().__init__()
        self.level_input = level_input

        # a_inf: reference sound speed = velocity scale of the model variables
        self.a_inf, self.dt, self.dx = a_inf, dt, dx

        self.proj_tap = nn.Linear(N_tap, d_model)
        self.proj_query = nn.Linear(N_query, d_model)

        #store offsets for pos encoding
        self.register_buffer("offsets", OFFSETS.float())   # [17, 2]

    def forward(self, taps, phi, l, dt=None):
        '''
        taps [Q, K, 4] (log-primatives), phi [Q, K, 12] payload, l (level)
        dt: step for the Courant input (None = config dt; LS-RASA passes k * dt)
        ->
        query embedding [Q, d], tap embedding [Q, 17, d], tap features [Q, 17, 6]

        - tap features : [asinh(dR / (2^l dx)), rel cell off (x, y)]
        - query features: [Mach (u/c, v/c), l, local cfl]
        '''

        Q = taps.shape[0]

        x_q = taps[:, CENTER]

        # TAP EMBEDDING
        tap_diff = torch.asinh(phi[..., :4] / (2**l * self.dx))

        # pos encoding
        pos_off = self.offsets.expand(Q, -1, -1)       # [Q, K, 2]

        tap_feat = torch.cat([tap_diff, pos_off], dim=-1)       # [Q, 17, 6]
        if phi.shape[-1] == 24:     # FR-RASA two_times: the predicted change at the tap, phi[12:16]
            tap_feat = torch.cat([tap_feat, torch.asinh(phi[..., 12:16] / (2**l * self.dx))], dim=-1)   # [Q, 17, 10]
        tap_embed = self.proj_tap(tap_feat)

        # QUERY EMBEDDING

        # local CFL
        c = torch.sqrt(torch.exp(x_q[:, 3] - x_q[:, 0]))
        s = torch.sqrt(x_q[:, 1] **2 + x_q[:, 2] ** 2) + c
        dt = self.dt if dt is None else dt
        cfl = s * self.a_inf * dt / (2**l * self.dx) #[Q]

        # Mach vector (u/c, v/c): replaces v1's absolute centre state
        mach = x_q[:, 1:3] / c[:, None]  # [Q, 2]

        #level index
        lvl = torch.full_like(cfl, float(l)) # [Q]

        query_feat = torch.cat([mach, lvl[:, None], cfl[:, None]] if self.level_input
                               else [mach, cfl[:, None]], dim=-1)   # [Q, 4] (or [Q, 3] without the level)
        query_embed = self.proj_query(query_feat)
        return query_embed, tap_embed, tap_feat