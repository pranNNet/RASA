'''
baselines.py

FNO and U-Net baselines, wrapped to look like a RASA model with one level and no refinement: raw (rho, u, v, P) in, raw
change over one step out. Training loop, loss and evaluation then run on them unchanged.
model variables -> normalised per channel -> ghost cells -> network -> normalised change -> new state
FNO: neuralop.models.FNO (pip install neuraloperator). U-Net: The Well's UNetConvNext (unet_convnext.py).
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.rasa import RASA
from model.stencil import PAD_MODE
from model.walls import add_walls


class Baseline(nn.Module):
    # Not a RASA subclass: the evaluation suite takes any model with local_update for a stencil model
    to_model_vars, from_model_vars, change = RASA.to_model_vars, RASA.from_model_vars, RASA.change

    def __init__(self, cfg):
        super().__init__()
        assert cfg['refine']['n_levels'] == 1, 'baselines have one level'
        self.cfg = cfg
        self.gamma = cfg['physics']['gamma']
        self.rho_inf = cfg['physics']['scale']['rho_inf']
        self.P_inf = cfg['physics']['scale']['P_inf']
        self.a_inf = (self.gamma * self.P_inf / self.rho_inf) ** 0.5
        self.damping = cfg.get('damping')
        self.bc = cfg['physics'].get('boundary_condition', 'outflow')
        if isinstance(self.bc, dict):       # walls and solid blocks, as RASA
            add_walls(self, self.bc)
            self.bc = 'outflow'

        for name in ('mean', 'std', 'change_std'):      # [4] each, over the training split
            values = cfg['normalisation'][name]
            assert values is not None, f'normalisation.{name} is empty: run tests/quick/baseline_normalisation.py'
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32).view(1, 4, 1, 1))

        self.ghost_cells = cfg['ghost_cells']
        if cfg['type'] == 'FNO':
            from neuralop.models import FNO     # imported here so the other models don't need neuraloperator
            self.multiple = 1
            self.net = FNO(in_channels=4, out_channels=4, **cfg['network'])
        else:
            from model.baselines.unet_convnext import UNetConvNext
            self.multiple = 2 ** cfg['network']['stages']       # grid size must be divisible by this
            self.net = UNetConvNext(dim_in=4, dim_out=4, **cfg['network'])

    def state_dict(self, *args, **kwargs):
        '''neuralop's FNO adds a '_metadata' entry that is not a tensor. The training loop saves and copies tensors only'''
        state = super().state_dict(*args, **kwargs)
        state.pop('_metadata', None)
        return state

    def forward(self, X0, return_levels=False):
        '''
        X0 [B, 4, Nx, Ny] raw primitives -> dX0 [B, 4, Nx, Ny], or (dX0, out) with return_levels
        out['levels'], out['masks']: as RASA.forward, one level with every cell in it
        '''
        X = self.to_model_vars(X0)
        nx, ny = X.shape[-2:]
        g = self.ghost_cells
        end_x, end_y = (g + (-(n + 2 * g)) % self.multiple for n in (nx, ny))   # extra cells up to a size the U-Net takes
        Z = F.pad((X - self.mean) / self.std, (g, end_y, g, end_x), mode=PAD_MODE[self.bc])
        Y = X + self.change_std * self.net(Z)[..., g:g + nx, g:g + ny]

        M = torch.ones(len(X), nx, ny, dtype=torch.bool, device=X.device)
        dX0 = self.change([Y], [M], X0)
        if not return_levels:
            return dX0
        return dX0, {'levels': [(Y.permute(0, 2, 3, 1).reshape(-1, 4), M.nonzero(as_tuple=True))], 'masks': [M]}
