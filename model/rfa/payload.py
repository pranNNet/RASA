'''
payload.py (RFA)

RFA payload: differences from the two face cells, no learned weights (RPA's payload, seen from both sides).
psi_k = [dR_k vs cell a, dR_k vs cell b], dR = (dlog rho, du_n/c, du_t/c, dlog P) with c of that face cell.
Also returns the face flux units (rho c, rho c^2, rho c^2, rho c^3) from the face means of rho and c.
'''
import torch

from model.flux.physics import flux_scale
from model.rfa.face_stencil import FACE_OFFSETS, A, B


def payload(taps):
    '''
    taps [F, 18, 4] model variables in the face frame
    ->
    phi [F, 18, 24] = [psi, dn * psi, dt * psi], scale [F, 4] face flux units
    '''
    Ra, Rb = taps[:, A], taps[:, B]
    c = torch.exp(0.5 * (taps[..., 3] - taps[..., 0]))                   # [F, 18]

    def diff(R, ci):
        one = torch.ones_like(ci)
        return (taps - R[:, None]) * torch.stack([one, 1 / ci, 1 / ci, one], -1)[:, None]

    psi = torch.cat([diff(Ra, c[:, A]), diff(Rb, c[:, B])], dim=-1)      # [F, 18, 8]
    off = FACE_OFFSETS.to(taps)                                          # [18, 2]
    phi = torch.cat([psi, off[:, 0, None] * psi, off[:, 1, None] * psi], dim=-1)

    rho_bar = 0.5 * (Ra[:, 0].exp() + Rb[:, 0].exp())
    c_bar = 0.5 * (c[:, A] + c[:, B])
    return phi, flux_scale(rho_bar, c_bar)
