'''
physics.py

Shared Euler physics for the conservative models (RPA-C, RFA, BT-RASA-C): conserved variables, physical flux,
wave speed, flux units and entropy variables. No numerical scheme here: the models learn the whole flux.
Scaled variables as in consistency.py: Q = (rho', rho'u', rho'v', E'), speeds in units of a_inf.
Inputs R are model variables (log rho', u', v', log P'), channels last [..., 4].
In these units the x-flux is (rho'u', rho'u'^2 + P'/gamma, rho'u'v', u'(E' + P')),
and one step is Q -= (a_inf dt / s) * (face flux differences), s = level spacing.
'''
import torch


def conserved(R, gamma):
    '''R [..., 4] -> Q [..., 4]'''
    rho, u, v, P = R[..., 0].exp(), R[..., 1], R[..., 2], R[..., 3].exp()
    E = P / (gamma - 1) + 0.5 * gamma * rho * (u**2 + v**2)
    return torch.stack([rho, rho * u, rho * v, E], dim=-1)


def flux(R, d, gamma):
    '''R [..., 4] -> physical flux along x (d = 0, rows) or y (d = 1, columns) [..., 4]'''
    rho, u, v, P = R[..., 0].exp(), R[..., 1], R[..., 2], R[..., 3].exp()
    E = P / (gamma - 1) + 0.5 * gamma * rho * (u**2 + v**2)
    un, p = R[..., 1 + d], P / gamma
    return torch.stack([rho * un,
                        rho * u * un + (p if d == 0 else 0),
                        rho * v * un + (p if d == 1 else 0),
                        un * (E + P)], dim=-1)


def speed(R, d):
    '''R [..., 4] -> |u_n| + c [...], c' = sqrt(P'/rho')'''
    return R[..., 1 + d].abs() + torch.exp(0.5 * (R[..., 3] - R[..., 0]))


def flux_scale(rho, c):
    '''rho, c [...] -> flux units (rho c, rho c^2, rho c^2, rho c^3) [..., 4]'''
    return torch.stack([rho * c, rho * c**2, rho * c**2, rho * c**3], dim=-1)


def entropy_variables(R, gamma):
    '''
    R [..., 4] -> V [..., 4] = d eta / dQ, the entropy variables of eta = -rho' s / (gamma - 1), s = ln P' - gamma ln rho'.
    In the scaled variables (E' = P'/(gamma-1) + gamma rho'|u'|^2/2):
    V = ((gamma - s)/(gamma-1) - gamma rho'|u'|^2/(2P'), gamma rho'u'/P', gamma rho'v'/P', -rho'/P')
    '''
    rho, u, v, P = R[..., 0].exp(), R[..., 1], R[..., 2], R[..., 3].exp()
    s = R[..., 3] - gamma * R[..., 0]
    q = u**2 + v**2
    return torch.stack([(gamma - s) / (gamma - 1) - gamma * rho * q / (2 * P),
                        gamma * rho * u / P, gamma * rho * v / P, -rho / P], dim=-1)


def entropy_quadratic(R, l, gamma):
    '''
    R [..., 4] state, l [..., 4] conserved-variable direction -> l^T H l [...], H = dV/dQ at R (symmetric positive definite).
    Closed form: dV along l by the product rule on entropy_variables (no autograd), then dV . l.
    '''
    rho, u, v, P = R[..., 0].exp(), R[..., 1], R[..., 2], R[..., 3].exp()
    q = u**2 + v**2
    dr = l[..., 0]
    du, dv = (l[..., 1] - u * dr) / rho, (l[..., 2] - v * dr) / rho
    dP = (gamma - 1) * (l[..., 3] - gamma * (u * l[..., 1] + v * l[..., 2]) + gamma * q * dr / 2)
    ds = dP / P - gamma * dr / rho
    dq = 2 * (u * du + v * dv)
    dV = torch.stack([-ds / (gamma - 1) - gamma * (dr * q + rho * dq) / (2 * P) + gamma * rho * q * dP / (2 * P**2),
                      gamma * (dr * u + rho * du) / P - gamma * rho * u * dP / P**2,
                      gamma * (dr * v + rho * dv) / P - gamma * rho * v * dP / P**2,
                      -dr / P + rho * dP / P**2], dim=-1)
    return (dV * l).sum(-1)
