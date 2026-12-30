'''
damping.py

Damping of false short-wave oscillations, shared by the RASA models. Applied to the new state at the end of a model call.
Nothing is learned. Config block `damping` (sensor_least, sensor_window, sensor_peaks); no block = off.
damp_oscillations: models that end their call with RASA.change; in training, pushforward steps and evaluation alike.
conserving_filter: conservative models (flux/update.py: BT-RASA-C, BW-RASA-C, RPA-C, RFA); only in eval mode, not in training.
LS-RASA and FR-RASA's multi_stage arm use neither.

Source: '2nd order at oscillations' in notes/fr_rasa_analysis/phase_4_findings.md, section filter_after_call.
On BT-RASA conserving_filter was no more stable and less accurate (tests/quick/damping_check.py); on BT-RASA-C it is
the better one (tests/quick/bt_rasa_c_analysis.py, stronger_damping).
'''
import torch
import torch.nn.functional as Fn

from model.consistency import to_conservative, to_primitive
from model.stencil import PAD_MODE


def ends(q, n, bc):
    '''q [B, C, N, M] -> [B, C, N, M + 2n]: n ghost cells at both ends of the last axis'''
    return Fn.pad(q, (n, n, 0, 0), mode=PAD_MODE[bc])


@torch.no_grad()
def flagged(q, bc, sensor_least, sensor_window, sensor_peaks):
    '''
    q [B, 2, N, M] log rho', log P' -> [B, 1, N, M] bool: cells where either has at least sensor_peaks peaks or dips
    (second difference above sensor_least) within sensor_window cells (odd) along the last axis
    '''
    d = ends(q, 1, bc).diff(dim=-1)
    peak = ((d[..., 1:] - d[..., :-1]).abs() > sensor_least) & (d[..., 1:] * d[..., :-1] < 0)
    n = Fn.avg_pool2d(ends(peak.float(), sensor_window // 2, bc), (1, sensor_window), 1) * sensor_window
    return (n > sensor_peaks - 0.5).any(1, keepdim=True)


def damp_oscillations(Y, bc, sensor_least, sensor_window, sensor_peaks):
    '''
    Y [B, 4, N, N] model variables (log rho', u', v', log P') -> the same after the filter along x, then y
    A flagged cell (flagged) becomes 1/4, 1/2, 1/4 of its neighbour, itself and its other neighbour. Other cells stay as they are.
    bc: ghost cells at the domain edge (outflow | periodic)
    '''
    for ax in (2, 3):
        Z = Y.transpose(2, 3) if ax == 2 else Y                     # the axis is last
        on = flagged(Z[:, ::3], bc, sensor_least, sensor_window, sensor_peaks)
        q = ends(Z, 1, bc)
        Z = Z - on * (2 * Z - q[..., 2:] - q[..., :-2]) / 4
        Y = Z.transpose(2, 3) if ax == 2 else Z
    return Y


def conserving_filter(Y, bc, gamma, sensor_least, sensor_window, sensor_peaks, close_walls=None):
    '''
    Y [B, 4, N, M] model variables (log rho', u', v', log P') -> the same after the filter along x, then y
    Two neighbours that are both flagged (flagged) exchange a quarter of their difference in rho', rho'u', rho'v' and E'.
    What one cell loses the other gains, so totals stay the same. Each new state is a weighted mean of old ones, so rho'
    and P' stay positive. Cells without an exchange keep their exact values.
    bc: ghost cells at the domain edge. outflow: no exchange through the edge, periodic: it wraps
    close_walls: model.close_walls (walls.py), so only normal momentum is exchanged through a wall
    '''
    for ax in (2, 3):
        turn = lambda A: A.transpose(2, 3) if ax == 2 else A       # the axis is last, or back again
        U = turn(to_conservative(Y, gamma))
        on = ends(flagged(turn(Y)[:, ::3], bc, sensor_least, sensor_window, sensor_peaks).float(), 1, bc)
        F = on[..., 1:] * on[..., :-1] * ends(U, 1, bc).diff(dim=-1) / 4           # M + 1 faces, first and last: domain edge
        if close_walls:
            inner, (N, M) = turn(F[..., 1:-1]), Y.shape[2:]
            inner = close_walls(inner, Y.new_zeros(len(Y), 4, N, M - 1), 0)[0] if ax == 2 else \
                close_walls(Y.new_zeros(len(Y), 4, N - 1, M), inner, 0)[1]
            F = torch.cat([F[..., :1], turn(inner), F[..., -1:]], dim=-1)
        used = turn((F != 0).any(1, keepdim=True)[..., 1:] | (F != 0).any(1, keepdim=True)[..., :-1])
        Y = torch.where(used, to_primitive(turn(U + F[..., 1:] - F[..., :-1]), gamma), Y)
    return Y
