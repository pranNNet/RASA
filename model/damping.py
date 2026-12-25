'''
damping.py

Damping of false short-wave oscillations, shared by the RASA models. Applied to the new state at the end of every model
call (RASA.change), so in training, pushforward steps and evaluation alike. Nothing is learned.
Config block `damping` (sensor_least, sensor_window, sensor_peaks); no block = off.
Only models that end their call with RASA.change use it: not BT-RASA-C, LS-RASA or FR-RASA's multi_stage arm.

Source: '2nd order at oscillations' in notes/fr_rasa_analysis/phase_4_findings.md, section filter_after_call.
A version that conserves mass, momentum and energy was no more stable and less accurate (tests/quick/damping_check.py).
'''
import torch
import torch.nn.functional as Fn

from model.stencil import PAD_MODE


def damp_oscillations(Y, bc, sensor_least, sensor_window, sensor_peaks):
    '''
    Y [B, 4, N, N] model variables (log rho', u', v', log P') -> the same after the filter along x, then y
    Sensor: a cell is flagged if log rho' or log P' has at least sensor_peaks peaks or dips (second difference above
    sensor_least) within sensor_window cells (odd) along the axis.
    Filter: a flagged cell becomes 1/4, 1/2, 1/4 of its neighbour, itself and its other neighbour. Other cells stay as they are.
    bc: ghost cells at the domain edge (outflow | periodic)
    '''
    ends = lambda q, n: Fn.pad(q, (n, n, 0, 0), mode=PAD_MODE[bc])
    for ax in (2, 3):
        Z = Y.transpose(2, 3) if ax == 2 else Y                     # the axis is last
        with torch.no_grad():
            d = ends(Z[:, ::3], 1).diff(dim=-1)                     # log rho', log P'
            peak = ((d[..., 1:] - d[..., :-1]).abs() > sensor_least) & (d[..., 1:] * d[..., :-1] < 0)
            n = Fn.avg_pool2d(ends(peak.float(), sensor_window // 2), (1, sensor_window), 1) * sensor_window
            on = (n > sensor_peaks - 0.5).any(1, keepdim=True)
        q = ends(Z, 1)
        Z = Z - on * (2 * Z - q[..., 2:] - q[..., :-2]) / 4
        Y = Z.transpose(2, 3) if ax == 2 else Z
    return Y
