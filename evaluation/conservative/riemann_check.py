'''
conservative/riemann_check.py

Face fluxes of a conservative model (RPA-C, RFA) against the exact Riemann solution, on a clean jump.
A jump uniform along the face sits on a face of L0, so its one-step exact solution is known: the exact flux at a face
is the physical flux of the exact Riemann solution there, averaged over the step (Toro ch. 4). Compared at faces
j = -faces..faces from the jump face (j > 0 = right of it), first step only, in model units (as flux/physics.py).
The jump is run along x and along y (isotropy). Momentum is reported as normal / tangential to the face.
Caveat: the exact flux assumes a perfectly sharp jump. Training data has smeared jumps, so read this as a check
of where (which face, which variable, which jump type) the model's fluxes depart from the exact ones.

Prints a table per case and Courant, saves out_dir/<model>/riemann.npz and riemann_C<C>.png
(rows = cases, columns = conserved variables; exact as a line, model as markers: o along x, x along y).

Run from rasa/:  python -m evaluation.conservative.riemann_check --config evaluation/configs/conservative/riemann_check.yaml [--model experiments/rfa/config.yaml]
'''
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from preprocess.data import load_config
from evaluation.evaluate import load_model
from model.consistency import build_levels
from model.refinement import refinement_masks
from model.flux.physics import flux
from evaluation.physics_tests import exact_riemann

NAMES = ['mass', 'normal mom', 'tangential mom', 'energy']


def jump_sides(kind, r, C, gamma, cf):
    '''-> (rho, u, P) left and right, P scaled so the max Courant is C (cf = dt N / L)'''
    rhoL, rhoR, PL, PR = 1.0, 1.0, 1.0, 1.0
    if kind in ('contact', 'moving'):
        rhoR = r
    else:
        PL = r
    cL, cR = (gamma * PL / rhoL) ** 0.5, (gamma * PR / rhoR) ** 0.5
    u = (0.5 if kind == 'moving' else 0.0) * cL
    s = (C / (cf * max(u + 2 * cL, u + 2 * cR))) ** 2
    return (rhoL, u * s ** 0.5, PL * s), (rhoR, u * s ** 0.5, PR * s)


def model_faces(model, WL, WR, d, N, cfg, gamma, device):
    '''Jump between L0 rows (d = 0) or columns (d = 1) N/2 - 1 | N/2 -> faces [4, N-1] (mean along the face),
    momentum as (normal, tangential), and whether faces next to the jump are all in the L0 mask'''
    X = torch.zeros(1, 4, N, N, device=device)
    for c, a, b in ((0, WL[0], WR[0]), (1 + d, WL[1], WR[1]), (3, WL[2], WR[2])):
        if d == 0:
            X[0, c, :N // 2], X[0, c, N // 2:] = a, b
        else:
            X[0, c, :, :N // 2], X[0, c, :, N // 2:] = a, b
    Xm = model.to_model_vars(X)
    Xs = build_levels(Xm, cfg['refine']['n_levels'], gamma)
    M = refinement_masks(levels=Xs, tol=cfg['refine']['tol'], w=cfg['refine']['dilation'])[0]
    with torch.no_grad():
        Fd = model.level_faces(Xm, M, torch.zeros_like(M), 0)[d]
    Fd = Fd[0].mean(-1) if d == 0 else Fd[0].mean(-2)
    Fd = Fd[[0, 1 + d, 2 - d, 3]].double().cpu().numpy()
    return Fd, M


def exact_faces(model, WL, WR, js, dx, dt, n_t, gamma):
    '''-> exact one-step face flux [4, len(js)], model units, momentum as (normal, tangential)'''
    sample = exact_riemann(WL, WR, gamma)
    ts = (np.arange(n_t) + 0.5) / n_t * dt
    out = []
    for j in js:
        W = np.array([sample(j * dx / t) for t in ts])
        R = torch.tensor(np.stack([np.log(W[:, 0] / model.rho_inf), W[:, 1] / model.a_inf,
                                   np.zeros(n_t), np.log(W[:, 2] / model.P_inf)], -1))
        out.append(flux(R, 0, gamma).mean(0).numpy())
    return np.array(out).T


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/conservative/riemann_check.yaml')
    p.add_argument('--model', default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    model_cfg = load_config(args.model or cfg['model'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(model_cfg, device, cfg.get('weights'))
    dom, gamma = model_cfg['physics']['domain'], model_cfg['physics']['gamma']
    N, dx, dt = dom['Nx'], dom['Lx'] / dom['Nx'], dom['dt']
    cf = dt * N / dom['Lx']
    js = np.arange(-cfg['faces'], cfg['faces'] + 1)
    k0 = N // 2 - 1                                    # interior face index of the jump face
    out = os.path.join(cfg['out_dir'], model_cfg['name'])
    os.makedirs(out, exist_ok=True)

    cases, Cs = cfg['cases'], cfg['courants']
    ex = np.zeros((len(cases), len(Cs), 4, len(js)))
    mf = np.zeros((len(cases), len(Cs), 2, 4, len(js)))   # [..., direction x / y, var, face]
    for a, (kind, r) in enumerate(cases):
        for c, C in enumerate(Cs):
            WL, WR = jump_sides(kind, r, C, gamma, cf)
            ex[a, c] = exact_faces(model, WL, WR, js, dx, dt, cfg['time_samples'], gamma)
            inM = []
            for d in (0, 1):
                Fd, M = model_faces(model, WL, WR, d, N, model_cfg, gamma, device)
                mf[a, c, d] = Fd[:, k0 + js]
                band = M[0, k0 + js[0]:k0 + js[-1] + 2] if d == 0 else M[0, :, k0 + js[0]:k0 + js[-1] + 2]
                inM.append(bool(band.all()))
            print(f'\n== {kind} {r}  C {C}   (faces all in the L0 mask: x {inM[0]}, y {inM[1]})')
            print(f'  {"var":15s} {"face":>4s} {"exact":>10s} {"along x":>10s} {"along y":>10s}')
            for v in range(4):
                for i, j in enumerate(js):
                    print(f'  {NAMES[v]:15s} {j:4d} {ex[a, c, v, i]:10.4f} {mf[a, c, 0, v, i]:10.4f} {mf[a, c, 1, v, i]:10.4f}')

    np.savez(os.path.join(out, 'riemann.npz'), exact=ex, model=mf, faces=js, courants=np.array(Cs),
             cases=np.array([f'{k} {r}' for k, r in cases]))
    for c, C in enumerate(Cs):
        fig, ax = plt.subplots(len(cases), 4, figsize=(14, 3 * len(cases)), squeeze=False)
        for a, (kind, r) in enumerate(cases):
            for v in range(4):
                ax[a, v].plot(js, ex[a, c, v], 'k-', label='exact')
                ax[a, v].plot(js, mf[a, c, 0, v], 'C0o', label='model, along x')
                ax[a, v].plot(js, mf[a, c, 1, v], 'C1x', label='model, along y')
                ax[a, v].axvline(0, color='grey', lw=0.6)
                ax[a, v].set_title(f'{kind} {r}: {NAMES[v]}', fontsize=9)
                if a == len(cases) - 1:
                    ax[a, v].set_xlabel('face (0 = jump face)')
        ax[0, 0].legend(fontsize=7)
        fig.suptitle(f'{model_cfg["name"]}: one-step face flux vs exact Riemann, C = {C}')
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'riemann_C{C}.png'), dpi=130)
    print('\nsaved to', out)
