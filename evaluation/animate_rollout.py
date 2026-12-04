'''
animate_rollout.py

Roll any trained checkpoint (RASA, RPA, BT-RASA, BT-RASA-base, RPA-C, RFA) out from frame 0 of one test sample and save
an animation: predicted log rho | true log rho | |error| | level map (0 = L0, 1 = L1, 2 = L2).

Run from rasa/:
  python -m evaluation.animate_rollout --model ./experiments/bt_rasa/config.yaml \
      --ckpt checkpoints/BT-RASA/stage3_best.pt --sample 0 --steps 100 --out rollout.mp4
--sample is the index inside the test split (0 = first test sample). Use .mp4 for --out if ffmpeg is installed.
'''
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def rollout(model, X0, steps):
    '''
    X0 [4, N, N] raw (rho, u, v, P) numpy
    ->
    pred [steps+1, 4, N, N] raw, levels [steps+1, N, N] int (level used at each fine cell)
    Each step: X <- X + model(X). The level map of frame k is the one the model used to step from k.
    '''
    import torch
    X = torch.from_numpy(X0)[None].to(next(model.parameters()).device)
    pred, levels = [X0], []
    with torch.no_grad():
        for _ in range(steps):
            dX, out = model(X, return_levels=True)
            levels.append(level_map(out['masks'], X.shape[-1]))
            X = X + dX
            pred.append(X[0].cpu().numpy())
        levels.append(level_map(model(X, return_levels=True)[1]['masks'], X.shape[-1]))
    return np.stack(pred), np.stack(levels)


def level_map(masks, N):
    '''masks: list of M bool tensors [1, N/2^l, N/2^l] (finest first) -> [N, N] int level per fine cell'''
    L = np.zeros((N, N), dtype=int)
    for l, M in enumerate(masks):
        s = N // M.shape[-1]
        L += l * np.kron(M[0].cpu().numpy(), np.ones((s, s), dtype=bool))
    return L


def animate(pred, true, levels, out, fps=10, horizon=None):
    '''
    pred [T, 4, N, N], true [T_true <= T, 4, N, N] raw (rho, u, v, P); levels [T, N, N] int or None
    Saves the animation to out (.gif or .mp4). Colour limits are fixed over all frames.
    Frames past the end of true show a blank true panel and no error.
    horizon: last step seen in training; later frames are labelled EXTRAPOLATING in red.
    '''
    T_true = len(true)
    true = np.concatenate([true, np.full((len(pred) - T_true,) + true.shape[1:], np.nan, true.dtype)])
    with np.errstate(invalid='ignore', divide='ignore'):
        lp, lt = np.log(pred[:, 0]), np.log(true[:, 0])
    err = np.abs(lp - lt)
    vmin, vmax = np.nanmin(lt), np.nanmax(lt)
    emax = np.nanmax(err) if np.isfinite(err).any() else 1.0

    panels = [(lp, 'predicted log rho', dict(cmap='viridis', vmin=vmin, vmax=vmax)),
              (lt, 'true log rho', dict(cmap='viridis', vmin=vmin, vmax=vmax)),
              (err, '|error| log rho', dict(cmap='magma', vmin=0, vmax=emax))]
    if levels is not None:
        panels.append((levels, 'level (0 = finest)', dict(cmap='Greys_r', vmin=0, vmax=2)))

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.2))
    ims = []
    for ax, (a, title, kw) in zip(axes, panels):
        ims.append(ax.imshow(a[0].T, origin='lower', **kw))   # x along rows (dim 2) -> horizontal axis
        ax.set_title(title)
        ax.set_xticks([]), ax.set_yticks([])
        fig.colorbar(ims[-1], ax=ax, fraction=0.046)
    label = fig.suptitle('step 0')

    def frame(k):
        for im, (a, _, _) in zip(ims, panels):
            im.set_data(a[k].T)
        e = f'mean |error| = {np.nanmean(err[k]):.3g}' if k < T_true else 'past end of data'
        past = horizon is not None and k > horizon
        label.set_text(f'step {k}   {e}' + (f'   EXTRAPOLATING (trained to step {horizon})' if past else ''))
        label.set_color('red' if past else 'black')
        return ims

    FuncAnimation(fig, frame, frames=len(pred), blit=False).save(out, fps=fps)
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    import torch
    from preprocess.data import load_config, load_window, sample_path, split_indices
    from evaluation.evaluate import load_model

    p = argparse.ArgumentParser()
    p.add_argument('--model', default='./experiments/BT-RASA/config.yaml')
    p.add_argument('--data', default='./experiments/rasa/dataset_config.yaml')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--sample', type=int, default=0, help='index inside the test split')
    p.add_argument('--file', default=None, help='path to one sample .h5 (overrides --sample), e.g. a longer run')
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--out', default='rollout.gif')
    p.add_argument('--fps', type=int, default=10)
    args = p.parse_args()

    model_cfg, data_cfg = load_config(args.model), load_config(args.data)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(model_cfg, device, args.ckpt)   # class from the config's type
    model.eval()

    import h5py
    with h5py.File(sample_path(data_cfg, split_indices(data_cfg)['train'][0])) as f:   # training horizon in model steps
        horizon = (f['u'].shape[0] - 1) // data_cfg['step_stride']
    path = args.file or sample_path(data_cfg, split_indices(data_cfg)['test'][args.sample])
    true = load_window(path, 0, args.steps, data_cfg['step_stride'], data_cfg['gamma'])
    if len(true) - 1 < args.steps:   # the file has fewer frames: keep rolling out with no truth after that
        print(f'sample has only {len(true) - 1} true steps; steps after that have no truth to compare')
    pred, levels = rollout(model, true[0], args.steps)
    animate(pred, true, levels, args.out, args.fps, horizon)
    print('saved', args.out)
