'''
profile_models.py

Time and peak GPU memory of one model step, for every model in the config, on real frames of the
first test sample (so masks and query counts are real; frames past its end are dropped). Weights are random (seed 0): the cost of a
step does not depend on them (E2 redo is the exception; it is off in the configs).
Every model gets the same execution settings from the config (chunk_size, checkpoint).
These runs are eager. The speed-ups (CUDA graphs, torch.compile) are timed separately, see fast_ms.

Per model (saved to cfg['out'] as yaml):
  queries            query cells per level (sums of out['masks'], over the batch)
  step_ms, step_GB   one forward step (no_grad), mean ms over n_rep, peak memory allocated
  train_ms, train_GB forward + backward of one step (only if cfg['backward'])
  snapshots          snapshots covered by one call (LS-RASA with subcycling: 4)
  parts              per part label: ms per step, GB = largest extra memory in one call.
                     Timed in a second pass with a GPU sync around every call, so this pass is a bit
                     slower than step_ms. other_ms = that pass's step time minus the sum of the parts.
With cfg['fast'], every model is timed again as it would be used: one state per call and cfg['fast']['execution'] on.
  fast_ms            ms per snapshot, one number per round: mean over the chosen test samples and frames, warm calls only
                     (the first calls capture graphs and compile). Rounds go through all models in turn, so a drifting GPU
                     clock hits them alike. Compare models only within one run of this script
  fast_used          the speed-ups the model really used (FNO and U-Net have none)
  fast_difference    largest |difference| of the raw change from the same call without speed-ups (compile: rounding)
  fast_weights       trained | random (no model.pt). The conservative models' limiter works harder on some states, so
                     their time depends on the weights
A model entry can set damping (the filter of model/damping.py), as in evaluate.py.

Run from rasa/:  python -m evaluation.profile_models --config evaluation/configs/profile.yaml
'''
import copy
import gc
import inspect
import os
import sys
import time

import h5py
import numpy as np
import torch
import yaml

from preprocess.data import load_config, load_window, sample_path, split_indices
from train.trainloop import MODELS, full_fp32, span
from evaluation.evaluate import box_average, load_model

class Parts:
    '''Wraps callables so every call adds its time and extra peak memory to its part label.
    Only the outermost timed call counts: a part called inside another part belongs to the outer one
    (e.g. LS masks -> refinement_masks, or build_levels for the E7 rings inside gather_e7 -> gather).'''
    def __init__(self, cuda):
        self.cuda, self.ms, self.gb, self.busy = cuda, {}, {}, False

    def wrap(self, label, fn):
        def timed(*a, **kw):
            if self.busy:
                return fn(*a, **kw)
            self.busy = True
            if self.cuda:
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            out = fn(*a, **kw)
            if self.cuda:
                torch.cuda.synchronize()
                self.gb[label] = max(self.gb.get(label, 0.0), (torch.cuda.max_memory_allocated() - base) / 2**30)
            self.ms[label] = self.ms.get(label, 0.0) + 1e3 * (time.perf_counter() - t)
            self.busy = False
            return out
        return timed

def install(model, parts_cfg, P):
    '''
    parts_cfg {label: [names]}. A name is looked up on the model first (submodule like 'Router',
    method like 'gather', or a path like 'Heads.mix'); otherwise it is a plain function in any
    model.* module (e.g. 'gather_stencil', 'reflux'). Names a model does not have are skipped.
    -> list of (module, name, original) to restore the module functions afterwards
    '''
    undo = []
    for label, names in parts_cfg.items():
        for name in names:
            *path, last = name.split('.')
            owner = model
            for p in path:
                owner = getattr(owner, p, None)
            obj = getattr(owner, last, None) if owner is not None else None
            if isinstance(obj, torch.nn.Module):
                obj.forward = P.wrap(label, obj.forward)
            elif callable(obj):
                setattr(owner, last, P.wrap(label, obj))
            else:
                for mod in list(sys.modules.values()):
                    fn = getattr(mod, name, None)
                    if (getattr(mod, '__name__', '').startswith('model.') and inspect.isfunction(fn)):
                        undo.append((mod, name, fn))
                        setattr(mod, name, P.wrap(label, fn))
    return undo

def measure(fn, n_warm, n_rep, cuda):
    '''-> mean ms per call, peak GB allocated during the calls (NaN on CPU)'''
    for _ in range(n_warm):
        fn()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(n_rep):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ms = 1e3 * (time.perf_counter() - t) / n_rep
    return ms, (torch.cuda.max_memory_allocated() / 2**30 if cuda else float('nan'))

def profile(model, X, cfg, cuda):
    '''one model, input X [B, 4, Nx, Nx] raw primitives -> dict described at the top'''
    nw, nr = cfg['n_warm'], cfg['n_rep']
    r = {'snapshots': span(model, 1)}
    model.eval()
    with torch.no_grad():
        r['step_ms'], r['step_GB'] = measure(lambda: model(X), nw, nr, cuda)
        r['queries'] = [int(M.sum()) for M in model(X, return_levels=True)[1]['masks']]

    if cfg['backward']:
        model.train()
        def fwd_bwd():
            model.zero_grad(set_to_none=True)
            model(X).abs().mean().backward()
        r['train_ms'], r['train_GB'] = measure(fwd_bwd, nw, nr, cuda)
        model.eval()

    P = Parts(cuda)
    undo = install(model, cfg['parts'], P)
    with torch.no_grad():
        step_ms, _ = measure(lambda: model(X), nw, nr, cuda)
    for mod, name, fn in undo:
        setattr(mod, name, fn)
    n = nw + nr   # the wrappers also counted the warm-up calls
    r['parts'] = {k: {'ms': P.ms[k] / n, 'GB': P.gb.get(k, float('nan'))} for k in P.ms}
    r['other_ms'] = step_ms - sum(p['ms'] for p in r['parts'].values())
    return r

def fast_step(model_cfg, states, fast, device):
    '''model config, states: list of raw [1, 4, Nx, Nx], fast: cfg['fast'] -> dict(ms, used, difference, weights)'''
    trained = os.path.exists(os.path.join(model_cfg['model_save_dir'], 'model.pt'))
    def build(execution):
        c = copy.deepcopy(model_cfg)
        c['execution'] = {**(c.get('execution') or {}), **execution}
        full_fp32(0)
        return load_model(c, device) if trained else MODELS[c['type']](c).to(device).eval()

    model, cuda = build(fast['execution']), device == 'cuda'
    with torch.no_grad():
        ms = np.mean([measure(lambda: model(X), fast['n_warm'], fast['n_rep'], cuda)[0] for X in states]) / span(model, 1)
        plain = build({k: False for k in fast['execution']})
        diff = max(float((model(X) - plain(X)).abs().max()) for X in states)
    used = [name for name, key in (('cuda_graphs', '_graphs'), ('compile', '_compiled')) if getattr(model, key, None)]
    for name in ('_graphs', '_compiled'):                # these keep the model, and its GPU memory, alive
        model.__dict__.pop(name, None)
    if 'compile' in used:
        torch._dynamo.reset()                            # frees this model's compiled code
    return {'ms': float(ms), 'used': used, 'difference': diff, 'weights': 'trained' if trained else 'random'}


def time_fast(cfg, data_cfg, results, device):
    '''adds the fast_ entries to results {label: dict}'''
    fast = cfg['fast']
    raw = [load_window(sample_path(data_cfg, s), f, 0, data_cfg['step_stride'], data_cfg['gamma'])[0]
           for s in split_indices(data_cfg)['test'][:fast['samples']] for f in fast['frames']]
    for _ in range(fast['rounds']):
        for m in cfg['models']:
            model_cfg = model_config(m)
            Nx = model_cfg['physics']['domain']['Nx']
            states = [torch.from_numpy(box_average(W, Nx, data_cfg['gamma'])).float()[None].to(device) for W in raw]
            t, r = fast_step(model_cfg, states, fast, device), results.setdefault(m['label'], {})
            r.setdefault('fast_ms', []).append(t['ms'])
            r.update(fast_used=t['used'], fast_difference=t['difference'], fast_weights=t['weights'])
            gc.collect()
            if device == 'cuda':
                torch.cuda.empty_cache()
    print('\nms per snapshot, one state per call, speed-ups on: median [range] over rounds')
    for m in cfg['models']:
        r = results[m['label']]
        v = r['fast_ms']
        print(f"  {m['label']}: {np.median(v):.2f} [{min(v):.2f}, {max(v):.2f}] | {', '.join(r['fast_used']) or 'no speed-ups'}"
              f" | {r['fast_weights']} weights | largest difference {r['fast_difference']:.1e}")


def model_config(m):
    '''model entry -> its config, with the entry's damping if it sets one'''
    model_cfg = load_config(m['config'])
    if 'damping' in m:
        model_cfg['damping'] = m['damping']
    return model_cfg


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/profile.yaml')
    cfg = load_config(p.parse_args().config)
    data_cfg = load_config(cfg['data'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cuda = device == 'cuda'

    path = sample_path(data_cfg, split_indices(data_cfg)['test'][0])
    with h5py.File(path, 'r') as f:
        T = len(f['u'])                                  # frames in this sample (samples differ in length)
    frames = [f for f in cfg['frames'] if f < T]
    print(f'sample has {T} frames, using frames {frames}')
    raw = [load_window(path, f, 0, data_cfg['step_stride'], data_cfg['gamma'])[0] for f in frames]

    results = {}
    for m in cfg['models']:
        model_cfg = model_config(m)
        model_cfg.setdefault('execution', {}).update(cfg['execution'])     # same chunking for every model
        Nx = model_cfg['physics']['domain']['Nx']
        X = torch.stack([torch.from_numpy(box_average(W, Nx, data_cfg['gamma'])).float() for W in raw]).to(device)
        full_fp32(0)
        model = MODELS[model_cfg['type']](model_cfg).to(device)
        r = results[m['label']] = profile(model, X, cfg, cuda)
        del model
        if cuda:
            torch.cuda.empty_cache()

        parts = ', '.join(f"{k} {v['ms']:.1f} ms / {v['GB']:.2f} GB" for k, v in r['parts'].items())
        print(f"{m['label']}: Q {r['queries']} | step {r['step_ms']:.1f} ms, {r['step_GB']:.2f} GB"
              + (f" | train {r['train_ms']:.1f} ms, {r['train_GB']:.2f} GB" if 'train_ms' in r else '')
              + f" | {parts}, other {r['other_ms']:.1f} ms")

    if cfg.get('fast'):
        time_fast(cfg, data_cfg, results, device)

    with open(cfg['out'], 'w') as f:
        yaml.safe_dump(results, f, sort_keys=False)
    print('saved', cfg['out'])