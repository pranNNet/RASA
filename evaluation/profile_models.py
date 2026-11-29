'''
profile_models.py

Time and peak GPU memory of one model step, for every model in the config, on real frames of the
first test sample (so masks and query counts are real; frames past its end are dropped). Weights are random (seed 0): the cost of a
step does not depend on them (E2 redo is the exception; it is off in the configs).
Every model gets the same execution settings from the config (chunk_size, checkpoint).
No model uses torch.compile, so everything runs eager.

Per model (saved to cfg['out'] as yaml):
  queries            query cells per level (sums of out['masks'], over the batch)
  step_ms, step_GB   one forward step (no_grad), mean ms over n_rep, peak memory allocated
  train_ms, train_GB forward + backward of one step (only if cfg['backward'])
  snapshots          snapshots covered by one call (LS-RASA with subcycling: 4)
  parts              per part label: ms per step, GB = largest extra memory in one call.
                     Timed in a second pass with a GPU sync around every call, so this pass is a bit
                     slower than step_ms. other_ms = that pass's step time minus the sum of the parts.

Run from rasa/:  python -m evaluation.profile_models --config evaluation/configs/profile.yaml
'''
import inspect
import sys
import time

import h5py
import torch
import yaml

from preprocess.data import load_config, load_window, sample_path, split_indices
from train.trainloop import MODELS, full_fp32, span
from evaluation.evaluate import box_average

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
        model_cfg = load_config(m['config'])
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

    with open(cfg['out'], 'w') as f:
        yaml.safe_dump(results, f, sort_keys=False)
    print('saved', cfg['out'])