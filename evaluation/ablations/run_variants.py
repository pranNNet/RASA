'''
ablations/run_variants.py

Ablation sub-suite: test-time variants of one trained model (no training). Each entry of variants: in
configs/ablations.yaml names a base model config and one or more of
  overrides: {dotted.key: value}   config changes, e.g. {refine.tol: 0.1}, {refine.n_levels: 4}, {refine.block_size: 1}
  weights: <file>                  another checkpoint, e.g. checkpoints/{name}/stage1_best.pt ({name} = model name)
  intervention: <name>             a change inside the model (INTERVENTIONS):
                                   frozen_mean_attention  every router head's attention weights replaced by their mean
                                   over the cells of the call (one level, or one chunk with execution.chunk_size);
                                   folded router only (Jeong et al. 2026)
It is rolled out with evaluate.py's evaluate_model and saved as an ordinary results file out_dir/<label>.npz, so
plot_eval.py and ablations/plot_ablations.py read it unchanged. Missing weights files are skipped.

Run from rasa/:  python -m evaluation.ablations.run_variants [--config evaluation/configs/ablations.yaml] [--only <label> ...]
'''
import copy
import os

import numpy as np
import torch

from preprocess.data import load_config
from evaluation.evaluate import evaluate_model, load_model


def with_overrides(cfg, overrides):
    '''model config -> copy with {dotted.key: value} set'''
    cfg = copy.deepcopy(cfg)
    for key, v in (overrides or {}).items():
        *path, last = key.split('.')
        d = cfg
        for p in path:
            d = d.setdefault(p, {})
        d[last] = v
    return cfg


def frozen_mean_forward(layer):
    '''FoldedLayer.forward (model/bt_rasa/folded_router.py) with alpha replaced by its mean over the cells of the call'''
    def forward(Eq, psi):
        Q = Eq.shape[0]
        q = layer.W_Q(layer.norm_Eq(Eq)).view(Q, layer.H, layer.d_h)
        qt = torch.einsum('qhd,hdf->qhf', q, layer.W_K)
        scores = (torch.einsum('qhf,qkf->qhk', qt, psi) + torch.einsum('qhd,hkd->qhk', q, layer.P)) / layer.d_h ** 0.5
        alpha = scores.softmax(dim=-1).mean(0, keepdim=True).expand(Q, -1, -1)
        v = torch.einsum('qhf,hdf->qhd', alpha @ psi, layer.W_V) + layer.b_V
        Eq = Eq + layer.W_O(v.reshape(Q, -1))
        Eq = Eq + layer.mlp(layer.norm_mlp(Eq))
        return Eq, alpha
    return forward


def frozen_mean_attention(model):
    layers = getattr(model.Router, 'layers', None) if hasattr(model, 'Router') else None
    assert layers is not None and hasattr(layers[0], 'W_O'), 'frozen_mean_attention: folded router only'
    for layer in layers:
        layer.forward = frozen_mean_forward(layer)


INTERVENTIONS = {'frozen_mean_attention': frozen_mean_attention}


def run_variant(v, ev, data_cfg, out_dir, device):
    model_cfg = with_overrides(load_config(v['config']), v.get('overrides'))
    w = v['weights'].format(name=model_cfg['name']) if v.get('weights') else None
    if w and not os.path.exists(w):
        print('skipping', v['label'], '(no file', w + ')')
        return
    model = load_model(model_cfg, device, w)
    if v.get('intervention'):
        INTERVENTIONS[v['intervention']](model)
    r = evaluate_model(model, model_cfg, data_cfg, ev, device)
    out = os.path.join(out_dir, f"{v['label']}.npz")
    np.savez(out, label=v['label'], **r)
    print('saved', out, '| blowups:', int((r['blowup_step'] > 0).sum()))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='evaluation/configs/ablations.yaml')
    p.add_argument('--only', nargs='+', default=None, help='variant labels to run (default: all)')
    args = p.parse_args()

    cfg = load_config(args.config)
    ev = load_config(cfg['eval'])
    data_cfg = load_config(ev['data'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(cfg['out_dir'], exist_ok=True)
    for v in cfg['variants']:
        if args.only is None or v['label'] in args.only:
            run_variant(v, ev, data_cfg, cfg['out_dir'], device)
