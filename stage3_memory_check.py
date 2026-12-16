'''
stage3_memory_check.py

Peak GPU memory and time of one stage-3 training step, per run, at the worst case of that stage:
K = K_max, k = k_max (LS-RASA), with the run's grad_steps G and its model config (execution.checkpoint included).
One batch of batch.size real training windows, spread over the train samples and start times (real masks).
Weights are random (seed 0): memory and time of a step do not depend on them.

Prints per run: peak memory allocated (GB), mean time of one optimiser step (s) over N_REP after N_WARM,
or OOM. The baselines are there for reference.

Run from rasa/ on a GPU node:  python stage3_memory_check.py
'''
import time

import torch

from preprocess.data import load_config
from train.dataset import RASADataset
from train.trainloop import MODELS, full_fp32, span, step_kw, train_step

STAGE = 'stage3'
N_WARM, N_REP = 1, 3
RUNS = [   # label, model config, train config, data config
    ('BT-RASA', 'experiments/bt_rasa/config.yaml', 'experiments/bt_rasa/train_config.yaml',
     'experiments/bt_rasa/dataset_config.yaml'),
    ('BT-RASA-multi-step-gradients', 'experiments/ablations/multi_step_gradients/config.yaml',
     'experiments/ablations/multi_step_gradients/train_config.yaml', 'experiments/bt_rasa/dataset_config.yaml'),
    ('LS-RASA', 'experiments/ls_rasa/config.yaml', 'experiments/ls_rasa/train_config.yaml',
     'experiments/ls_rasa/dataset_config.yaml'),
    ('LS-RASA-large-step-fit', 'experiments/ls_rasa_large_step_fit/config.yaml',
     'experiments/ls_rasa_large_step_fit/train_config.yaml', 'experiments/ls_rasa/dataset_config.yaml'),
]


def check(model_path, train_path, data_path, device):
    model_cfg, train_cfg, data_cfg = load_config(model_path), load_config(train_path), load_config(data_path)
    full_fp32(seed=0)
    model = MODELS[model_cfg['type']](cfg=model_cfg).to(device)
    st = train_cfg[STAGE]
    K, k, G = st['K_max'], st.get('k_max', 1), st.get('grad_steps', 1)
    frames = (K + G - 1) * span(model, k)

    ds = RASADataset(data_cfg=data_cfg, split='train', K_max=frames)
    B = train_cfg['batch']['size']
    idx = torch.linspace(0, len(ds) - 1, B).long()
    x = torch.stack([ds[int(i)] for i in idx])[:, ::span(model, k)].to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=st['lr'], weight_decay=train_cfg['optim']['weight_decay'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    lw = train_cfg['loss']
    args = dict(model=model, optimizer=opt, scheduler=sched, x=x, K=K, boundary_weight=lw['boundary_weight'],
                level_weight=lw['level_weight'], grad_weight=lw['grad_weight'], clip=train_cfg['optim']['grad_clip'],
                kw=step_kw(model, k), G=G)

    for _ in range(N_WARM):
        train_step(**args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(N_REP):
        train_step(**args)
    torch.cuda.synchronize()
    t = (time.perf_counter() - t0) / N_REP
    return f'K {K}, k {k}, G {G}, batch {B}: peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, ' \
           f'{t:.2f} s per optimiser step'


if __name__ == '__main__':
    device = 'cuda'
    print(torch.cuda.get_device_name(), f'{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB')
    for label, m, t, d in RUNS:
        try:
            print(f'{label}: {check(m, t, d, device)}', flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f'{label}: OOM', flush=True)
        torch.cuda.empty_cache()
