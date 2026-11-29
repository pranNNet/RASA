'''
check_redo.py (LS-RASA, E2)

Per-block check after a candidate step. A block fails if log rho or log P of any of its kept cells
leaves the old range of its taps (own-level 3 x 3 and rings), widened by rel * range + abs.
The redo itself (substeps from the same old state) is in each model, since LS-RASA and LS-RASA-C
redo differently.
Starting values (guesses): rel = 0.05, abs = 0.01, substeps 2 then 4, then accept and log.
'''
import torch

def block_fail(taps, x, keep, B, rel, abs_tol):
    '''
    taps [nb * B * B, K, 4] old taps of the tile cells (gather_e7 order: block, then cells)
    x [nb * B * B, 4] new values of the same cells, keep [nb * B * B] bool (real cells)
    ->
    fail [nb] bool
    '''
    BB, K = B * B, taps.shape[1]
    t = taps[..., [0, 3]].reshape(-1, BB * K, 2)              # log rho, log P of every tap of a block
    lo, hi = t.amin(1), t.amax(1)                             # [nb, 2]
    w = rel * (hi - lo) + abs_tol
    y = x[:, [0, 3]].reshape(-1, BB, 2)                       # [nb, BB, 2]
    out = ((y < (lo - w)[:, None]) | (y > (hi + w)[:, None])).any(-1)   # [nb, BB]
    return (out & keep.view(-1, BB)).any(-1)

def fail_cells(fail, idx, keep, M, B):
    '''
    fail [nb] bool, idx (b, i, j) of the tile cells, keep [nb * B * B], M [Bt, n, n] level mask
    -> [Bt, n, n] bool: the kept cells of the failing blocks
    '''
    b, i, j = idx
    c = fail.repeat_interleave(B * B) & keep
    out = torch.zeros_like(M)
    out[b[c], i[c], j[c]] = True
    return out