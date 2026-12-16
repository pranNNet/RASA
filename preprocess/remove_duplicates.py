'''
remove_duplicates.py
- deletes sample files whose solution array u is identical to an earlier sample's, then renames the remaining
  files so the indices are contiguous again (order kept; the first copy of each sample is the one kept)
- run after split_dataset.py. Run: python -m preprocess.remove_duplicates data_config.yaml [--dry-run]
'''
import glob
import hashlib
import os
import sys

import h5py
import yaml

from preprocess.data import sample_path


def remove_duplicates(sample_dir, dry_run=False):
    """-> list of (deleted index, index of the earlier identical sample), indices before renaming."""
    paths = sorted(glob.glob(os.path.join(sample_dir, "sample_*.h5")))
    first, keep, removed = {}, [], []
    for i, p in enumerate(paths):
        with h5py.File(p, "r") as f:
            h = hashlib.sha1(f["u"][...].tobytes()).hexdigest()
        if h in first:
            removed.append((i, first[h]))
        else:
            first[h] = i
            keep.append(p)
    if not dry_run:
        for i, _ in removed:
            os.remove(paths[i])
        # ascending order: each target index is lower than or equal to the source, and already free
        for k, p in enumerate(keep):
            os.rename(p, sample_path({"sample_dir": sample_dir}, k))
    return removed


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        cfg = yaml.safe_load(f)
    dry = "--dry-run" in sys.argv
    removed = remove_duplicates(cfg["sample_dir"], dry)
    for i, j in removed:
        print(f"sample_{i:03d} duplicates sample_{j:03d}")
    print("would delete" if dry else "deleted", len(removed), "samples")
