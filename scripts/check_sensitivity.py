"""Does the documented channel order really work best, and do flips matter? (MPS, ~1 min)"""
import itertools, json, sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mri_seg.labels import REGIONS, dice, msd_labels_to_regions
from mri_seg.model import load_model, predict_logits
from mri_seg.paths import FIRST_CASE, WEIGHTS, case_dir
from mri_seg.preprocessing import MODEL_CHANNELS, load_msd_image, normalize

C = case_dir(FIRST_CASE)
x = normalize(load_msd_image(C / "image.nii.gz").image)
t = msd_labels_to_regions(np.asarray(nib.load(C / "label.nii.gz").dataobj))
net = load_model(WEIGHTS, "mps")
def score(img, axes=()):
    y = predict_logits(net, torch.flip(img, axes) if axes else img)
    y = (torch.flip(y, axes) if axes else y).numpy() >= 0
    return {n: round(dice(y[i], t[i]), 4) for i, n in enumerate(REGIONS)}
perms = [dict(order=[MODEL_CHANNELS[i] for i in p], **score(x[list(p)])) for p in itertools.permutations(range(4))]
perms.sort(key=lambda r: -np.mean([r[n] for n in REGIONS]))
flips = [dict(flipped_axes=[a - 1 for a in f], **score(x, f)) for k in range(4) for f in itertools.combinations((1, 2, 3), k)]
(ROOT / "outputs/sensitivity.json").write_text(json.dumps(dict(channel_orders=perms, flips=flips), indent=1))
for i, r in enumerate(perms):
    if i < 5 or r["order"] in (list(MODEL_CHANNELS), ["FLAIR", "T1w", "T1gd", "T2w"]): print(i + 1, r)
for r in flips: print(r)
