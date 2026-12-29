"""Compare saved CPU and MPS logits, score them against the label, and draw figure 2.

Tolerances were chosen before seeing any result. Exact equality is not expected:
devices order float32 arithmetic differently. What matters is that probabilities
barely move and only voxels sitting on the 0.5 threshold can change class.
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mri_seg.labels import REGIONS, dice, msd_labels_to_regions
from mri_seg.preprocessing import load_msd_image

TOL = dict(max_prob_diff=1e-2, mean_prob_diff=1e-4, min_region_dice=0.999)
O, CASE = ROOT / "outputs", ROOT / "data/raw/BRATS_457"
prob = lambda name: 1 / (1 + np.exp(-np.load(O / f"logits_{name}.npy").astype(np.float64)))
truth = msd_labels_to_regions(np.asarray(nib.load(CASE / "label.nii.gz").dataobj))

def compare(p, q):
    d = np.abs(p - q); a, b = p >= 0.5, q >= 0.5
    flipped = a != b
    r = dict(max_prob_diff=float(d.max()), mean_prob_diff=float(d.mean()),
             p99_9_prob_diff=float(np.percentile(d, 99.9)),
             region_dice={n: dice(a[i], b[i]) for i, n in enumerate(REGIONS)},
             voxels_changed_class={n: int(flipped[i].sum()) for i, n in enumerate(REGIONS)},
             furthest_changed_voxel_from_threshold=float(np.abs(p[flipped] - .5).max()) if flipped.any() else 0.0)
    r["pass"] = bool(r["max_prob_diff"] <= TOL["max_prob_diff"] and r["mean_prob_diff"] <= TOL["mean_prob_diff"]
                     and min(r["region_dice"].values()) >= TOL["min_region_dice"])
    return r

cpu, mps = prob("cpu"), prob("mps")
res = dict(tolerances=TOL, cpu_vs_mps=compare(cpu, mps))
if (O / "logits_cpu_reference.npy").exists():
    res["slab_cpu_vs_standard_cpu"] = compare(cpu, prob("cpu_reference"))
pred = cpu >= 0.5
res["dice_vs_label_one_case_not_validation"] = {
    d: {n: round(dice(m[i] >= .5, truth[i]), 4) for i, n in enumerate(REGIONS)} for d, m in (("cpu", cpu), ("mps", mps))}
res["voxels"] = {n: dict(label=int(truth[i].sum()), predicted=int(pred[i].sum())) for i, n in enumerate(REGIONS)}
(O / "comparison.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))

img = load_msd_image(CASE / "image.nii.gz").image
z = int(truth[2].sum((0, 1)).argmax())
fig, ax = plt.subplots(1, 4, figsize=(18, 5), layout="constrained")
for i, n in enumerate(REGIONS):
    s = img[0 if n != "WT" else 3, :, :, z]
    ax[i].imshow(np.rot90(s), cmap="gray", vmax=np.percentile(s[s > 0], 99.5))
    for m, c in ((truth, "lime"), (pred, "red")):
        if m[i, :, :, z].any(): ax[i].contour(np.rot90(m[i, :, :, z]).astype(float), [.5], colors=c, linewidths=1)
    ax[i].set_title(f"{n} on {'FLAIR' if n == 'WT' else 'T1gd'}: label green, model red")
im = ax[3].imshow(np.rot90(np.abs(cpu - mps).max(0)[:, :, z]), cmap="magma")
ax[3].set_title("max |CPU - MPS| probability"); fig.colorbar(im, ax=ax[3], shrink=.8)
for a in ax: a.axis("off")
fig.suptitle(f"BRATS_457, axial slice {z}"); fig.savefig(O / "fig2_predictions.png", dpi=75)
