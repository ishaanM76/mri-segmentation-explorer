"""Score all six cases, analyse errors and draw overlays. EXPLORATORY: cases may be in the training data.

Conventions fixed before any score was seen:
- Failure = a region Dice below 0.70, or any enhancing tumor predicted where the label has none.
- Dice with an empty label is 0 if anything was predicted and undefined (null) if nothing was.
- SD is the sample SD (n - 1). Enhancing Dice is summarised with and without empty-label cases.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mri_seg.labels import REGIONS, dice, msd_labels_to_regions
from mri_seg.paths import case_dir, evaluated_cases, output_dir
from mri_seg.preprocessing import load_msd_image

FAIL, O = 0.70, ROOT / "outputs"
CLASSES = ("background", "edema", "non_enhancing", "enhancing")

def near_boundary(mask, r=2):
    """Voxels within r voxels (box distance) of the mask's surface."""
    m = torch.from_numpy(mask)[None, None].float(); k = 2 * r + 1
    grown, shrunk = F.max_pool3d(m, k, 1, r), 1 - F.max_pool3d(1 - m, k, 1, r)
    return (grown - shrunk)[0, 0].numpy() > 0

def evaluate(case):
    torch.set_num_threads(1)
    d, out = case_dir(case), output_dir(case)
    raw = np.asarray(nib.load(d / "label.nii.gz").dataobj).astype(np.uint8)
    t = msd_labels_to_regions(raw)
    logits = np.load(out / "logits_mps.npy"); p = logits >= 0
    pc = np.where(p[2], 3, np.where(p[0], 2, np.where(p[1], 1, 0)))   # same nesting as the bundle
    b = json.loads((out / "benchmark_mps.json").read_text())
    r = dict(case=case, regions={}, runtime_s=b["median_s"], warmup_s=b["warmup_s"], peak_memory_gb=b["peak_footprint_gb"])
    for i, n in enumerate(REGIONS):
        tp, nt, np_ = int((t[i] & p[i]).sum()), int(t[i].sum()), int(p[i].sum()); err = t[i] ^ p[i]
        r["regions"][n] = dict(dice=None if nt + np_ == 0 else dice(t[i], p[i]), label_voxels=nt, predicted_voxels=np_,
            recall=tp / nt if nt else None, precision=tp / np_ if np_ else None,
            errors_within_2_voxels_of_label_surface=float((err & near_boundary(t[i])).sum() / err.sum()) if nt and err.any() else None,
            max_probability=float(1 / (1 + np.exp(-float(logits[i].max())))))
    r["where_each_label_went"] = {CLASSES[k]: {CLASSES[j]: round(float((pc[raw == k] == j).mean()), 3) for j in range(4)}
                                  for k in range(1, 4) if (raw == k).any()}
    r["failures"] = [n for n in REGIONS if r["regions"][n]["dice"] is not None and r["regions"][n]["dice"] < FAIL]
    img = load_msd_image(d / "image.nii.gz").image
    z1 = int(t[0].sum((0, 1)).argmax()); z2 = int((t ^ p).sum((0, 1, 2)).argmax())   # biggest core; most errors
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.8), layout="constrained")
    for row, z, why in ((0, z1, "largest tumor core"), (1, z2, "most errors")):
        for col, (ch, reg, name) in enumerate(((0, None, "T1gd"), (3, 1, "WT on FLAIR"), (0, 0, "TC on T1gd"), (0, 2, "ET on T1gd"))):
            a, s = ax[row, col], img[ch, :, :, z]; a.axis("off")
            a.imshow(np.rot90(s), cmap="gray", vmin=0, vmax=np.percentile(s[s > 0], 99.5) if (s > 0).any() else 1)
            title = f"{name}, slice {z} ({why})" if reg is None else name
            if reg is not None:
                for m, c in ((t, "lime"), (p, "red")):
                    if m[reg, :, :, z].any(): a.contour(np.rot90(m[reg, :, :, z]).astype(float), [.5], colors=c, linewidths=1.1)
                q = r["regions"][REGIONS[reg]]["dice"]; title += f"  Dice {'undefined' if q is None else format(q, '.3f')}"
            a.set_title(title, fontsize=11)
    fig.suptitle(f"{case}: expert label green, model red (3D Dice). Exploratory; may overlap training data")
    (O / "overlays").mkdir(exist_ok=True); fig.savefig(O / "overlays" / f"{case}.png", dpi=70); plt.close(fig)
    return r

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: rows = list(ex.map(evaluate, evaluated_cases()))
    ms = lambda v: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), n=len(v))
    summary = {n: ms([r["regions"][n]["dice"] for r in rows if r["regions"][n]["dice"] is not None]) for n in REGIONS}
    summary["ET_only_cases_with_enhancing_label"] = ms([r["regions"]["ET"]["dice"] for r in rows if r["regions"]["ET"]["label_voxels"]])
    summary["runtime_s"] = ms([r["runtime_s"] for r in rows]); summary["peak_memory_gb"] = ms([r["peak_memory_gb"] for r in rows])
    (O / "evaluation.json").write_text(json.dumps(dict(warning="Exploratory: cases may overlap the model's training data",
                                                       cases=rows, summary=summary), indent=2))
    for r in rows:
        print("\n" + r["case"], "FAIL:", r["failures"])
        for n, q in r["regions"].items(): print("  ", n, {k: round(v, 3) if isinstance(v, float) else v for k, v in q.items()})
        print("  ", r["where_each_label_went"])
    print(json.dumps(summary, indent=1))
