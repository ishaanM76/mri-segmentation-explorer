"""Do wrongly predicted enhancing voxels look enhanced? Mean z-scores, T1gd vs T1w, per group."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import nibabel as nib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from mri_seg.paths import case_dir, evaluated_cases, output_dir
from mri_seg.preprocessing import load_msd_image, normalize

def run(c):
    d = case_dir(c); x = normalize(load_msd_image(d / "image.nii.gz").image).numpy()
    y = np.asarray(nib.load(d / "label.nii.gz").dataobj)
    et = np.load(output_dir(c) / "logits_mps.npy", mmap_mode="r")[2] >= 0
    brain = x[3] != 0
    groups = dict(true_et_found=(y == 3) & et, true_et_missed=(y == 3) & ~et, false_et_in_non_enh=(y == 2) & et,
                  false_et_in_edema=(y == 1) & et, non_enh_correctly_not_et=(y == 2) & ~et, normal_brain=brain & (y == 0) & ~et)
    return c, {k: dict(n=int(m.sum()), T1gd=round(float(x[0][m].mean()), 2), T1w=round(float(x[1][m].mean()), 2),
                       difference=round(float((x[0] - x[1])[m].mean()), 2)) for k, m in groups.items() if m.sum() >= 20}
with ThreadPoolExecutor(3) as ex: res = dict(ex.map(run, evaluated_cases()))
(ROOT / "outputs/enhancement_check.json").write_text(json.dumps(res, indent=1))
for c, g in res.items():
    print(c); [print("   ", k, v) for k, v in g.items()]
