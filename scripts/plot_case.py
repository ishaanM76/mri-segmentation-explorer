"""Figure 1: the four channels plus converted regions, to check order and labels by eye."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mri_seg.labels import REGIONS, msd_labels_to_regions
from mri_seg.preprocessing import MODEL_CHANNELS, load_msd_image

case = ROOT / "data/raw/BRATS_457"
img = load_msd_image(case / "image.nii.gz").image
raw = np.asarray(nib.load(case / "label.nii.gz").dataobj)
reg = msd_labels_to_regions(raw)
z = int(reg[2].sum((0, 1)).argmax())   # slice with the most enhancing tumor
show = lambda a: np.rot90(a)           # anterior up if the header's axes are right
fig, ax = plt.subplots(2, 4, figsize=(16, 8.8), layout="constrained")
for c in range(4):
    s = img[c, :, :, z]
    ax[0, c].imshow(show(s), cmap="gray", vmin=0, vmax=np.percentile(s[s > 0], 99.5))
    ax[0, c].set_title(f"model ch {c}: {MODEL_CHANNELS[c]}")
ax[1, 0].imshow(show(raw[:, :, z]), cmap="viridis", vmin=0, vmax=3, interpolation="nearest")
ax[1, 0].set_title("raw MSD labels (1 edema, 2 non-enh, 3 enh)")
for r in range(3):
    s = img[3, :, :, z]
    ax[1, r + 1].imshow(show(s), cmap="gray", vmax=np.percentile(s[s > 0], 99.5))
    ax[1, r + 1].contour(show(reg[r, :, :, z]).astype(float), [0.5], colors="red", linewidths=1)
    ax[1, r + 1].set_title(f"{REGIONS[r]} on FLAIR ({int(reg[r].sum())} voxels)")
for a in ax.flat: a.axis("off")
fig.suptitle(f"BRATS_457, axial slice {z}")
(ROOT / "outputs").mkdir(exist_ok=True)
fig.savefig(ROOT / "outputs/fig1_channels_labels.png", dpi=80); print("slice", z)
