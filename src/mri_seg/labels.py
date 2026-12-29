"""Convert Decathlon (MSD) Task01 labels to the three regions the model predicts.

MSD labels:   0 background, 1 edema, 2 non-enhancing tumor, 3 enhancing tumor
BraTS 2018:   0 background, 2 edema, 1 necrotic/non-enhancing, 4 enhancing

MONAI's ConvertToMultiChannelBasedOnBratsClasses assumes BraTS numbering, so it
must NOT be applied to MSD labels: it would swap edema and non-enhancing tumor.
"""
import numpy as np

REGIONS = ("TC", "WT", "ET")  # the model's output channel order
EDEMA, NON_ENHANCING, ENHANCING = 1, 2, 3


def msd_labels_to_regions(label: np.ndarray) -> np.ndarray:
    """Return a boolean (3, X, Y, Z) array in TC, WT, ET order."""
    label = np.asarray(label)
    if label.ndim != 3:
        raise ValueError(f"Expected a 3D label volume, got shape {label.shape}")
    unexpected = set(np.unique(label).tolist()) - {0, 1, 2, 3}
    if unexpected:
        raise ValueError(f"Not MSD Task01 labels; unexpected values {sorted(unexpected)}")
    et = label == ENHANCING
    tc = et | (label == NON_ENHANCING)
    wt = tc | (label == EDEMA)
    return np.stack([tc, wt, et])


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice overlap of two boolean masks. NaN when both are empty (undefined)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    total = int(a.sum()) + int(b.sum())
    return float("nan") if total == 0 else 2.0 * int((a & b).sum()) / total
