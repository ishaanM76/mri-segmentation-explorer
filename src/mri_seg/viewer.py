"""Data loading and slice drawing for the Streamlit app. No Streamlit code and no inference here.

The app displays predictions already saved by scripts/run_inference.py, so what is on
screen is exactly what was evaluated.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from .labels import REGIONS, msd_labels_to_regions
from .paths import ROOT, case_dir, output_dir, selected_cases
from .preprocessing import MODEL_CHANNELS, load_msd_image

SEQUENCES = {"FLAIR": "FLAIR", "T1": "T1w", "T1gd": "T1gd", "T2": "T2w"}  # button text -> channel
REGION_NAMES = {"WT": "Whole tumor", "TC": "Tumor core", "ET": "Enhancing tumor"}  # outer to inner
REGION_COLORS = {"WT": "#338ced", "TC": "#e76624", "ET": "#00a888"}  # colorblind-checked trio

REASONS = {"large_non_enhancing": "large non-enhancing area", "no_enhancing": "no enhancing tumor",
           "large_enhancing": "large enhancing tumor", "small_tumor": "small tumor", "typical": "typical volumes"}


@dataclass
class CaseView:
    """One case cropped in-plane to the brain. Axial slice numbers are unchanged."""
    image: np.ndarray       # (4, x, y, z) uint8, display contrast only, MODEL channel order
    expert: np.ndarray      # (3, x, y, z) bool, REGIONS order
    predicted: np.ndarray   # (3, x, y, z) bool, REGIONS order


def prediction_path(case: str, root: Path = ROOT) -> Path:
    return output_dir(case, root) / "logits_mps.npy"


def load_evaluation(root: Path = ROOT) -> dict:
    """Saved six-case results; each case also gets the reason it was selected."""
    data = json.loads((root / "outputs/evaluation.json").read_text())
    reasons = {p["case"]: REASONS[p["reason"]] for p in selected_cases(root)}
    for c in data["cases"]:
        c["reason"] = reasons.get(c["case"], "original case")
    return data


def missing_files(case: str, root: Path = ROOT) -> list[Path]:
    d = case_dir(case, root)
    return [p for p in (d / "image.nii.gz", d / "label.nii.gz", prediction_path(case, root)) if not p.exists()]


def load_case(case: str, root: Path = ROOT, margin: int = 8) -> CaseView:
    """Load scans, expert label and saved prediction, then crop to the brain for display."""
    d = case_dir(case, root)
    raw = load_msd_image(d / "image.nii.gz").image
    expert = msd_labels_to_regions(np.asarray(nib.load(d / "label.nii.gz").dataobj))
    predicted = np.load(prediction_path(case, root)) >= 0  # logit 0 = probability 0.5, as evaluated
    if not raw.shape[1:] == expert.shape[1:] == predicted.shape[1:]:
        raise ValueError(f"{case}: scan, label and prediction shapes differ")
    keep = (raw > 0).any(axis=(0, 3)) | expert.any(axis=(0, 3)) | predicted.any(axis=(0, 3))
    crop = []
    for axis in (1, 0):
        idx = np.flatnonzero(keep.any(axis=axis))
        crop.append(slice(max(idx[0] - margin, 0), idx[-1] + margin + 1))
    sel = (slice(None), *crop)
    shown = np.empty_like(raw[sel], dtype=np.uint8)
    for c, channel in enumerate(raw):
        top = np.percentile(channel[channel > 0][::7], 99.5)   # every 7th voxel is plenty for contrast
        shown[c] = np.clip(channel[tuple(crop)] / top * 255, 0, 255)
    return CaseView(shown, expert[sel].copy(), predicted[sel].copy())


def start_slice(view: CaseView) -> int:
    """Axial slice with the most expert-labelled tumor core (else whole tumor)."""
    for region in ("TC", "WT"):
        area = view.expert[REGIONS.index(region)].sum((0, 1))
        if area.any():
            return int(area.argmax())
    return view.image.shape[3] // 2


def region_areas(masks: np.ndarray, region: str) -> np.ndarray:
    """Area of one region on every axial slice, in cm2 (pixels are 1 mm x 1 mm)."""
    return masks[REGIONS.index(region)].sum((0, 1)) / 100


def _rgb(hex_color: str) -> np.ndarray:
    return np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], float)


def _outline(mask: np.ndarray, width: int) -> np.ndarray:
    """Pixels inside the mask within `width` of its edge."""
    inner = np.pad(mask, 1)
    for _ in range(width):
        core = inner.copy()
        for axis in (0, 1):
            for step in (-1, 1):
                core &= np.roll(inner, step, axis)
        inner = core
    return mask & ~inner[1:-1, 1:-1]


def render_slice(view: CaseView, z: int, sequence: str, masks: np.ndarray | None = None,
                 regions=("WT", "TC", "ET"), opacity: float = 0.35, scale: int = 4) -> np.ndarray:
    """Draw one axial slice as an RGB image, optionally with coloured regions.

    Regions are nested, so each pixel is tinted by its innermost visible region and
    every visible region also gets a solid outline. The scan is smoothed for display;
    the masks keep their true voxel edges.
    """
    gray = view.image[MODEL_CHANNELS.index(SEQUENCES[sequence]), :, :, z]
    big = lambda a: np.rot90(a).repeat(scale, 0).repeat(scale, 1)
    flat = np.ascontiguousarray(np.rot90(gray))
    smooth = Image.fromarray(flat).resize((flat.shape[1] * scale, flat.shape[0] * scale), Image.Resampling.BILINEAR)
    out = np.repeat(np.asarray(smooth)[..., None], 3, 2).astype(float)
    if masks is not None:
        shown = [(big(masks[REGIONS.index(r), :, :, z]), _rgb(REGION_COLORS[r])) for r in REGION_NAMES if r in regions]
        tint = np.zeros_like(out); covered = np.zeros(out.shape[:2], bool)
        for m, color in shown:
            tint[m] = color; covered |= m
        out[covered] = (1 - opacity) * out[covered] + opacity * tint[covered]
        for m, color in shown:
            out[_outline(m, max(scale // 2, 1))] = color
    return out.round().astype(np.uint8)


def doc_sections(filename: str, root: Path = ROOT) -> dict[str, str]:
    """Split a project document into {heading: text}, so the app never duplicates the docs."""
    parts = (root / "docs" / filename).read_text().split("\n## ")
    return {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1].strip() for p in parts[1:]}
