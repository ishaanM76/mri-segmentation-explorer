"""Prepare an MSD Task01 image exactly as the MONAI bundle's inference.json expects.

The bundle does only two things: load the file, then z-score each channel over its
non-zero voxels. It does NOT resample or reorient, so we check those properties
and refuse unsuitable input instead of silently altering it.
"""
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.transforms import NormalizeIntensity

MSD_CHANNELS = ("FLAIR", "T1w", "T1gd", "T2w")     # order in the MSD file
MODEL_CHANNELS = ("T1gd", "T1w", "T2w", "FLAIR")   # order the model expects (T1c == T1gd)
MSD_TO_MODEL = tuple(MSD_CHANNELS.index(c) for c in MODEL_CHANNELS)  # (2, 1, 3, 0)
EXPECTED_SHAPE = (240, 240, 155)


@dataclass
class Case:
    image: np.ndarray   # (4, X, Y, Z), raw intensities, MODEL channel order
    affine: np.ndarray


def check_geometry(shape, affine, tol: float = 1e-3) -> None:
    """Raise unless the grid is BraTS-like: 240x240x155, 1 mm, axes = L-R, A-P, I-S.

    Left/right-style flips are allowed because training used random flips on every
    axis. Swapped axes are not, because training never showed the model any.
    """
    if tuple(shape) != EXPECTED_SHAPE:
        raise ValueError(f"Expected shape {EXPECTED_SHAPE}, got {tuple(shape)}")
    spacing = nib.affines.voxel_sizes(affine)
    if not np.allclose(spacing, 1.0, atol=tol):
        raise ValueError(f"Expected 1 mm isotropic spacing, got {spacing}")
    codes = nib.aff2axcodes(affine)
    for code, allowed in zip(codes, ("LR", "AP", "IS")):
        if code not in allowed:
            raise ValueError(f"Unexpected axis order {codes}; reorient the image first")


def load_msd_image(path: str | Path) -> Case:
    """Load a 4D MSD NIfTI file, check it, and reorder channels for the model."""
    nii = nib.load(path)
    if len(nii.shape) != 4 or nii.shape[3] != 4:
        raise ValueError(f"Expected (X, Y, Z, 4), got {nii.shape}")
    check_geometry(nii.shape[:3], nii.affine)
    data = np.moveaxis(nii.get_fdata(dtype=np.float32), -1, 0)
    if not np.isfinite(data).all():
        raise ValueError("Image contains NaN or infinite values")
    return Case(image=data[list(MSD_TO_MODEL)], affine=nii.affine)


def normalize(image: np.ndarray) -> torch.Tensor:
    """Z-score each channel over non-zero voxels; background stays 0 (bundle settings)."""
    out = NormalizeIntensity(nonzero=True, channel_wise=True)(torch.from_numpy(image.copy()))
    return torch.as_tensor(out).float()
