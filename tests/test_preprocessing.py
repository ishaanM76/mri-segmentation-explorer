import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from mri_seg.preprocessing import (MODEL_CHANNELS, MSD_CHANNELS, MSD_TO_MODEL,
                                   check_geometry, load_msd_image, normalize)

ROOT = Path(__file__).parents[1]
SHAPE = (240, 240, 155)


def test_channel_order_matches_both_published_specs():
    assert MSD_TO_MODEL == (2, 1, 3, 0)
    meta = json.loads((ROOT / "models/brats_mri_segmentation/metadata.json").read_text())
    spec = meta["network_data_format"]["inputs"]["image"]["channel_def"]
    names = {"T1c": "T1gd", "T1": "T1w", "T2": "T2w", "FLAIR": "FLAIR"}
    assert tuple(names[spec[str(i)]] for i in range(4)) == MODEL_CHANNELS
    msd_file = ROOT / "data/raw/dataset.json"
    if not msd_file.exists():
        pytest.skip("dataset.json not downloaded")
    msd = json.loads(msd_file.read_text())["modality"]
    assert [msd[str(i)].lower() for i in range(4)] == [c.lower() for c in MSD_CHANNELS]


def test_loader_reorders_channels(tmp_path):
    data = np.zeros(SHAPE + (4,), np.float32)
    data[...] = [10, 20, 30, 40]  # FLAIR, T1w, T1gd, T2w
    nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / "x.nii")
    assert load_msd_image(tmp_path / "x.nii").image[:, 0, 0, 0].tolist() == [30, 20, 40, 10]


def test_normalize_matches_an_independent_numpy_version():
    rng = np.random.default_rng(0)
    img = rng.uniform(1, 900, (4, 16, 16, 16)).astype(np.float32)
    img[:, :6] = 0
    original, out = img.copy(), normalize(img).numpy()
    np.testing.assert_array_equal(img, original)  # input not modified
    for c in range(4):
        v = img[c][img[c] != 0].astype(np.float64)
        expected = np.where(img[c] != 0, (img[c] - v.mean()) / v.std(), 0)
        np.testing.assert_allclose(out[c], expected, atol=1e-4)


def test_geometry_checks():
    check_geometry(SHAPE, np.eye(4))
    check_geometry(SHAPE, np.diag([-1.0, -1, 1, 1]))  # flips are allowed
    with pytest.raises(ValueError, match="spacing"):
        check_geometry(SHAPE, np.diag([1.0, 1, 2, 1]))
    with pytest.raises(ValueError, match="axis order"):
        check_geometry(SHAPE, np.eye(4)[[1, 0, 2, 3]])
    with pytest.raises(ValueError, match="shape"):
        check_geometry((128, 128, 128), np.eye(4))
