import numpy as np
import pytest
import torch
from monai.transforms import ConvertToMultiChannelBasedOnBratsClasses
from mri_seg.labels import dice, msd_labels_to_regions


def test_each_label_maps_to_the_right_regions():
    out = msd_labels_to_regions(np.arange(4).reshape(4, 1, 1))[:, :, 0, 0]
    assert out[0].tolist() == [False, False, True, True]   # TC = 2, 3
    assert out[1].tolist() == [False, True, True, True]    # WT = 1, 2, 3
    assert out[2].tolist() == [False, False, False, True]  # ET = 3


def test_agrees_with_monai_after_translating_to_brats_numbers():
    msd = np.random.default_rng(0).integers(0, 4, (12, 13, 14))
    brats = np.array([0, 2, 1, 4])[msd]
    expected = ConvertToMultiChannelBasedOnBratsClasses()(torch.from_numpy(brats))
    np.testing.assert_array_equal(msd_labels_to_regions(msd), np.asarray(expected))


def test_monai_converter_is_wrong_for_raw_msd_labels():
    msd = np.arange(4).reshape(4, 1, 1)
    wrong = np.asarray(ConvertToMultiChannelBasedOnBratsClasses()(torch.from_numpy(msd)))
    assert not np.array_equal(wrong, msd_labels_to_regions(msd))


def test_brats_numbering_is_rejected():
    with pytest.raises(ValueError, match="unexpected"):
        msd_labels_to_regions(np.full((2, 2, 2), 4))


def test_dice():
    a, b = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
    assert dice(a, a) == 1 and dice(a, b) == 0.5 and dice(a, 1 - a) == 0
    assert np.isnan(dice(a * 0, a * 0))
