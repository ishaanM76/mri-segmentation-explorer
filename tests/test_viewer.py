import numpy as np
import pytest
from mri_seg.labels import REGIONS, dice
from mri_seg.viewer import (REGION_COLORS, CaseView, _rgb, doc_sections, load_case, load_evaluation,
                            missing_files, region_areas, render_slice, start_slice)

CASES = ("BRATS_457", "BRATS_047", "BRATS_023", "BRATS_427", "BRATS_024", "BRATS_273")


@pytest.fixture
def toy():
    image = np.stack([np.full((30, 20, 5), v, np.uint8) for v in (10, 20, 30, 40)])  # T1gd, T1w, T2w, FLAIR
    m = np.zeros((3, 30, 20, 5), bool)
    m[1, 4:26, 4:16, 2] = m[0, 8:22, 6:14, 2] = m[2, 12:18, 8:12, 2] = True
    return CaseView(image, m, np.zeros_like(m))


def test_each_sequence_button_shows_its_own_channel(toy):
    got = {s: int(render_slice(toy, 0, s)[0, 0, 0]) for s in ("FLAIR", "T1", "T1gd", "T2")}
    assert got == {"FLAIR": 40, "T1": 20, "T1gd": 10, "T2": 30}


def test_overlay_colors_follow_the_innermost_visible_region(toy):
    full = render_slice(toy, 2, "T1", toy.expert, opacity=1, scale=1)
    assert full.shape == (20, 30, 3)
    assert (full[10, 15] == _rgb(REGION_COLORS["ET"])).all()
    assert (full[10, 5] == _rgb(REGION_COLORS["WT"])).all() and (full[0, 0] == 20).all()
    no_et = render_slice(toy, 2, "T1", toy.expert, regions=("WT", "TC"), opacity=1, scale=1)
    assert (no_et[10, 15] == _rgb(REGION_COLORS["TC"])).all()


def test_no_regions_or_empty_prediction_leaves_the_scan_untouched(toy):
    plain = render_slice(toy, 2, "FLAIR")
    np.testing.assert_array_equal(render_slice(toy, 2, "FLAIR", toy.expert, regions=()), plain)
    np.testing.assert_array_equal(render_slice(toy, 2, "FLAIR", toy.predicted), plain)


def test_drawing_does_not_flip_or_move_the_mask(toy):
    toy.expert[:] = False; toy.expert[1, 3, 17, 2] = True      # low x, high y (anterior)
    changed = (render_slice(toy, 2, "T1", toy.expert, opacity=1, scale=1) != 20).any(-1)
    assert np.argwhere(changed).tolist() == [[2, 3]]           # top = high y, left = low x


def test_start_slice_and_areas(toy):
    assert start_slice(toy) == 2 and region_areas(toy.expert, "ET").tolist() == [0, 0, .24, 0, 0]


def test_documents_have_the_sections_the_app_uses():
    assert {"Failures", "Where the model struggles", "Method"} <= doc_sections("EVALUATION.md").keys()
    assert {"Model", "Dataset", "Sources and licenses"} <= doc_sections("LIMITATIONS.md").keys()
    assert "Preprocessing expected by the model" in doc_sections("VALIDATION.md")


@pytest.mark.parametrize("case", CASES)
def test_displayed_masks_reproduce_the_reported_dice(case):
    if missing_files(case):
        pytest.skip("case files not generated")
    saved = {c["case"]: c for c in load_evaluation()["cases"]}[case]["regions"]
    v = load_case(case)
    for i, r in enumerate(REGIONS):
        assert dice(v.expert[i], v.predicted[i]) == pytest.approx(saved[r]["dice"], abs=1e-9)
        assert int(v.predicted[i].sum()) == saved[r]["predicted_voxels"]   # cropping lost nothing
