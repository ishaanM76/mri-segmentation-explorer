import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("evaluate_cases", ROOT / "scripts/evaluate_cases.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)


def test_near_boundary_marks_only_voxels_close_to_the_surface():
    m = np.zeros((20, 20, 20), bool); m[5:15, 5:15, 5:15] = True
    b = ev.near_boundary(m, r=2)
    assert b[5, 10, 10] and b[3, 10, 10] and b[6, 10, 10]
    assert not b[10, 10, 10] and not b[2, 10, 10] and not b[7, 10, 10]


def test_selection_is_five_distinct_new_cases():
    picks = [p["case"] for p in json.loads((ROOT / "data/case_selection.json").read_text())["selected"]]
    assert len(set(picks)) == 5 and "BRATS_457" not in picks
    assert set(picks) == set(json.loads((ROOT / "data/cases_manifest.json").read_text()))
