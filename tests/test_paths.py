from mri_seg.paths import FIRST_CASE, case_dir, evaluated_cases, output_dir


def test_each_case_has_its_own_folders(tmp_path):
    cases = evaluated_cases()
    assert cases[0] == FIRST_CASE and len(set(cases)) == 6
    assert len({output_dir(c, tmp_path) for c in cases}) == len({case_dir(c, tmp_path) for c in cases}) == 6
    assert output_dir(FIRST_CASE, tmp_path) == tmp_path / "outputs"
    assert output_dir("BRATS_023", tmp_path) == tmp_path / "outputs/cases/BRATS_023"
