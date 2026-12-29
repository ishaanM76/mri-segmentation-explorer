"""Drive the real app without a browser: every control, every case."""
from pathlib import Path

import pytest
from mri_seg.viewer import ROOT, load_evaluation, missing_files
from streamlit.testing.v1 import AppTest

CASES = ("BRATS_457", "BRATS_047", "BRATS_023", "BRATS_427", "BRATS_024", "BRATS_273")
pytestmark = pytest.mark.skipif(any(missing_files(c) for c in CASES), reason="case files not generated")


@pytest.fixture
def app():
    at = AppTest.from_file(str(Path(ROOT) / "app.py"), default_timeout=60).run()
    assert not at.exception and not at.error
    return at

def text(at): return "\n".join(m.value for m in at.markdown)

def test_opens_side_by_side_with_the_disclaimer(app):
    assert "Expert annotation" in text(app) and "Model prediction" in text(app)
    page = " ".join(str(h.proto.body) for h in app.get("html"))
    assert "Not a medical device and not for diagnosis" in page and "not independent validation" in page

def test_every_case_opens_with_its_own_scores(app):
    for case, wt in zip(CASES, ("0.897", "0.896", "0.898", "0.923", "0.853", "0.863")):
        app.selectbox(key="case").select(case).run()
        assert not app.exception and app.metric[0].value == wt
        assert app.slider(key=f"slice_{case}").value > 0

def test_sequence_view_and_slice_controls(app):
    for seq in ("T1", "T1gd", "T2", "FLAIR"):
        app.segmented_control(key="sequence").set_value(seq).run()
        assert not app.exception and f"· {seq}, slice" in text(app)
    for z in (0, 154, 60):
        app.slider(key="slice_BRATS_457").set_value(z).run()
        assert not app.exception and f"slice {z}" in text(app)
    app.radio(key="mode").set_value("MRI only").run()
    assert not app.exception and "Expert annotation" not in text(app)

def test_regions_can_all_be_hidden(app):
    app.pills(key="regions").set_value([]).run()
    assert not app.exception

def test_evaluation_and_documentation_content(app):
    t = text(app)
    s = load_evaluation()["summary"]   # time and memory depend on the Mac, so read the saved values
    assert [m.value for m in app.metric][3:] == [
        "0.888", "0.785", "0.518", f"{s['runtime_s']['mean']:.2f} s", f"{s['peak_memory_gb']['mean']:.1f} GB"]
    for phrase in ("BRATS_024, ET 0.000", "Subdividing the tumor", "CC-BY-SA 4.0", "Z-score per channel", "was not retrained"):
        assert phrase in t
