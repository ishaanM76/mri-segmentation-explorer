"""Where project files live, and which cases are evaluated. Shared by the scripts and the app."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models/brats_mri_segmentation/model.pt"
FIRST_CASE = "BRATS_457"  # the original validation case; its results sit directly in outputs/


def case_dir(case: str, root: Path = ROOT) -> Path:
    """Folder holding a case's image.nii.gz and label.nii.gz."""
    return root / "data/raw" / case


def output_dir(case: str, root: Path = ROOT) -> Path:
    """Folder holding a case's saved logits and benchmark."""
    return root / "outputs" if case == FIRST_CASE else root / "outputs/cases" / case


def selected_cases(root: Path = ROOT) -> list[dict]:
    """The five cases chosen by scripts/select_cases.py, with the reason for each."""
    return json.loads((root / "data/case_selection.json").read_text())["selected"]


def evaluated_cases(root: Path = ROOT) -> list[str]:
    """All six case names, original case first."""
    return [FIRST_CASE] + [s["case"] for s in selected_cases(root)]
