from pathlib import Path

import pytest
import torch
from mri_seg.model import load_model, predict_logits

W = Path(__file__).parents[1] / "models/brats_mri_segmentation/model.pt"
pytestmark = pytest.mark.skipif(not W.exists(), reason="weights not downloaded")


def test_weights_load_strictly_in_eval_mode():
    net = load_model(W)
    assert not net.training
    assert sum(p.numel() for p in net.parameters()) > 4_000_000


def test_output_shape_and_determinism(monkeypatch):
    monkeypatch.setattr("mri_seg.model.ROI_SIZE", (32, 32, 32))  # small and quick
    net, x = load_model(W), torch.randn(4, 32, 32, 27)
    a, b = predict_logits(net, x), predict_logits(net, x)
    assert a.shape == (3, 32, 32, 27) and torch.isfinite(a).all() and torch.equal(a, b)


def test_slab_convolutions_do_not_change_the_result(monkeypatch):
    monkeypatch.setattr("mri_seg.model.ROI_SIZE", (32, 32, 72))
    x = torch.randn(4, 32, 32, 72)
    full, slab = load_model(W, slabs=False), load_model(W, slabs=True)
    assert sum(type(m).__name__ == "SlabConv3d" for m in slab.modules()) > 10
    torch.testing.assert_close(predict_logits(slab, x), predict_logits(full, x), rtol=1e-4, atol=1e-4)
