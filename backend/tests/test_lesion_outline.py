"""The outline goes back to the right place, and losing it never loses the box."""

import numpy as np
from PIL import Image

from src.models.segmentation import lesion_outline as lo
from src.workflow.specialists import lesion


class Disc:
    """A model that fills the box it is given, as marked in the third channel."""

    def run(self, _, feed):
        return [(feed["image"][:, 2:] > 0).astype(np.float32)]


def test_the_outline_returns_to_the_box_also_at_the_image_edge(monkeypatch):
    monkeypatch.setattr(lo, "session", lambda _: Disc())
    for box in ([100, 60, 180, 200], [0, 0, 60, 40], [500, 350, 640, 480]):
        line = np.array(lo.outline(np.zeros((480, 640, 3), np.uint8), np.array(box, float))) * [640, 480]
        assert np.abs(np.r_[line.min(0), line.max(0)] - box).max() <= 3, box


def test_an_empty_mask_or_a_failure_keeps_the_box(monkeypatch):
    class Empty:
        def run(self, *_):
            return [np.zeros((1, 1, lo.SIZE, lo.SIZE), np.float32)]

    class Broken:
        def run(self, *_):
            raise RuntimeError("no model")

    img = Image.new("RGB", (640, 480))
    monkeypatch.setattr(lesion, "predict", lambda _: (np.array([[0.2, 0.2, 0.5, 0.5]]), np.array([1]), np.array([0.9])))
    monkeypatch.setattr(lesion, "_cutoff", lambda: 0.3)
    for model, shapes in ((Empty(), ["box"]), (Broken(), ["box"]), (Disc(), ["box", "polygon"])):
        monkeypatch.setattr(lo, "session", lambda _, m=model: m)
        r = lesion.evaluate_lesions(img, np.ones((480, 640), np.uint8))
        assert len(r["findings"]) == 1 and [g["shape"] for g in r["regions"]] == shapes
    assert r["regions"][1]["regionId"] == r["regions"][0]["regionId"] + "-contour"
