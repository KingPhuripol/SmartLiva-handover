"""The scan view: nothing outside the fan reaches the model, and doubt gives no view."""

import numpy as np
import pytest
from PIL import Image

import src.models.view as view


def scan() -> np.ndarray:
    img = np.zeros((400, 500, 3), np.uint8)
    yy, xx = np.mgrid[:400, :500]
    img[(np.hypot(yy + 40, xx - 250) < 400) & (np.abs(xx - 250) < (yy + 40) * 0.6)] = 120
    return img


def test_an_icon_outside_the_fan_is_removed():
    plain, marked = scan(), scan()
    marked[350:380, 5:30] = 255
    assert np.array_equal(view.clean(Image.fromarray(plain)), view.clean(Image.fromarray(marked)))
    assert view.clean(Image.fromarray(plain)).max() > 100


@pytest.mark.parametrize("top, code", [(0.9, "RH"), (0.7, None)])
def test_a_low_score_gives_no_view(monkeypatch, top, code):
    class Fake:
        def run(self, *_):
            return [np.array([[1 - top, top]])]

    monkeypatch.setattr(view, "session", lambda _: Fake())
    monkeypatch.setattr(view, "_card", lambda: {"classes": ["GBH", "RH"], "cutoff": 0.8})
    assert view.read_view(Image.fromarray(scan())) == {"code": code, "score": top}
