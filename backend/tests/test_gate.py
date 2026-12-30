"""The organ check's decision: liver has its own cut-off, and doubt never counts as liver."""

import numpy as np
import pytest

from src.models.gate.classify import decide

CLASSES = ["kidney", "liver", "outside"]


@pytest.mark.parametrize(
    "p, answer",
    [
        ([0.02, 0.96, 0.02], "liver"),
        ([0.35, 0.40, 0.25], "liver"),
        ([0.10, 0.39, 0.51], "UNCERTAIN"),
        ([0.31, 0.38, 0.31], "UNCERTAIN"),
        ([0.90, 0.05, 0.05], "kidney"),
        ([0.05, 0.05, 0.90], "outside"),
    ],
)
def test_decide(p, answer):
    assert decide(np.array(p), CLASSES, liver_cut=0.40) == answer
