import json

import numpy as np
import pytest
from PIL import Image

from src.config import LESION_CLASSES, LESION_WEIGHTS_PATH
from src.workflow.specialists import lesion

IMG = Image.new("RGB", (700, 500))
LIVER = np.zeros((500, 700), np.uint8)
LIVER[:, :350] = 1  # the left half


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Four raw detections as RF-DETR gives them: centre, size, and 3 logits of which the last is unused."""
    dets = np.array([[[0.2, 0.5, 0.1, 0.2], [0.2, 0.5, 0.1, 0.21], [0.8, 0.5, 0.1, 0.2], [0.5, 0.5, 0.1, 0.1]]], np.float32)
    logits = np.full((1, 4, 3), -9.0, np.float32)
    logits[0, 0, 1], logits[0, 1, 0], logits[0, 2, 0], logits[0, 3, 0] = 2, 1, 1, -3
    logits[0, :, 2] = 9

    class Session:
        def run(self, _, feed):
            assert feed["input"].shape == (1, 3, 512, 512) and feed["input"].dtype == np.float32
            return [dets, logits]

    path = tmp_path / "m.onnx"
    path.touch()
    monkeypatch.setattr(lesion, "LESION_WEIGHTS_PATH", path)
    monkeypatch.setattr(lesion, "session", lambda _: Session())
    monkeypatch.setattr(lesion, "_cutoff", lambda: 0.3)
    monkeypatch.setattr(lesion, "_outline", lambda *_: None)


def test_cut_off_overlap_and_boxes(fake):
    r = lesion.evaluate_lesions(IMG, np.ones_like(LIVER))
    assert [f["label"] for f in r["findings"]] == ["Malignant", "Benign"]  # the benign box on the same spot scored lower
    assert np.allclose(r["regions"][0]["points"], [[0.15, 0.4], [0.25, 0.6]])
    assert r["confidence"] == r["findings"][0]["confidence"]


def test_a_box_outside_the_liver_is_dropped_and_said(fake):
    r = lesion.evaluate_lesions(IMG, LIVER)
    assert all(g["points"][1][0] < 0.5 for g in r["regions"]) and "ตัดออก 1 ตำแหน่ง" in r["rationale"]
    r = lesion.evaluate_lesions(IMG, 1 - LIVER)  # the only box left is the one on the right
    assert len(r["findings"]) == 1 and r["regions"][0]["points"][0][0] > 0.5


def test_only_boxes_outside_the_liver_is_not_called_normal(fake):
    corner = np.zeros_like(LIVER)
    corner[:100] = 1
    r = lesion.evaluate_lesions(IMG, corner)
    assert r["findings"] == [] and "ตัดออก 2 ตำแหน่ง" in r["rationale"] and "ไม่ได้แปลว่าไม่มีรอยโรค" in r["rationale"]


def test_a_box_outside_does_not_hide_an_overlapping_one_inside(monkeypatch, fake):
    outside, inside = [0.5, 0.4, 0.9, 0.6], [0.45, 0.4, 0.8, 0.6]
    monkeypatch.setattr(lesion, "predict", lambda _: (np.array([outside, inside]), np.array([0, 0]), np.array([0.9, 0.5])))
    monkeypatch.setattr(lesion, "_touches", lambda _, b: b[0] < 0.5)
    r = lesion.evaluate_lesions(IMG, LIVER)
    assert [f["confidence"] for f in r["findings"]] == [0.5] and "ตัดออก 1 ตำแหน่ง" in r["rationale"]


def test_no_outline_drops_nothing(fake):
    r = lesion.evaluate_lesions(IMG, np.zeros_like(LIVER))
    assert len(r["findings"]) == 2 and "ตัดออก" not in r["rationale"]


def test_a_dent_in_the_outline_is_filled():
    dented = np.ones((100, 100), np.uint8)
    dented[30:70, 30:] = 0
    assert lesion.liver_area(dented)[50, 60] == 1


def test_nothing_found_is_not_called_normal(fake, monkeypatch):
    monkeypatch.setattr(lesion, "_cutoff", lambda: 0.99)
    r = lesion.evaluate_lesions(IMG, LIVER)
    assert r["findings"] == [] and r["confidence"] is None and "ไม่ได้แปลว่าไม่มีรอยโรค" in r["rationale"]


def test_missing_model_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(lesion, "LESION_WEIGHTS_PATH", tmp_path / "none.onnx")
    assert "error" in lesion.evaluate_lesions(IMG, LIVER)


@pytest.mark.skipif(not LESION_WEIGHTS_PATH.exists(), reason="weights not installed")
def test_installed_model_matches_its_card():
    card = json.loads(LESION_WEIGHTS_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    assert card["classes"] == list(LESION_CLASSES.values()) and 0 < card["cutoff"] < 1
    boxes, classes, scores = lesion.predict(IMG)
    assert len(boxes) == len(classes) == len(scores) == 300 and classes.max() < len(LESION_CLASSES)
