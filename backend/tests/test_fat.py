import json

import numpy as np
import pytest

from src.config import FAT_WEIGHTS_PATH
from src.workflow.specialists import fatty_liver as fl

LIVER = np.zeros((500, 700), np.uint8)
LIVER[100:300, 100:400] = 1


def test_preprocess_drops_the_border_and_keeps_the_scale():
    img = np.zeros((500, 700), np.uint8)
    img[int(0.12 * 500) : int(0.95 * 500), int(0.08 * 700) : int(0.92 * 700)] = 200
    x = fl.preprocess(img)
    assert x.shape == (1, 1, 256, 256) and x.min() == x.max() == 200


def test_missing_model_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(fl, "FAT_WEIGHTS_PATH", tmp_path / "none.onnx")
    assert "error" in fl.evaluate_steatosis(np.zeros((500, 700), np.uint8), LIVER)


@pytest.mark.skipif(not FAT_WEIGHTS_PATH.exists(), reason="weights not installed")
def test_answer_follows_the_cut_off():
    r = fl.evaluate_steatosis(np.random.default_rng(0).integers(0, 255, (500, 700), np.uint8), LIVER)
    card = json.loads(FAT_WEIGHTS_PATH.with_suffix(".json").read_text())
    assert r["value"] == f"S{sum(r['score'] >= c for c in card['grade_cuts'])}"
    assert card["status"] == "experimental" and card["grade_cuts"] == sorted(card["grade_cuts"])


@pytest.mark.parametrize("score,grade", [(-1, "S0"), (0, "S1"), (1, "S2"), (1.9, "S2"), (2, "S3")])
def test_each_cut_off_starts_a_grade(monkeypatch, tmp_path, score, grade):
    path = tmp_path / "fat.onnx"
    path.touch()
    path.with_suffix(".json").write_text('{"grade_cuts": [0, 1, 2]}')
    monkeypatch.setattr(fl, "FAT_WEIGHTS_PATH", path)
    monkeypatch.setattr(fl, "session", lambda _: type("S", (), {"run": lambda *a: [[score]]})())
    assert fl.evaluate_steatosis(np.zeros((500, 700), np.uint8), LIVER)["value"] == grade


@pytest.mark.parametrize("card", ["{}", '{"grade_cuts": [0, 1, 2, 3]}', '{"grade_cuts": [0, 2, 1]}'])
def test_a_model_without_three_ordered_cuts_is_an_error(monkeypatch, tmp_path, card):
    path = tmp_path / "fat.onnx"
    path.touch()
    path.with_suffix(".json").write_text(card)
    monkeypatch.setattr(fl, "FAT_WEIGHTS_PATH", path)
    assert "error" in fl.evaluate_steatosis(np.zeros((500, 700), np.uint8), LIVER)


def test_only_patches_with_liver_count():
    w, found = fl.liver_weights(LIVER)
    assert found and w.shape == (1, 1, 16, 16) and w.max() == 1 and w[0, 0, -1, -1] == 0


def test_no_outline_reads_the_whole_scan():
    w, found = fl.liver_weights(np.zeros_like(LIVER))
    assert not found and (w == 1).all()
