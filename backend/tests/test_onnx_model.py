import numpy as np

from src import onnx_model


def test_same_image_runs_once_and_another_image_runs_again(monkeypatch):
    calls = []
    fake = type("S", (), {"run": lambda self, _, feed: calls.append(1) or [feed["image"] * 2]})()
    monkeypatch.setattr(onnx_model, "session", lambda _: fake)
    monkeypatch.setattr(onnx_model, "_recent", {})
    a, b = np.ones((1, 3), np.float32), np.zeros((1, 3), np.float32)
    assert (onnx_model.run_once("m", a) == 2).all() and (onnx_model.run_once("m", a) == 2).all()
    assert (onnx_model.run_once("m", b) == 0).all()
    assert len(calls) == 2
    for n in range(40):
        onnx_model.run_once("m", a + n)
    assert len(onnx_model._recent) == 32
