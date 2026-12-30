import pytest
from fastapi import HTTPException

from src.api import report_writer as rw
from src.api import server
from src.workflow.specialists.fluke_risk import evaluate_fluke_findings


def test_template_never_assumes_normal():
    assert rw.template(rw.Findings()).count("ไม่ได้ประเมิน") == 4


def test_model_risk_group_is_not_reported_as_a_stage():
    text = rw.template(rw.Findings(fibrosis_risk="high"))
    assert "เสี่ยงสูง" in text and "ผลเลือด" in text and "ระดับ F" not in text
    assert "FibroScan 10.2 kPa" in rw.template(rw.Findings(fibrosis_risk="high", fibrosis_kpa=10.2))


def test_model_fat_result_is_marked_experimental():
    assert "งานทดลอง" in rw.template(rw.Findings(steatosis="น่าจะ S2"))
    assert "งานทดลอง" not in rw.template(rw.Findings(steatosis="S2"))


def test_readers_say_so_when_they_cannot_answer():
    assert "error" in evaluate_fluke_findings(None)
    assert evaluate_fluke_findings({"raw_fish_consumption": True})["verdict"] == "Positive"
    assert evaluate_fluke_findings({"age": 50})["verdict"] == "Negative"
    assert "CT" in evaluate_fluke_findings({"sign_mass": True})["rationale"]
    assert evaluate_fluke_findings({"age": 50}, {"alp": 300})["verdict"] == "Negative"  # many other causes


def test_a_suspected_cancer_asks_for_ct_or_mri():
    assert "CT หรือ MRI" in rw.template(rw.Findings(lesions=["Malignant"]))
    assert "CT หรือ MRI" not in rw.template(rw.Findings(lesions=["Benign"]))


def test_a_failed_reader_is_an_error_not_a_value():
    with pytest.raises(HTTPException):
        server._reply("lesion", "x", 0.0, {"error": "x"})
