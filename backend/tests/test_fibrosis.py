import pytest

from src.workflow.specialists.fibrosis_risk import evaluate_fibrosis

WELL = {"age": 35, "gender": "F", "weight_kg": 55, "height_cm": 162}
BLOOD = {"ast": 18, "alt": 15, "platelets": 270}


def test_groups_from_blood_results():
    low = evaluate_fibrosis(WELL, BLOOD)
    assert low["value"] == "low" and "ต่ำกว่า 25" in low["rationale"]  # the model misses thin people
    sick = {"age": 62, "gender": "M", "weight_kg": 105, "height_cm": 168, "diabetes": True}
    assert evaluate_fibrosis(sick, {"ast": 70, "alt": 50, "platelets": 110, "ggt": 150, "albumin": 3.4})["value"] == "high"


@pytest.mark.parametrize("kpa, value", [(8.1, "low"), (8.2, "intermediate"), (9.7, "high"), (13.6, "high")])
def test_a_fibroscan_value_comes_first(kpa, value):
    assert evaluate_fibrosis({**WELL, "hbv_positive": True}, {**BLOOD, "stiffness_kpa": kpa})["value"] == value


@pytest.mark.parametrize("change", [{"hbv_positive": True}, {"gender": None}, {"age": 12}, {"height_cm": 1.62}, {"height_cm": 1e-300}, {"weight_kg": "55"}, {"age": float("nan")}])
def test_no_answer_rather_than_a_guess(change):
    assert "error" in evaluate_fibrosis({**WELL, **change}, BLOOD)


def test_missing_blood_results_are_named():
    assert "Platelets" in evaluate_fibrosis(WELL, {"ast": 18, "alt": 15})["error"]
