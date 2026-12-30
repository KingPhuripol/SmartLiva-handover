"""Fibrosis risk group from FibroScan or from blood results and body size. It never uses the image.

The weights come from training/fibrosis_blood.py (NHANES, public US survey), the kPa cut-offs from
Eddowes 2019, 450 biopsied people with suspected fatty liver (doi 10.1053/j.gastro.2019.01.042).
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

from src.lang import t

MODEL = json.loads(Path(__file__).with_name("fibrosis_model.json").read_text())
CUTS = (("F4", 13.6), ("F3", 9.7), ("F2", 8.2))
HEADLINE = {"low": ("เสี่ยงต่ำ", "Low risk"), "intermediate": ("เสี่ยงปานกลาง", "Intermediate risk"), "high": ("เสี่ยงสูง", "High risk")}


def _positive(value: Any) -> Optional[float]:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
    return float(value) if ok else None


def _answer(group: str, rationale: str) -> Dict[str, Any]:
    return {"value": group, "headline": t(*HEADLINE[group]), "confidence": None, "regions": [], "rationale": rationale}


def evaluate_fibrosis(history: Optional[Dict[str, Any]], lab: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    history, lab = history or {}, lab or {}
    kpa = _positive(lab.get("stiffness_kpa"))
    if kpa:
        stage, cut = next(((s, c) for s, c in CUTS if kpa >= c), (None, 8.2))
        group = "low" if stage is None else "intermediate" if stage == "F2" else "high"
        where = (
            t(f"ต่ำกว่าเกณฑ์ F2 ({cut} kPa)", f"below the F2 cut-off ({cut} kPa)")
            if stage is None
            else t(f"ถึงเกณฑ์ {stage} ({cut} kPa)", f"at or above the {stage} cut-off ({cut} kPa)")
        )
        return _answer(group, t(
            f"จากค่า FibroScan ที่กรอก {kpa:g} kPa {where} เกณฑ์นี้มาจากผู้ที่สงสัยไขมันพอกตับ โรคตับอื่นอาจใช้เกณฑ์ต่างกัน",
            f"From the FibroScan value entered, {kpa:g} kPa, {where}. The cut-offs come from people with suspected fatty liver and may differ in other liver diseases",
        ))
    if history.get("hbv_positive"):
        return {"error": t(
            "ประเมินจากผลเลือดไม่ได้ เพราะข้อมูลที่ใช้สร้างมีผู้ติดไวรัสตับอักเสบบีน้อยเกินไป ให้กรอกค่า FibroScan แทน",
            "Cannot be assessed from blood results: the data behind it had too few people with hepatitis B. Enter a FibroScan value instead",
        )}
    age, weight, height = (_positive(history.get(k)) for k in ("age", "weight_kg", "height_cm"))
    blood = {k: _positive(lab.get(k)) for k in ("ast", "alt", "platelets", "alp", "ggt", "albumin")}
    needed = {t("อายุ", "age"): age, t("เพศ", "sex"): history.get("gender") in ("M", "F"), t("น้ำหนัก", "weight"): weight, t("ส่วนสูง", "height"): height,
              "AST": blood["ast"], "ALT": blood["alt"], "Platelets": blood["platelets"]}
    missing = [name for name, value in needed.items() if not value]
    if missing:
        return {"error": t("AI อ่านพังผืดจากภาพไม่ได้ ให้กรอกค่า FibroScan หรือกรอกให้ครบ ยังขาด: ", "Fibrosis cannot be read from the image. Enter a FibroScan value, or complete: ") + ", ".join(missing)}
    if age < 18:
        return {"error": t("ตัวประเมินนี้ใช้กับผู้ใหญ่อายุ 18 ปีขึ้นไปเท่านั้น", "This assessment is only for adults aged 18 or over")}
    bmi = weight / (height / 100) ** 2 if 50 <= height <= 250 else 0
    if not 10 <= bmi <= 80:
        return {"error": t("น้ำหนักหรือส่วนสูงไม่น่าถูกต้อง", "The weight or height does not look right")}
    x = {"age": age, "male": float(history["gender"] == "M"), "albumin": blood["albumin"], "bmi": math.log(bmi),
         "diabetes": float(bool(history.get("diabetes"))), "hcv_positive": float(bool(history.get("hcv_positive"))),
         **{k: math.log(blood[k]) if blood[k] else None for k in ("ast", "alt", "platelets", "alp", "ggt")}}
    x = {k: MODEL["median"][k] if v is None else min(max(v, MODEL["min"][k]), MODEL["max"][k]) for k, v in x.items()}
    p = 1 / (1 + math.exp(-(MODEL["intercept"] + sum(w * x[k] for k, w in MODEL["weights"].items()))))
    group = "low" if p < MODEL["low"] else "high" if p >= MODEL["high"] else "intermediate"
    share = MODEL["share_at_9.7_kPa"][group] * 100
    text = t(
        f"คำนวณจากผลเลือดและ BMI {bmi:.1f} ไม่ได้อ่านจากภาพ ในการสำรวจที่สหรัฐฯ คนในกลุ่มนี้ {share:.0f}% มีค่าความแข็งตับถึงเกณฑ์ F3 (9.7 kPa)",
        f"Calculated from blood results and BMI {bmi:.1f}, not read from the image. In a US survey {share:.0f}% of this group had liver stiffness at the F3 cut-off (9.7 kPa) or above",
    )
    if group == "low" and bmi < 25:
        text += t(" ผู้ป่วยรายนี้ BMI ต่ำกว่า 25 ซึ่งตัวประเมินพลาดคนที่ตับแข็งตัวสูงไปราวสองในสาม จึงอย่าใช้ผลนี้ตัดพังผืดออก",
                  ". This patient's BMI is under 25, where about two in three people with stiff livers were missed, so do not use this to rule out fibrosis")
    return _answer(group, text)
