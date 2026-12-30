"""Liver fluke and bile duct cancer risk factors: history, signs the physician saw, and labs.

A list, not a score. No open ultrasound set of liver fluke disease exists, so nothing is read from the
image. In a survey of 16,701 people in 21 Thai provinces (doi 10.1371/journal.pntd.0013095, table 4),
eating raw fish was reported by 81% of the infected and by 79% of the others, so history cannot tell them apart.
"""

from typing import Any, Dict, Optional

from src.lang import t

HISTORY = (
    ("raw_fish_consumption", ("กินปลาน้ำจืดดิบ", "eats raw freshwater fish")),
    ("fluke_infection_history", ("เคยติดพยาธิใบไม้ตับ", "past liver fluke infection")),
    ("family_cancer_history", ("ครอบครัวมีมะเร็งท่อน้ำดี", "family history of bile duct cancer")),
    ("endemic_area", ("อยู่ในพื้นที่ระบาด", "lives in an endemic area")),
)
SIGNS = (
    ("sign_periductal", ("ผนังท่อน้ำดีหนาและ echo สูง", "bright, thick bile duct walls")),
    ("sign_dilated_ducts", ("ท่อน้ำดีในตับโป่ง", "dilated ducts in the liver")),
    ("sign_mass", ("ก้อนที่สงสัยมะเร็งท่อน้ำดี", "a mass suspicious for bile duct cancer")),
)
LABS = (
    ("alp", 120, ("ALP สูงกว่า 120 U/L", "ALP above 120 U/L")),
    ("ca19_9", 37, ("CA 19-9 สูงกว่า 37 U/mL", "CA 19-9 above 37 U/mL")),
)


def evaluate_fluke_findings(
    history: Optional[Dict[str, Any]] = None, lab: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    if not history:
        return {"error": t("ยังไม่มีประวัติผู้ป่วย จึงประเมินความเสี่ยงพยาธิไม่ได้", "There is no patient history, so liver fluke risk cannot be assessed")}
    lab = lab or {}
    past = [t(*text) for key, text in HISTORY if history.get(key)]
    signs = [t(*text) for key, text in SIGNS if history.get(key)]
    labs = [t(*text) for key, limit, text in LABS if (lab.get(key) or 0) > limit]
    parts = [
        label + ", ".join(found)
        for label, found in ((t("ประวัติ: ", "History: "), past), (t("แพทย์เห็นในภาพ: ", "Seen by the physician: "), signs), (t("ผลเลือด: ", "Blood results: "), labs))
        if found
    ]
    if signs:
        parts.append(t("พิจารณา CT หรือ MRI ทางเดินน้ำดี", "Consider CT or MRI of the bile ducts"))
    if past or signs:
        parts.append(t("ประวัติอย่างเดียวแยกคนที่ติดพยาธิไม่ได้ ให้ยืนยันด้วยการตรวจอุจจาระหรือปัสสาวะ", "History alone cannot tell who is infected. Confirm with a stool or urine test"))
    return {
        # Raised labs have many other causes, so alone they do not count.
        "verdict": "Positive" if past or signs else "Negative",
        "confidence": None,
        "regions": [],
        "rationale": ". ".join(parts) or t("ไม่พบปัจจัยเสี่ยงจากข้อมูลที่กรอก", "No risk factor in the data given"),
    }
