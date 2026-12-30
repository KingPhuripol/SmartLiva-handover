"""Stops any image that is not clearly a liver ultrasound before a disease reader sees it.

Stopped: pictures that are not ultrasound or fail the quality check, other organs,
and images where the organ check is not sure.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

from src.models.gate.classify import classify

logger = logging.getLogger("SmartLiva.GatekeeperHarness")


ORGAN_NAMES_TH: Dict[str, str] = {
    "aorta": "หลอดเลือดแดงใหญ่ (Aorta)",
    "gallbladder": "ถุงน้ำดี (Gallbladder)",
    "kidney": "ไต (Kidney)",
    "ovary": "รังไข่ (Ovary)",
    "pancreas": "ตับอ่อน (Pancreas)",
    "pelvis": "อุ้งเชิงกราน (Pelvis)",
    "spleen": "ม้าม (Spleen)",
    "outside": "อวัยวะนอกกลุ่มช่องท้อง เช่น หัวใจ ไทรอยด์ เต้านม หรือทารกในครรภ์",
}


class GatekeeperVerdict:
    def __init__(
        self,
        is_liver: bool,
        verdict: str,
        detected_organ: str,
        confidence: Optional[float],
        quality: str,
        rejection_reason: Optional[str] = None,
        top3: Optional[List[Tuple[str, float]]] = None,
        warnings: Optional[List[str]] = None,
    ):
        self.is_liver = is_liver
        self.verdict = verdict
        self.detected_organ = detected_organ
        self.confidence = confidence
        self.quality = quality
        self.rejection_reason = rejection_reason
        self.top3 = top3 or []
        self.warnings = warnings or []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_liver": self.is_liver,
            "verdict": self.verdict,
            "detected_organ": self.detected_organ,
            "confidence": self.confidence,
            "quality": self.quality,
            "rejection_reason": self.rejection_reason,
            "top3": self.top3,
            "warnings": self.warnings,
        }


def run_organ_gatekeeper_harness(
    img: Union[np.ndarray, Image.Image, str],
) -> GatekeeperVerdict:
    """Quality check, then the organ check."""
    try:
        gate_res = classify(img)
        
        is_liver_us = bool(gate_res.get("is_liver_us", False))
        verdict = gate_res.get("verdict", "UNCERTAIN")
        organ = gate_res.get("organ", "unknown")
        conf = gate_res.get("confidence")
        quality = gate_res.get("quality", "ACCEPT")
        top3 = gate_res.get("top3", [])
        reasons = gate_res.get("reasons", [])

        # If quality gate rejected the image
        if quality == "REJECT":
            reason_str = ", ".join(reasons) if reasons else "Physics quality envelope failed"
            return GatekeeperVerdict(
                is_liver=False,
                verdict="REJECT_NOT_ULTRASOUND",
                detected_organ="Non-Ultrasound / Poor Quality",
                confidence=conf,
                quality=quality,
                rejection_reason=f"⛔ ภาพที่อัปโหลดไม่ผ่านเกณฑ์มาตรฐานฟิสิกส์คลื่นเสียง B-mode: {reason_str}",
                top3=top3,
                warnings=[reason_str],
            )

        # If organ classification failed or abstained
        if verdict == "UNCERTAIN":
            return GatekeeperVerdict(
                is_liver=False,
                verdict="UNCERTAIN_ORGAN",
                detected_organ=organ,
                confidence=conf,
                quality=quality,
                rejection_reason="⚠️ ระบบไม่มั่นใจว่าเป็นภาพอัลตราซาวด์ตับ โปรดตรวจสอบมุมมองภาพ",
                top3=top3,
                warnings=["Uncertain organ classification"],
            )

        # If classified as another organ
        if not is_liver_us or verdict != "liver":
            organ_th = ORGAN_NAMES_TH.get(organ, organ)
            conf_str = f"{conf * 100:.1f}%" if conf is not None else "-"
            return GatekeeperVerdict(
                is_liver=False,
                verdict=f"NON_LIVER_{organ.upper()}",
                detected_organ=organ_th,
                confidence=conf,
                quality=quality,
                rejection_reason=f"⛔ ภาพที่อัปโหลดไม่ใช่ภาพอัลตราซาวด์ตับ: ระบบตรวจพบว่าเป็น '{organ_th}' (ความมั่นใจ {conf_str}) จึงระงับการวิเคราะห์โรคตับเพื่อความปลอดภัยของผู้ป่วย",
                top3=top3,
                warnings=[f"Detected {organ} instead of liver"],
            )

        # Valid liver ultrasound
        return GatekeeperVerdict(
            is_liver=True,
            verdict="liver",
            detected_organ="Liver",
            confidence=conf,
            quality=quality,
            rejection_reason=None,
            top3=top3,
            warnings=[],
        )

    except Exception as err:
        logger.error(f"Gatekeeper harness execution failed: {err}")
        return GatekeeperVerdict(
            is_liver=False,
            verdict="GATEKEEPER_ERROR",
            detected_organ="Error",
            confidence=None,
            quality="ERROR",
            rejection_reason=f"เกิดข้อผิดพลาดในการตรวจสอบภาพ: {err}",
            top3=[],
            warnings=[str(err)],
        )
