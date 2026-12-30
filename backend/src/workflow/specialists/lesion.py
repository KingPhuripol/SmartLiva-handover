"""Focal lesion reader: RF-DETR-S, 8-bit, run with ONNX Runtime. A second model draws an outline inside each box.

The cut-off and the measured results are in weights/app/lesion_rfdetr_s.json.
"""

import json
import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.config import LESION_CLASSES, LESION_WEIGHTS_PATH
from src.lang import t
from src.models.segmentation.lesion_outline import outline
from src.onnx_model import normalize, session

logger = logging.getLogger("SmartLiva.Specialists.Lesion")


@lru_cache(maxsize=1)
def _cutoff() -> float:
    return float(json.loads(LESION_WEIGHTS_PATH.with_suffix(".json").read_text(encoding="utf-8"))["cutoff"])


def predict(img: Image.Image) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every candidate as corner boxes in 0..1, its best class, and that class's score."""
    x = normalize(np.asarray(img.convert("RGB").resize((512, 512), Image.BILINEAR)))
    dets, logits = session(LESION_WEIGHTS_PATH).run(None, {"input": x})[:2]
    c, half = dets[0, :, :2], dets[0, :, 2:] / 2
    scores = 1 / (1 + np.exp(-logits[0, :, : len(LESION_CLASSES)]))
    return np.clip(np.hstack([c - half, c + half]), 0, 1), scores.argmax(1), scores.max(1)


def select(boxes: np.ndarray, scores: np.ndarray, cutoff: float) -> np.ndarray:
    """Indexes at or above the cut-off, best first. Of two boxes on the same spot, only the better one stays."""
    keep = np.flatnonzero(scores >= cutoff)
    if not len(keep):
        return keep
    xywh = np.hstack([boxes[keep, :2], boxes[keep, 2:] - boxes[keep, :2]])
    return keep[np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores[keep].tolist(), 0.0, 0.7), int).ravel()]


def liver_area(mask: np.ndarray) -> np.ndarray:
    """The outline with its dents filled, so a lesion at a badly drawn edge still counts as inside. No outline: the whole image."""
    if mask.mean() < 0.03:
        return np.ones_like(mask)
    parts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.fillPoly(np.zeros_like(mask), [cv2.convexHull(np.concatenate(parts))], 1)


def _touches(mask: np.ndarray, box: np.ndarray) -> bool:
    """Centre inside the liver, or at least a quarter of the box."""
    h, w = mask.shape
    x1, y1, x2, y2 = (box * [w, h, w, h]).astype(int)
    patch = mask[y1 : y2 + 1, x1 : x2 + 1]
    return bool(mask[min((y1 + y2) // 2, h - 1), min((x1 + x2) // 2, w - 1)] == 1 or (patch == 1).mean() >= 0.25)


def _outline(img: Image.Image, box: np.ndarray) -> Optional[List[List[float]]]:
    """Without an outline the box is still a finding, so a failure here only leaves the box."""
    try:
        return outline(np.asarray(img.convert("RGB")), box * np.tile(img.size, 2))
    except Exception:
        logger.exception("Lesion outline failed, showing the box only")
        return None


def evaluate_lesions(img: Image.Image, mask: np.ndarray) -> Dict[str, Any]:
    if not LESION_WEIGHTS_PATH.exists():
        return {"error": t("ไม่พบไฟล์โมเดลรอยโรค จึงหารอยโรคไม่ได้", "The lesion model is missing, so lesions cannot be found")}
    try:
        boxes, classes, scores = predict(img)
        area = liver_area(mask)
        inside = np.array([_touches(area, b) for b in boxes])
        # Before overlaps are removed, so a box outside the liver cannot take the place of one inside.
        picked = select(boxes, scores * inside, _cutoff())
        dropped = len(select(boxes, scores * ~inside, _cutoff()))
    except Exception as err:
        logger.exception("Lesion reader failed")
        return {"error": f"{t('หารอยโรคไม่สำเร็จ', 'Lesion reading failed')}: {err}"}

    findings, regions = [], []
    for n, i in enumerate(picked, 1):
        label, score = LESION_CLASSES[int(classes[i])], round(float(scores[i]), 4)
        x1, y1, x2, y2 = (round(float(v), 4) for v in boxes[i])
        region = f"les-region-{n:02d}"
        findings.append({"findingId": f"les-{n:02d}", "label": label, "confidence": score, "regionId": region})
        regions.append(
            {"regionId": region, "shape": "box", "points": [[x1, y1], [x2, y2]], "label": label, "confidence": score, "source": "lesion"}
        )
        if line := _outline(img, boxes[i]):
            # The screen draws this in place of the box that has the same id.
            regions.append({**regions[-1], "regionId": f"{region}-contour", "shape": "polygon", "points": line})

    if not findings:
        rationale = t("ไม่มีตำแหน่งใดในตับผ่านจุดตัดของโมเดล ซึ่งไม่ได้แปลว่าไม่มีรอยโรค", "Nothing in the liver passed the model's cut-off. This does not mean there is no lesion")
    else:
        rationale = t(
            f"วงไว้ {len(findings)} ตำแหน่งจากภาพเดียว ควรดูร่วมกับภาพมุมอื่นก่อนสรุป",
            f"{len(findings)} marked from one image. Look at other views before concluding",
        )
    # Always said: the outline can be wrong, and then a real lesion is dropped.
    if dropped:
        rationale += t(
            f" ตัดออก {dropped} ตำแหน่งที่อยู่นอกขอบเขตตับ เช่น ไตหรือถุงน้ำดี ถ้าวงตับไม่ครบ ควรดูภาพเองอีกครั้ง",
            f". {dropped} left out because they are outside the liver outline, for example in the kidney or gallbladder. If the outline misses part of the liver, look at the image again yourself",
        )
    return {
        "findings": findings,
        "regions": regions,
        "confidence": max((f["confidence"] for f in findings), default=None),
        "rationale": rationale,
    }
