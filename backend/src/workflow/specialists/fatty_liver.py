"""Fat grade S0-S3 (experimental): DINOv3-L and the early layers of DINOv3-S with a linear head, run with ONNX Runtime.

Reads the tissue inside the liver outline, plus one summary of the whole scan.
One score, three cut-offs. Trained on 55 biopsied patients and 346 reader-labelled images.
Cut-offs, results and limits: weights/app/fat_dinov3l.json.
"""

import json
from bisect import bisect_right
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from src.config import FAT_WEIGHTS_PATH
from src.lang import t
from src.onnx_model import session

GRADES = ("S0", "S1", "S2", "S3")
MEANING = {"S0": ("ไขมันต่ำกว่า 5%", "fat below 5%"), "S1": ("ไขมัน 5–33%", "fat 5–33%"), "S2": ("ไขมัน 34–66%", "fat 34–66%"), "S3": ("ไขมันมากกว่า 66%", "fat above 66%")}


def preprocess(gray: np.ndarray) -> np.ndarray:
    """The crop used in training. It cuts off most of the text around the scan."""
    h, w = gray.shape
    crop = gray[int(0.12 * h) : int(0.95 * h), int(0.08 * w) : int(0.92 * w)]
    return cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)[None, None]


def liver_weights(liver: np.ndarray) -> Tuple[np.ndarray, bool]:
    """How much of each 16x16 patch is liver, for the same crop. Too little liver: every patch counts the same."""
    w = preprocess(liver.astype(np.float32))[0, 0]
    w = cv2.resize(w, (16, 16), interpolation=cv2.INTER_AREA)
    found = bool(w.mean() >= 0.03)
    return (w if found else np.ones_like(w))[None, None], found


def evaluate_steatosis(gray: np.ndarray, liver: np.ndarray) -> Dict[str, Any]:
    """``liver``: 1 inside the liver outline, 0 outside, same size as ``gray``."""
    card = FAT_WEIGHTS_PATH.with_suffix(".json")
    cuts = json.loads(card.read_text(encoding="utf-8")).get("grade_cuts", []) if card.exists() else []
    if not FAT_WEIGHTS_PATH.exists() or len(cuts) != 3 or cuts != sorted(cuts):
        return {"error": t("ไม่พบไฟล์โมเดลไขมันของรุ่นนี้ จึงประเมินไขมันไม่ได้", "The fat model of this version is missing, so fat cannot be assessed")}
    weights, found = liver_weights(liver)
    score = float(session(FAT_WEIGHTS_PATH).run(None, {"image": preprocess(gray), "liver": weights})[0][0])
    grade = GRADES[bisect_right(cuts, score)]
    limits = " / ".join(f"{c:.2f}" for c in cuts)
    return {
        "value": grade,
        "headline": f"{t('น่าจะ', 'Likely')} {grade}",
        "score": round(score, 3),
        "rationale": t(
            f"{MEANING[grade][0]} {'เน้นเนื้อตับในวง' if found else 'หาวงตับไม่เจอ จึงดูทั้งภาพ'} (คะแนน {score:+.2f} จุดแบ่งระดับ {limits}) ระดับอาจคลาดได้หนึ่งขั้นหรือมากกว่า",
            f"{MEANING[grade][1].capitalize()}, {'from the liver inside the outline' if found else 'from the whole image because no liver outline was found'} (score {score:+.2f}, cut-offs {limits}). The grade can be off by one step or more",
        ),
    }
