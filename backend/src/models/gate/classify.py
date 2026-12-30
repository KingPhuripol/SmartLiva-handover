"""Image quality check, then an organ classifier that answers UNCERTAIN when it is not sure.

The groups and the liver cut-off are in weights/app/organ_gate.json.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

from src.config import ORGAN_GATE_PATH
from src.models.gate import quality_gate
from src.onnx_model import normalize, run_once

ROUTE: Dict[str, str] = {"liver": "liver_disease", "kidney": "kidney_stone"}
CONF_MIN: float = 0.55
ENTROPY_MAX: float = 1.30


@lru_cache(maxsize=1)
def _card() -> Dict[str, Any]:
    return json.loads(ORGAN_GATE_PATH.with_suffix(".json").read_text(encoding="utf-8"))


def decide(p: np.ndarray, classes: List[str], liver_cut: float) -> str:
    """Name the organ, or UNCERTAIN. Liver has its own cut-off, set on images held out of training."""
    if p[classes.index("liver")] >= liver_cut:
        return "liver"
    organ, entropy = classes[int(p.argmax())], float(-(p * np.log(p + 1e-9)).sum())
    return organ if organ != "liver" and p.max() >= CONF_MIN and entropy <= ENTROPY_MAX else "UNCERTAIN"


def _probs(img: Image.Image) -> np.ndarray:
    gray = img.convert("L").convert("RGB").resize((224, 224), Image.BILINEAR)
    return run_once(ORGAN_GATE_PATH, normalize(np.asarray(gray)))[0]


def _ensure_pil(path_or_img: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(path_or_img, Image.Image):
        return path_or_img.convert("RGB")
    if isinstance(path_or_img, np.ndarray):
        if path_or_img.ndim == 2:
            return Image.fromarray(path_or_img).convert("RGB")
        return Image.fromarray(path_or_img).convert("RGB")
    return Image.open(str(path_or_img)).convert("RGB")


def classify(
    path_or_img: Union[str, Path, Image.Image, np.ndarray],
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Quality check, organ group, and "not sure"."""
    name = (
        filename
        or (Path(path_or_img).name if isinstance(path_or_img, (str, Path)) else "image.jpg")
    )

    # 1. Quality Assessment
    q = quality_gate.assess(path_or_img)
    if q["decision"] == "REJECT":
        v = "NOT_US" if any("physics" in r for r in q.get("reasons", [])) else "LOW_QUALITY"
        return {
            "path": name,
            "verdict": v,
            "is_liver_us": False,
            "confidence": None,
            "route": None,
            "quality": q["decision"],
            "q_score": q.get("quality"),
            "reasons": q.get("reasons"),
            "top3": [],
        }

    # 2. Organ Classification
    card = _card()
    classes = card["classes"]
    img_pil = _ensure_pil(path_or_img)
    p = _probs(img_pil)
    top = int(p.argmax())
    conf = float(p[top])
    ent = float(-(p * np.log(p + 1e-9)).sum())
    organ = classes[top]

    # 3. Abstain Logic
    verdict = decide(p, classes, card["liver_cut"])
    route = ROUTE.get(verdict)
    is_liver = verdict == "liver"
    if is_liver:
        organ, conf = verdict, float(p[classes.index("liver")])

    top3 = sorted(
        [(classes[i], round(float(p[i]), 3)) for i in p.argsort()[-3:][::-1]],
        key=lambda x: -x[1],
    )

    return {
        "path": name,
        "verdict": verdict,
        "is_liver_us": is_liver,
        "organ": organ,
        "confidence": round(conf, 4),
        "entropy": round(ent, 3),
        "route": route,
        "quality": q["decision"],
        "q_score": q.get("quality"),
        "reasons": q.get("reasons"),
        "top3": top3,
    }
