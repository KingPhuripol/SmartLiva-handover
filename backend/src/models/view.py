"""Which of the seven standard liver views an image shows. Information for the reader only: no disease model uses it.

The names, the "not sure" cut-off and the measured results are in weights/app/view.json.
"""

import json
from functools import lru_cache
from typing import Any, Dict

import numpy as np
from PIL import Image

from src.config import VIEW_PATH
from src.models.segmentation.seg_contour import fan_mask
from src.onnx_model import normalize, session

SIZE = 256


@lru_cache(maxsize=1)
def _card() -> Dict[str, Any]:
    return json.loads(VIEW_PATH.with_suffix(".json").read_text(encoding="utf-8"))


def clean(img: Image.Image) -> np.ndarray:
    """Grey, with the header and everything outside the ultrasound fan black: a probe-position icon would give the view away."""
    grey = np.asarray(img.convert("L")) * fan_mask(img)
    grey[: int(len(grey) * 0.12)] = 0
    return np.asarray(Image.fromarray(grey).resize((SIZE, SIZE), Image.BILINEAR))


def read_view(img: Image.Image) -> Dict[str, Any]:
    """The view's code, or None when the score is under the cut-off."""
    card = _card()
    x = normalize(np.repeat(clean(img)[..., None], 3, 2))
    p = session(VIEW_PATH).run(None, {"image": x})[0][0]
    best = int(p.argmax())
    return {"code": card["classes"][best] if p[best] >= card["cutoff"] else None, "score": round(float(p[best]), 3)}
