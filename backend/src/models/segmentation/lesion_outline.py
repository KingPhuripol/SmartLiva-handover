"""An outline inside each lesion box: U-Net with a ResNet-34 encoder, on a crop around the box.

It cannot find, move or remove a lesion. The results are in results/lesion_outline.json.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import LESION_OUTLINE_PATH
from src.onnx_model import session

SIZE = 256
MARGIN = 0.25


def window(box: np.ndarray) -> Tuple[float, float, float]:
    """Square around a pixel box, with a margin that shows the edge and some tissue outside it: left, top, side."""
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1, 8) * (1 + 2 * MARGIN)
    return (x1 + x2) / 2 - side / 2, (y1 + y2) / 2 - side / 2, side


def crop(img: np.ndarray, win: Tuple[float, float, float], flags: int = cv2.INTER_LINEAR) -> np.ndarray:
    left, top, side = win
    k = SIZE / side
    return cv2.warpAffine(img, np.array([[k, 0, -left * k], [0, k, -top * k]], np.float32), (SIZE, SIZE), flags=flags)


def model_input(grey: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The crop twice, and the box itself as the third channel."""
    win = window(box)
    x1, y1, x2, y2 = np.rint((np.asarray(box) - np.tile(win[:2], 2)) * SIZE / win[2]).astype(int)
    inside = np.zeros((SIZE, SIZE), np.uint8)
    inside[max(y1, 0) : y2, max(x1, 0) : x2] = 255
    tissue = crop(grey, win)
    return np.stack([tissue, tissue, inside])


def to_image(prob: np.ndarray, box: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    left, top, side = window(box)
    k = side / SIZE
    return cv2.warpAffine(prob, np.array([[k, 0, left], [0, k, top]], np.float32), shape[::-1]) > 0.5


def outline(rgb: np.ndarray, box: np.ndarray) -> Optional[List[List[float]]]:
    """The largest closed line inside a pixel box's surroundings, in 0..1. None when nothing is drawn."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x = model_input(grey, box)[None].astype(np.float32) / 255 - 0.5
    prob = session(LESION_OUTLINE_PATH).run(None, {"image": x})[0][0, 0]
    lines, _ = cv2.findContours(to_image(prob, box, grey.shape).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not lines:
        return None
    line = max(lines, key=cv2.contourArea)
    line = cv2.approxPolyDP(line, 0.003 * cv2.arcLength(line, True), True)[:, 0]
    if len(line) < 3:
        return None
    return np.round(line / [grey.shape[1], grey.shape[0]], 4).tolist()
