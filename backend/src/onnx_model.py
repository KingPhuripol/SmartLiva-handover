"""One ONNX Runtime session per model file, on the CPU, shared by all requests."""

import hashlib
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Dict, Tuple

import numpy as np
import onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@lru_cache(maxsize=None)
def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    # Waiting threads sleep, so they do not take the processor from another model or user.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


_recent: Dict[Tuple[Path, Tuple[int, ...], bytes], np.ndarray] = {}
_lock = Lock()


def run_once(path: Path, x: np.ndarray) -> np.ndarray:
    """First output for one image. The last 32 are kept, because every reader repeats the organ check and the liver outline."""
    key = (path, x.shape, hashlib.sha256(x.tobytes()).digest())
    with _lock:
        out = _recent.get(key)
    if out is None:
        out = session(path).run(None, {"image": x})[0]
        out.flags.writeable = False  # shared between requests
        with _lock:
            _recent[key] = out
            if len(_recent) > 32:
                del _recent[next(iter(_recent))]
    return out


def normalize(rgb: np.ndarray) -> np.ndarray:
    """Height x width x 3 in 0..255 to a batch of one, with ImageNet scaling."""
    return ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
