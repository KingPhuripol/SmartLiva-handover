"""Paths and class names."""

import os
from pathlib import Path
from typing import Dict

BASE_DIR: Path = Path(__file__).resolve().parents[2]

WEIGHTS_DIR: Path = Path(os.getenv("SMARTLIVA_WEIGHTS", BASE_DIR / "weights" / "app"))
ORGAN_GATE_PATH: Path = WEIGHTS_DIR / "organ_gate.onnx"
LIVER_OUTLINE_PATH: Path = WEIGHTS_DIR / "liver_outline.onnx"
VIEW_PATH: Path = WEIGHTS_DIR / "view.onnx"
FAT_WEIGHTS_PATH: Path = WEIGHTS_DIR / "fat_dinov3l.onnx"
LESION_WEIGHTS_PATH: Path = WEIGHTS_DIR / "lesion_rfdetr_s.onnx"
LESION_OUTLINE_PATH: Path = WEIGHTS_DIR / "lesion_outline.onnx"
MODELS: Dict[str, Path] = {
    "organ_gate": ORGAN_GATE_PATH,
    "liver_outline": LIVER_OUTLINE_PATH,
    "view": VIEW_PATH,
    "fat": FAT_WEIGHTS_PATH,
    "lesion": LESION_WEIGHTS_PATH,
    "lesion_outline": LESION_OUTLINE_PATH,
}

FLYWHEEL_DIR: Path = BASE_DIR / "data" / "flywheel"
FLYWHEEL_DB_PATH: Path = FLYWHEEL_DIR / "flywheel.db"
STATIC_DIR: Path = BASE_DIR / "public"  # built by `npm run build`

# The only lesion labels with outlines in an open dataset (Zenodo 7272660).
LESION_CLASSES: Dict[int, str] = {0: "Benign", 1: "Malignant"}
