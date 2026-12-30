"""SmartLiva Medical De-identification & PDPA Compliance Engine.

Provides dual-layer de-identification for clinical ultrasound:
1. DICOM Metadata Tag Anonymization (stripping PHI according to DICOM PS 3.15 Annex E & Thai PDPA Sec 26).
2. Burned-in Text Pixel Masking (removing patient name, HN, DOB, and hospital watermarks burned onto the ultrasound frame).
"""

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np
import pydicom
from pydicom.dataset import FileDataset

logger = logging.getLogger("smartliva.dicom.anonymizer")

# DICOM Tags containing Direct or Indirect Identifiers (PHI) under PDPA & HIPAA
PHI_TAGS_TO_REMOVE: Set[Tuple[int, int]] = {
    (0x0010, 0x0010),  # Patient's Name
    (0x0010, 0x0020),  # Patient ID (HN)
    (0x0010, 0x0030),  # Patient's Birth Date
    (0x0010, 0x0032),  # Patient's Birth Time
    (0x0010, 0x0050),  # Patient's Insurance Plan Code Sequence
    (0x0010, 0x1000),  # Other Patient IDs
    (0x0010, 0x1001),  # Other Patient Names
    (0x0010, 0x1040),  # Patient's Address
    (0x0010, 0x1060),  # Patient's Mother's Birth Name
    (0x0010, 0x2154),  # Patient's Telephone Numbers
    (0x0008, 0x0050),  # Accession Number
    (0x0008, 0x0080),  # Institution Name (Hospital Name)
    (0x0008, 0x0081),  # Institution Address
    (0x0008, 0x0090),  # Referring Physician's Name
    (0x0008, 0x1048),  # Physician(s) of Record
    (0x0008, 0x1050),  # Performing Physician's Name
    (0x0008, 0x1060),  # Name of Physician(s) Reading Study
    (0x0008, 0x1070),  # Operators' Name
}


@dataclass
class AnonymizationReport:
    """Audit record of de-identification actions applied."""
    pseudo_study_id: str
    tags_cleared_count: int
    burned_in_header_masked: bool
    header_mask_height_px: int
    bottom_mask_height_px: int
    hash_seed: str


def generate_pseudo_id(original_id: str, salt: str = "SmartLiva_PDPA_2026") -> str:
    """Generate a reproducible, irreversible cryptographic pseudonym for a patient/study."""
    hasher = hashlib.sha256()
    hasher.update(salt.encode("utf-8"))
    hasher.update(original_id.encode("utf-8"))
    digest = hasher.hexdigest()[:12].upper()
    return f"SL-ANON-{digest}"


def anonymize_dicom_dataset(
    ds: FileDataset,
    pseudo_id: Optional[str] = None,
    salt: str = "SmartLiva_PDPA_2026",
) -> Tuple[FileDataset, AnonymizationReport]:
    """De-identify a DICOM FileDataset in-place to comply with Thai PDPA and HIPAA rules.

    Args:
        ds: pydicom FileDataset to anonymize.
        pseudo_id: Explicit pseudo ID (e.g. SL-ANON-A1B2C3D4). If None, generated from PatientID.
        salt: Secret salt for one-way hash pseudonymization.

    Returns:
        (anonymized_dataset, audit_report)
    """
    raw_pid = str(getattr(ds, "PatientID", "ANON"))
    if not pseudo_id:
        pseudo_id = generate_pseudo_id(raw_pid, salt=salt)

    cleared_count = 0

    # 1. Strip or replace Direct PHI Tags
    for tag in PHI_TAGS_TO_REMOVE:
        if tag in ds:
            del ds[tag]
            cleared_count += 1

    # 2. Inject Safe Pseudonyms
    ds.PatientName = pseudo_id
    ds.PatientID = pseudo_id
    ds.PatientBirthDate = "19000101"  # Standard anonymized placeholder date
    ds.InstitutionName = "CLINICAL_SHADOW_STUDY_SITE"

    report = AnonymizationReport(
        pseudo_study_id=pseudo_id,
        tags_cleared_count=cleared_count,
        burned_in_header_masked=False,
        header_mask_height_px=0,
        bottom_mask_height_px=0,
        hash_seed=salt,
    )
    return ds, report


def mask_burned_in_annotations(
    img_bgr: np.ndarray,
    region: Optional[Tuple[int, int, int, int]] = None,
    top_header_pct: float = 0.12,
    bottom_footer_pct: float = 0.05,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Black out where scanners print names, dates and settings.

    If the scanner says where the B-mode picture is (``DicomMetadata.scan_region``) and that
    leaves out a banner at the top, everything outside it goes black. Otherwise the top 12%
    and the bottom 5% do, which can hide a little tissue and can miss text at the sides.

    Returns:
        (sanitized_image_bgr, masking_audit_info)
    """
    h, w = img_bgr.shape[:2]
    x0, y0, x1, y1 = 0, int(h * top_header_pct), w, int(h * (1.0 - bottom_footer_pct))
    # A region that starts at the very top may include the banner, so it is not trusted.
    by_region = region is not None and region[1] >= 0.03 * h
    if by_region:
        x0, y0, x1, y1 = region
    sanitized = np.zeros_like(img_bgr)
    sanitized[y0:y1, x0:x1] = img_bgr[y0:y1, x0:x1]
    return sanitized, {
        "applied": True,
        "method": "scan region" if by_region else "strips",
        "image_shape": [h, w],
        "top_header_masked_px": y0,
        "bottom_footer_masked_px": h - y1,
        "masked_pixels_total": h * w - (y1 - y0) * (x1 - x0),
    }
