"""Receives images that a PACS sends (DICOM C-STORE) and lists them for the first screen.

Off unless ``python app.py --pacs-port 11112``. Nothing from the DICOM header is kept: the
picture is decoded, the parts where scanners print names are blacked out, and only that
picture is saved. Names printed inside the picture can remain, so each one has to be checked.
AE titles are names, not passwords, so use it only inside a closed network.
"""

import datetime
import hashlib
import hmac
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pynetdicom import AE, evt
from pynetdicom.sop_class import UltrasoundImageStorage, UltrasoundMultiFrameImageStorage, Verification
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEGBaseline8Bit, RLELossless

from src.config import BASE_DIR
from src.dicom import mask_burned_in_annotations, parse_dicom

logger = logging.getLogger("SmartLiva.PACS")
logging.getLogger("pynetdicom").setLevel(logging.WARNING)  # its INFO lines are long and may quote headers

INBOX = BASE_DIR / "data" / "inbox"
KEEP = 200  # oldest go first; the originals stay in the PACS
AE_TITLE = "SMARTLIVA"
SYNTAXES = [ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEGBaseline8Bit, RLELossless]

router = APIRouter(prefix="/api/v1/inbox", tags=["PACS"])


def _code(uid: str) -> str:
    """The same exam gets the same code. It cannot be traced back without this machine's key."""
    return hmac.new((INBOX / ".key").read_bytes(), uid.encode(), hashlib.sha256).hexdigest()


def _images() -> List[Path]:
    """Newest first. The name is time_exam_image.png."""
    return sorted(INBOX.glob("*_*_*.png"), reverse=True)


def store(event: evt.Event) -> int:
    """One image from the PACS. Returns the DICOM status it gets back."""
    try:
        ds = event.dataset
        ds.file_meta = event.file_meta
        exam, image = _code(str(ds.StudyInstanceUID))[:8].upper(), _code(str(ds.SOPInstanceUID))[:16]
        if any(INBOX.glob(f"*_{image}.png")):
            return 0x0000  # sent twice
        bgr, meta = parse_dicom(ds)
        picture, _ = mask_burned_in_annotations(bgr, meta.scan_region)
        ok, png = cv2.imencode(".png", picture)
        if not ok:
            raise ValueError("PNG")
        name = f"{datetime.datetime.now():%Y%m%dT%H%M%S%f}_{exam}_{image}.png"
        # Written under another name first, so the screen never lists half a picture.
        part = INBOX / f"{name}.part"
        part.write_bytes(png.tobytes())
        part.rename(INBOX / name)
        for old in _images()[KEEP:]:
            old.unlink(missing_ok=True)
        logger.info("Received an image from %s, exam %s", event.assoc.requestor.ae_title, exam)
        return 0x0000
    except Exception as err:
        # The reason may quote patient tags, so only its type is logged.
        logger.error("An image from the PACS could not be read: %s", type(err).__name__)
        return 0xC000


def start(host: str, port: int, allowed: Optional[List[str]] = None) -> Any:
    """Listen in the background. ``allowed``: AE titles that may send; empty means any."""
    INBOX.mkdir(parents=True, exist_ok=True)
    INBOX.chmod(0o700)
    key = INBOX / ".key"
    if not key.exists():
        with open(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(os.urandom(32))
    ae = AE(ae_title=AE_TITLE)
    ae.require_called_aet = True
    ae.require_calling_aet = allowed or []
    ae.add_supported_context(Verification)
    for kind in (UltrasoundImageStorage, UltrasoundMultiFrameImageStorage):
        ae.add_supported_context(kind, SYNTAXES)
    return ae.start_server((host, port), block=False, evt_handlers=[(evt.EVT_C_STORE, store), (evt.EVT_C_ECHO, lambda _: 0x0000)])


@router.get("")
def list_images() -> List[Dict[str, str]]:
    found = [p.stem.split("_") for p in _images()[:12]]
    return [{"id": image, "exam": exam, "received": datetime.datetime.strptime(at, "%Y%m%dT%H%M%S%f").astimezone().isoformat()} for at, exam, image in found]


@router.get("/{image}")
def one_image(image: str) -> FileResponse:
    for p in _images():
        if p.stem.rpartition("_")[2] == image:
            return FileResponse(p, media_type="image/png")
    raise HTTPException(status_code=404, detail="Not in the inbox")
