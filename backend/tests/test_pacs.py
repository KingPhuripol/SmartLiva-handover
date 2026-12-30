"""A simulated PACS sends images over the real DICOM network protocol."""

import io

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGBaseline8Bit, generate_uid
from pynetdicom import AE
from pynetdicom.sop_class import SecondaryCaptureImageStorage, UltrasoundImageStorage, UltrasoundMultiFrameImageStorage, Verification

from src import pacs
from src.api.server import app
from test_server import SCAN, dicom

client = TestClient(app)


@pytest.fixture
def receiver(tmp_path, monkeypatch):
    monkeypatch.setattr(pacs, "INBOX", tmp_path / "inbox")
    server = pacs.start("127.0.0.1", 0, ["TEST_PACS"])
    yield server.server_address[1]
    server.shutdown()


def image(study="1.2.3"):
    ds = pydicom.dcmread(io.BytesIO(dicom(np.array(Image.open(SCAN).convert("RGB")))))
    ds.StudyInstanceUID = study
    ds.AccessionNumber, ds.InstitutionName = "ACC777", "Some Hospital"
    return ds


def connect(port, sender="TEST_PACS", to="SMARTLIVA", kind=UltrasoundImageStorage, syntax=None):
    ae = AE(ae_title=sender)
    ae.add_requested_context(Verification)
    ae.add_requested_context(kind, syntax) if syntax else ae.add_requested_context(kind)
    return ae.associate("127.0.0.1", port, ae_title=to)


def send(port, ds, **how):
    link = connect(port, **how)
    assert link.is_established
    status = link.send_c_store(ds).Status
    link.release()
    return status


def jpeg(ds, frames):
    ds.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
    ds.PhotometricInterpretation = "YBR_FULL_422"
    parts = []
    for f in frames:
        out = io.BytesIO()
        Image.fromarray(f).save(out, "JPEG", quality=95)
        parts.append(out.getvalue())
    ds.PixelData = encapsulate(parts)
    ds["PixelData"].is_undefined_length = True
    return ds


def test_an_image_arrives_without_anything_from_its_header(receiver):
    link = connect(receiver)
    assert link.send_c_echo().Status == 0
    link.release()
    ds = image()
    assert send(receiver, ds) == 0 and send(receiver, ds) == 0  # the second copy is not listed twice
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    assert send(receiver, ds) == 0

    listed = client.get("/api/v1/inbox").json()
    assert len(listed) == 2 and listed[0]["exam"] == listed[1]["exam"] and listed[0]["id"] != listed[1]["id"]
    r = client.get(f"/api/v1/inbox/{listed[0]['id']}")
    picture = np.array(Image.open(io.BytesIO(r.content)))
    assert r.status_code == 200 and picture.shape[:2] == (ds.Rows, ds.Columns)
    assert not picture[: int(ds.Rows * 0.12)].any() and picture.any()
    for f in pacs.INBOX.iterdir():
        kept = f.name.encode() + f.read_bytes()
        assert not any(x in kept for x in (b"Somchai", b"HN123", b"ACC777", b"Some Hospital", str(ds.SOPInstanceUID).encode()))


def test_a_compressed_colour_clip_keeps_its_colours(receiver):
    ds = image()
    frame = np.full((ds.Rows, ds.Columns, 3), 90, np.uint8)
    frame[200:300, 200:300] = (200, 40, 40)
    jpeg(ds, [np.zeros_like(frame), frame, np.zeros_like(frame)])  # the middle frame is the one kept
    ds.NumberOfFrames = 3
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = UltrasoundMultiFrameImageStorage
    assert send(receiver, ds, kind=UltrasoundMultiFrameImageStorage, syntax=JPEGBaseline8Bit) == 0
    r = client.get(f"/api/v1/inbox/{client.get('/api/v1/inbox').json()[0]['id']}")
    got = np.array(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(int)
    assert abs(got[150, 150] - 90).max() < 4 and abs(got[250, 250] - (200, 40, 40)).max() < 6


def test_the_scan_region_decides_what_is_blacked_out(receiver):
    ds = image()
    r = pydicom.Dataset()
    r.RegionSpatialFormat = r.RegionDataType = 1
    r.RegionLocationMinX0, r.RegionLocationMinY0 = 60, 40
    r.RegionLocationMaxX1, r.RegionLocationMaxY1 = ds.Columns - 61, ds.Rows - 1
    ds.PixelData = np.full((ds.Rows, ds.Columns, 3), 90, np.uint8).tobytes()
    for top, expected in ((40, 40), (0, int(ds.Rows * 0.12))):  # a region with no banner above it is not trusted
        r.RegionLocationMinY0 = top
        ds.SequenceOfUltrasoundRegions = [r]
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        assert send(receiver, ds) == 0
        got = client.get(f"/api/v1/inbox/{client.get('/api/v1/inbox').json()[0]['id']}").content
        got = np.array(Image.open(io.BytesIO(got)))
        assert not got[:expected].any() and got[expected, ds.Columns // 2].all()
        assert got[ds.Rows // 2, 0].any() == (top == 0)


def test_strangers_and_other_kinds_of_image_are_refused(receiver):
    assert not connect(receiver, sender="STRANGER").is_established
    assert not connect(receiver, to="SOMEONE").is_established
    link = connect(receiver, kind=SecondaryCaptureImageStorage)
    assert not any(c.abstract_syntax == SecondaryCaptureImageStorage for c in link.accepted_contexts)
    link.release()


def test_a_broken_image_is_refused_and_the_next_one_still_arrives(receiver):
    bad = image()
    bad.PixelData = b"\0\0"
    assert send(receiver, bad) == 0xC000 and client.get("/api/v1/inbox").json() == []
    huge = image()
    huge.Rows = huge.Columns = 60000
    assert send(receiver, huge) == 0xC000
    assert send(receiver, image()) == 0 and len(client.get("/api/v1/inbox").json()) == 1


def test_only_the_newest_images_are_kept(receiver, monkeypatch):
    monkeypatch.setattr(pacs, "KEEP", 2)
    for _ in range(4):
        ds = image()
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        assert send(receiver, ds) == 0
    assert len(client.get("/api/v1/inbox").json()) == 2


def test_the_inbox_serves_only_its_own_images(receiver):
    assert send(receiver, image()) == 0
    key = (pacs.INBOX / ".key").read_bytes()
    assert client.get("/api/v1/inbox/.key").status_code == 404
    for name in (".key", "..%2finbox%2f.key", "nothing"):
        r = client.get(f"/api/v1/inbox/{name}")  # a path with a slash gets the web page instead
        assert key not in r.content and not r.headers["content-type"].startswith("image")
