"""Plays the part of a PACS: sends a picture to SmartLiva as a DICOM ultrasound image.

    python app.py --pacs-port 11112
    python scripts/pacs_send.py frontend/public/scans/drawn-plain.jpg

The patient name and number in the file are made up, to show that they are not kept.
"""

import argparse

import numpy as np
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from pynetdicom import AE
from pynetdicom.sop_class import UltrasoundImageStorage, Verification

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("images", nargs="+", help="JPG or PNG files, sent as one exam")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=11112)
parser.add_argument("--from", dest="sender", default="TEST_PACS", metavar="AE")
args = parser.parse_args()

ae = AE(ae_title=args.sender)
ae.add_requested_context(Verification)
ae.add_requested_context(UltrasoundImageStorage, ExplicitVRLittleEndian)
link = ae.associate(args.host, args.port, ae_title="SMARTLIVA")
if not link.is_established:
    raise SystemExit("No connection. Is the app running with --pacs-port, and may this AE title send?")
print("C-ECHO", "ok" if link.send_c_echo().get("Status") == 0 else "failed")
exam, failed = generate_uid(), 0
for path in args.images:
    pixels = np.array(Image.open(path).convert("RGB"))
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID, ds.SOPInstanceUID = UltrasoundImageStorage, generate_uid()
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.Modality = exam, generate_uid(), "US"
    ds.PatientName, ds.PatientID = "Test^Patient", "TEST001"
    ds.Rows, ds.Columns = pixels.shape[:2]
    ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit, ds.PixelRepresentation, ds.PixelData = 7, 0, pixels.tobytes()
    ok = link.send_c_store(ds).get("Status") == 0
    failed += not ok
    print("C-STORE", path, "ok" if ok else "failed")
link.release()
raise SystemExit(bool(failed))
