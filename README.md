<div align="center">

<img src="frontend/public/smartliva-logo.png" alt="SmartLiva logo: a liver under an ultrasound beam" height="96">

# SmartLiva

### Liver ultrasound reading from one image to a report the physician confirms

*The system drafts. The physician decides.*

![Research use only](https://img.shields.io/badge/research%20use%20only-not%20a%20diagnostic%20device-0B4FA8)
![React 19](https://img.shields.io/badge/React-19-20232a?logo=react)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-on%20the%20CPU-005CED?logo=onnx&logoColor=white)
![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)

KMUTT

<img src="docs/review.png" alt="SmartLiva review screen: the scan with outlines on the left, findings with agree and correct buttons on the right" width="860">

</div>

> [!IMPORTANT]
> **Real:** the workflow from image to confirmed report, the organ check, the liver outline, the readers and the physician's corrections.
>
> **Demo:** every scan in this repository is drawn by computer. None is a patient image, so the findings on them mean nothing clinically. SmartLiva is not a diagnostic device and has not been through a clinical study.

> [!NOTE]
> **ผู้รับช่วงต่อ เริ่มอ่านที่ [docs/handover](docs/handover/README.md) (ภาษาไทย):** ข้อมูลมาจากไหน ใช้โมเดลและเทคนิคอะไร ผลเทียบเป้าหมายทีละข้อ และอะไรที่ยังขาด

## Contents

[Why it matters](#why-it-matters) · [Run it](#run-it) · [Workflow](#workflow) · [Screens](#screens) · [Architecture](#architecture) · [Real vs demo](#real-vs-demo) · [Results](#results) · [Limits](#limits) · [Data](#data) · [Develop](#develop) · [Team](#team) · [Image credits](#image-credits) · [License](#license)

## Why it matters

Liver stiffness is usually measured with a dedicated device such as FibroScan. An ordinary B-mode ultrasound image needs no extra equipment. SmartLiva studies how much can be read from that one image, and puts every reading in front of a physician before it becomes a result.

## Run it

Needs Python 3.10 to 3.13 and Node 22 or later. No graphics card is needed.

The models (about 830 MB) are files of the [release](https://github.com/KingPhuripol/SmartLiva-handover/releases/tag/v3.12.0). The start script downloads them the first time:

```bash
git clone https://github.com/KingPhuripol/SmartLiva-handover.git && cd SmartLiva-handover
```

```bash
scripts/run.sh
```

Without git, Node or a build, download `SmartLiva-3.12.0.zip` from the release in a browser. It holds the code, the models and the built screens. Unpack it and run `scripts/run.sh` in the folder.

Open http://localhost:8000 and try a drawn scan, or add your own. If port 8000 is in use, run `scripts/run.sh --port 8010`. After the first run it works without internet, and images do not leave the machine.

The screens are in Thai and English. The button at the top right switches between them.

### Sign-in

There is no sign-in until the first user is added. After that everyone has to sign in, each saved review holds the user's name, and `data/audit.jsonl` records who asked for what:

```bash
python app.py --add-user NAME
```

Run it with the app's Python (`.venv/bin/python` after `scripts/run.sh`). The browser sends the password with every request, so put HTTPS in front before other computers use the app. Sign-in works in the built app, not with the Vite development server.

### Images from a PACS

The app can receive images over the DICOM network (C-STORE). It is off until a port is given:

```bash
python app.py --pacs-port 11112 --pacs-from HOSPITAL_PACS
```

The PACS sends to the AE title `SMARTLIVA`, and new images appear on the first screen within a few seconds. To try it without a PACS, start the app with `--pacs-port 11112` and send the drawn scans:

```bash
python scripts/pacs_send.py frontend/public/scans/drawn-plain.jpg
```

- **What is kept:** only the picture, in `data/inbox`, for the newest 200 images. Nothing from the DICOM header is saved. Images of one exam share a random-looking code.
- **Names printed on the picture:** everything outside the scan area is blacked out when the file says where that area is. If it does not, the top 12% and bottom 5% are, which can hide a little tissue and change a result. Text inside the scan area or at the sides can remain, so check each picture.
- **Limits:** ultrasound images only, uncompressed, JPEG or RLE. For a clip, the middle frame is kept. The app does not search a PACS or send results back.
- **Security:** AE titles are names, not passwords, and the transfer is not encrypted. Use it only inside a closed network.

With Docker (this command has not been tested):

```bash
docker compose run --rm -p 127.0.0.1:8000:8000 -p 11112:11112 smartliva python app.py --host 0.0.0.0 --pacs-port 11112 --pacs-from HOSPITAL_PACS
```

With Docker, download the models first: `scripts/get_models.sh && docker compose up --build`.

## Workflow

| Step | What happens | Status |
|---|---|---|
| Image | One B-mode image is added as JPG, PNG or DICOM, or sent by a PACS | Working. DICOM and PACS were tested with generated files and a simulated sender, not with a real scanner or a hospital PACS |
| Organ check | An image that is not a liver scan is stopped | Other organs from a new scanner still get through at times. The physician must confirm the organ |
| Liver outline | The liver is outlined on the image | Working |
| Scan view | One of seven standard views is named, or "not sure" | For information only. Often "not sure" on scanners it has not seen |
| Fibrosis | A risk group (low, intermediate, high) from a FibroScan value, or calculated from blood results and body size | Experimental. The image is not read: no open dataset gave a model that works on a second scanner |
| Liver fat | A likely grade, S0 to S3 | Experimental. The exact grade is right about half the time |
| Focal lesions | Suspected lesions are outlined and marked benign or malignant | Working. Still gives false alarms, and misses some lesions. The outline is not a measurement |
| Fluke and bile duct cancer risk | Risk factors in the history, signs the physician ticked and blood results are listed | A list, not a score, and not read from the image. Never tested on patients |
| First reading | The physician reads fat, lesions and fibrosis before the system's answers are shown | Working. It can be skipped, and the saved review says so |
| Review | The physician agrees with or corrects each finding | Working. Required before saving |
| Report | A draft is written for the physician to edit | Working, from a fixed template. No language model |

## Screens

The pictures show the Thai screens. All scans are computer-drawn.

| Web | |
|---|---|
| ![Upload](docs/upload.png)<br>Add an image | ![Reading](docs/reading.png)<br>The image is checked and read step by step |

## Architecture

```mermaid
flowchart LR
  IMG["Ultrasound image"] --> WEB["Web app"]
  WEB --> API["FastAPI"]
  API --> GATE{"Quality and<br/>organ check"}
  GATE -- not a liver scan --> STOP["Stop"]
  GATE -- liver --> OUT["Liver outline"]
  GATE -- liver --> VIEW["Scan view"]
  OUT --> FAT["Liver fat"]
  OUT --> LES["Focal lesions"]
  HX["History and<br/>blood results"] --> FLUKE["Fluke risk factors"]
  HX --> FIB["Fibrosis risk group"]
  FAT & LES & FLUKE & FIB & VIEW --> REV["Physician review"]
  REV --> REP["Report"]
```

## Real vs demo

| Item | Real | Demo or simulated |
|---|---|---|
| Upload, reading, review, report | Working software | |
| Findings on screen | Output of the real models | Run on a drawn scan on this page |
| A reader that cannot answer | The screen says "not assessed" and never fills in a normal result | |
| Where it runs | On one computer, on the CPU, without internet | |

## Results

Internal results on retrospective data. None of them is a clinical performance claim. [MODEL_CARD.md](MODEL_CARD.md) describes each model and where it fails, and [`results/`](results) has the full numbers.

| Result | Number | Read it with |
|---|---|---|
| Liver outline | Dice 0.946 in the main source, 0.86 on another hospital's images when they were left out of training, 0.80 on a Polish scanner | The Polish reference (12 people) was drawn by an AI assistant, not a doctor |
| Liver position | mAP 0.989 at IoU 0.5 in the main source, 0.92 and 0.95 at another hospital when it was left out of training | The box is drawn around the liver outline |
| Organ check | accepts 86% of liver images collected by a second radiologist and 90% from South Korea, lets 1.4% of other organs through | The 1.4% comes from the same hospital as part of the training images. On collections it had not seen, 9% of other organs got through on average |
| Scan view, seven views | right in 90 to 92% of images, 96% when it gives an answer | 725 healthy people from the same Chinese source as training. Accuracy on other scanners is unknown |
| Lesions at another hospital | flags 86% of images with HCC and 78% with hemangioma, after boxes outside the liver are dropped | 1,200 public images from South Korea, which also helped choose the model |
| Images flagged where no lesion is expected | 8% | 165 images of 55 people in Poland, which also set the cut-off and the filter. Nobody checked those people for lesions |
| Malignant or benign | AUROC 0.84 cross-validated, 0.76 at another hospital | Do not read it as a diagnosis |
| Liver fat, grade S0 to S3 from one image | AUROC 0.87 to 0.93 at the three cut-offs, exact grade 58%, within one grade 93% | Experimental. 55 biopsied patients in Poland, one scanner, also used to pick the recipe |
| Fibrosis from blood results and body size, not the image | AUROC 0.80, 0.82 and 0.85 at the F2, F3 and F4 stiffness cut-offs. FIB-4 on the same people: 0.60, 0.63 and 0.67 | 4,889 people in the US, against FibroScan and not biopsy. BMI alone gives 0.72 to 0.76. With BMI under 25 it missed 29 of 43 people with stiff livers |
| Fibrosis from the image | no model | AUROC about 0.50 across scanners, so it was left out |

## Limits

- No image from Thailand was used for training or testing.
- The fat grade can be off by one step or more. Mild fat is often read as none.
- It cannot tell HCC, CCA, cysts or other lesion types apart.
- The fibrosis group was never tested on Thai patients. It gives no answer for people with hepatitis B, because the survey had too few of them, unless a FibroScan value is entered.
- The organ check can stop real liver scans from a scanner it has not seen, and it can let other organs through. A kind of organ it never saw in training got through 16% of the time on average, and the heart 60%. A person must confirm that the image shows the liver.
- It names the right organ in 86% of abdominal images. It mixes up ovary and pelvis most often.
- It has not been compared with physicians in a clinical study.
- It has not been tested prospectively on other hospitals and scanners.
- One image takes about 1 second on a Mac laptop with one user, about 3 seconds when 4 people send an image at the same moment, and 5.1 to 5.5 seconds with 8. On 16 cores of a server, 8 people at once took under 2 seconds. It is slower when the computer is busy with other work: an earlier version took 4 seconds alone and about 20 with 8. Nothing failed in either test.
- It reads one image at a time, while a real exam uses many views.

## Data

**Every model was trained only on public datasets under CC BY 4.0 or Apache 2.0.** [DATA.md](DATA.md) (Thai) lists each source, licence, method and result, and the datasets that were left out and why. [docs/PUBLIC_DATASETS.md](docs/PUBLIC_DATASETS.md) (Thai) lists the public liver ultrasound datasets we found. This repository holds no scans, image lists or per-patient results.

| Model | Trained on |
|---|---|
| Liver outline | [LUS-7Seg](https://doi.org/10.17632/cwc37g672d.1) and [Zenodo 7272660](https://doi.org/10.5281/zenodo.7272660), China, and liver images from four more public sets that an earlier model outlined |
| Scan view | LUS-7Seg |
| Organ check | [Karim abdominal ultrasound](https://doi.org/10.54718/LZXF6315), Bangladesh, and liver and other-organ images from nine more public sets, listed in [DATA.md](DATA.md) |
| Lesions | [Annotated Ultrasound Liver images](https://doi.org/10.5281/zenodo.7272660), China, and 600 healthy people from LUS-7Seg |
| Fat | [B-mode fatty liver](https://doi.org/10.5281/zenodo.1009146), Poland, and [FOCUS-7D](https://doi.org/10.5281/zenodo.21806452), China |

Reviews saved in the app, including the image, stay in `data/` on the machine running it.

## Develop

```bash
python3 -m pytest
cd frontend && npm run lint && npm run build
```

```text
app.py                 starts the API and serves the web app
backend/src/api        endpoints and the report template
backend/src/workflow   organ gate and the readers
backend/src/models     image quality, liver outline, preprocessing
backend/src/users.py   sign-in and the usage log
backend/src/pacs.py    receives images from a PACS
scripts/pacs_send.py   plays the part of a PACS, for testing
scripts/load_test.py   several users at the same time
sbom.json              software parts and licences, made by scripts/sbom.py
frontend/src           screens (React)
results/               measured numbers behind the tables above
training/              how each model was trained and tested
```

## Team

A team project at King Mongkut's University of Technology Thonburi (KMUTT).

## Image credits

All scans in this repository were drawn by computer for this demo.

## License

All rights reserved for the code and the trained weights. RF-DETR is Apache-2.0. The fat model contains Meta's DINOv3 backbone, under the [DINOv3 License](licenses/DINOv3-LICENSE.md).
