# Model card

SmartLiva 3.12.0, the open-data edition. 3.1.0 changed the lesion model, 3.2.0 the fat model, 3.3.0 the organ check, 3.4.0 the liver outline and the fat model, 3.5.0 the fat model again, 3.6.0 drops lesion boxes outside the liver, 3.7.0 adds the scan view, 3.8.0 an outline inside each lesion box, 3.9.0 and 3.10.0 change the app but no model, 3.11.0 adds a fibrosis risk group from blood results, and 3.12.0 only makes the app faster. The models and their answers are the same as in 3.11.0. Every model was trained only on datasets that are public under CC BY 4.0 or, for one set, Apache 2.0. The fibrosis group uses a US public health survey. Every other model reads one B-mode image, and all run on the CPU through ONNX Runtime. All results are retrospective. None is a clinical performance claim.

**Intended use:** research, and drafting a reading for a physician to check. **Not for:** diagnosis, screening without a physician, or ruling disease out.

Sources, licences and methods for all of them are in [DATA.md](DATA.md) (Thai). The training code is in [`training/`](training).

## Lesions: RF-DETR-S

- **Finds:** a focal lesion, named benign or malignant. It cannot name HCC, CCA, cyst or any other type, because no open dataset with those labels and positions was found.
- **Data:** [Zenodo 7272660](https://doi.org/10.5281/zenodo.7272660) (Xu et al., CC BY 4.0), China: 100 normal, 200 benign and 435 malignant images. New in 3.1.0: one image from each of 600 healthy people in [LUS-7Seg](https://doi.org/10.17632/cwc37g672d.1) (China, CC BY 4.0).
- **Cut-off:** set so that 80% of 165 images from 55 people in [Poland](https://doi.org/10.5281/zenodo.1009146) stay clear, before the filter below.
- **Liver filter, new in 3.6.0:** a box is dropped when its centre is outside the liver outline and less than a quarter of it is inside. Dents in the outline are filled first. If no outline is found, nothing is dropped. When boxes are dropped, the screen says how many.

| Images flagged, same model and cut-off | 3.6.0, with the filter | Without | Change |
|---|---|---|---|
| Poland, no lesion expected* | 8% (4 to 13) | 20% (11 to 30) | -12 points (-19 to -6) |
| South Korea, HCC* | 86% (82 to 90) | 88% (84 to 91) | -1.9 (-3.0 to -0.9) |
| South Korea, hemangioma* | 78% (74 to 81) | 79% (75 to 82) | -1.0 (-1.9 to -0.3) |
| USA, mostly HCC | 94% (91 to 96) | 95% (93 to 97) | -1.3 (-2.7 to -0.2) |

- **Real lesions lost:** 2 of 635 masses drawn in Zenodo 7272660 lie where the filter would drop them, 4 of 635 with an outline that never saw that set. Of the 24 images from South Korea and the USA that lost their only box, most had it on a kidney or the gallbladder. That was judged by eye by an AI assistant, not a doctor, and a few may be real lesions.
- **On a scanner the outline never saw:** with an outline trained on LUS-7Seg alone, Poland was again 8%, but HCC fell by 3.1 points instead of 1.9.
- **Kidneys it still boxes:** where the liver curves around the kidney, filling the dent takes the kidney in. 18 of the 43 boxes on the Polish images stay. Using the outline exactly as drawn would leave 8, but HCC would fall by 4.2 points, more than the 2 allowed before the test.
- **A kidney model was tried and not used:** a separate outline model trained on 860 FOCUS-7D kidney images (Dice 0.89 on the smaller collection when it was left out of training, 0.58 on the larger one). Dropping boxes on a kidney cut the Polish images flagged from 8% to 3%, but HCC in South Korea fell from 86% to 69%, because large tumours were drawn as kidneys. With the tumours of Zenodo 7272660 added as counter-examples it still fell to 80 or 81%, and American images fell from 94% to between 72 and 78%. Best boxes on measured American lesions fell from 53% to between 40 and 46%.
- **Not taken:** a lower cut-off that brings Poland back to 20% flagged would raise HCC to 92% and hemangioma to 91%, but would also flag 78% of the 100 normal Zenodo images, up from 35%.

Images flagged at other hospitals without the filter, with 95% confidence intervals:

| | 3.1.0 | 3.0.0 |
|---|---|---|
| South Korea, HCC, 620 images* | 88% (84 to 91) | 94% (90 to 96) |
| South Korea, hemangioma, 580 images* | 79% (75 to 82) | 92% (89 to 94) |
| USA, 468 B-mode images, mostly HCC | 95% (93 to 97) | 95% (92 to 97) |
| USA, 93 people, at least one image | 99% (97 to 100) | 100% (100 to 100) |
| Iran, 600 images, no lesion expected | 23% (19 to 26) | 43% (38 to 46) |
| Poland, 55 people, no lesion expected* | 20% (11 to 30) | 57% (46 to 68) |

\* These helped choose the 3.1.0 model or set its cut-off, so its numbers there are optimistic.

- **What changed:** fewer flags where no lesion is expected, and more missed lesions. Much of that is the new cut-off. At equal false-alarm rates the new recipe was slightly better on the Korean images and clearly better on the American ones (three seeds each).
- **Cross-validated on Zenodo 7272660:** AUROC 0.95 (0.92 to 0.97) for any lesion, 0.84 (0.80 to 0.87) for malignant or benign. 3.0.0 had 0.96 and 0.84, so there is no gain inside one source.
- **HCC against hemangioma, South Korea:** AUROC 0.76 (0.72 to 0.79).
- **Position:** 76% (73 to 80) of lesions located in cross-validation. On 210 American images with measuring marks, the best box covered the centre of the marks in 51% (44 to 60), against 29% by chance; with the filter, 53% (45 to 62). 3.0.0 reached 57% (48 to 65), against 34%. Do not rely on the box.
- **Tried and not used:** 576 synthetic images made by pasting real lesions on healthy livers, and 216 [US-Liver](https://huggingface.co/datasets/Tansuna/US-Liver) images with boxes drawn by the older model. Recipes with them did worse. AI-generated images were not tried.
- **Where it fails:** it misses about one in seven HCC images and one in five hemangioma images from South Korea. A lesion where the outline is wrong can be dropped. Country, scanner and disease change together in these tests, so part of the difference may come from the scanner. Nobody checked the people from Iran and Poland for lesions. The Iranian set (BEHSOF) has since been withdrawn by figshare and will not be used again. The Iranian images have no patient numbers, so that interval may be too narrow. The American and Iranian results were visible when the recipe was chosen, although the rule did not use them. The Zenodo data has no patient IDs, so one patient may be on both sides of the cross-validation.

## Fibrosis: not read from the image

The open F0 to F4 set ([Joo et al.](https://doi.org/10.1109/ACCESS.2023.3240216), re-uploaded on Kaggle) ties the stage to the scanner: all F0 images come from one and all F2 and F3 images from the other. A model reached AUROC 0.78 and 0.81 for F4 inside one scanner, and 0.49 and 0.51 when trained on one and tested on the other, which is chance. Reading only the tissue inside the 3.4.0 outline did not change that: 28 recipes gave 0.31 to 0.59 in one direction and 0.39 to 0.51 in the other. The screen says "not assessed", and FIB-4 is calculated from blood results instead.

## Fibrosis risk group from blood results (new in 3.11.0, experimental)

It does not look at the image. If a FibroScan value is entered, the app only compares it with the cut-offs of [Eddowes 2019](https://doi.org/10.1053/j.gastro.2019.01.042): 8.2, 9.7 and 13.6 kPa for F2, F3 and F4, from 450 biopsied people with suspected fatty liver. Without one, a logistic regression answers low, intermediate or high.

- **Reads:** age, sex, BMI, AST, ALT and platelets (required), and diabetes, current hepatitis C infection (RNA), ALP, GGT and albumin (a missing value is replaced by the median).
- **Trained on:** 7,118 adults in [NHANES](https://wwwn.cdc.gov/nchs/nhanes/), 2017 to March 2020. **Tested on:** 4,889 other adults, August 2021 to August 2023. The reference is FibroScan at the cut-offs above, not biopsy.

| Stiffness | AUROC (95% interval) | FIB-4 | BMI alone |
|---|---|---|---|
| F2 cut-off, 8.2 kPa | 0.80 (0.77 to 0.82) | 0.60 | 0.72 |
| F3 cut-off, 9.7 kPa | 0.82 (0.80 to 0.85) | 0.63 | 0.73 |
| F4 cut-off, 13.6 kPa | 0.85 (0.82 to 0.88) | 0.67 | 0.76 |

Shares are of the people tested, without the survey weights, so they are not shares of the US population.

| Group shown | Share of people tested | At 9.7 kPa or more |
|---|---|---|
| Low | 57% | 2% |
| Intermediate | 30% | 8% |
| High | 13% | 32% |

- **Much of the answer is BMI.** On its own it already beats FIB-4 here, and stiffness itself is harder to measure well in larger people.
- **Where it fails:** under BMI 25, 29 of the 43 people at 9.7 kPa or more were in the low group (AUROC 0.68). The app says so next to a low answer. This matters in Thailand, where many patients are thinner than in the US.
- **No answer** for hepatitis B (the survey had too few people), under 18, or when a required value is missing.
- **Not tested:** Thai people, fibrosis around the bile ducts from liver fluke, and a hospital clinic. The survey is of the general population. It had 269 Asian Americans, of whom 6 reached 9.7 kPa.
- **A mistake that was fixed:** the first run read the hepatitis B antibody column as infection. The model was fitted and scored again without that field; the AUROCs moved by 0.001 or less. So the test years were scored more than once.
- **Not a pass of the project's fibrosis goal**, which is about reading the image. Code: `training/fibrosis_blood.py`, numbers: `results/fibrosis_blood.json`.

## Fluke and bile duct cancer: a list, no model

Up to 3.10.0 the app added up points that had no published source. 3.11.0 removes the score and lists what was entered: history, signs the physician saw on the scan, and blood results. In a [Thai survey](https://doi.org/10.1371/journal.pntd.0013095) of 16,701 people, 81% of the infected and 79% of the others had eaten raw fish, so history cannot tell who is infected. The app asks for a stool or urine test. The list was never tested on patients.

## Fat grade S0 to S3: DINOv3-L with a linear head (experimental)

- **Answers:** likely S0 (under 5% fat), S1 (5 to 33%), S2 (34 to 66%) or S3 (over 66%). One score with three cut-offs. New in 3.2.0; earlier versions said only fat or no fat.
- **Data:** 550 images from 55 patients in Poland, labelled by biopsy ([Byra et al.](https://doi.org/10.5281/zenodo.1009146), CC BY 4.0), and 346 liver images from China labelled fatty or not by readers ([FOCUS-7D](https://doi.org/10.5281/zenodo.21806452), CC BY 4.0). Only the Polish patients have grades: 17 S0, 20 S1, 8 S2, 10 S3.
- **Backbone:** Meta DINOv3 ViT-L/16 and the first 6 blocks of ViT-S/16, not fine-tuned, under the DINOv3 License. New in 3.5.0; before, ViT-S/16 alone. The file is 629 MB instead of 87 MB.
- **Head:** ridge regression on the square root of the fat percentage. Before 3.5.0, fat or no fat.
- **What it reads:** since 3.4.0, the tissue inside the liver outline, plus one summary of the whole scan. If no outline is found, it reads the whole scan and says so.

Poland, 55 patients, cross-validated by patient, cut-offs set without the tested patients. The app reads one image, so the first column is the one that applies to it.

| | One image | Mean of 10 images |
|---|---|---|
| AUROC, S1 or more | 0.93 (0.86 to 0.98) | 0.94 (0.87 to 0.99) |
| AUROC, S2 or more | 0.91 (0.84 to 0.97) | 0.93 (0.85 to 0.98) |
| AUROC, S3 | 0.87 (0.75 to 0.96) | 0.87 (0.74 to 0.96) |
| Exact grade | 58% (49 to 66) | 61% (51 to 70) |
| Within one grade | 93% (87 to 98) | 94% (88 to 99) |
| Quadratic kappa | 0.72 (0.57 to 0.83) | 0.74 (0.58 to 0.85) |

Share of each true grade that got each answer, one image:

| Biopsy | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| S0 | 89% | 9% | 2% | 0% |
| S1 | 38% | 37% | 13% | 12% |
| S2 | 0% | 30% | 28% | 42% |
| S3 | 10% | 1% | 20% | 69% |

- **Fat or no fat on the Chinese images:** AUROC 0.87 (0.83 to 0.91), cross-validated by groups of near-identical images. The images have no patient numbers and the source does not say how fat was judged, so this may be optimistic.
- **Healthy people:** 1 to 3% of 400 images per view from LUS-7Seg were called fatty (4 to 15% in 3.4.0). Their fat was never measured, so this is not a true false-alarm rate. At a cut-off that finds the same share of Polish patients, the 3.1.0 recipe, trained on Poland alone, called 43 to 58% fatty.
- **Not counted above:** the organ check runs first in the app. The 3.3.0 check accepts all 55 Polish images, one per patient (25 of 55 before), but it was trained on that set.
- **Where it fails:** mild fat is called S0 almost four times in ten, and S2 is right only three times in ten. One of the ten S3 patients is called S0, which 3.4.0 did not do. 27% of the fatty Chinese images are called S0, up from 20%. Grades were tested on one scanner in one country, in people with severe obesity. No other open set with biopsy grades was found.
- **How far to trust the exact grade:** about 20 recipes were compared on the same 55 patients, so 58% is optimistic. When the recipe was picked from the first nine inside the training patients only, the exact grade was 53%, against 52% without picking. Against the 3.4.0 recipe on the same patients, the gain was +2 to +15 points (95% CI).
- **Why not 80%:** more than half of the patients (29 of 55) lie within 5 fat points of a cut-off, so 80% needs a typical error of about 6 to 7 points. Going from 33 to 44 training patients no longer raised the score. It needs biopsied patients from more scanners.
- **Reading inside the outline:** a small gain, not a proven one. On the same patients, the mean AUROC over the three cut-offs went from 0.863 to 0.877 (change -0.02 to +0.05) and the exact grade from 49% to 50% (3.4.0 recipe). Fewer healthy people are called fatty. With the 3.3.0 outline, which missed most of the liver on many Polish scans, the exact grade had fallen to 42%. The outline model had seen images of 31 of these 55 patients, without their fat results.
- **Tried and not used:** blacking out everything outside the liver, and cutting the image to the liver. Also tried: AI-generated images, blended images, liver-to-kidney brightness, 28 numbers for tissue texture, cut-offs tuned for exact grades, more healthy or unlabelled images. None gave a clear gain.

## Organ gate and liver outline

- **Organ gate:** the average of three ResNet-18 trained from different seeds. Nine groups: aorta, gallbladder, kidney, liver, ovary, pancreas, pelvis, spleen, and "outside" (heart, fetus, thyroid, breast, appendix, carotid). New in 3.3.0. An image passes if its liver score is at least 0.41. Otherwise the answer is the top group, or "uncertain".
- **Data:** the [Karim abdominal set](https://doi.org/10.54718/LZXF6315) (2,413 images), liver images from six public sets, and other organs from four more sources. Sources are in [DATA.md](DATA.md). On-screen letters were painted over in the Karim images, because they spell the organ's name.

Images never used in training:

| | 3.3.0 | 3.2.0 and earlier |
|---|---|---|
| Second radiologist, Bangladesh: liver images accepted | 86% | 77% |
| Second radiologist, Bangladesh: other organs let through | 1.4% | 0.7% |
| Second radiologist, Bangladesh: right organ, 963 images | 86% | 85% |
| South Korea: 500 liver images accepted | 90% | 74% |

Training was repeated with one collection left out each time, to see what a new scanner would do:

| Left out of training | 3.3.0 recipe | 3.2.0 and earlier |
|---|---|---|
| Liver images accepted, mean of 5 collections | 82% | 83% |
| Other organs let through, kind seen elsewhere, mean of 8 collections | 9% | 46% |
| Other organs let through, kind never seen, mean of 6 kinds | 16% | 28% |
| Kidney let through, both new kidney collections left out | 69% | 38% |

- **Where the gate fails:** on a new scanner it accepts liver images no more often than before. The gain comes from having those scanners in training. Liver images from the USA were accepted 52% of the time when that set was left out, against 91% before. A kind of organ that was never in training can still pass: heart 60%, fetus 32%. Kidney images from new scanners passed more often than before when both collections were left out. Many of them also show liver.
- **Which organs it mixes up:** ovary is right 68% of the time and spleen 80%. Counting ovary and pelvis as one group, 92% of images get the right organ. Ovary, pelvis, spleen, pancreas, gallbladder and aorta come from one hospital only.
- **How it was chosen:** the rules were written before training. The first cut-off let too much through, so a stricter one and the average of three were chosen after seeing these results. One rule was not met: other organs let through, with the kind or its new scanners left out, had to fall by half. They fell from 30% to 23% with kidney counted.
- **Against the project's goal of 95%:** on a 15% slice of the training sources, each of the three models names the right group in 97% and finds 98% of livers. Those images come from the same collections as training. On new sources the gate accepts 82 to 90% of livers, so the goal is not met there.
- **Tried in 3.9.0 and not used:** larger frozen models (DINOv3-B and DINOv3-L). They let fewer unknown organs through (10 to 13%, against 16%) but accepted only 64 to 73% of livers from left-out collections, against 82%.
- A person must confirm that the image shows the liver.

### Liver outline

U-Net with a ResNet-34 encoder. New in 3.4.0: training images redrawn in the wide wedge shape of a phased-array probe, the liver outlines of Zenodo 7272660, and 693 public liver images without an outline, labelled by earlier models of the same recipe (675 were kept). The rest is 1,690 people from [LUS-7Seg](https://doi.org/10.17632/cwc37g672d.1).

| Dice | 3.4.0 | 3.3.0 |
|---|---|---|
| China, LUS-7Seg, 483 people not in training | 0.946 (0.944 to 0.948) | 0.948 (0.945 to 0.950) |
| Same people, gallbladder | 0.887 (0.868 to 0.903) | 0.899 (0.883 to 0.915) |
| China, Zenodo 7272660, with that set left out of training | 0.860, one run | 0.845 |
| **Poland, 12 people, looked at once*** | **0.80 (0.73 to 0.86)** | **0.44 (0.32 to 0.56)** |
| Poland, 12 other people, used to choose the recipe* | 0.83 (0.77 to 0.88) | 0.64 (0.49 to 0.77) |
| USA, 9 people* | 0.86 (0.81 to 0.90) | 0.86 (0.79 to 0.93) |

\* The reference was drawn by eye by an AI assistant before any model output was seen. It was **not** drawn by a doctor. These rows show the change between versions, not clinical accuracy.

- **A scanner it has never seen:** the same recipe before it learned from any Polish image reached 0.71 to 0.76 on the 12 test people (three seeds). The rest of the gain comes from 31 other patients on that scanner.
- **Where it fails:** scans with a weak edge between liver and kidney, and the shadowed side of the wedge. On one American scan it took in fluid around the liver.

**Liver position (measured in 3.9.0, same model).** One box around the outline, against the box around the drawn liver, mAP at IoU 0.5: **0.989** (0.979 to 0.989) on 2,062 images of 483 people who were not in training, 37 of them without liver. On another hospital's 732 images, two models that never saw that hospital gave 0.92 and 0.95. The stricter mean over IoU 0.5 to 0.95 is 0.84, and 0.60 to 0.63 at the other hospital.

## Lesion outline (new in 3.8.0)

U-Net with a ResNet-34 encoder, on a crop around each box from the lesion model. It cannot find, move, drop or rename a lesion. Training: the 635 lesions outlined in [Zenodo 7272660](https://doi.org/10.5281/zenodo.7272660). If it fails, the box is shown.

| Zenodo 7272660, five folds, 735 images | Lesion model + this outline (used) | RF-DETR-Seg-S instead (not used) |
|---|---|---|
| Mask mAP at IoU 0.5, mean of benign and malignant | **0.55 (0.51 to 0.61)** | 0.57 (0.53 to 0.62) |
| Benign / malignant | 0.35 / 0.75 | 0.38 / 0.76 |
| Ignoring the type | 0.78 (0.74 to 0.82) | 0.76 (0.72 to 0.80) |
| Median Dice when a box of any score is in the right place, whatever its type | 0.90 (607 of 635 lesions) | 0.89 (601 of 635) |

- **Above the app's cut-off:** 530 of 635 lesions have a box in the right place, with a median Dice of 0.90. For 473 the type is also right.
- **The goal was 0.70 and is not met** when the type counts. The outline itself is not the limit: finding and naming benign lesions is.
- **Why the second model is not used:** the rule written before training asked for a gain above 0.03, and it gained 0.02.
- **USA:** nobody outlined these lesions. On 66 images where the box held the lesion that staff had measured, the outline was 8% longer than the measured distance (median) and within 20% of it in 58%, against 39% for the box. Another 41 measured images had no box on the measured lesion. The measuring crosses are visible to the model.
- **Tried in 3.9.0 and not used:** a second model that names each lesion from a close-up (frozen DINOv3-L) gave 0.58 (0.55 to 0.64). Averaging both lesion models and adding that reader gave 0.59 (0.55 to 0.64). Both are still far from 0.70, and the extra passes would take one image over 5 seconds (estimated, not measured).
- **Do not use it to measure a lesion.** If the box is in the wrong place, so is the outline. The set has no patient numbers, so one patient may be on both sides of a fold.

## Fibrosis from the image: no model

No open dataset gave a model that reads fibrosis on a second scanner, so the image is not read for it. The latest try (29 December 2026) trained the whole network with random changes of look, inside the liver outline only: AUROC for F4 was 0.48 (0.39 to 0.57) and 0.44 (0.39 to 0.49) across the two Korean scanners, where 0.50 is a guess and the goal was 0.80. These average the answers of three models; the mean of their three AUROCs is 0.48 and 0.46. Earlier recipes had been tested on the same images. The numbers are in `results/fibrosis.json`.

## Scan view (new in 3.7.0)

ResNet-34. It names one of the seven standard views in [LUS-7Seg](https://doi.org/10.17632/cwc37g672d.1), or says it is not sure. It is shown to the reader only: no disease model uses it. Training: 1,690 healthy people. Everything outside the ultrasound fan is blacked out first, because many images carry an icon of the probe position.

| 483 people not in training, 2,062 images | |
|---|---|
| Right view, every image | 91.7% (90.5 to 93.0) |
| Macro-F1 | 0.91 (0.90 to 0.92) |
| "Not sure" | 17% of images |
| Right view when it gives one | 96.4% (95.5 to 97.3) |
| Weakest view | SPH, 76% found. 38 of 187 were called RH |

- **Other scanners: accuracy unknown.** We found no other open set with view labels. It says "not sure" on 70% of images from Poland, 69% from South Korea and 74% from the USA.
- **A rough check:** of 138 gallbladder images from Bangladesh it gave a view for 45, and 39 of those were the gallbladder view. Forced to answer every image, it would be right on 44%.
- **The view names are our reading.** The dataset's pages give no meaning for the codes, so the app shows the code next to the name. A radiologist should confirm them.
- **How it was chosen:** the rules were written before this training, and the first seed is used. Two more seeds gave 91.5% and 91.4%. One earlier trial, on images with the icons left in, had been scored on the same test people. On 242 other people, who set the "not sure" cut-off but were not trained on, it is right in 89.9% (87.9 to 91.6).
- **Not measured:** many RH images carry a dotted measuring line, which may help the model.

## Conversion

The organ gate and outline use 16-bit weights, and their results above were measured on the ONNX files, except the runs with a collection left out. The lesion model uses 8-bit weights: its results at other hospitals were measured on the 8-bit file, and the cross-validated ones before conversion. At the cut-off, a Mac gave the same answer as the test server on 127 of 127 images. Its scores depend on the ONNX Runtime version and the processor. `requirements.txt` pins version 1.23.2.
