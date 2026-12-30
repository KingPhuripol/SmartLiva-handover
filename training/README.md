# Training code

How each model in this release was trained and tested. The app does not import anything from here. Scripts ran on one GPU server; run them from one working folder.

```bash
export SMARTLIVA_DATA=/path/to/datasets SMARTLIVA_RUN=$PWD
```

`SMARTLIVA_DATA` holds the unpacked downloads: `LUS-7Seg/`, `7272660/`, `SMC-LUD/`, `Korean-F0F4/`, `Fatty/`, `Iran-BEHSOF/`, `US-Liver/`, `TCIA-liver/still/`, `FOCUS-7D/`, `FETAL_PLANES/`, `BUSBRA/`, `100-IMT-ImagesCY/`. `usliver_new.json` in the working folder lists the US-Liver images that are not copies from Zenodo 7272660. `SmartLiva-checkpoints.zip` in the release holds that list, the other lists of images used and held out, and the PyTorch weights for further training. The Karim set is unpacked in `karim_dl/x/` in the working folder.

| Order | Script | What it does |
|---|---|---|
| 1 | `outline.py` | The 3.3.0 liver outline on LUS-7Seg. Makes the split by person that later steps use |
| 2 | `neg.py` | Picks 600 people from the outline's training part |
| 3 | `gate_data.py`, then `gate.py R none` with seeds 0 to 2, `gate.py R SOURCES SEED` for each left-out set, `gate_test.py` | Organ check (3.3.0): image cache, training, cut-off, export and tests. The set names are at the top of `gate_test.py`. Recipes `B` and `G` are the larger models tried in 3.9.0 and not used. It compares with the old check in `old/organ_gate.onnx` |
| 3b | `gate_crop_data.py`, then `gate_crop.py C` and `CM` with the same sets and seeds, `gate_crop_score.py R C CM` | Cutting each picture to the scan area (3.12.0). Better on new livers, worse on organs never seen, so not used |
| 4 | `lesion_data.py`, then `lesion_train.py A0` to `A4`, `B0` to `B4`, `Aall`, `Ball` | Lesion folds and training. The `all` runs train on every image, so their validation numbers mean nothing and are not used |
| 5 | `lesion_score.py` | Out-of-fold results of recipes A and B, and the 3.0.0 model |
| 6 | `lesion_recipes.py`, then `lesion_train.py` with `Aall` to `Dall` and seeds 0 to 2 | Recipes with pasted lesions and US-Liver images |
| 7 | `lesion_test.py tcia`, `score A` to `score D`, `pick` | Picks the 3.1.0 model, exports it, compares it with 3.0.0 |
| 7b | `lesion_mask.py boxes K`, `train K` for folds 0 to 4, `score`, `train all`, `export`, then `lesion_mask_test.py` | Lesion outline (3.8.0). `lesion_seg_arm.py` is the recipe that was tried and not used. `lesion_type.py` holds two ideas for naming lesions better (3.9.0), also not used |
| 7c | `lesion_more.py pre L`, `pre M`, `run ARM FOLD`, `score`, then `lesion_more_all.py data`, `train ARM`, `export ARM`, then `lesion_more_test.py lesion/onnx_last` | Three more lesion models joined with the one in use (3.12.0). Better outlines, fewer lesions found in other hospitals, so not used |
| 8 | `fibrosis.py`, then `fibrosis_ft.py data`, `train SCANNER SEED`, `score` | Shows why there is no fibrosis model. The second script needs the outline from step 9 |
| 8b | `fibrosis_blood.py FOLDER` | Fibrosis risk group from blood results (3.11.0). Downloads the survey itself and runs in about a minute on a laptop. No image is used |
| 9 | `outline_wide.py` | The 3.4.0 liver outline: image cache, three models, self-labels, final model, scores, export. The stages are listed at the top of the file. `outline_refs.py` holds the Polish and American outlines drawn by eye |
| 9a | `liver_box.py wide_szu_1.pt wide_s_0.pt wide_s_1.pt` | Liver position as mAP (3.9.0) |
| 9b | `view.py data`, `train 0` to `train 2`, `export`, then `view_test.py` | Scan view (3.7.0). Run in a folder holding `outline_split.json` from step 1. `SMARTLIVA_KARIM` is the unpacked Karim folder |
| 10 | `lesion_filter.py` | Dropping lesion boxes outside the liver (3.6.0): four filters, how many real lesions each loses. Run it from the repository root, after step 9 |
| 11 | `fat.py` | Fat grade S0 to S3 (3.5.0): training, cut-offs, cross-validation and export. Run it from the repository root, after step 9, with the new outline in `weights/app/`: it finds the liver with the app's own code |
