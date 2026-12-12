# Solar Panel Defect Inspection and Root-Cause Analysis (AI CUP 2026)

Instance segmentation of solar modules in paired visible (EO) and thermal (IR) drone images, with a
Traditional-Chinese root-cause sentence for every defective module.

**Final result: Private 0.8243 (rank 86 / 368), Public 0.84976 (rank 118 / 362).**
The final submission is reproduced byte-for-byte from this repository (see [Reproducibility](#reproducibility)).

## Task

| | |
|---|---|
| Input | 1,046 training and 696 test scenes; each scene has one EO image (1920×1080) and one IR image (640×512), paired by file name but not pixel-aligned |
| Output | one polygon per module, labelled `solar_panel`, `crack` (EO) or `hotspot` (IR); `crack` and `hotspot` also need a root-cause sentence |
| Score | 0.7 × F1_TIoU (polygon overlap, three classes averaged) + 0.3 × F1_TEXT (BERTScore of the root-cause text, only for matched defects) |

Defects are rare: about 25 modules per image, of which 1–2% are defective
(EO: 29,553 normal / 352 crack; IR: 26,257 normal / 444 hotspot).

## Approach

The final pipeline has three parts: a segmentation model, hotspot rules on top of it, and
post-processing that exploits how the test images were prepared.

**1. Segmentation.** YOLO11s-seg, one model per modality (EO imgsz 1280, IR imgsz 640, 50 epochs, seed 0),
trained on a scene-level split (`splits/split_v1.json`).

**2. Domain shift in the test set.** 200 of the 696 test IR images are pseudo-colour, while every training
image is grayscale (`src/data/check_ir_palette.py`). Converting them to grayscale before inference
raised the score from 0.6788 to 0.7308. Running IR inference at imgsz 1280 instead of 640
raised hotspot F1 from 0.094 to 0.247.

**3. Hotspot decisions.** The detector finds modules well but hotspots poorly, so hotspots are re-decided per module:
- a YOLO11s-cls classifier on module crops (`src/hotcls/`), applied to pseudo-colour modules;
- a residual bright-spot rule (`src/hotcls/spot2.py`): each module is resized, flattened and compared
  with the per-image median ("typical") module; modules with a strong residual bright spot are promoted
  to hotspot, weak ones demoted. This was the largest single gain (hotspot F1 0.380 → 0.478).

**4. Root-cause text.** Training sentences fall into a few groups decided by whether the other modality of the
same scene is also defective, so four template sentences are used (`configs/reason_templates.json`).
Stripe-shaped hotspots with no crack in the paired EO image get a bypass-diode sentence
(`src/text/diode_reasons.py`), which brought F1_TEXT from 0.923 to 1.0.

**5. Masked-background post-processing.** In the test images everything outside the ground-truth polygons is
painted black, and neighbouring modules are separated by black lines. `src/submit/mask_cleanup.py` and
`src/submit/snap_components.py` use this to drop boxes in black areas, fill uncovered module-sized regions,
clip boxes to non-black pixels, grow them into nearby uncovered pixels, and finally replace a box by the
convex hull of its unmasked connected component.

### Score progression (Public)

| Step | Submission | Score |
|---|---|---|
| YOLO11s-seg baseline | #2 | 0.6569 |
| Duplicate removal | #3 | 0.6788 |
| Pseudo-colour IR → grayscale, hotspot priority | #6, #9 | 0.7308 → 0.7496 |
| IR inference at 1280, hotspots of #9 kept for the text score | #19 | 0.7604 |
| Hotspot classifier | #22 | 0.7624 |
| Bright-spot rule v1, bypass-diode sentence | #31, #32 | 0.7843 → 0.8073 |
| Residual bright-spot rule v2 | #43 | 0.8406 |
| Official-baseline grayscale hotspots, missing panels | #51, #54 | 0.8410 → 0.8416 |
| Masked-background cleanup, clipping, growing | #57, #62, #68 | 0.84166 → 0.8449 → 0.84950 |
| Snap boxes to unmasked components (final) | #72 | **0.84976** |

Final Public breakdown: F1_TIoU 0.7854, F1_TEXT 1.0; F1 per class: solar_panel 0.9282, crack 0.9444, hotspot 0.4835.

### What did not work

IR retraining at 1280, flip test-time augmentation, whole-module brightness and warm-module rules,
a residual CNN classifier, root-cause sentences selected by BERTScore against training sentences,
the official baseline's pseudo-colour hotspots and EO cracks, and linking EO cracks to IR hotspots.
Each is kept in the history with the Public result that rejected it.

## Repository

```
.
├── configs/        # root-cause sentence templates
├── docs/           # how the official-baseline output is produced
├── env/            # pinned packages and versions of the original environment
├── splits/         # scene-level train / validation split
└── src/
    ├── data/       # dataset statistics, validation split, IR palette detection
    ├── baseline/   # YOLO11s-seg training and inference
    ├── hotcls/     # hotspot classifier and bright-spot rules
    ├── text/       # root-cause sentences
    ├── submit/     # submission building and masked-background post-processing
    └── eval/       # local evaluation and diagnostics
```

Not in the repository: `data/` (competition data), `weights/`, `outputs/`, `runs/`.

Commits follow the order of the original experiments, one commit per stage. Each commit message lists
the steps of that stage, their Public scores and the reproduction result.

## Reproducing the final submission

### 1. Environment

```bash
python3.13 -m venv venv && source venv/bin/activate
pip install -r env/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

`env/requirements-lock.txt` pins every package of the original environment; `env/runtime.txt` is the version
printout of the original runs (Python 3.13.5, PyTorch 2.11.0 + CUDA 12.8, Ultralytics 8.4.184, OpenCV 5.0.0,
NumPy 2.5.2, RTX 5090 with driver 580.95.05).
RTX 50-series GPUs need a CUDA 12.8 build of PyTorch, hence the extra index.

### 2. Data

Download the competition data from the organisers and unpack it to `data/`
(`data/train/{EO,IR}/{image,label}`, `data/test/{EO,IR}/image`). All commands run from the repository root.

### 3. Training

```bash
python src/baseline/labelme_to_yolo.py --split splits/split_v1.json
src/baseline/train_baseline.sh EO           # add BATCH_OVERRIDE=4 if GPU memory is short
src/baseline/train_baseline.sh IR
python src/hotcls/make_crops.py
src/hotcls/train_hotcls.sh
```

The commands below use `EO_W`, `IR_W` and `CLS_W` for the three weight files.

### 4. Test-set predictions

```bash
python src/data/check_ir_palette.py --out outputs/ir_palette.csv
python src/baseline/predict_yolo.py --set test --ir-gray --eo-weights $EO_W --ir-weights $IR_W \
    --out outputs/pred_ir640.json
python src/baseline/predict_yolo.py --set test --ir-gray --imgsz-ir 1280 --eo-weights $EO_W --ir-weights $IR_W \
    --out outputs/pred_ir1280.json
```

### 5. Base submissions

`sub14` (IR at 1280) is the starting point; `sub09` (IR at 640) only supplies extra grayscale hotspots in step 6.

```bash
POST="--thr solar_panel=0.3 crack=0.25 hotspot=0.15 --priority hotspot"
python src/submit/make_submission_file.py --pred outputs/pred_ir640.json  --out outputs/sub09.json $POST
python src/submit/make_submission_file.py --pred outputs/pred_ir1280.json --out outputs/sub14.json $POST
```

### 6. Hotspot decisions and root-cause text (#43)

```bash
python src/hotcls/apply_hotcls.py --sub outputs/sub14.json --model $CLS_W --thr 0.5 --only color --out outputs/s1.json
python src/hotcls/spot2.py        --sub outputs/s1.json --promote 250 --demote 200 --out outputs/s2.json
python src/submit/add_hotspots.py --base outputs/s2.json --donor outputs/sub09.json --dedupe --only gray --out outputs/s3.json
python src/text/diode_reasons.py  --sub outputs/s3.json --thr-gray 35 --thr-color 999 \
    --sentence "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。" --out outputs/s4.json
```

### 7. Official-baseline hotspots and missing panels (#54)

`outputs/baseline_sub.json` is the output of the organisers' baseline. It runs in its own environment and is not
included because of its GPL-3.0 licence; see [`docs/official_baseline.md`](docs/official_baseline.md).

```bash
python src/submit/add_hotspots.py --base outputs/s4.json --donor outputs/baseline_sub.json --dedupe --relabel --only gray --out outputs/s5.json
python src/submit/fill_panels.py  --base outputs/s5.json --donor outputs/baseline_sub.json --out outputs/s6.json
```

### 8. Masked-background post-processing (#72)

```bash
python src/submit/mask_cleanup.py --sub outputs/s6.json --out outputs/s7.json        # remove, deduplicate, fill
python src/submit/mask_cleanup.py --sub outputs/s7.json --out outputs/s8.json \
    --clip --clip-black-eo 50 --clip-black-ir 15 --clip-min 0.001 --no-remove --no-fill --no-dedupe
python src/submit/mask_cleanup.py --sub outputs/s8.json --out outputs/s9.json \
    --grow 0.03 --grow-min 0 --no-remove --no-fill --no-dedupe
python src/submit/snap_components.py --sub outputs/s9.json --out outputs/submission.json --black-ir 30
```

## Reproducibility

The whole pipeline was re-run on a different machine from the original experiments and compared with the
files submitted during the competition:

- Test-set predictions with the original weights, every intermediate submission (#9, #14, #22, #43, #51,
  #54, #57, #62, #68) and the final submission #72 are **byte-identical** to the originals
  (`sn.json` SHA-256 `bda87fed…0e590`).
- Retrained models are close to the originals: validation mask mAP50-95 EO 0.9073 vs 0.9071,
  IR 0.7919 vs 0.7930; hotspot-classifier validation F1 0.995 vs 0.989.

## Team and my contributions

Two-person team. I was responsible for the localisation model and the IR experiments; my teammate
[muru0323](https://github.com/muru0323) was responsible for data analysis, evaluation, hotspot rules,
root-cause text, post-processing and submissions.

My work:
- **Validation design.** Scene-level split that keeps the EO and IR images of a scene, and consecutive scenes,
  on the same side (`splits/split_v1.json`).
- **Segmentation baseline.** YOLO11s-seg models for EO and IR, and the prediction format shared by the whole pipeline
  (first submission, Public 0.6569).
- **Test-set domain shift.** Found that 200 of the 696 test IR images are pseudo-colour while the training set is all
  grayscale, and added grayscale conversion at inference: Public 0.6788 → 0.7308, the largest gain before the hotspot rules.
- **IR inference size.** Running IR inference at 1280 instead of 640 raised hotspot F1 from 0.094 to 0.247;
  this prediction file is the base of every later submission.
- **Experiments that ruled options out.** IR retraining at 1280, a weight × inference-size sweep for pseudo-colour
  images, flip test-time augmentation and a whole-module brightness rule, each logged with its result.
- **Post-competition reproduction.** Re-ran the full pipeline on a new machine and verified every intermediate file
  and the final submission byte for byte; reorganised the history into one documented commit per stage and added the
  missing training scripts (`train_baseline.sh`, `train_hotcls.sh`) from the settings stored in the original runs.
