# Official baseline output

Two post-processing steps use the output of the organisers' baseline (`baseline_sub.json`):
grayscale-IR hotspots (`src/submit/add_hotspots.py --relabel`) and missing panels (`src/submit/fill_panels.py`).

The baseline is not part of this repository. Its detector (`prb/`, PRB-FPN on a YOLOv7 architecture)
is licensed under GPL-3.0, and it runs in its own Python 3.12 environment.

- Detector: PRB-FPN, input 1280, rectangular boxes
- Root-cause text: Qwen2.5-0.5B
- Command (about 3 minutes):

      python pipeline.py all --reason-model weights/qwen_reason \
          --train-root <repo>/data/train --test-root <repo>/data/test

- Copy its `outputs/submission.json` to `outputs/baseline_sub.json` in this repository.

What we use from it, and what we tried and dropped:

| Use | Result |
|---|---|
| Grayscale-IR hotspots, relabelling our matching panels | Public 0.8406 -> 0.8410 (#51) |
| Panels we missed | 0.8410 -> 0.8416 (#53, #54) |
| Pseudo-colour hotspots | worse, hotspot F1 0.480 -> 0.415 (#56) |
| EO cracks | worse, crack F1 0.923 -> 0.806 (#59) |
