# pure_eye

Real-time detection of **men and women in video**, designed to run on edge devices and
inside browser extensions. Open source under Apache-2.0 (code and released weights;
third-party components listed in [NOTICE](NOTICE)).

Labels describe *perceived gender presentation* from appearance, not anyone's gender
identity. See the [model card](docs/MODEL_CARD.md) for intended use and limitations.

## Start here
- **[docs/benchmark-report.pdf](docs/benchmark-report.pdf)**: accuracy, speed and size of all models
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md): what the model does, training data, intended use and limitations
- [results/](results/): benchmark tables and raw metric files

Code comments that mention `docs/DECISIONS.md` or numbers such as D-012 refer to an internal decision log that is not published.

## Pipeline

```
video frame ─► person detector ─► position tracker ────► per-track gender evidence ─► man / woman
                                        │                     ▲
                       new or stale track └─► crop ─► gender classifier
```

| Configuration | Detector (Apache-2.0) | Gender classifier (MIT + Apache-2.0) | Photos AP50 (m / w) | Video AP50 (m / w) | Chrome WebGPU (Apple M4) |
|---|---|---|---|---|---|
| Quality, pre-processed video | D-FINE-S @ 800 | fine-tuned TinyCLIP-39M | 82.6 / 80.0 | 72.7 / 66.3 | ~9 FPS end to end |
| Live | D-FINE-S @ 640 | fine-tuned TinyCLIP-39M | 82.8 / 78.9 | 69.3 / 63.5 | ~11 FPS |
| Lite | D-FINE-N @ 416 | fine-tuned TinyCLIP-8M | 70.5 / 69.6 * | 58.1 / 55.2 * | ~35 FPS |

Video scores use smoothing: whole-video for Quality, past frames only for Live and Lite.
\* measured with the detector at 640 px; expect less at 416 px.

ONNX files for the browser are produced in `web/models/` (`scripts/export_onnx.py`);
`web/demo.html` is a reference pipeline for measuring speed in a real browser.

### See it work

Blur every woman in a video file (writes `blurred.mp4`, `compare.mp4` and `boxes.mp4` to `runs/demo_blur/`):

```bash
uv run python scripts/blur_video.py path/to/video.mp4
```

Live, in Chrome or Edge, from a webcam, a shared tab or a video file. Nothing leaves the computer:

```bash
python3 web/serve.py
```

then open <http://localhost:8765/live.html>. The "Street clip" button needs a video at `web/samples/street.webm`;
we used [this CC0 clip](https://commons.wikimedia.org/wiki/File:DiagonalCrosswalkYongeDundas.webm).

## Benchmarks

| Tier | Data | What it measures |
|---|---|---|
| 1 | Open Images V7 val (821) / test (2,610), gender-verified images | Still images: per-class precision, recall, AP50; slices by size, occlusion, drawings |
| 2 | PersonPath22 test subset (37 videos, dev/test halves) + our per-track gender labels | Video: frame- and track-level precision/recall, online vs offline smoothing, label flips |
| Speed | ONNX Runtime Web 1.31 (WebGPU / WASM) in Chromium; PyTorch on Apple M4 | Latency per model and end to end; model size |

## Reproduce

There is no one-command setup. These inputs were downloaded by hand and must be in place first:

| Put in | What | Source |
|---|---|---|
| `data/openimages/annotations/` | box, image-label, rotation and class-name CSVs for train / validation / test | https://storage.googleapis.com/openimages/web/download_v7.html |
| `data/personpath22/annotation/` | PersonPath22 annotations and `splits.json` | https://github.com/amazon-science/tracking-dataset |
| `data/personpath22/test_videos.csv` | per-video size table, kept in [benchmarks/tier2](benchmarks/tier2) | this repo |
| `third_party/D-FINE` | D-FINE code, commit `c09540b` | https://github.com/Peterande/D-FINE |
| `models/dfine/` | `dfine_n_coco.pth`, `dfine_s_obj2coco.pth` | https://github.com/Peterande/storage/releases/tag/dfinev1.0 |

The Tier 2 gender labels are in [benchmarks/tier2](benchmarks/tier2). The trained gender heads
and ONNX files are not in git (too large); rebuild them with the commands below.

```bash
uv sync --all-groups   # plain `uv sync` leaves out the AGPL YOLOv8 and OpenVINO comparison models
# Tier 1 data (Open Images val/test, ~720 MB)
uv run python -m pure_eye.data.openimages --split validation
uv run python -m pure_eye.data.openimages --split test
# Tier 2 data (PersonPath22 subset, evaluation only, CC BY-NC 4.0)
uv run python -m pure_eye.data.personpath all
# classifier training data and heads
uv run python -m pure_eye.data.oi_crops --images 30000
uv run python scripts/build_teacher.py
uv run python scripts/train_frozen_head.py --backbone tinyclip39m --aug-frac 0.5
uv run python scripts/extend_oi_crops.py --images 30000
# crops of the dev videos, only to report accuracy during fine-tuning (needs a stored video run)
uv run python scripts/run_tier2.py --model 2s:pe=tinyclip39m_mlp --det-size dfine-s
uv run python scripts/make_dev_crops.py runs/tier2_people_5fps/dfine-s+pe-tinyclip39m_mlp
uv run python scripts/finetune_gender.py --name tinyclip39m_ft4 --blocks 4 --epochs 1.5
# benchmarks
uv run python scripts/run_tier1.py --model 2s:pe=tinyclip39m_ft4 --det-size dfine-s@800 --split val
uv run python scripts/run_tier1.py --model 2s:pe=tinyclip39m_ft4 --det-size dfine-s@800 --split test
uv run python scripts/run_tier2.py --model 2s:pe=tinyclip39m_ft4 --det-size dfine-s@800
uv run python scripts/eval_tier1.py && uv run python scripts/eval_tier2.py
uv run pytest -q
```

Third-party code is cloned into `third_party/` (D-FINE). MiVOLO v2 (reference only,
CC BY-NC weights) runs in `envs/mivolo` because it needs older `transformers`/`timm`/`torch`.

## Auditing the video labels
`uv run python scripts/make_review_page.py`, then `python3 web/serve.py 8766 runs/review_site`
and open http://localhost:8766. Each track shows its crops and label; corrections can be
exported as JSON. Save the export as `data/tier2/human_corrections.json` and run
`uv run python scripts/tier2_labels.py finalize` to apply it; it overrides every other label.

## Data and model licenses
- Open Images V7: annotations CC BY 4.0 (Google LLC), images listed as CC BY 2.0.
- PersonPath22: CC BY-NC 4.0, used for evaluation only; videos are not redistributed. Our
  per-track gender labels for it are CC BY-NC 4.0.
- Benchmark-only references (not shipped): MiVOLO v2 (CC BY-NC 4.0), Ultralytics YOLOv8-OIv7 (AGPL-3.0).
