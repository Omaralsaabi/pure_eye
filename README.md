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

## Model weights

On Hugging Face, each with ONNX files, PyTorch classifier weights and a short example script:

- **Quality:** [OmarAlsaabi/pure-eye-quality](https://huggingface.co/OmarAlsaabi/pure-eye-quality)
- **Live:** [OmarAlsaabi/pure-eye-live](https://huggingface.co/OmarAlsaabi/pure-eye-live)
- **Lite:** [OmarAlsaabi/pure-eye-lite](https://huggingface.co/OmarAlsaabi/pure-eye-lite)

## See it work

**Live**, in Chrome or Edge, from a webcam, a shared tab or a video file. Nothing leaves the computer.
Download the models you want to try (Quality is the page's default), then start the page:

```bash
uvx hf download OmarAlsaabi/pure-eye-quality --include "*.onnx" --local-dir web/models
uvx hf download OmarAlsaabi/pure-eye-live --include "*.onnx" --local-dir web/models
uvx hf download OmarAlsaabi/pure-eye-lite --include "*.onnx" --local-dir web/models
npm ci --prefix web
python3 web/serve.py
```

Open <http://localhost:8765/live.html>. The "Street clip" button needs a video at `web/samples/street.webm`;
we used [this CC0 clip](https://commons.wikimedia.org/wiki/File:DiagonalCrosswalkYongeDundas.webm).

**A video file:** blur every woman in it (writes `blurred.mp4`, `compare.mp4` and `boxes.mp4` to `runs/demo_blur/`; needs ffmpeg):

```bash
uv sync
git clone https://github.com/Peterande/D-FINE third_party/D-FINE
git -C third_party/D-FINE checkout c09540b
curl -L --create-dirs -o models/dfine/dfine_s_obj2coco.pth https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_s_obj2coco.pth
uvx hf download OmarAlsaabi/pure-eye-quality --include "*.pt" --local-dir models/pure_eye
uv run python scripts/blur_video.py path/to/video.mp4
```

## Benchmarks

| Tier | Data | What it measures |
|---|---|---|
| 1 | Open Images V7 val (821) / test (2,610), gender-verified images | Still images: per-class precision, recall, AP50; slices by size, occlusion, drawings |
| 2 | PersonPath22 test subset (37 videos, dev/test halves) + our per-track gender labels | Video: frame- and track-level precision/recall, online vs offline smoothing, label flips |
| Speed | ONNX Runtime Web 1.31 (WebGPU / WASM) in Chromium; PyTorch on Apple M4 | Latency per model and end to end; model size |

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
