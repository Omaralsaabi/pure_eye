"""Run one benchmark candidate over a Tier 1 split and save its predictions.

Usage:
  uv run python scripts/run_tier1.py --model owlv2 --split val
  uv run python scripts/run_tier1.py --model 2s:siglip2 --split test
Two-stage models ("2s:<classifier>") share cached RF-DETR person boxes and YuNet faces.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
from tqdm import tqdm

from pure_eye.data.format import load_gt


def build(name: str, gt: dict, root: Path, det_size: str):
    if name.startswith("2s:"):
        from pure_eye.models.classifiers import TwoStage
        from pure_eye.models.detectors import FaceDetector, PersonDetector, cached

        clf = name[3:]
        if det_size.startswith(("dfine-n", "dfine-s")):
            from pure_eye.models.dfine import DFinePerson

            name, _, sz = det_size.partition("@")
            det = DFinePerson(name, size=int(sz or 640))
        else:
            det = PersonDetector(det_size)
        det_name = det.name
        persons = cached(det_name, root, det, gt["images"], root)
        del det
        faces = cached("yunet", root, FaceDetector(), gt["images"], root) if clf in ("fairface",) else None
        return TwoStage(clf, persons, faces, det_name)
    if name == "owlv2":
        from pure_eye.models.onestage import OWLv2

        return OWLv2()
    if name.startswith("yolov8") and name.endswith("-oiv7"):
        from pure_eye.models.onestage import UltralyticsOIV7

        return UltralyticsOIV7(name[len("yolov8")])
    raise SystemExit(f"unknown model {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--data", type=Path, default=Path("data/tier1"))
    ap.add_argument("--det-size", default="medium")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    root = a.data / a.split
    gt = load_gt(root / "gt.json")
    images = gt["images"][: a.limit] if a.limit else gt["images"]
    model = build(a.model, gt, root, a.det_size)
    preds, times = {}, []
    for im in tqdm(images, desc=a.model):
        img = cv2.cvtColor(cv2.imread(str(root / im["file"])), cv2.COLOR_BGR2RGB)
        t = time.perf_counter()
        dets = model.predict(img, im["id"])
        times.append(time.perf_counter() - t)
        preds[im["id"]] = [d.row() for d in dets]
    out = Path("runs/tier1") / f"{model.info.name}__{a.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    info = model.info.__dict__
    out.write_text(
        json.dumps(
            {
                "model": model.info.name,
                "info": info,
                "dataset": gt["name"],
                "images": preds,
                "timing": {"mean_ms": 1000 * sum(times) / len(times), "note": "Python/PyTorch on Apple M4, excludes cached stages"},
            }
        )
    )
    print(f"saved {out}  mean {1000 * sum(times) / len(times):.1f} ms/img")


if __name__ == "__main__":
    main()
