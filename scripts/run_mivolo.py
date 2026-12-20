"""MiVOLO v2 (face + body) on Tier 1, reusing the cached RF-DETR persons and YuNet faces.

Runs in its own environment because MiVOLO pins transformers==4.51.0:
  envs/mivolo/bin/python scripts/run_mivolo.py --split val
Weights are CC BY-NC 4.0: reference only, never shipped (docs/DECISIONS.md D-001).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pure_eye.models.detectors import assign_faces  # noqa: E402


def _female_prob(cls_idx, pr, fidx) -> float:
    """MiVOLO returns either the winning class prob (scalar) or per-class probs (list)."""
    if isinstance(pr, (list, tuple)):
        return float(pr[fidx])
    return float(pr) if cls_idx == fidx else 1.0 - float(pr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--det", default="rfdetr-medium")
    ap.add_argument("--data", type=Path, default=Path("data/tier1"))
    a = ap.parse_args()
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = AutoConfig.from_pretrained("iitolstykh/mivolo_v2", trust_remote_code=True)
    model = AutoModelForImageClassification.from_pretrained("iitolstykh/mivolo_v2", trust_remote_code=True, torch_dtype=torch.float16).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained("iitolstykh/mivolo_v2", trust_remote_code=True)
    female_idx = [k for k, v in cfg.gender_id2label.items() if str(v).lower().startswith("f")][0]

    root = a.data / a.split
    gt = json.loads((root / "gt.json").read_text())
    persons = json.loads(Path(f"runs/cache/{a.det}__{a.split}.json").read_text())
    faces = json.loads(Path(f"runs/cache/yunet__{a.split}.json").read_text())
    preds, times = {}, []
    for n, im in enumerate(gt["images"]):
        bgr = cv2.imread(str(root / im["file"]))
        ps = persons[im["id"]]
        fs = assign_faces(ps, faces[im["id"]])
        t = time.perf_counter()
        dets = []
        if ps:
            H, W = bgr.shape[:2]

            def cut(b):
                x1, y1, x2, y2 = [int(v) for v in b[:4]]
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
                return bgr[y1:y2, x1:x2] if x2 - x1 > 2 and y2 - y1 > 2 else None

            face_crops = [cut(f) if f is not None else None for f in fs]
            body_crops = [cut(p) for p in ps]
            fin = proc(images=face_crops)["pixel_values"].to(dtype=model.dtype, device=dev)
            bin_ = proc(images=body_crops)["pixel_values"].to(dtype=model.dtype, device=dev)
            with torch.no_grad():
                out = model(faces_input=fin, body_input=bin_)
            cls = out.gender_class_idx.view(-1).cpu().tolist()
            prob = out.gender_probs.float().view(-1).cpu().tolist()
            for p, c, pr in zip(ps, cls, prob):
                pw = _female_prob(c, pr, female_idx)
                lab, conf = ("woman", pw) if pw >= 0.5 else ("man", 1 - pw)
                dets.append([*[round(v, 2) for v in p[:4]], lab, round(p[4] * conf, 5)])
        times.append(time.perf_counter() - t)
        preds[im["id"]] = dets
        if n % 200 == 0:
            print(f"  {n}/{len(gt['images'])}", flush=True)
    name = f"{a.det}+mivolo-v2"
    out = Path("runs/tier1") / f"{name}__{a.split}.json"
    info = {"name": name, "approach": "face+body", "license": "CC BY-NC 4.0", "shippable": False, "notes": "reference only", "params_m": 29}
    out.write_text(json.dumps({"model": name, "info": info, "dataset": gt["name"], "images": preds,
                               "timing": {"mean_ms": 1000 * sum(times) / len(times), "note": "MPS fp16, excludes cached detectors"}}))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
