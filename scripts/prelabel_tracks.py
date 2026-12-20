"""Pre-label Tier 2 tracks with a strong model, averaging P(woman) over each track's crops.

  envs/mivolo/bin/python scripts/prelabel_tracks.py --model mivolo
  uv run python scripts/prelabel_tracks.py --model siglip2-so400m
Output: data/tier2/prelabels_<model>.json  {video: {track_id: {"p_woman": float, "n": int}}}
These are only *suggestions* shown on the review sheets (docs/DECISIONS.md D-007).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

T2 = Path("data/tier2")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
YUNET = Path("models/yunet/face_detection_yunet_2023mar.onnx")


def crops_by_track(vdir: Path) -> dict[str, list[Path]]:
    out = defaultdict(list)
    for p in sorted((vdir / "crops").glob("t*_f*.jpg")):
        tid = re.match(r"t(\d+)_f", p.name).group(1)
        out[tid].append(p)
    return out


class MiVOLO:
    def __init__(self):
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

        cfg = AutoConfig.from_pretrained("iitolstykh/mivolo_v2", trust_remote_code=True)
        self.model = AutoModelForImageClassification.from_pretrained(
            "iitolstykh/mivolo_v2", trust_remote_code=True, torch_dtype=torch.float16).to(DEV).eval()
        self.proc = AutoImageProcessor.from_pretrained("iitolstykh/mivolo_v2", trust_remote_code=True)
        self.fidx = [k for k, v in cfg.gender_id2label.items() if str(v).lower().startswith("f")][0]
        self.face = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6, 0.3, 50)

    @torch.no_grad()
    def __call__(self, paths: list[Path]) -> list[float]:
        bodies, faces = [], []
        for p in paths:
            b = cv2.imread(str(p))
            h, w = b.shape[:2]
            self.face.setInputSize((w, h))
            _, f = self.face.detect(b)
            fc = None
            if f is not None and len(f):
                x, y, fw, fh = [int(v) for v in f[0][:4]]
                if fw >= 10 and fh >= 10:
                    fc = b[max(0, y): y + fh, max(0, x): x + fw]
            bodies.append(b)
            faces.append(fc)
        fi = self.proc(images=faces)["pixel_values"].to(dtype=self.model.dtype, device=DEV)
        bi = self.proc(images=bodies)["pixel_values"].to(dtype=self.model.dtype, device=DEV)
        out = self.model(faces_input=fi, body_input=bi)
        res = []
        for c, pr in zip(out.gender_class_idx.view(-1).cpu().tolist(), out.gender_probs.float().view(-1).cpu().tolist()):
            res.append(_female_prob(c, pr, self.fidx))
        return res


class SigLIP:
    def __init__(self, ckpt="google/siglip2-so400m-patch14-224"):
        from transformers import AutoModel, AutoProcessor

        self.proc = AutoProcessor.from_pretrained(ckpt)
        self.model = AutoModel.from_pretrained(ckpt, torch_dtype=torch.float16).to(DEV).eval()
        texts = ["a photo of a man.", "a photo of a boy.", "a photo of a male person.",
                 "a photo of a woman.", "a photo of a girl.", "a photo of a female person."]
        t = self.proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(DEV)
        with torch.no_grad():
            e = self.model.get_text_features(**t)
            e = e if isinstance(e, torch.Tensor) else e.pooler_output
        e = e / e.norm(dim=-1, keepdim=True)
        self.text = torch.stack([e[:3].mean(0), e[3:].mean(0)])
        self.text = self.text / self.text.norm(dim=-1, keepdim=True)
        self.scale = self.model.logit_scale.exp()

    @torch.no_grad()
    def __call__(self, paths):
        ims = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths]
        x = self.proc(images=ims, return_tensors="pt").to(DEV)
        x["pixel_values"] = x["pixel_values"].half()
        e = self.model.get_image_features(**x)
        e = e if isinstance(e, torch.Tensor) else e.pooler_output
        e = e / e.norm(dim=-1, keepdim=True)
        return torch.softmax((self.scale * e @ self.text.T).float(), -1)[:, 1].cpu().tolist()


def _female_prob(cls_idx, pr, fidx) -> float:
    """MiVOLO returns either the winning class prob (scalar) or per-class probs (list)."""
    if isinstance(pr, (list, tuple)):
        return float(pr[fidx])
    return float(pr) if cls_idx == fidx else 1.0 - float(pr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mivolo", "siglip2-so400m-224"], required=True)
    a = ap.parse_args()
    m = MiVOLO() if a.model == "mivolo" else SigLIP()
    vids = [v.replace(".mp4", "") for v in json.loads((T2 / "selected.json").read_text())]
    out_path = T2 / f"prelabels_{a.model}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for v in vids:
        if v in out:
            continue
        res = {}
        for tid, paths in crops_by_track(T2 / v).items():
            pw = m(paths)
            res[tid] = {"p_woman": float(np.mean(pw)), "per_crop": [round(x, 3) for x in pw], "n": len(pw)}
        out[v] = res
        out_path.write_text(json.dumps(out))
        print(f"  {v}: {len(res)} tracks", flush=True)


if __name__ == "__main__":
    main()
