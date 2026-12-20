"""Does a second, zoomed view of the upper body help a small backbone? (D-017)

Linear probe on frozen TinyCLIP-8M features: full crop vs [full crop, upper-body crop].
Upper body = top 45% of the person crop (head, hair, shoulders), letterboxed to 224 px.
  uv run python scripts/probe_upper_body.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from train_gender_clf import build_model, letterbox, to_tensor  # noqa: E402

DATA = Path("data/oi_crops")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
UPPER = 0.45


def upper(im: Image.Image, frac: float = UPPER) -> Image.Image:
    w, h = im.size
    return im.crop((0, 0, w, max(8, int(h * frac)))) if h > 1.2 * w else im  # wide crops are already close-ups


@torch.no_grad()
def feats(backbone, files, view):
    out = []
    for i in range(0, len(files), 256):
        xs = []
        for f in files[i: i + 256]:
            im = Image.open(DATA / "images" / f).convert("RGB")
            xs.append(to_tensor(letterbox(view(im), 224)))
        out.append(backbone(torch.stack(xs).to(DEV)).float().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    meta = pd.read_csv(DATA / "meta.csv")
    full_cache = np.load(DATA / "emb_tinyclip8m_lb224.npz")["clean"]
    tr_idx = meta.index[meta.split == "train"].to_series().sample(12000, random_state=0).values
    va_idx = meta.index[meta.split == "val"].values
    m = build_model("tinyclip8m").to(DEV).eval()
    backbone = nn.Sequential(m.pre, m.backbone)
    Utr = feats(backbone, meta.file.values[tr_idx].tolist(), upper)
    Uva = feats(backbone, meta.file.values[va_idx].tolist(), upper)
    y = (meta.label == "woman").values
    res = {}
    for name, Xtr, Xva in [
        ("full", full_cache[tr_idx], full_cache[va_idx]),
        ("upper", Utr, Uva),
        ("full+upper", np.hstack([full_cache[tr_idx], Utr]), np.hstack([full_cache[va_idx], Uva])),
    ]:
        clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(Xtr, y[tr_idx])
        p = clf.predict_proba(Xva)[:, 1]
        res[name] = {"val_auc": round(float(roc_auc_score(y[va_idx], p)), 4), "val_acc": round(float(((p >= 0.5) == y[va_idx]).mean()), 4)}
        print(name, res[name], flush=True)
    np.save(DATA / "emb_tinyclip8m_upper_val.npy", Uva)
    Path("results/upper_body_probe.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
