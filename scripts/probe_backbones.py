"""Which small backbone already "knows" gender? Linear probe on frozen features (D-014).

Same crops for every backbone: 6,000 training crops, the full 5,855 held-out crops,
letterboxed to 224 px. Logistic regression on L2-normalised features.
  uv run python scripts/probe_backbones.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from train_gender_clf import letterbox  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
DATA = Path("data/oi_crops")


def timm_backbone(name, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), **kw):
    import timm

    m = timm.create_model(name, pretrained=True, num_classes=0, **kw).to(DEV).eval()
    return m, mean, std


def tinyclip(name):
    from transformers import CLIPModel

    m = CLIPModel.from_pretrained(name).vision_model.to(DEV).eval()

    class W(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m  # registered, so the parameter count is right

        def forward(self, x):
            return self.m(pixel_values=x).pooler_output

    return W(), (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)


BACKBONES_ALL = {
    "mobilenetv4_conv_small (2.5M, IN-1k)": lambda: timm_backbone("mobilenetv4_conv_small.e2400_r224_in1k"),
    "vit_tiny_patch16 (5.5M, IN-21k)": lambda: timm_backbone("vit_tiny_patch16_224.augreg_in21k", (0.5,) * 3, (0.5,) * 3),
    "TinyCLIP ViT-8M/16 (YFCC15M)": lambda: tinyclip("wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"),
    "DINOv2 ViT-S/14 (21M)": lambda: timm_backbone("vit_small_patch14_dinov2.lvd142m", img_size=224),
}


BACKBONES_MORE = {
    "TinyCLIP ViT-39M/16 (YFCC15M)": lambda: tinyclip("wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M"),
    "TinyCLIP ViT-40M/32 (LAION-400M)": lambda: tinyclip("wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M"),
}
import os

BACKBONES = BACKBONES_MORE if os.environ.get("PE_PROBE") == "more" else BACKBONES_ALL


@torch.no_grad()
def embed(model, mean, std, files, bs=128):
    mean_t = torch.tensor(mean, device=DEV).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=DEV).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(files), bs):
        ims = [np.asarray(letterbox(Image.open(DATA / "images" / f).convert("RGB"), 224), np.float32) / 255 for f in files[i: i + bs]]
        x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).to(DEV)
        e = model((x - mean_t) / std_t)
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    meta = pd.read_csv(DATA / "meta.csv")
    tr = meta[meta.split == "train"].sample(6000, random_state=0)
    va = meta[meta.split == "val"]
    ytr, yva = (tr.label == "woman").values, (va.label == "woman").values
    res = {}
    for name, fn in BACKBONES.items():
        model, mean, std = fn()
        n_params = sum(p.numel() for p in model.parameters()) / 1e6 or getattr(model, "n_params", 0)
        t = time.time()
        Xtr, Xva = embed(model, mean, std, tr.file.tolist()), embed(model, mean, std, va.file.tolist())
        clf = LogisticRegression(C=2.0, max_iter=5000, class_weight="balanced").fit(Xtr, ytr)
        p = clf.predict_proba(Xva)[:, 1]
        res[name] = {"params_m": round(n_params, 1), "val_auc": round(float(roc_auc_score(yva, p)), 4),
                     "val_acc": round(float(((p >= 0.5) == yva).mean()), 4), "sec": round(time.time() - t)}
        print(name, res[name], flush=True)
        del model
    res["reference: SigLIP 2 base teacher (93M, 6k crops)"] = {"val_auc": 0.9624, "val_acc": 0.8965}
    out = Path("results/backbone_probe.json")
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(res)
    out.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
