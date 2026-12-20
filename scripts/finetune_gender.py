"""Fine-tune the last blocks of TinyCLIP on "video-like" person crops (docs/DECISIONS.md D-022).

  uv run python scripts/finetune_gender.py --name tinyclip39m_ft --blocks 4 --epochs 2
Starts from the frozen-backbone model with its trained head (linear probe first, then fine-tune:
the order that keeps pretrained features intact). Early blocks stay frozen. Training data is
Open Images train only. Reports accuracy on held-out Open Images crops, the same crops degraded,
and Tier 2 *dev* video crops (never trained on).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from train_gender_clf import Crops, build_model, letterbox, to_tensor  # noqa: E402

DATA = Path("data/oi_crops")
DEV_CROPS = Path("runs/dev_crops")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


class VideoCrops(Dataset):
    """Open Images crops with the old degradations plus: other people in front, tiny figures."""

    def __init__(self, df: pd.DataFrame, root: Path, mode: str):
        self.files, self.y = df.file.tolist(), (df.label == "woman").astype(np.float32).tolist()
        self.root, self.mode = root, mode
        self.base = Crops(pd.DataFrame({"file": [], "label": []}), 224, True)

    def __len__(self):
        return len(self.files)

    def _open(self, i):
        return Image.open(self.root / self.files[i]).convert("RGB")

    def occlude(self, im: Image.Image) -> Image.Image:
        """Paste part of another person over one side or the lower part, as in a crowd."""
        w, h = im.size
        o = self._open(random.randrange(len(self.files)))
        k = random.uniform(0.8, 1.3) * h / o.size[1]
        o = o.resize((max(4, int(o.size[0] * k)), max(4, int(o.size[1] * k))), Image.BILINEAR)
        share = random.uniform(0.15, 0.45)
        im = im.copy()
        if random.random() < 0.75:  # neighbour from the left or right
            x = int(w * share) - o.size[0] if random.random() < 0.5 else int(w * (1 - share))
            im.paste(o, (x, int(h * random.uniform(-0.1, 0.3))))
        else:  # someone in front hides the legs
            im.paste(o, (int(w * random.uniform(-0.3, 0.3)), int(h * (1 - share))))
        return im

    def tiny(self, im: Image.Image) -> Image.Image:
        h = random.uniform(28, 110)  # a person this many pixels tall, then enlarged by the letterbox
        k = h / im.size[1]
        if k >= 1:
            return im
        return im.resize((max(6, int(im.size[0] * k)), int(h)), random.choice([Image.BILINEAR, Image.BOX, Image.BICUBIC]))

    def __getitem__(self, i):
        im = self._open(i)
        if self.mode == "degraded":  # fixed degradation per image, so epochs are comparable
            st = random.getstate()
            random.seed(i)
        if self.mode != "clean":
            if random.random() < 0.35:
                im = self.occlude(im)
            im = self.base.aug(im)
            if random.random() < 0.35:
                im = self.tiny(im)
        if self.mode == "degraded":
            random.setstate(st)
        return to_tensor(letterbox(im, 224)), self.y[i]


@torch.no_grad()
def predict(model, dl) -> np.ndarray:
    model.eval()
    return np.concatenate([torch.sigmoid(model(x.to(DEV)).float().view(-1)).cpu().numpy() for x, _ in dl])


def balanced(y, p) -> float:
    return float(((p[y == 1] >= 0.5).mean() + (p[y == 0] < 0.5).mean()) / 2)


def report(model, loaders, dev_meta) -> dict:
    out = {}
    for k, dl in loaders.items():
        p, y = predict(model, dl), np.array(dl.dataset.y)
        out[k] = {"auc": round(float(roc_auc_score(y, p)), 4), "bacc": round(balanced(y, p), 4)}
        if k == "video_dev":
            lo = np.log(np.clip(p, 0.02, 0.98) / (1 - np.clip(p, 0.02, 0.98)))
            t = dev_meta.assign(lo=lo).groupby(["video", "track"]).agg(lo=("lo", "mean"), y=("label", "first"))
            ty, tp = (t.y == "woman").values.astype(int), 1 / (1 + np.exp(-t.lo.values))
            out["video_dev_track"] = {"auc": round(float(roc_auc_score(ty, tp)), 4), "bacc": round(balanced(ty, tp), 4)}
            # every video counts equally, so one long video cannot decide
            e = dev_meta.assign(ok=(p >= 0.5) == (dev_meta.label == "woman").values).groupby("video").ok.mean()
            out[k]["acc_mean_over_videos"] = round(float(e.mean()), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="models/pure_eye/tinyclip39m_mlp/best.pt")
    ap.add_argument("--name", default="tinyclip39m_ft")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=2e-4)
    ap.add_argument("--decay", type=float, default=0.75)
    ap.add_argument("--eval-every", type=int, default=1200)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    st = torch.load(a.init, map_location="cpu", weights_only=False)
    model = build_model(st["arch"])
    model.load_state_dict(st["state"])
    model = model.to(DEV)
    meta = pd.read_csv(DATA / "meta.csv")
    va = meta[meta.split == "val"].reset_index(drop=True)
    dm = pd.read_csv(DEV_CROPS / "meta.csv", dtype={"track": str})
    kw = dict(batch_size=128, num_workers=4)
    loaders = {"still": DataLoader(VideoCrops(va, DATA / "images", "clean"), **kw),
               "still_degraded": DataLoader(VideoCrops(va, DATA / "images", "degraded"), **kw),
               "video_dev": DataLoader(VideoCrops(dm, DEV_CROPS, "clean"), **kw)}
    r0 = report(model, loaders, dm)
    print("start", json.dumps(r0), flush=True)
    if a.eval_only:
        return
    tr = [meta[meta.split == "train"]]
    if (DATA / "meta_extra.csv").exists():
        tr.append(pd.read_csv(DATA / "meta_extra.csv"))
    tr = pd.concat(tr).reset_index(drop=True)
    pos = float((tr.label == "woman").mean())
    dl = DataLoader(VideoCrops(tr, DATA / "images", "train"), batch_size=a.bs, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    vis = model.backbone.v
    layers = vis.encoder.layers
    n = len(layers)
    for p in model.parameters():
        p.requires_grad_(False)
    groups = [{"params": list(model.head.parameters()), "lr": a.head_lr}]
    for d, i in enumerate(range(n - 1, n - 1 - a.blocks, -1)):
        groups.append({"params": list(layers[i].parameters()), "lr": a.lr * a.decay**d})
    groups.append({"params": list(vis.post_layernorm.parameters()), "lr": a.lr})
    for g in groups:
        for p in g["params"]:
            p.requires_grad_(True)
    train_p = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    base_lr = [g["lr"] for g in opt.param_groups]
    total, warm = int(len(dl) * a.epochs), 300
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - pos) / pos], device=DEV))
    ema = [p.detach().clone() for p in train_p]
    out = Path("models/pure_eye") / a.name
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(tr):,} crops ({pos:.1%} women), {total} steps, training {sum(p.numel() for p in train_p) / 1e6:.1f}M params", flush=True)
    log, best, step, t0, run = [{"step": 0, **r0}], -1.0, 0, time.time(), 0.0
    while step < total:
        for x, y in dl:
            if step >= total:
                break
            f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, b in zip(opt.param_groups, base_lr):
                g["lr"] = b * f
            model.train()
            y = y.float().to(DEV) * 0.95 + 0.025
            loss = crit(model(x.to(DEV)).view(-1), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(train_p, 1.0)
            opt.step()
            with torch.no_grad():
                for e, p in zip(ema, train_p):
                    e.lerp_(p, 1 - min(0.999, (step + 1) / (step + 10)))
            run += float(loss) if step % 20 == 0 else 0.0
            step += 1
            if step % 200 == 0:
                print(f"  step {step}/{total} loss {run / 10:.4f} {1000 * (time.time() - t0) / step:.0f} ms/step", flush=True)
                run = 0.0
            if step % a.eval_every == 0 or step == total:
                keep = [p.detach().clone() for p in train_p]
                with torch.no_grad():
                    for p, e in zip(train_p, ema):
                        p.copy_(e)
                r = report(model, loaders, dm)
                log.append({"step": step, **r})
                print(step, json.dumps(r), flush=True)
                sel = r["still_degraded"]["auc"]  # selection uses Open Images only, not the video labels
                if sel > best:
                    best = sel
                    torch.save({"arch": st["arch"], "size": 224, "state": model.state_dict(), "metrics": r, "params_m": st.get("params_m")}, out / "best.pt")
                with torch.no_grad():
                    for p, k in zip(train_p, keep):
                        p.copy_(k)
                (out / "train_log.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))


if __name__ == "__main__":
    main()
