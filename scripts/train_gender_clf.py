"""Train the pure_eye gender classifier on Open Images person crops (docs/DECISIONS.md D-009).

  uv run python scripts/train_gender_clf.py --arch mobilenetv4_conv_medium.e500_r256_in1k --size 224 --epochs 12

Input: a person crop, letterboxed (aspect kept, grey padding) to size x size.
Output: one logit; sigmoid = P(woman).
Augmentations target the "hard video" brief: low resolution (down/up-scaling), motion
blur, JPEG artefacts, colour shifts, partial crops (people cut by the frame edge).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

DATA = Path("data/oi_crops")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def letterbox(im: Image.Image, size: int, fill=(114, 114, 114)) -> Image.Image:
    w, h = im.size
    s = size / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    out = Image.new("RGB", (size, size), fill)
    out.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    return out


def to_tensor(im: Image.Image) -> torch.Tensor:
    a = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


class Crops(Dataset):
    def __init__(self, df: pd.DataFrame, size: int, train: bool):
        self.files = df.file.tolist()
        self.y = (df.label == "woman").astype(np.float32).tolist()
        # distillation target (D-012): mix of human label and teacher probability, if provided
        self.t = df.p_teacher.astype(np.float32).tolist() if "p_teacher" in df else [float("nan")] * len(df)
        self.size, self.train = size, train

    def __len__(self):
        return len(self.files)

    def aug(self, im: Image.Image) -> Image.Image:
        r = random.random
        w, h = im.size
        if r() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        if r() < 0.4:  # partial view: keep a random 70-100% window (frame edges, occlusion)
            cw, ch = int(w * random.uniform(0.7, 1)), int(h * random.uniform(0.7, 1))
            x, y = random.randint(0, w - cw), random.randint(0, h - ch)
            im = im.crop((x, y, x + cw, y + ch))
        if r() < 0.35:  # low resolution: small / distant people
            f = random.uniform(0.15, 0.6)
            sw, sh = max(8, int(im.size[0] * f)), max(16, int(im.size[1] * f))
            im = im.resize((sw, sh), Image.BILINEAR).resize(im.size, Image.BILINEAR)
        if r() < 0.2:
            im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 2.0)))
        if r() < 0.3:  # video compression
            b = io.BytesIO()
            im.save(b, "JPEG", quality=random.randint(20, 70))
            im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
        a = np.asarray(im, np.float32)
        if r() < 0.8:  # brightness / contrast / colour cast
            a = a * random.uniform(0.6, 1.4) + random.uniform(-30, 30)
            a = a * np.array([random.uniform(0.85, 1.15) for _ in range(3)], np.float32)
        if r() < 0.1:
            a = a.mean(axis=2, keepdims=True).repeat(3, axis=2)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    def __getitem__(self, i):
        im = Image.open(DATA / "images" / self.files[i]).convert("RGB")
        if self.train:
            im = self.aug(im)
        return to_tensor(letterbox(im, self.size)), torch.tensor(self.y[i]), torch.tensor(self.t[i])


class _ClipVision(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, x):
        return self.v(pixel_values=x).pooler_output


class Renorm(nn.Module):
    """Inputs arrive ImageNet-normalised (to_tensor); convert to the backbone's own normalisation.
    Living inside the model means the exported ONNX needs no special preprocessing."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("a", torch.tensor(STD / np.array(std, np.float32)).view(1, 3, 1, 1))
        self.register_buffer("b", torch.tensor((MEAN - np.array(mean, np.float32)) / np.array(std, np.float32)).view(1, 3, 1, 1))

    def forward(self, x):
        return x * self.a + self.b


class WithHead(nn.Module):
    def __init__(self, pre, backbone, dim, feat=lambda o: o):
        super().__init__()
        self.pre, self.backbone, self.feat = pre, backbone, feat
        self.head = nn.Linear(dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.feat(self.backbone(self.pre(x))))


def build_model(arch: str) -> nn.Module:
    if arch == "tinyclip8m":
        from transformers import CLIPModel

        v = CLIPModel.from_pretrained("wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M").vision_model
        return WithHead(Renorm((0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)),
                        _ClipVision(v), v.config.hidden_size)
    if arch == "tinyclip39m":
        from transformers import CLIPModel

        v = CLIPModel.from_pretrained("wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M").vision_model
        return WithHead(Renorm((0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)),
                        _ClipVision(v), v.config.hidden_size)
    if arch in ("tinyclip8m_mlp", "tinyclip39m_mlp"):
        # frozen TinyCLIP + MLP head (scripts/train_frozen_head.py); same layout as MLPHead.net
        m = build_model(arch[: -len("_mlp")])
        d = m.head.in_features
        m.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 1))
        return m
    if arch == "vit_tiny_in21k":
        b = timm.create_model("vit_tiny_patch16_224.augreg_in21k", pretrained=True, num_classes=0)
        return WithHead(Renorm((0.5,) * 3, (0.5,) * 3), b, b.num_features)
    if arch == "dinov2s":
        b = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
        return WithHead(nn.Identity(), b, b.num_features)
    if arch.startswith("dinov2"):
        from transformers import AutoModel

        class Dino(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = AutoModel.from_pretrained("facebook/dinov2-small")
                self.head = nn.Linear(self.backbone.config.hidden_size, 1)

            def forward(self, x):
                return self.head(self.backbone(pixel_values=x).pooler_output)

        return Dino()
    m = timm.create_model(arch, pretrained=True, num_classes=1)
    head = m.get_classifier()
    nn.init.zeros_(head.weight)  # start at logit 0 (P = 0.5): avoids the early blow-up seen with random init
    nn.init.zeros_(head.bias)
    return m


@torch.no_grad()
def evaluate(model, loader, dev) -> dict:
    model.eval()
    ps, ys = [], []
    for x, y, _t in loader:
        ps.append(torch.sigmoid(model(x.to(dev)).float().view(-1)).cpu())
        ys.append(y)
    p, y = torch.cat(ps).numpy(), torch.cat(ys).numpy()
    acc = float(((p >= 0.5) == (y == 1)).mean())
    order = np.argsort(-p)
    yy = y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    auc = float(np.trapezoid(tp / max(tp[-1], 1), fp / max(fp[-1], 1)))
    return {"acc": acc, "auc": auc, "acc_man": float((p[y == 0] < 0.5).mean()), "acc_woman": float((p[y == 1] >= 0.5).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenetv4_conv_medium.e500_r256_in1k")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--name")
    ap.add_argument("--teacher", help="CSV with file,p_teacher (scripts/build_teacher.py)")
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of the teacher in the target")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    random.seed(0)
    meta = pd.read_csv(DATA / "meta.csv")
    if a.teacher:
        meta = meta.merge(pd.read_csv(a.teacher), on="file", how="left")
    tr, va = meta[meta.split == "train"], meta[meta.split == "val"]
    if a.limit:
        tr = tr.sample(min(a.limit, len(tr)), random_state=0)
    dl_tr = DataLoader(Crops(tr, a.size, True), batch_size=a.bs, shuffle=True, num_workers=8, persistent_workers=True, drop_last=True)
    dl_va = DataLoader(Crops(va, a.size, False), batch_size=a.bs * 2, num_workers=4)
    model = build_model(a.arch).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    # class balance: weight positives so both genders count equally
    pos = float((tr.label == "woman").mean())
    pos_weight = torch.tensor([(1 - pos) / pos], device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    print(f"device {dev}", flush=True)
    name = a.name or f"{a.arch.split('.')[0]}_{a.size}"
    out = Path("models/pure_eye") / name
    out.mkdir(parents=True, exist_ok=True)
    log, best = [], -1.0
    print(f"{name}: {n_params:.1f}M params, train {len(tr)} val {len(va)}, women {pos:.2%}, {len(dl_tr)} steps/epoch", flush=True)
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for i, (x, y, t) in enumerate(dl_tr):
            x, y, t = x.to(dev), y.to(dev), t.to(dev)
            y = y * (1 - a.smooth) + 0.5 * a.smooth
            if a.teacher:
                y = torch.where(torch.isnan(t), y, (1 - a.alpha) * y + a.alpha * t)
            loss = crit(model(x).view(-1), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        m = evaluate(model, dl_va, dev)
        m.update(epoch=ep + 1, loss=tot / len(dl_tr), sec=round(time.time() - t0))
        log.append(m)
        print(json.dumps(m), flush=True)
        if m["auc"] > best:
            best = m["auc"]
            torch.save({"arch": a.arch, "size": a.size, "state": model.state_dict(), "metrics": m, "params_m": n_params}, out / "best.pt")
    (out / "train_log.json").write_text(json.dumps({"args": vars(a), "log": log, "params_m": n_params}, indent=1))
    print(f"best val AUC {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
