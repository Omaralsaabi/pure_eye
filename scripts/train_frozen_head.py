"""Gender classifier = frozen TinyCLIP ViT-8M/16 (MIT) + small MLP head (docs/DECISIONS.md D-015).

  uv run python scripts/train_frozen_head.py
1. Extract TinyCLIP pooled features for every Open Images crop, twice: the clean crop and
   one copy with a random "video" degradation (low resolution, blur, JPEG, colour, partial view).
2. Train heads on CPU: logistic regression (human labels), MLP (human labels), MLP with
   distillation targets (0.5 human + 0.5 SigLIP teacher). Pick the best on held-out crops.
3. Save models/pure_eye/tinyclip8m_mlp/best.pt, loadable by PureEyeGenderClf / export_onnx.py.
"""

from __future__ import annotations

import json
import random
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
from train_gender_clf import Crops, build_model, letterbox, to_tensor  # noqa: E402

DATA = Path("data/oi_crops")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
import argparse

AP = argparse.ArgumentParser()
AP.add_argument("--backbone", default="tinyclip8m", choices=["tinyclip8m", "tinyclip39m"])
AP.add_argument("--aug-frac", type=float, default=1.0, help="share of training crops that also get a degraded copy")
ARGS = AP.parse_args()
OUT = Path(f"models/pure_eye/{ARGS.backbone}_mlp")


@torch.no_grad()
def extract(backbone: nn.Module, files: list[str], augment: bool, bs: int = 256) -> np.ndarray:
    aug = Crops(pd.DataFrame({"file": [], "label": []}), 224, True).aug
    rng_state = random.getstate()
    random.seed(1)
    feats = []
    for i in range(0, len(files), bs):
        xs = []
        for f in files[i: i + bs]:
            im = Image.open(DATA / "images" / f).convert("RGB")
            if augment:
                im = aug(im)
            xs.append(to_tensor(letterbox(im, 224)))
        e = backbone(torch.stack(xs).to(DEV))
        feats.append(e.float().cpu().numpy())
        if (i // bs) % 50 == 0:
            print(f"  {'aug' if augment else 'clean'} {i}/{len(files)}", flush=True)
    random.setstate(rng_state)
    return np.concatenate(feats)


class MLPHead(nn.Module):
    def __init__(self, d: int, h: int = 512, p: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x)


def train_mlp(Xtr, ytr, Xva, yva, epochs=40, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    m = MLPHead(Xtr.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    pos = float((ytr >= 0.5).mean())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - pos) / pos]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = -1, None
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 1024):
            idx = perm[i: i + 1024]
            loss = crit(m(Xt[idx]).view(-1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            p = torch.sigmoid(m(torch.tensor(Xva)).view(-1)).numpy()
        auc = roc_auc_score(yva, p)
        if auc > best:
            best, best_state = auc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    return m, best


def main() -> None:
    meta = pd.read_csv(DATA / "meta.csv").merge(pd.read_csv(DATA / "teacher_siglip2-base-patch16-224.csv"), on="file")
    full = build_model(ARGS.backbone).to(DEV).eval()
    backbone = nn.Sequential(full.pre, full.backbone)
    cache = DATA / f"emb_{ARGS.backbone}_lb224_aug{ARGS.aug_frac:g}.npz"
    if ARGS.backbone == "tinyclip8m" and (DATA / "emb_tinyclip8m_lb224.npz").exists():
        cache = DATA / "emb_tinyclip8m_lb224.npz"
    if cache.exists():
        z = np.load(cache)
        Xc, Xa = z["clean"], z["aug"]
    else:
        Xc = extract(backbone, meta.file.tolist(), False)
        tr_files = meta[meta.split == "train"].file.tolist()
        n_aug = int(len(tr_files) * ARGS.aug_frac)
        Xa = extract(backbone, tr_files[:n_aug], True)
        np.savez(cache, clean=Xc, aug=Xa)
    tr, va = (meta.split == "train").values, (meta.split == "val").values
    y = (meta.label == "woman").values.astype(np.float32)
    t = meta.p_teacher.values.astype(np.float32)
    n_aug = len(Xa)
    Xtr = np.concatenate([Xc[tr], Xa])
    ytr = np.concatenate([y[tr], y[tr][:n_aug]])
    ttr = np.concatenate([t[tr], t[tr][:n_aug]])
    Xva, yva = Xc[va], y[va]
    res = {}
    lr = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(Xtr, ytr)
    p = lr.predict_proba(Xva)[:, 1]
    res["logreg_human"] = float(roc_auc_score(yva, p))
    print("logreg human", res["logreg_human"], flush=True)
    smooth = ytr * 0.95 + 0.025
    m_h, res["mlp_human"] = train_mlp(Xtr, smooth, Xva, yva)
    print("mlp human", res["mlp_human"], flush=True)
    m_kd, res["mlp_kd"] = train_mlp(Xtr, 0.5 * smooth + 0.5 * ttr, Xva, yva)
    print("mlp kd", res["mlp_kd"], flush=True)
    best_name = max(("mlp_human", "mlp_kd"), key=lambda k: res[k])
    head = m_h if best_name == "mlp_human" else m_kd
    with torch.no_grad():
        p = torch.sigmoid(head(torch.tensor(Xva)).view(-1)).numpy()
    res.update(chosen=best_name, val_acc=float(((p >= 0.5) == (yva == 1)).mean()),
               val_acc_man=float((p[yva == 0] < 0.5).mean()), val_acc_woman=float((p[yva == 1] >= 0.5).mean()))
    # assemble the deployable model: frozen TinyCLIP + MLP head
    full = full.cpu()
    full.head = head.net
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": f"{ARGS.backbone}_mlp", "size": 224, "state": full.state_dict(), "metrics": res,
                "params_m": sum(p.numel() for p in full.parameters()) / 1e6}, OUT / "best.pt")
    Path(f"results/{ARGS.backbone}_mlp.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
