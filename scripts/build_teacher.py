"""Teacher for distillation (docs/DECISIONS.md D-012): logistic regression on frozen SigLIP 2
image features, trained on the human labels of the Open Images crops (all Apache-2.0 / CC BY).

  uv run python scripts/build_teacher.py --ckpt google/siglip2-base-patch16-224

Train crops get *out-of-fold* teacher probabilities (5-fold cross-fitting), so the student
never sees a teacher score that was fitted on that same crop. Output:
  data/oi_crops/teacher_<name>.csv   file, p_teacher
  results/teacher_<name>.json        val AUC / accuracy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA = Path("data/oi_crops")


def embed(ckpt: str, files: list[str], bs: int = 128) -> np.ndarray:
    from transformers import AutoModel, AutoProcessor

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(ckpt)
    m = AutoModel.from_pretrained(ckpt, dtype=torch.float16).to(dev).eval()
    out = []
    for i in range(0, len(files), bs):
        ims = [Image.open(DATA / "images" / f).convert("RGB") for f in files[i: i + bs]]
        x = proc(images=ims, return_tensors="pt").to(dev)
        x["pixel_values"] = x["pixel_values"].half()
        with torch.no_grad():
            e = m.get_image_features(**x)
            e = e if isinstance(e, torch.Tensor) else e.pooler_output
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        if (i // bs) % 100 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="google/siglip2-base-patch16-224")
    ap.add_argument("--C", type=float, default=2.0)
    a = ap.parse_args()
    name = a.ckpt.split("/")[-1]
    meta = pd.read_csv(DATA / "meta.csv")
    emb_path = DATA / f"emb_{name}.npy"
    if emb_path.exists():
        X = np.load(emb_path)
    else:
        X = embed(a.ckpt, meta.file.tolist())
        np.save(emb_path, X)
    y = (meta.label == "woman").values
    tr = (meta.split == "train").values
    p = np.zeros(len(meta))
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    idx = np.where(tr)[0]
    for k, (a_, b_) in enumerate(skf.split(idx, y[idx])):
        clf = LogisticRegression(C=a.C, max_iter=5000, class_weight="balanced").fit(X[idx[a_]], y[idx[a_]])
        p[idx[b_]] = clf.predict_proba(X[idx[b_]])[:, 1]
        print(f"  fold {k} done", flush=True)
    full = LogisticRegression(C=a.C, max_iter=5000, class_weight="balanced").fit(X[tr], y[tr])
    p[~tr] = full.predict_proba(X[~tr])[:, 1]
    pd.DataFrame({"file": meta.file, "p_teacher": p.round(5)}).to_csv(DATA / f"teacher_{name}.csv", index=False)
    yv, pv = y[~tr], p[~tr]
    rep = {
        "teacher": f"logreg(C={a.C}) on {a.ckpt} image features",
        "val_auc": float(roc_auc_score(yv, pv)),
        "val_acc": float(((pv >= 0.5) == yv).mean()),
        "val_acc_man": float((pv[~yv] < 0.5).mean()),
        "val_acc_woman": float((pv[yv] >= 0.5).mean()),
        "train_oof_auc": float(roc_auc_score(y[tr], p[tr])),
    }
    Path("results").mkdir(exist_ok=True)
    Path(f"results/teacher_{name}.json").write_text(json.dumps(rep, indent=1))
    # keep the fitted head so the teacher can also be benchmarked as a two-stage model
    import joblib

    joblib.dump(full, f"models/pure_eye/teacher_{name}.joblib")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
