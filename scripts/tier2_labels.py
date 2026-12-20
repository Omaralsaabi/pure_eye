"""Tier 2 track labelling workflow (docs/DECISIONS.md D-007).

  plan      combine model pre-labels; decide which tracks need a visual review
  sheets    render contact sheets for the review queue (runs/review/*.jpg)
  finalize  merge auto labels + review verdicts into data/tier2/labels.json

Rules:
  - tallest box < MIN_H px            -> unsure (too small to judge)        [provenance: too-small]
  - MiVOLO and SigLIP-so400m (224 px, fp16) both >= 0.85 or both <= 0.15 -> provisional label [auto-agree]
    (a random 15% of these is also reviewed to measure how often they are wrong)
  - everything else                   -> visual review by Claude            [review]
Review verdicts live in data/tier2/review_verdicts.json: {video: {track: "man"|"woman"|"unsure"}}.
Human corrections from the review page (scripts/make_review_page.py) go in
data/tier2/human_corrections.json: {"video/track": "man"|"woman"|"unsure"}. `finalize` applies
them last, so they override every automatic label and every Claude verdict.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np

T2 = Path("data/tier2")
MIN_H = 48
MIN_H_SCORED = 100  # D-010: below this even a careful visual check can't judge gender reliably
CONF = 0.85
SAMPLE = 0.15


def plan() -> dict:
    pm = json.loads((T2 / "prelabels_mivolo.json").read_text())
    ps = json.loads((T2 / "prelabels_siglip2-so400m-224.json").read_text())
    vids = [v.replace(".mp4", "") for v in json.loads((T2 / "selected.json").read_text())]
    rng = random.Random(0)
    out, stats = {}, {"too-small": 0, "auto-agree": 0, "review": 0, "sampled": 0, "pp-ignore": 0}
    for v in vids:
        meta = json.loads((T2 / v / "tracks.json").read_text())
        out[v] = {}
        for tid, tr in meta["tracks"].items():
            if tr["pp_ignore"]:
                stats["pp-ignore"] += 1
                continue
            hmax = max(b[3] - b[1] for b in tr["boxes"].values())
            a, b = pm.get(v, {}).get(tid), ps.get(v, {}).get(tid)
            e = {"hmax": round(hmax), "p_mivolo": a and round(a["p_woman"], 3), "p_siglip": b and round(b["p_woman"], 3)}
            if hmax < MIN_H:
                e.update(auto="unsure", how="too-small", review=False)
            elif a and b and ((a["p_woman"] >= CONF and b["p_woman"] >= CONF) or (a["p_woman"] <= 1 - CONF and b["p_woman"] <= 1 - CONF)):
                e.update(auto="woman" if a["p_woman"] >= 0.5 else "man", how="auto-agree", review=rng.random() < SAMPLE)
                stats["sampled"] += e["review"]
            else:
                e.update(auto=None, how="review", review=True)
            stats[e["how"]] += 1
            out[v][tid] = e
    (T2 / "label_plan.json").write_text(json.dumps(out, indent=0))
    print(stats)
    return out


def _crops(v: str, tid: str) -> list[np.ndarray]:
    ps = sorted((T2 / v / "crops").glob(f"t{tid}_f*.jpg"), key=lambda p: int(re.search(r"_f(\d+)", p.name).group(1)))
    return [cv2.imread(str(p)) for p in ps]


def sheets(per_sheet: int = 30, cols: int = 3, h: int = 150, max_crops: int = 5) -> None:
    pl = json.loads((T2 / "label_plan.json").read_text())
    done = json.loads((T2 / "review_verdicts.json").read_text()) if (T2 / "review_verdicts.json").exists() else {}
    queue = [(v, t, e) for v, d in pl.items() for t, e in d.items() if e["review"] and t not in done.get(v, {})]
    out = Path("runs/review")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("sheet_*.jpg"):
        old.unlink()
    cell_w = 560
    for s in range(0, len(queue), per_sheet):
        chunk = queue[s: s + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = np.full((rows * (h + 26), cols * cell_w, 3), 255, np.uint8)
        for i, (v, t, e) in enumerate(chunk):
            r, c = divmod(i, cols)
            x0, y0 = c * cell_w, r * (h + 26)
            tag = f"{i:02d} {v[-5:]}/t{t} h{e['hmax']} M{e['p_mivolo']} S{e['p_siglip']}"
            cv2.putText(sheet, tag, (x0 + 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 180), 1, cv2.LINE_AA)
            x = x0 + 4
            for cimg in _crops(v, t)[:max_crops]:
                if cimg is None or cimg.size == 0:
                    continue
                sc = h / cimg.shape[0]
                w = max(1, int(cimg.shape[1] * sc))
                if x + w > x0 + cell_w - 4:
                    break
                sheet[y0 + 24: y0 + 24 + h, x: x + w] = cv2.resize(cimg, (w, h))
                x += w + 3
            cv2.rectangle(sheet, (x0, y0), (x0 + cell_w - 1, y0 + h + 25), (200, 200, 200), 1)
        name = out / f"sheet_{s // per_sheet:03d}.jpg"
        cv2.imwrite(str(name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        (out / f"sheet_{s // per_sheet:03d}.json").write_text(json.dumps([[v, t] for v, t, _ in chunk]))
    print(f"{len(queue)} tracks to review in {(len(queue) + per_sheet - 1) // per_sheet} sheets")


def plan_v2(sample: float = 0.10) -> None:
    """D-010: Qwen3-VL labels; MiVOLO disagreement or Qwen 'unsure' -> Claude review; 10% spot check."""
    pl = json.loads((T2 / "label_plan.json").read_text())
    q = json.loads((T2 / "prelabels_Qwen3-VL-2B-Instruct.json").read_text())
    rng = random.Random(1)
    stats = {}
    for v, d in pl.items():
        for t, e in d.items():
            if e["how"] == "too-small":
                continue
            if t not in q.get(v, {}):
                e.update(auto=None, how="pending", review=False)  # Qwen hasn't labelled it yet
                stats["pending"] = stats.get("pending", 0) + 1
                continue
            a = q[v][t].get("answer")
            pm = e["p_mivolo"]
            mv = None if pm is None else ("woman" if pm >= 0.5 else "man")
            e["qwen"] = a
            if a in ("man", "woman") and a == mv:
                e.update(auto=a, how="qwen+mivolo-agree", review=rng.random() < sample)
            else:
                e.update(auto=None, how="review", review=True)
            k = e["how"] + ("+checked" if e["review"] and e["how"] != "review" else "")
            stats[k] = stats.get(k, 0) + 1
    (T2 / "label_plan.json").write_text(json.dumps(pl, indent=0))
    print(stats)


def sheets_big(per_sheet: int = 12, cols: int = 3, h: int = 280, max_crops: int = 4) -> None:
    """Larger tiles; the target person is outlined in green (crops were cut with 15%/8% padding)."""
    pl = json.loads((T2 / "label_plan.json").read_text())
    done = json.loads((T2 / "review_verdicts.json").read_text()) if (T2 / "review_verdicts.json").exists() else {}
    queue = [(v, t, e) for v, d in pl.items() for t, e in d.items() if e.get("review") and t not in done.get(v, {})]
    out = Path("runs/review")
    out.mkdir(parents=True, exist_ok=True)
    cell_w = 620
    n_sheets = 0
    for s in range(0, len(queue), per_sheet):
        chunk = queue[s: s + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = np.full((rows * (h + 26), cols * cell_w, 3), 255, np.uint8)
        for i, (v, t, e) in enumerate(chunk):
            r, c = divmod(i, cols)
            x0, y0 = c * cell_w, r * (h + 26)
            cv2.putText(sheet, f"{i:02d}", (x0 + 4, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2, cv2.LINE_AA)
            x = x0 + 4
            crops = sorted(_crops(v, t), key=lambda im: -(im.shape[0] if im is not None else 0))[:max_crops]
            for cimg in crops:
                if cimg is None or cimg.size == 0:
                    continue
                ch, cw = cimg.shape[:2]
                c2 = cimg.copy()
                bx1, bx2 = int(cw * 0.15 / 1.3), int(cw * 1.15 / 1.3)
                by1, by2 = int(ch * 0.08 / 1.16), int(ch * 1.08 / 1.16)
                cv2.rectangle(c2, (bx1, by1), (bx2, by2), (0, 220, 0), max(1, ch // 120))
                sc = h / ch
                w = max(1, int(cw * sc))
                if x + w > x0 + cell_w - 4:
                    break
                sheet[y0 + 24: y0 + 24 + h, x: x + w] = cv2.resize(c2, (w, h))
                x += w + 4
            cv2.rectangle(sheet, (x0, y0), (x0 + cell_w - 1, y0 + h + 25), (180, 180, 180), 1)
        cv2.imwrite(str(out / f"big_{s // per_sheet:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out / f"big_{s // per_sheet:03d}.json").write_text(json.dumps([[v, t] for v, t, _ in chunk]))
        n_sheets += 1
    print(f"{len(queue)} tracks to review in {n_sheets} big sheets")


def record(sheet: int, verdicts: str, prefix: str = "big") -> None:
    """verdicts: one char per tile in sheet order: m=man w=woman u=unsure."""
    idx = json.loads((Path("runs/review") / f"{prefix}_{sheet:03d}.json").read_text())
    assert len(verdicts) == len(idx), f"{len(verdicts)} verdicts for {len(idx)} tiles"
    p = T2 / "review_verdicts.json"
    done = json.loads(p.read_text()) if p.exists() else {}
    for (v, t), ch in zip(idx, verdicts):
        done.setdefault(v, {})[t] = {"m": "man", "w": "woman", "u": "unsure"}[ch]
    p.write_text(json.dumps(done, indent=0))


def finalize() -> None:
    pl = json.loads((T2 / "label_plan.json").read_text())
    done = json.loads((T2 / "review_verdicts.json").read_text()) if (T2 / "review_verdicts.json").exists() else {}
    labels, stats = {}, {}
    sample_agree = sample_n = 0
    for v, d in pl.items():
        labels[v] = {}
        for t, e in d.items():
            verdict = done.get(v, {}).get(t)
            if e["hmax"] < MIN_H_SCORED:
                labels[v][t] = {"label": "unsure", "how": "too-small", "hmax": e["hmax"]}
                stats[("unsure", "too-small")] = stats.get(("unsure", "too-small"), 0) + 1
                continue
            if e["how"] in ("auto-agree", "qwen+mivolo-agree") and verdict is not None:
                sample_n += 1
                sample_agree += verdict == e["auto"]
            if verdict is not None:
                lab, how = verdict, ("claude-review" if e["how"] == "review" else e["how"] + "+checked")
            elif e["how"] == "review":
                lab, how = "unsure", "not-reviewed"
            elif e["how"] == "pending" or e["auto"] is None:
                lab, how = "unsure", "pending"
            else:
                lab, how = e["auto"], e["how"]
            labels[v][t] = {"label": lab, "how": how, "hmax": e["hmax"]}
            stats[(lab, how)] = stats.get((lab, how), 0) + 1
    hp = T2 / "human_corrections.json"
    if hp.exists():
        corrections = json.loads(hp.read_text())
        for key, lab in corrections.items():
            v, t = key.split("/")
            e = labels[v][t]
            assert lab in ("man", "woman", "unsure"), f"bad label {lab!r} for {key}"
            stats[(e["label"], e["how"])] -= 1
            labels[v][t] = {**e, "label": lab, "how": "human"}
            stats[(lab, "human")] = stats.get((lab, "human"), 0) + 1
        print(f"applied {len(corrections)} human corrections")
    (T2 / "labels.json").write_text(json.dumps(labels, indent=0))
    for k, n in sorted(stats.items()):
        print(k, n)
    if sample_n:
        print(f"auto-agree spot check: {sample_agree}/{sample_n} confirmed ({100 * sample_agree / sample_n:.1f}%)")
    # among spot-checked tracks Claude could decide, how often the automatic label was right
    dec = ok = 0
    for v, d in pl.items():
        for t, e in d.items():
            vv = done.get(v, {}).get(t)
            if e["how"] in ("auto-agree", "qwen+mivolo-agree") and vv in ("man", "woman") and e["hmax"] >= MIN_H_SCORED:
                dec += 1
                ok += vv == e["auto"]
    if dec:
        print(f"auto labels correct where decidable (>= {MIN_H_SCORED}px): {ok}/{dec} ({100 * ok / dec:.1f}%)")
    (T2 / "labels_stats.json").write_text(json.dumps({"spot_checked": sample_n, "spot_confirmed": sample_agree,
                                                       "decidable": dec, "decidable_correct": ok,
                                                       "counts": {f"{a}|{b}": n for (a, b), n in stats.items()}}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["plan", "plan_v2", "sheets", "sheets_big", "record", "finalize"])
    ap.add_argument("--sheet", type=int)
    ap.add_argument("--verdicts")
    a = ap.parse_args()
    {"plan": plan, "plan_v2": plan_v2, "sheets": sheets, "sheets_big": sheets_big, "finalize": finalize}.get(
        a.step, lambda: record(a.sheet, a.verdicts))()


if __name__ == "__main__":
    main()
