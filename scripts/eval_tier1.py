"""Score every model that has both val and test predictions in runs/tier1/.

Thresholds are tuned for best F1 per class on val, then applied unchanged to test
(docs/DECISIONS.md D-006). Writes results/tier1/<model>.json and results/tier1/SUMMARY.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from pure_eye.data.format import load_gt, load_preds
from pure_eye.metrics.detection import evaluate

RUNS = Path("runs/tier1")
# Runs kept on disk but not reported, with the reason (see docs/DECISIONS.md).
EXCLUDED = {
    "deim-n+siglip2-zeroshot": "DEIM-N checkpoint needs DEIM's own config; with D-FINE's it outputs nothing",
    "owlv2-base": "partial smoke-test run only",
}
OUT = Path("results/tier1")


def pct(x) -> str:
    return "–" if x is None or x != x else f"{100 * x:.1f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gt_val = load_gt("data/tier1/val/gt.json")
    gt_test = load_gt("data/tier1/test/gt.json")
    rows = []
    for vp in sorted(RUNS.glob("*__val.json")):
        name = vp.name[: -len("__val.json")]
        if name in EXCLUDED:
            continue
        tp = RUNS / f"{name}__test.json"
        if not tp.exists():
            continue
        pv, pt = load_preds(vp), load_preds(tp)
        if len(pv["images"]) < len(gt_val["images"]) or len(pt["images"]) < len(gt_test["images"]):
            print(f"skip {name}: incomplete run")
            continue
        rv = evaluate(gt_val, pv["images"], slices=["all"])
        thr = {c: rv["classes"][c].get("best_f1_thr", 0.5) for c in ("man", "woman")}
        rt = evaluate(gt_test, pt["images"], thr=thr)
        rep = {"model": name, "info": pt.get("info", {}), "val": rv, "test": rt, "timing": pt.get("timing")}
        (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1, default=float))
        info = pt.get("info", {})
        c = rt["classes"]
        conf = rt["confusion"]
        wrong = (conf["matrix"]["man"]["woman"] + conf["matrix"]["woman"]["man"]) / max(
            1, sum(conf["matrix"][g][o] for g in ("man", "woman") for o in ("man", "woman", "person"))
        )
        unsure = (conf["matrix"]["man"]["person"] + conf["matrix"]["woman"]["person"]) / max(
            1, sum(conf["matrix"][g][o] for g in ("man", "woman") for o in ("man", "woman", "person"))
        )
        rows.append(
            (
                c["woman"]["AP50"] + c["man"]["AP50"],
                f"| {name} | {info.get('approach', '')} | {info.get('license', '')} | {'yes' if info.get('shippable') else 'no'} "
                f"| {pct(c['man']['AP50'])} | {pct(c['woman']['AP50'])} "
                f"| {pct(c['man']['P'])} / {pct(c['man']['R'])} | {pct(c['woman']['P'])} / {pct(c['woman']['R'])} "
                f"| {pct(rt['person']['AP50'])} | {pct(wrong)} | {pct(unsure)} | {pt.get('timing', {}).get('mean_ms', 0):.0f} |",
            )
        )
        print(f"{name}: man AP50 {pct(c['man']['AP50'])}  woman AP50 {pct(c['woman']['AP50'])}")
    rows.sort(key=lambda r: -r[0])
    md = [
        "# Tier 1 results: Open Images V7 test (2,610 gender-verified images)",
        "",
        "Thresholds tuned for best F1 per class on the validation split (821 images), applied unchanged to test.",
        "P / R = precision / recall at that operating point. *Person AP50* ignores gender (did we find the person?).",
        "*Wrong gender* and *Unsure* are shares of detected people. Time = Python/PyTorch on Apple M4, per image,",
        "excluding stages that are cached (two-stage models: person detector ~58 ms and face detector are extra).",
        "",
        "| Model | Approach | Weights license | Shippable | Man AP50 | Woman AP50 | Man P / R | Woman P / R | Person AP50 | Wrong gender % | Unsure % | ms/img |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *[r[1] for r in rows],
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
