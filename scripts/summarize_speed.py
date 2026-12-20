"""Combine size, compute and latency of every pipeline (D-023).

  uv run python scripts/summarize_speed.py
Reads results/speed/model_cost.json, the raw timings of web/speed.html and web/speed_cpu.mjs in runs/speed/, and
results/tier2/reclassify5.json. Writes results/speed/pipelines.json. Latency = median over rounds of each round's median.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

PIPE = {  # id: (name, detector parts, classifier, Tier 2 run)
    "pure_eye-800": ("pure_eye (800 px)", ["dfine-s_800"], "tinyclip39m", "dfine-s@800+pe-tinyclip39m_ft4"),
    "pure_eye-640": ("pure_eye (640 px)", ["dfine-s_640"], "tinyclip39m", "dfine-s+pe-tinyclip39m_ft4"),
    "pure_eye-lite": ("pure_eye-Lite", ["dfine-n_640"], "tinyclip8m", "dfine-n+pe-tinyclip8m_ft6"),
    "rfdetr-siglip2": ("RF-DETR-M + SigLIP 2", ["rfdetr-m_576"], "siglip2-b16", "rfdetr-medium+siglip2-zeroshot"),
    "dfine-n-siglip2": ("D-FINE-N + SigLIP 2", ["dfine-n_640"], "siglip2-b16", None),
    "yolov8x": ("YOLOv8x-OIv7", ["yolov8x-oiv7_640"], None, "yolov8x-oiv7"),
    "yolov8s": ("YOLOv8s-OIv7", ["yolov8s-oiv7_640"], None, "yolov8s-oiv7"),
    "rfdetr-fairface": ("RF-DETR-M + FairFace", ["rfdetr-m_576", "yunet_640"], "fairface-res34", "rfdetr-medium+fairface-res34"),
    "rfdetr-openvino": ("RF-DETR-M + OpenVINO 0238", ["rfdetr-m_576"], "openvino-0238", None),
}


def latency(path: str) -> tuple[dict, dict]:
    d = json.loads(Path(path).read_text())
    assert d.get("finished") and not d["errors"], path
    g = defaultdict(list)
    for r in d["runs"]:
        g[r["id"], r["people"]].append(r)
    out = defaultdict(dict)
    for (i, n), rs in g.items():
        m = [r["median"] for r in rs]
        out[i][n] = {"ms": round(median(m), 1), "detector_ms": round(median(r["detector"] for r in rs), 1), "min": min(m), "max": max(m), "rounds": len(m)}
    return out, {k: v for k, v in d.items() if k not in ("runs", "errors")}


def main() -> None:
    cost = json.loads(Path("results/speed/model_cost.json").read_text())
    gpu, gi = latency("runs/speed/gpu-fp32-cool.json")
    cpu, ci = latency("runs/speed/cpu-fp32.json")
    rec = json.loads(Path("results/tier2/reclassify5.json").read_text())
    out = {"machine": "Apple M4 MacBook Air (Mac16,12, no fan), 8-core GPU, 16 GB", "gpu_run": gi, "cpu_run": ci, "pipelines": {}}
    for i, (name, dets, clf, run) in PIPE.items():
        parts = [cost[k] for k in (*dets, *([clf] if clf else []))]
        row = {"name": name, "params_m": round(sum(p["params_m"] for p in parts), 1), "fp32_mb": round(sum(p["fp32_mb"] for p in parts), 1),
               "gmacs_frame": round(sum(cost[k]["gmacs"] for k in dets), 1), "gmacs_person": round(cost[clf]["gmacs"], 1) if clf else 0.0,
               "gpu": gpu[i], "cpu": cpu[i]}
        if run:
            c = json.loads(Path(f"results/tier2/{run}.json").read_text())["test"]["frame"]["online"]["classes"]
            row["online_ap50"] = [round(100 * c[g]["AP50"], 1) for g in ("man", "woman")]
        if run in rec:
            a, b = rec[run]["every_frame"], rec[run]["every_5th"]
            share = b["classifications_per_frame"] / a["classifications_per_frame"]
            t = gpu[i][10]
            row["every_5th"] = {"online_ap50": [b["online"][g]["AP50"] for g in ("man", "woman")], "classifier_calls_share": round(share, 3),
                                "estimated_gpu_ms_10_people": round(t["detector_ms"] + (t["ms"] - t["detector_ms"]) * share, 1)}
        out["pipelines"][i] = row
        f = lambda d: {n: f"{v['ms']:.0f} ({1000 / v['ms']:.1f})" for n, v in d.items()}  # noqa: E731
        print(name, "|", row["params_m"], row["fp32_mb"], row["gmacs_frame"], row["gmacs_person"], "| GPU", f(gpu[i]), "| CPU", f(cpu[i]), "|", row.get("online_ap50"), row.get("every_5th"))
    Path("results/speed/pipelines.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
