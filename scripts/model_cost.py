"""Parameters, file size and multiply-accumulates of every exported model (D-023).

  uv run --all-groups python scripts/model_cost.py
First trims the YOLOv8 graphs to the five person classes: otherwise 605 x 8400 values would be copied
back from the GPU every frame, which no deployment would do. Writes results/speed/model_cost.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

W = Path("web/models")
B = W / "bench"
MODELS = {
    "dfine-s_800": W / "dfine-s_800.onnx", "dfine-s_640": W / "dfine-s_640.onnx", "dfine-n_640": W / "dfine-n_640.onnx",
    "rfdetr-m_576": B / "rfdetr-m_576.onnx", "yolov8x-oiv7_640": B / "yolov8x-oiv7_640_person.onnx",
    "yolov8s-oiv7_640": B / "yolov8s-oiv7_640_person.onnx", "yunet_640": B / "yunet_640.onnx",
    "tinyclip39m": W / "tinyclip39m_ft4.onnx", "tinyclip8m": W / "tinyclip8m_ft6.onnx", "siglip2-b16": B / "siglip2-b16.onnx",
    "fairface-res34": B / "fairface-res34.onnx", "openvino-0238": B / "openvino-0238.onnx",
}


def trim_yolo(size: str) -> None:
    dst = B / f"yolov8{size}-oiv7_640_person.onnx"
    if dst.exists():
        return
    from ultralytics import YOLO

    names = YOLO(f"models/ultralytics/yolov8{size}-oiv7.pt").names
    ids = [4 + i for i, n in names.items() if n in ("Man", "Woman", "Boy", "Girl", "Person")]
    m = onnx.load(str(B / f"yolov8{size}-oiv7_640.onnx"))
    g = m.graph
    g.initializer.append(numpy_helper.from_array(np.array([0, 1, 2, 3, *ids], np.int64), "person_rows"))
    g.node.append(helper.make_node("Gather", ["output0", "person_rows"], ["people"], axis=1))
    del g.output[:]
    g.output.append(helper.make_tensor_value_info("people", onnx.TensorProto.FLOAT, [1, 9, 8400]))
    onnx.save(m, str(dst))


def macs(path: Path) -> float:
    """Run once with every Conv / MatMul / Gemm input and output exposed, and count from the real shapes."""
    m = onnx.load(str(path))
    init = {t.name: tuple(t.dims) for t in m.graph.initializer}
    heavy = [n for n in m.graph.node if n.op_type in ("Conv", "ConvTranspose", "MatMul", "Gemm")]
    want = {x for n in heavy for x in (*n.input[:2], n.output[0]) if x and x not in init}
    have = {o.name for o in m.graph.output} | {i.name for i in m.graph.input}
    m.graph.output.extend(onnx.ValueInfoProto(name=x) for x in want if x not in have)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    s = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    feeds = {}
    for i in s.get_inputs():
        sh = [d if isinstance(d, int) else 1 for d in i.shape]
        feeds[i.name] = np.array([[640, 640]], np.int64) if "int64" in i.type else np.random.default_rng(0).random(sh, np.float32)
    shp = {o.name: v.shape for o, v in zip(s.get_outputs(), s.run(None, feeds))} | {k: v.shape for k, v in feeds.items()} | init
    tot = 0
    for n in heavy:
        a, b, o = shp[n.input[0]], shp[n.input[1]], shp[n.output[0]]
        if n.op_type == "Conv":
            tot += int(np.prod(o)) * int(np.prod(b[1:]))
        elif n.op_type == "ConvTranspose":
            tot += int(np.prod(a)) * int(np.prod(b[1:]))
        else:
            tot += int(np.prod(o)) * a[-1]
    return tot / 1e9


def main() -> None:
    for k in "xs":
        trim_yolo(k)
    out = {}
    for k, p in MODELS.items():
        m = onnx.load(str(p))
        n = sum(int(np.prod(t.dims)) for t in m.graph.initializer if t.data_type in (1, 10) and len(t.dims) > 0)
        out[k] = {"file": str(p), "params_m": round(n / 1e6, 2), "fp32_mb": round(p.stat().st_size / 1e6, 1), "gmacs": round(macs(p), 2)}
        print(k, out[k], flush=True)
    Path("results/speed/model_cost.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
