"""Convert OpenVINO person-attributes-recognition-crossroad-0238 (IR only) to ONNX FP32, for equal timing (D-023).

  uv run --all-groups python scripts/openvino_ir_to_onnx.py
Covers just the operations this network uses, and fails on anything else. Checked against OpenVINO itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import openvino as ov
from onnx import TensorProto, helper, numpy_helper

SRC = "models/openvino-0238/person-attributes-recognition-crossroad-0238.xml"
DST = Path("web/models/bench/openvino-0238.onnx")


def main() -> None:
    m = ov.Core().read_model(SRC)
    nodes, inits, name = [], [], {}

    def out(o) -> str:
        return name[o.get_node().get_friendly_name(), o.get_index()]

    for i, op in enumerate(m.get_ordered_ops()):
        t, at = op.get_type_name(), op.get_attributes()
        me = f"t{i}"
        for k in range(op.get_output_size()):
            name[op.get_friendly_name(), k] = me
        if t == "Parameter":
            name[op.get_friendly_name(), 0] = "input"
            continue
        if t == "Constant":
            a = np.array(op.data)
            if a.dtype in (np.float16, np.float64):
                a = a.astype(np.float32)
            if np.issubdtype(a.dtype, np.integer):
                a = a.astype(np.int64)
            inits.append(numpy_helper.from_array(a, me))
            continue
        x = [out(op.input_value(k)) for k in range(op.get_input_size())]
        if t == "Result":
            nodes.append(helper.make_node("Identity", x, ["attributes"]))
            continue
        pads = lambda: [*at["pads_begin"], *at["pads_end"]]  # noqa: E731
        if t == "Convolution":
            n = helper.make_node("Conv", x, [me], strides=at["strides"], dilations=at["dilations"], pads=pads())
        elif t in ("AvgPool", "MaxPool"):
            kw = {"count_include_pad": int(not at["exclude-pad"])} if t == "AvgPool" else {}
            n = helper.make_node("AveragePool" if t == "AvgPool" else t, x, [me], kernel_shape=at["kernel"], strides=at["strides"],
                                 pads=pads(), ceil_mode=int("ceil" in str(at["rounding_type"]).lower()), **kw)
        elif t in ("Relu", "Add"):
            n = helper.make_node(t, x, [me])
        elif t == "Subtract":
            n = helper.make_node("Sub", x, [me])
        elif t == "Concat":
            n = helper.make_node(t, x, [me], axis=at["axis"])
        elif t == "Softmax":
            n = helper.make_node(t, x, [me], axis=at["axis"])
        elif t == "MatMul":
            assert not at["transpose_a"]
            if at["transpose_b"]:
                w = next(q for q in inits if q.name == x[1])
                inits.append(numpy_helper.from_array(numpy_helper.to_array(w).T.copy(), me + "_w"))
                x[1] = me + "_w"
            n = helper.make_node(t, x, [me])
        elif t == "ShapeOf":
            n = helper.make_node("Shape", x, [me])
        elif t == "Gather":
            n = helper.make_node(t, x[:2], [me], axis=int(op.input_value(2).get_node().data.item()))
        elif t == "Unsqueeze":
            n = helper.make_node(t, x, [me])
        elif t == "Reshape":
            n = helper.make_node(t, x, [me])
        elif t == "ReduceMean":
            n = helper.make_node(t, [x[0]], [me], axes=np.array(op.input_value(1).get_node().data).ravel().tolist(), keepdims=int(at["keep_dims"]))
        else:
            raise SystemExit(f"unsupported {t}")
        nodes.append(n)
    used = {i for n in nodes for i in n.input}
    g = helper.make_graph(nodes, "person_attributes_0238",
                          [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["n", 3, 160, 80])],
                          [helper.make_tensor_value_info("attributes", TensorProto.FLOAT, ["n", 7])], [q for q in inits if q.name in used])
    mod = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    mod.ir_version = 9
    onnx.checker.check_model(mod)
    onnx.save(mod, str(DST))
    s = ort.InferenceSession(str(DST), providers=["CPUExecutionProvider"])
    c = ov.Core().compile_model(m, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    x = np.random.default_rng(0).uniform(0, 255, (4, 3, 160, 80)).astype(np.float32)
    a = s.run(None, {"input": x})[0]
    b = np.concatenate([c([x[i : i + 1]])[c.output(0)].reshape(1, -1) for i in range(4)])
    print(f"{DST.name}: {DST.stat().st_size / 1e6:.1f} MB, max abs diff {np.abs(a - b).max():.1e}, outputs {a[0].round(3)}")


if __name__ == "__main__":
    main()
