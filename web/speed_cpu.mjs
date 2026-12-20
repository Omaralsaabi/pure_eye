// CPU latency of every pipeline with the browser's own WASM build of ONNX Runtime, run in Node (D-023).
//   cd web && node speed_cpu.mjs --people 1,5,10 --iters 10 --warm 2 --rounds 3 --threads 4 --save cpu-fp32
// Same models, batches and timing as speed.html. Node is used because macOS slows down hidden browser pages.
// 4 threads is ONNX Runtime Web's default on machines with 8 or more cores.
import * as ort from "onnxruntime-web";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import os from "node:os";

const a = Object.fromEntries(process.argv.slice(2).join(" ").split("--").filter(Boolean).map((s) => s.trim().split(" ")));
const people = (a.people || "1,5,10").split(",").map(Number), iters = +(a.iters || 10), warm = +(a.warm || 2), rounds = +(a.rounds || 3), cool = +(a.cool || 0);
ort.env.wasm.numThreads = +(a.threads || 4);
const M = {
  dfs800: ["models/dfine-s_800.onnx", "images", 3, 800, 800], dfs640: ["models/dfine-s_640.onnx", "images", 3, 640, 640],
  dfn640: ["models/dfine-n_640.onnx", "images", 3, 640, 640], rfm: ["models/bench/rfdetr-m_576.onnx", "input", 3, 576, 576],
  y8x: ["models/bench/yolov8x-oiv7_640_person.onnx", "images", 3, 640, 640], y8s: ["models/bench/yolov8s-oiv7_640_person.onnx", "images", 3, 640, 640],
  yunet: ["models/bench/yunet_640.onnx", "input", 3, 640, 640], tc39: ["models/tinyclip39m_ft4.onnx", "crops", 3, 224, 224],
  tc8: ["models/tinyclip8m_ft6.onnx", "crops", 3, 224, 224], siglip: ["models/bench/siglip2-b16.onnx", "input", 3, 224, 224],
  fairface: ["models/bench/fairface-res34.onnx", "input", 3, 224, 224], ov: ["models/bench/openvino-0238.onnx", "input", 3, 160, 80],
};
const PIPE = [
  ["pure_eye-800", ["dfs800"], "tc39"], ["pure_eye-640", ["dfs640"], "tc39"], ["pure_eye-lite", ["dfn640"], "tc8"],
  ["rfdetr-siglip2", ["rfm"], "siglip"], ["dfine-n-siglip2", ["dfn640"], "siglip"], ["yolov8x", ["y8x"], null],
  ["yolov8s", ["y8s"], null], ["rfdetr-fairface", ["rfm", "yunet"], "fairface"], ["rfdetr-openvino", ["rfm"], "ov"],
].filter((p) => !a.only || a.only.split(",").includes(p[0]));
const noise = Float32Array.from({ length: 20 * 3 * 224 * 224 }, Math.random);
function input(k, n) {
  const [, name, c, h, w] = M[k], f = { [name]: new ort.Tensor("float32", noise.subarray(0, n * c * h * w), [n, c, h, w]) };
  if (k.startsWith("df")) f.orig_target_sizes = new ort.Tensor("int64", BigInt64Array.from([1280n, 720n]), [1, 2]);
  return f;
}
const quant = (x, p) => { const s = [...x].sort((i, j) => i - j); return s[Math.min(s.length - 1, Math.floor(s.length * p))]; };
const out = { ep: "wasm (node)", precision: "fp32", iters, warm, rounds, cool, threads: ort.env.wasm.numThreads, ort: ort.env.versions?.web, node: process.version,
  cpu: os.cpus()[0].model, started: new Date().toISOString(), runs: [], errors: [] };
const save = () => { mkdirSync("../runs/speed", { recursive: true }); writeFileSync(`../runs/speed/${a.save || "cpu"}.json`, JSON.stringify(out, null, 1)); };
for (let r = 0; r < rounds; r++) {
  for (const [id, dets, clf] of PIPE.map((_, i) => PIPE[(i + r * 4) % PIPE.length])) {
    if (cool) await new Promise((r) => setTimeout(r, 1000 * cool));
    const S = {};
    try {
      for (const k of [...dets, ...(clf ? [clf] : [])]) S[k] = await ort.InferenceSession.create(readFileSync(M[k][0]), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      for (const n of clf ? people : [0]) {
        const t = [], d = [];
        for (let i = -warm; i < iters; i++) {
          const t0 = performance.now();
          for (const k of dets) await S[k].run(input(k, 1));
          const t1 = performance.now();
          if (clf) await S[clf].run(input(clf, n));
          if (i >= 0) { t.push(performance.now() - t0); d.push(t1 - t0); }
        }
        out.runs.push({ id, round: r, people: n, median: +quant(t, 0.5).toFixed(1), p90: +quant(t, 0.9).toFixed(1), detector: +quant(d, 0.5).toFixed(1) });
        console.log(r, id, n, out.runs.at(-1).median, out.runs.at(-1).detector);
      }
    } catch (e) { out.errors.push({ id, round: r, error: String(e).slice(0, 300) }); console.log("ERROR", id, String(e).slice(0, 200)); }
    for (const s of Object.values(S)) await s.release();
    save();
  }
}
out.finished = new Date().toISOString();
save();
process.exit(0);
