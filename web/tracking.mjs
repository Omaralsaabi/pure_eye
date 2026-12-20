// Browser version of src/pure_eye/video/{matching,tracking}.py (online mode, D-008/D-022).
// One difference: pairs are matched greedily, best first, instead of with the Hungarian method.

const inter = (a, b) =>
  Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
const area = (a) => Math.max((a[2] - a[0]) * (a[3] - a[1]), 1e-9);
const iou = (a, b) => { const i = inter(a, b); return i / Math.max(area(a) + area(b) - i, 1e-9); };

/** Remove near-identical boxes. people: [{b: [x1, y1, x2, y2], s}] */
export function dedupe(people, thr = 0.9) {
  const keep = [];
  for (const p of [...people].sort((x, y) => y.s - x.s)) if (keep.every((k) => iou(k.b, p.b) < thr)) keep.push(p);
  return keep;
}

/** How much this frame's gender evidence counts: clearly seen, not hidden behind someone, large. */
function weight(p, all) {
  let cover = 0;
  for (const o of all) if (o !== p && o.b[3] > p.b[3]) cover = Math.max(cover, inter(p.b, o.b) / area(p.b));
  return p.s * Math.max(0.05, 1 - cover) * Math.sqrt(Math.min(3, Math.max(0.1, (p.b[3] - p.b[1]) / 100)));
}

export class Tracker {
  constructor({ high = 0.4, iouHigh = 0.5, iouLow = 0.45, gate = 0.7, bufferS = 1.0 } = {}) {
    Object.assign(this, { high, iouHigh, iouLow, gate, bufferS, tracks: new Map(), next: 0, step: 0 });
  }

  _affinity(tr, p, t) {
    const dt = Math.min(t - tr.t, 0.6), q = tr.b.map((v, i) => v + tr.v[i] * dt);
    const h = Math.max(q[3] - q[1], 1);
    const cx = (q[0] + q[2] - p.b[0] - p.b[2]) / 2 / h, cy = (q[1] + q[3] - p.b[1] - p.b[3]) / 2 / h;
    const size = Math.abs(Math.log(Math.max(p.b[3] - p.b[1], 1) / h));
    return Math.hypot(cx, cy) >= this.gate || size >= 0.5 ? -1 : iou(q, p.b);
  }

  /** Link one frame's people (already deduped) at time t (seconds); sets p.id and p.w on each. */
  assign(people, t) {
    this.step++;
    for (const [id, k] of this.tracks) if (t - k.t > this.bufferS) this.tracks.delete(id);
    const free = new Set(this.tracks.values());
    const rounds = [[people.filter((p) => p.s >= this.high), this.iouHigh], [people.filter((p) => p.s < this.high), this.iouLow]];
    for (const [sel, need] of rounds) {
      const pairs = [];
      for (const k of free) for (const p of sel) { const a = this._affinity(k, p, t); if (a >= need) pairs.push([a, k, p]); }
      for (const [, k, p] of pairs.sort((x, y) => y[0] - x[0])) {
        if (!free.has(k) || p.id !== undefined) continue;
        const dt = Math.max(t - k.t, 1e-3), vx = (p.b[0] + p.b[2] - k.b[0] - k.b[2]) / 2 / dt, vy = (p.b[1] + p.b[3] - k.b[1] - k.b[3]) / 2 / dt;
        k.v = [vx, vy, vx, vy].map((v, i) => 0.5 * k.v[i] + 0.5 * v);
        k.b = p.b; k.t = t; p.id = k.id; free.delete(k);
      }
    }
    for (const p of people) {
      if (p.id === undefined) { p.id = this.next++; this.tracks.set(p.id, { id: p.id, b: p.b, t, v: [0, 0, 0, 0], ev: 0, w: 0, last: -1e9 }); }
      p.w = weight(p, people);
    }
  }

  /** People whose gender should be checked now: new, or last checked >= every steps ago. */
  due(people, every) { return people.filter((p) => this.step - this.tracks.get(p.id).last >= every); }

  addEvidence(p, pWoman) {
    const k = this.tracks.get(p.id), q = Math.min(0.98, Math.max(0.02, pWoman));
    k.ev += p.w * Math.log(q / (1 - q)); k.w += p.w; k.last = this.step;
    k.pw = 1 / (1 + Math.exp(-k.ev / k.w));
  }
}
