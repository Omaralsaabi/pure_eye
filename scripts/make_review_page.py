"""Build a static page for a human to audit the Tier 2 track labels (docs/DECISIONS.md D-007).

  uv run python scripts/make_review_page.py
  python3 web/serve.py 8766 runs/review_site   # then open http://localhost:8766

Each track shows its crops and current label; click a button to change it. "Export"
downloads a JSON of the changes, which `scripts/tier2_labels.py` can merge
(save it as data/tier2/human_corrections.json).
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

T2 = Path("data/tier2")
SITE = Path("runs/review_site")


def main() -> None:
    labels = json.loads((T2 / "labels.json").read_text())
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "crops").mkdir(parents=True)
    items = []
    for v, d in labels.items():
        for t, e in d.items():
            if e["how"] == "too-small":
                continue
            crops = sorted((T2 / v / "crops").glob(f"t{t}_f*.jpg"), key=lambda p: int(re.search(r"_f(\d+)", p.name).group(1)))[:5]
            names = []
            for c in crops:
                n = f"{v}_{c.name}"
                shutil.copy(c, SITE / "crops" / n)
                names.append(n)
            items.append({"v": v, "t": t, "label": e["label"], "how": e["how"], "crops": names})
    (SITE / "items.json").write_text(json.dumps(items))
    (SITE / "index.html").write_text(PAGE)
    print(f"{len(items)} tracks -> {SITE}/index.html")


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>pure_eye · Tier 2 label review</title>
<style>
body{font:14px system-ui,sans-serif;margin:1.5rem}
.row{display:flex;align-items:center;gap:.75rem;border-bottom:1px solid #ddd;padding:.4rem 0}
.row img{height:120px}
.meta{width:16rem;font-size:12px;color:#555}
button{padding:.3rem .6rem;border:1px solid #999;background:#fff;border-radius:4px;cursor:pointer}
button.on{background:#222;color:#fff}
.changed{background:#fff7d6}
header{position:sticky;top:0;background:#fff;padding:.5rem 0;border-bottom:2px solid #222}
</style></head><body>
<header><b>pure_eye Tier 2 label review</b> &middot; perceived gender presentation per track &middot;
filter: <select id="f"><option value="">all</option><option>man</option><option>woman</option><option>unsure</option></select>
<button id="exp">Export changes</button> <span id="n"></span></header>
<div id="list"></div>
<script type="module">
const items = await (await fetch("items.json")).json();
const changes = JSON.parse(localStorage.getItem("pe_changes") || "{}");
const list = document.getElementById("list");
function render(){
  const f = document.getElementById("f").value; list.innerHTML = "";
  for (const it of items){
    const key = it.v + "/" + it.t, cur = changes[key] || it.label;
    if (f && cur !== f) continue;
    const row = document.createElement("div"); row.className = "row" + (changes[key] ? " changed" : "");
    row.innerHTML = `<div class="meta">${it.v} / track ${it.t}<br>label: <b>${cur}</b><br>source: ${it.how}</div>` +
      it.crops.map(c => `<img loading="lazy" src="crops/${c}">`).join("");
    for (const l of ["man","woman","unsure"]){
      const b = document.createElement("button"); b.textContent = l; if (l === cur) b.className = "on";
      b.onclick = () => { if (l === it.label) delete changes[key]; else changes[key] = l;
        localStorage.setItem("pe_changes", JSON.stringify(changes)); render(); };
      row.appendChild(b);
    }
    list.appendChild(row);
  }
  document.getElementById("n").textContent = Object.keys(changes).length + " changes";
}
document.getElementById("f").onchange = render;
document.getElementById("exp").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(changes, null, 1)], {type: "application/json"}));
  a.download = "human_corrections.json"; a.click();
};
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
