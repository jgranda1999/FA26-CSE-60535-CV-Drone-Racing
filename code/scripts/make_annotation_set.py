#!/usr/bin/env python3
"""Sample test frames for hand annotation and build a self-contained HTML tool.

Sampling is blind to every model: `--per-run` frames are drawn uniformly at
random (seeded) from *all* readable frames of each test run, detected or not,
so the ground-truth set measures misses and wrong-gate picks as well as corner
accuracy. Output:

  data/part5_gt/frames.csv     - the sampled frames (run_id, frame_id, file, ...)
  data/part5_gt/annotate.html  - open in any browser; click TL, TR, BR, BL of the
                                 next gate's inner square; export JSON when done.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

import pandas as pd

HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>Gate Corner Annotator</title>
<style>
:root{--bg:#16181c;--fg:#e8e8e8;--mut:#9aa0a6;--acc:#ff5a1f;--ok:#3ecf8e}
body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
#top{display:flex;gap:16px;align-items:center;padding:8px 16px;flex-wrap:wrap}
#top b{color:var(--acc)} button{background:#2a2e35;color:var(--fg);border:1px solid #444;border-radius:6px;padding:6px 10px;cursor:pointer}
button:hover{border-color:var(--acc)} #wrap{display:flex;gap:12px;padding:0 16px}
canvas{background:#000;cursor:crosshair;border-radius:4px} #side{width:260px;color:var(--mut);line-height:1.5}
.k{display:inline-block;background:#2a2e35;border:1px solid #444;border-radius:4px;padding:0 5px;color:var(--fg)}
#bar{height:6px;background:#2a2e35;margin:0 16px 8px;border-radius:3px}#bar>div{height:100%;background:var(--ok);border-radius:3px}
#status{font-weight:600}
</style></head><body>
<div id="top"><span>Frame <b id="idx"></b> / <span id="n"></span></span><span id="meta"></span>
<span id="status"></span><span style="flex:1"></span>
<button onclick="prev()">&larr; Prev</button><button onclick="next()">Next &rarr;</button>
<button onclick="nextTodo()">Next unlabeled</button><button onclick="exportJson()">Export JSON</button></div>
<div id="bar"><div id="prog"></div></div>
<div id="wrap"><canvas id="cv"></canvas><div id="side">
<p><b style="color:var(--fg)">Click the 4 INNER corners of the NEXT gate</b> (the one the drone must fly through next; the active gate index is shown up top) in order:
<b style="color:#ff4d4d">TL</b>, <b style="color:#ffd54d">TR</b>, <b style="color:#4dff88">BR</b>, <b style="color:#4db8ff">BL</b>.</p>
<p>The dark margin is outside the image. Click there to extrapolate corners cut off by the frame edge.</p>
<p><span class="k">Z</span> undo point &middot; <span class="k">C</span> clear<br>
<span class="k">N</span> next gate not visible<br><span class="k">U</span> unsure / skip<br>
<span class="k">&larr;</span>/<span class="k">&rarr;</span> navigate &middot; <span class="k">Space</span> next unlabeled</p>
<p>The loupe (bottom-right of the image) shows 4&times; zoom around the cursor.</p>
<p>Progress is saved in this browser. Click <b>Export JSON</b> at the end (or any time) and save it as <code>data/part5_gt/annotations.json</code>.</p>
</div></div>
<script>
const FR = __FRAMES__;
const S = 2, PAD = 60, W = 640, H = 360, LOUPE = 140, LZ = 4;
const KEY = "gate-annot-" + __KEYSUFFIX__;
let ann = {}; try { ann = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
cv.width = W * S + 2 * PAD; cv.height = H * S + 2 * PAD;
let i = 0, img = new Image(), mouse = null;
const COL = ["#ff4d4d", "#ffd54d", "#4dff88", "#4db8ff"];
function save() { try { localStorage.setItem(KEY, JSON.stringify(ann)); } catch (e) {} }
function key(f) { return f.run_id + "/" + f.frame_id; }
function cur() { return ann[key(FR[i])] || (ann[key(FR[i])] = { status: "todo", pts: [] }); }
function load() { img = new Image(); img.onload = draw; img.src = "data:image/jpeg;base64," + FR[i].b64; }
function toImg(e) { const r = cv.getBoundingClientRect(); const x = (e.clientX - r.left) * cv.width / r.width, y = (e.clientY - r.top) * cv.height / r.height; return [(x - PAD) / S, (y - PAD) / S]; }
function draw() {
  const f = FR[i], a = cur();
  ctx.fillStyle = "#0b0c0e"; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.drawImage(img, PAD, PAD, W * S, H * S);
  ctx.strokeStyle = "#555"; ctx.strokeRect(PAD, PAD, W * S, H * S);
  const P = a.pts.map(p => [PAD + p[0] * S, PAD + p[1] * S]);
  ctx.lineWidth = 1.5; ctx.strokeStyle = "#fff";
  if (P.length > 1) { ctx.beginPath(); ctx.moveTo(...P[0]); P.slice(1).forEach(p => ctx.lineTo(...p)); if (P.length == 4) ctx.closePath(); ctx.stroke(); }
  P.forEach((p, k) => { ctx.fillStyle = COL[k]; ctx.beginPath(); ctx.arc(p[0], p[1], 4, 0, 7); ctx.fill(); });
  if (mouse) { // loupe
    const [mx, my] = mouse, sx = mx - LOUPE / (2 * LZ), sy = my - LOUPE / (2 * LZ);
    const lx = cv.width - LOUPE - 8, ly = cv.height - LOUPE - 8;
    ctx.save(); ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#000"; ctx.fillRect(lx, ly, LOUPE, LOUPE);
    ctx.drawImage(img, sx, sy, LOUPE / LZ, LOUPE / LZ, lx, ly, LOUPE, LOUPE);
    a.pts.forEach((p, k) => { ctx.fillStyle = COL[k]; ctx.fillRect(lx + (p[0] - sx) * LZ - 2, ly + (p[1] - sy) * LZ - 2, 4, 4); });
    ctx.strokeStyle = COL[Math.min(a.pts.length, 3)]; ctx.strokeRect(lx, ly, LOUPE, LOUPE);
    ctx.beginPath(); ctx.moveTo(lx + LOUPE / 2, ly); ctx.lineTo(lx + LOUPE / 2, ly + LOUPE); ctx.moveTo(lx, ly + LOUPE / 2); ctx.lineTo(lx + LOUPE, ly + LOUPE / 2); ctx.stroke(); ctx.restore();
  }
  document.getElementById("idx").textContent = i + 1; document.getElementById("n").textContent = FR.length;
  document.getElementById("meta").textContent = `${f.run_id}  frame ${f.frame_id}  active gate ${f.active_gate}`;
  const st = document.getElementById("status");
  st.textContent = a.status === "todo" ? `click ${["TL","TR","BR","BL"][a.pts.length] || ""}` : a.status.toUpperCase();
  st.style.color = a.status === "done" ? "var(--ok)" : (a.status === "todo" ? "var(--acc)" : "var(--mut)");
  const nd = FR.filter(f => (ann[key(f)] || {}).status && ann[key(f)].status !== "todo").length;
  document.getElementById("prog").style.width = (100 * nd / FR.length) + "%";
}
cv.addEventListener("mousemove", e => { mouse = toImg(e); draw(); });
cv.addEventListener("mouseleave", () => { mouse = null; draw(); });
cv.addEventListener("click", e => {
  const a = cur(); if (a.pts.length >= 4) return;
  const p = toImg(e); a.pts.push([+p[0].toFixed(2), +p[1].toFixed(2)]);
  if (a.pts.length == 4) a.status = "done"; save(); draw();
  if (a.status === "done") setTimeout(nextTodo, 250);
});
function setStatus(s) { const a = cur(); a.status = s; a.pts = []; save(); nextTodo(); }
function prev() { if (i > 0) { i--; load(); } }
function next() { if (i < FR.length - 1) { i++; load(); } }
function nextTodo() { for (let k = 1; k <= FR.length; k++) { const j = (i + k) % FR.length; if (((ann[key(FR[j])] || {}).status || "todo") === "todo") { i = j; load(); return; } } draw(); alert("All frames labeled. Click Export JSON."); }
document.addEventListener("keydown", e => {
  const a = cur();
  if (e.key === "z") { a.pts.pop(); a.status = "todo"; save(); draw(); }
  else if (e.key === "c") { a.pts = []; a.status = "todo"; save(); draw(); }
  else if (e.key === "n") setStatus("not_visible");
  else if (e.key === "u") setStatus("unsure");
  else if (e.key === "ArrowLeft") prev(); else if (e.key === "ArrowRight") next();
  else if (e.key === " ") { e.preventDefault(); nextTodo(); }
});
function exportJson() {
  const out = FR.map(f => Object.assign({ run_id: f.run_id, frame_id: f.frame_id, file: f.file, active_gate: f.active_gate }, ann[key(f)] || { status: "todo", pts: [] }));
  const b = new Blob([JSON.stringify(out, null, 1)], { type: "application/json" });
  const u = URL.createObjectURL(b), l = document.createElement("a"); l.href = u; l.download = "annotations.json"; l.click();
}
load();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--detections", default="data/part5_detections_test.csv")
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--outdir", default="data/part5_gt")
    ap.add_argument("--per-run", type=int, default=3)
    ap.add_argument("--seed", type=int, default=60535)
    args = ap.parse_args()

    det = pd.read_csv(args.detections)
    det = det[det.readable & (det.active_gate >= 0)]   # in-race frames only
    # seeded shuffle, then the first `per_run` frames of each run = uniform sample per run;
    # the shuffled order is kept so consecutive frames in the tool come from different runs
    pick = (det.sample(frac=1.0, random_state=args.seed)
               .groupby("run_id").head(args.per_run)
               .reset_index(drop=True))
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    pick[["run_id", "frame_id", "file", "active_gate", "t_rel", "attempt"]].to_csv(out / "frames.csv", index=False)

    frames = []
    for r in pick.itertuples():
        b = (Path(args.recordings) / r.run_id / "frames" / r.file).read_bytes()
        frames.append(dict(run_id=r.run_id, frame_id=int(r.frame_id), file=r.file,
                           active_gate=int(r.active_gate), b64=base64.b64encode(b).decode()))
    html = HTML.replace("__FRAMES__", json.dumps(frames)).replace("__KEYSUFFIX__", json.dumps(str(args.seed)))
    (out / "annotate.html").write_text(html)
    print(f"{len(pick)} frames from {pick.run_id.nunique()} runs -> {out/'annotate.html'} "
          f"({os.path.getsize(out/'annotate.html')/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
