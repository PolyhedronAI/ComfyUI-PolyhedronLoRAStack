# -*- coding: ascii -*-
"""Guard v1418 -- MiniMax Reference: a text field fed by a WIRE shows that it is not used.

Frank, 27.11.: the cat run's Reference node still carried an old fox prompt in its field; the wired
prompt_in (the CLIP Text Encode) replaced it completely, but nothing on the node said so.

DRIVEN in node.js against a fake LiteGraph node (real ph_widget_vis.js next to it, only the `app` import
stubbed), plus the backend facts:

  B  BACKEND: nodes/ph_minimax_ref.py declares prompt_in and tags_in as sockets, and build() lets the wired
     text WIN over the field (the rule the frontend now shows) -- driven: build() with a fake latent is not
     needed, the two assignment lines are read from the source.
  P  PARITY: WIRED_FIELDS of the frontend names exactly the (field, socket) pairs the backend overrides.
  W  prompt_in wired: the prompt textarea turns read-only, faded, carries the watermark and a title naming
     prompt_in; the tags field (tags_in unwired) stays live.
  V  The VALUE is never touched (the saved text survives, a later unwire gives it back).
  U  Unwired again: read-only off, colour, watermark and title cleared.
  T  tags_in wired: the tags field greys the same way, naming tags_in.
  I  tidy() calls it (a connection change is enough), and twice changes nothing.

Script-style: exit 0 = pass.
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "web" / "js" / "ph_minimax_ref.js"
VIS = ROOT / "web" / "js" / "ph_widget_vis.js"
PY = ROOT / "nodes" / "ph_minimax_ref.py"
FAILS = []


def check(ok, msg):
    print(("  ok    " if ok else "  FAIL  ") + msg)
    if not ok:
        FAILS.append(msg)


# ---- B
py = PY.read_text(encoding="utf-8")
check('"prompt_in": ("STRING", {"forceInput": True' in py and '"tags_in"' in py, "B prompt_in and tags_in are sockets")
check(re.search(r'if opt\.get\("prompt_in"\) is not None:.*\n\s+prompt = str\(opt\["prompt_in"\]\)', py) is not None,
      "B the wired prompt_in replaces the prompt field")
check(re.search(r'if opt\.get\("tags_in"\) is not None:\s*\n\s+opt\["tags"\] = str\(opt\["tags_in"\]\)', py) is not None,
      "B the wired tags_in replaces the tags field")

if shutil.which("node") is None:
    print("  note  node.js not found -- the driven part of test_v1418 SKIPPED")
    sys.exit(1 if FAILS else 0)

tmp = Path(tempfile.mkdtemp(prefix="v1418_"))
src = JS.read_text(encoding="utf-8").replace('import { app } from "../../scripts/app.js";',
                                             'const app = { registerExtension() {} };')
(tmp / "ph_minimax_ref.mjs").write_text(src, encoding="utf-8")
shutil.copy(VIS, tmp / "ph_widget_vis.js")
(tmp / "package.json").write_text('{"type": "module"}', encoding="utf-8")

DRIVER = r"""
globalThis.requestAnimationFrame = (f) => f();
const M = await import("./ph_minimax_ref.mjs");
const ta = () => ({ tagName: "TEXTAREA", readOnly: false, title: "", style: {}, value: "" });
const mkw = (name, value) => { const el = ta(); el.value = value; return { name, value, element: el, inputEl: el, options: {} }; };
const node = {
  inputs: [{ name: "clip", link: 1 }, { name: "vae", link: 2 }, { name: "audio_vae", link: null }, { name: "latent", link: 3 },
           { name: "prompt_in", link: null }, { name: "tags_in", link: null }],
  widgets: [mkw("prompt", "PixelArt_TeraWatt fox walking"), mkw("tags", "")],
  addInput(n, t) { this.inputs.push({ name: n, type: t, link: null }); },
  removeInput(i) { this.inputs.splice(i, 1); },
  setSize() {}, computeSize() { return [400, 300]; }, size: [400, 300], setDirtyCanvas() {},
};
const pin = (n) => node.inputs.find((i) => i.name === n);
const look = (n) => { const w = node.widgets.find((x) => x.name === n), e = w.inputEl;
  return { ro: e.readOnly, color: e.style.color || "", bg: e.style.backgroundImage || "", title: e.title, value: w.value, by: w._plsWiredBy || null }; };
const out = { pairs: M.WIRED_FIELDS };
M.tidy(node); out.fresh = { p: look("prompt"), t: look("tags") };
pin("prompt_in").link = 9; M.tidy(node); out.wired = { p: look("prompt"), t: look("tags") };
M.tidy(node); out.twice = { p: look("prompt"), t: look("tags") };
pin("prompt_in").link = null; M.tidy(node); out.unwired = { p: look("prompt"), t: look("tags") };
pin("tags_in").link = 10; M.tidy(node); out.tags = { p: look("prompt"), t: look("tags") };
out.hint = M.wiredHint("prompt_in");
console.log(JSON.stringify(out));
"""
(tmp / "drive.mjs").write_text(DRIVER, encoding="utf-8")
r = subprocess.run(["node", "drive.mjs"], cwd=tmp, capture_output=True, text=True, timeout=120)
line = [x for x in r.stdout.splitlines() if x.startswith("{")]
if r.returncode != 0 or not line:
    check(False, "driver ran: " + (r.stderr or r.stdout)[-400:])
    sys.exit(1)
o = json.loads(line[-1])

# ---- P
check([tuple(p) for p in o["pairs"]] == [("prompt", "prompt_in"), ("tags", "tags_in")], "P the pairs match the backend overrides")
# ---- W
f, w = o["fresh"], o["wired"]
check(not f["p"]["ro"] and f["p"]["bg"] == "" and f["p"]["title"] == "", "W fresh: the prompt field is live")
check(w["p"]["ro"] and w["p"]["color"] != "" and "data:image/svg+xml" in w["p"]["bg"] and "prompt_in" in w["p"]["title"]
      and w["p"]["by"] == "prompt_in", "W prompt_in wired: read-only, faded, watermark, title names prompt_in")
check("prompt_in" in __import__("urllib.parse").parse.unquote(w["p"]["bg"]), "W the watermark text names prompt_in")
check(not w["t"]["ro"] and w["t"]["bg"] == "" and w["t"]["by"] is None, "W the tags field stays live (tags_in unwired)")
# ---- V
check(all(s["p"]["value"] == "PixelArt_TeraWatt fox walking" for s in (f, w, o["twice"], o["unwired"], o["tags"])),
      "V the saved text is never touched")
# ---- U
u = o["unwired"]
check(not u["p"]["ro"] and u["p"]["color"] == "" and u["p"]["bg"] == "" and u["p"]["title"] == "" and u["p"]["by"] is None,
      "U unwired again: the field is live as before")
# ---- T
t = o["tags"]
check(t["t"]["ro"] and "tags_in" in t["t"]["title"] and t["t"]["by"] == "tags_in" and not t["p"]["ro"],
      "T tags_in wired: the tags field greys, the prompt field stays live")
# ---- I
check(o["twice"] == o["wired"], "I a second tidy changes nothing")
check(o["hint"] == "wired: text comes from prompt_in -- this field is not used", "I the hint text")

if FAILS:
    print("FAIL test_v1418_ref_wired_field: %d" % len(FAILS))
    sys.exit(1)
print("PASS test_v1418_ref_wired_field")
