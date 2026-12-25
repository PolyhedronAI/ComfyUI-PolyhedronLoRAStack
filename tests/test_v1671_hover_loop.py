"""v1671: a tile of the Defect Bank's browser runs its loop while the pointer is on it (the tiles stand still by default).

  L1  pointer on a held tile: the canvas goes, the running picture comes back
  L2  pointer off: held again in one canvas, the picture let go
  L3  a tile whose picture had not come yet: nothing is held too early ("later"), the mark stays for the load
  L4  nothing is held (play was pressed): the pointer changes nothing
  L5  the pane: both pointer events are wired to hoverTile, a load under the pointer does not hold the tile, the
      tip says it
  M   mutations: pointer off not holding -> L2 red; the pointer thawing though nothing is held -> L4 red
Driven in node with a small stand-in for the page; the real page was checked in the frontend.
"""
import json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
JS = os.path.join(ROOT, "web", "js", "ph_defect_browser.js")
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


DRIVE = r'''
import * as B from "./b.mjs";
class El { constructor(tag) { this.tagName = tag; this.kids = []; this.attrs = {}; this.dataset = {}; this.style = {}; this.className = ""; this.parentNode = null; this.drawn = 0; }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; } removeAttribute(k) { delete this.attrs[k]; }
  set src(v) { this.attrs.src = v; } get src() { return this.attrs.src || ""; }
  insertBefore(n, ref) { n.parentNode = this; const i = this.kids.indexOf(ref); this.kids.splice(i < 0 ? this.kids.length : i, 0, n); }
  append(n) { n.parentNode = this; this.kids.push(n); }
  remove() { if (this.parentNode) this.parentNode.kids.splice(this.parentNode.kids.indexOf(this), 1); this.parentNode = null; }
  querySelector(s) { return this.kids.find((k) => s === ".ph-dfb-still" && k.className === "ph-dfb-still") || null; }
  getContext() { const me = this; return { drawImage(img) { me.drawn += 1; } }; } }
const doc = { createElement: (t) => new El(t) };
const tile = () => { const t = new El("div"), i = new El("img"); i.dataset.src = "/thumb/x"; t.append(i); return [t, i]; };
const n = (t) => t.kids.filter((k) => k.className === "ph-dfb-still").length;
const [t1, i1] = tile(); i1.src = "/thumb/x"; i1.complete = true; i1.naturalWidth = 160; i1.naturalHeight = 120;
B.freezeTile(i1, doc); i1.dataset.still = "held";
const r1 = B.hoverTile(i1, true, true, doc);
const l1 = { r: r1, canvases: n(t1), src: i1.getAttribute("src"), shown: i1.style.display, hover: i1.dataset.hover };
i1.complete = true;
const r2 = B.hoverTile(i1, false, true, doc);
const l2 = { r: r2, canvases: n(t1), src: i1.getAttribute("src"), hidden: i1.style.display, hover: i1.dataset.hover || "", mark: i1.dataset.still, again: B.hoverTile(i1, false, true, doc) };
const [t3, i3] = tile(); i3.complete = false; i3.naturalWidth = 0; B.hoverTile(i3, true, true, doc);
const l3 = { r: B.hoverTile(i3, false, true, doc), canvases: n(t3), mark: i3.dataset.still };
const [t4, i4] = tile(); i4.src = "/thumb/x"; i4.complete = true; i4.naturalWidth = 160; i4.naturalHeight = 120;
const l4 = { on: B.hoverTile(i4, true, false, doc), off: B.hoverTile(i4, false, false, doc), canvases: n(t4), src: i4.getAttribute("src"), hover: i4.dataset.hover || "" };
console.log(JSON.stringify({ l1, l2, l3, l4 }));
'''


def drive(src):
    node = shutil.which("node")
    d = tempfile.mkdtemp(prefix="pls1671_")
    try:
        open(os.path.join(d, "b.mjs"), "w").write(src.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {} };").replace(
            'import { api } from "../../scripts/api.js";', "const api = {};"))
        open(os.path.join(d, "d.mjs"), "w").write(DRIVE)
        q = subprocess.run([node, "d.mjs"], cwd=d, capture_output=True, text=True, timeout=60)
        return json.loads(q.stdout) if q.returncode == 0 else {"error": q.stderr[-400:]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def check(src):
    g = drive(src)
    l1, l2, l3, l4 = (g.get(k, {}) for k in ("l1", "l2", "l3", "l4"))
    _need(l1.get("r") == "plays" and l1.get("canvases") == 0 and l1.get("src") == "/thumb/x" and l1.get("shown") == "" and l1.get("hover") == "1", "L1 pointer on a held tile: its loop runs %s" % g.get("error", ""))
    _need(l2.get("r") == "held" and l2.get("canvases") == 1 and l2.get("src") is None and l2.get("hidden") == "none" and l2.get("hover") == "" and l2.get("mark") == "held" and l2.get("again") == "still", "L2 pointer off: held again, one canvas")
    _need(l3.get("r") == "later" and l3.get("canvases") == 0 and l3.get("mark") == "1", "L3 no picture yet: held when it comes")
    _need(l4.get("on") == "runs" and l4.get("off") == "runs" and l4.get("canvases") == 0 and l4.get("src") == "/thumb/x" and l4.get("hover") == "", "L4 nothing held: the pointer changes nothing")


def check_pane(src):
    _need(all(s in src for s in ('t.addEventListener("pointerenter", () => hoverTile(img, true, this.held));', 't.addEventListener("pointerleave", () => hoverTile(img, false, this.held));',
                                 'if (img.dataset.hover) return;', "pointer on it: its loop runs", "a stopped tile runs while the pointer is on it")), "L5 the pane wires the pointer, a load under it does not hold, the tips say it")


if __name__ == "__main__":
    src = open(JS, encoding="utf-8").read()
    check(src); check_pane(src)
    QUIET[0] = True
    for name, a, b in (("pointer off not holding", '    if (freezeTile(img, doc) !== "held") return "later";\n    img.dataset.still = "held";\n    return "held";', '    return "held";'),
                       ("the pointer thawing though nothing is held", '    if (!held) return "runs";\n    if (on) {', '    if (on) {')):
        assert a in src, name
        n0 = len(_fails); check(src.replace(a, b, 1)); red = len(_fails) > n0; del _fails[n0:]
        QUIET[0] = False; _need(red, "M  mutation '%s' turns the guard red" % name); QUIET[0] = True
    print("FAILED: " + "; ".join(_fails) if _fails else "PASS test_v1671_hover_loop")
    sys.exit(1 if _fails else 0)
