"""v1638: the Defect Bank's browser can hold its running tiles still.

  H1  a loaded tile is held: its picture drawn once into a canvas in its place, the running picture let go
  H2  a tile not loaded yet is marked and held when its picture comes, not before
  H3  play: the canvas goes, the picture comes back and runs; a second hold replaces the canvas, never two
  H4  the pane: a pause / play button in the top row, the state kept in node.properties with the filters, new tiles
      held on load, the view's loader leaves a held tile alone
  M   mutations: the picture not let go -> H1 red; the canvas not taken away on play -> H3 red
Driven in node with a small stand-in for the page (images, canvases); the real page was checked in the frontend.
"""
import json, os, re, shutil, subprocess, sys, tempfile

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
  getContext() { const me = this; return { drawImage(img) { me.drawn += 1; me.from = img.attrs.src; } }; } }
const doc = { createElement: (t) => new El(t) };
const tile = () => { const t = new El("div"), i = new El("img"); i.dataset.src = "/thumb/x"; t.append(i); return [t, i]; };
const [t1, i1] = tile(); i1.src = "/thumb/x"; i1.complete = true; i1.naturalWidth = 112; i1.naturalHeight = 84;
const r1 = B.freezeTile(i1, doc); const c1 = t1.querySelector(".ph-dfb-still");
const h1 = { r: r1, canvas: !!c1, drawn: c1 && c1.drawn, from: c1 && c1.from, size: c1 && [c1.width, c1.height], src: i1.getAttribute("src"), hidden: i1.style.display, order: t1.kids.indexOf(c1) < t1.kids.indexOf(i1) };
const [t2, i2] = tile(); i2.complete = false; i2.naturalWidth = 0;
const h2 = { r: B.freezeTile(i2, doc), canvas: !!t2.querySelector(".ph-dfb-still"), mark: i2.dataset.still };
B.thawTile(i1);
const h3 = { canvas: !!t1.querySelector(".ph-dfb-still"), src: i1.getAttribute("src"), shown: i1.style.display, mark: i1.dataset.still || "" };
i1.complete = true; B.freezeTile(i1, doc); B.freezeTile(i1, doc);
h3.twice = t1.kids.filter((k) => k.className === "ph-dfb-still").length;
console.log(JSON.stringify({ h1, h2, h3 }));
'''


def drive(src):
    node = shutil.which("node")
    d = tempfile.mkdtemp(prefix="pls1638_")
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
    h1, h2, h3 = g.get("h1", {}), g.get("h2", {}), g.get("h3", {})
    _need(h1.get("r") == "held" and h1.get("canvas") and h1.get("drawn") == 1 and h1.get("from") == "/thumb/x" and h1.get("size") == [112, 84]
          and h1.get("src") is None and h1.get("hidden") == "none" and h1.get("order"), "H1 a loaded tile held in a canvas, its picture let go %s" % g.get("error", ""))
    _need(h2.get("r") == "later" and not h2.get("canvas") and h2.get("mark") == "1", "H2 a tile not loaded yet: marked, held when it comes")
    _need(not h3.get("canvas") and h3.get("src") == "/thumb/x" and h3.get("shown") == "" and h3.get("mark") == "" and h3.get("twice") == 1,
          "H3 play brings the picture back; a second hold leaves one canvas")


def check_pane(src):
    ok = all(s in src for s in ('this.stillBtn = button("pause"', "this.f.still = !!on", 'if (this.held && img.dataset.still !== "held")',   # AMENDED v1640: paused by default (this.held)
                                'if (img.dataset.still && img.parentNode && img.parentNode.querySelector(".ph-dfb-still")) continue;'))
    ok &= bool(re.search(r"row\.append\(this\.setSel, this\.toneSel, this\.orderSel, (?:this\.madeBtn, )?el\(\"div\", \"ph-dfb-gap\"\), this\.stillBtn", src))   # AMENDED v1684: the button "generator" stands before the gap
    _need(ok, "H4 the button in the top row, the state in the node's properties, new tiles held, the loader leaves held tiles alone")


src = open(JS, encoding="utf-8").read()
if shutil.which("node"):
    check(src)
else:
    print("  skip  H1-H3 (no node binary)")
check_pane(src)
base = list(_fails)
QUIET[0] = True
muts = [("the picture not let go", lambda: check(src.replace('    img.removeAttribute("src");\n    img.style.display = "none";\n    return "held";', '    img.style.display = "none";\n    return "held";'))),
        ("the canvas not taken away on play", lambda: check(src.replace("    delete img.dataset.still;\n    const old = img.parentNode && img.parentNode.querySelector && img.parentNode.querySelector(\".ph-dfb-still\");\n    if (old) old.remove();",
                                                                        "    delete img.dataset.still;")))] if shutil.which("node") else []
for name, run in muts:
    _fails.clear()
    try:
        run()
    except Exception:
        _fails.append("raised")
    print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
    if not _fails:
        base.append("M " + name)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1638_defect_pause")
sys.exit(1 if base else 0)
