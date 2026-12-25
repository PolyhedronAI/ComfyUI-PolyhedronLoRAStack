#!/usr/bin/env python3
"""
test_v1465_snapshot_dock -- the Snapshot camera floats and parks like Align
(web/js/ph_snapshot.js; ph_align.js untouched).

Frank 02.12.: "wie wir oben die Fixierung bei Align richtig hingekriegt haben
... da kann man das reinziehen, dann ist es aber von der Canvas runter" --
"Bitte bauen".

  D1  PLACE -- snapPlace: nothing stored = top of the canvas, centred on its first
      quarter, 10 px in (RE-GROUNDED v1466, DECLARED: v1465 put it top right,
      under ComfyUI's action bar),
      a stored offset is used, a place outside is pulled back inside.
  D2  PARK -- mountSnap on a fake tab row: parked without Align = first in the
      right-hand group; with a parked Align bar = right AFTER it; a second
      tick moves nothing (no swap with Align, which keeps the first place);
      unparked = back on the body, floating style.
  D3  WIRING -- own setting Polyhedron.Snapshot.ParkInTopBar, own position key,
      drop on the tab row parks, the node has "reset bar position" (named
      as Align's since v1467, RE-GROUNDED, DECLARED),
      ph_align.js has no Snapshot code (Align unchanged).
  M   MUTATIONS -- three wounds, each must go red.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
JS = os.path.join(ROOT, "web", "js")
TAG = "[test_v1465_snapshot_dock]"
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print(TAG, "FAIL", msg)


STUB_APP = "export const app = { registerExtension() {}, canvas: null, graph: null, extensionManager: null };\n"
STUB_API = "export const api = { addEventListener() {}, fetchApi: async () => ({ ok: true, json: async () => ({}) }) };\n"

DRIVER = r"""
class El {
  constructor(cls) { this.className = cls || ""; this.children = []; this.parentNode = null; this.dataset = {}; this.style = {}; }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get nextElementSibling() { const p = this.parentNode; if (!p) return null; const i = p.children.indexOf(this); return p.children[i + 1] || null; }
  get previousElementSibling() { const p = this.parentNode; if (!p) return null; const i = p.children.indexOf(this); return i > 0 ? p.children[i - 1] : null; }
  _detach(c) { if (c.parentNode) { const a = c.parentNode.children; a.splice(a.indexOf(c), 1); c.parentNode = null; } }
  appendChild(c) { this._detach(c); this.children.push(c); c.parentNode = this; return c; }
  insertBefore(c, ref) { this._detach(c); if (!ref) return this.appendChild(c); const i = this.children.indexOf(ref); this.children.splice(i, 0, c); c.parentNode = this; return c; }
  querySelector(sel) { return this._find((e) => sel.split(",").some((s) => s.trim().split(".").filter(Boolean).every((k) => (" " + e.className + " ").includes(" " + k + " ")))); }
  querySelectorAll() { return []; }
  _find(f) { for (const c of this.children) { if (f(c)) return c; const r = c._find(f); if (r) return r; } return null; }
}
globalThis.document = { createElement: () => new El(), body: new El("body") };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.window = { innerWidth: 1800, innerHeight: 1000, addEventListener() {} };
globalThis.LiteGraph = { NODE_TITLE_HEIGHT: 30 };
const s = await import("./ph_snapshot.js");
const out = {};
const cv = { left: 100, top: 50, width: 1000, height: 800 };
out.def = s.snapPlace(cv, { w: 90, h: 38 }, null);
out.stored = s.snapPlace(cv, { w: 90, h: 38 }, { dx: 300, dy: 200 });
out.outside = s.snapPlace(cv, { w: 90, h: 38 }, { dx: 5000, dy: -50 });
const mkRow = () => {
  const root = new El("root"), row = new El("workflow-tabs-container pointer-events-auto"), inner = new El("workflow-tabs-container flex");
  const tabs = new El("tabs"), right = new El("ml-auto flex"), user = new El("user");
  root.appendChild(row); row.appendChild(inner); inner.appendChild(tabs); inner.appendChild(right); right.appendChild(user);
  return { root, right, user };
};
const names = (p) => p.children.map((c) => c.className.split(" ")[0]);
{ const { root, right } = mkRow(); const bar = new El("ph-snap-bar"); const body = document.body;
  const m1 = s.mountSnap(bar, root, body, true); const m2 = s.mountSnap(bar, root, body, true);
  out.noAlign = { order: names(right), m1, m2, parked: bar.dataset.parked };
  const m3 = s.mountSnap(bar, root, body, false);
  out.unpark = { m3, onBody: bar.parentNode === body, parked: bar.dataset.parked }; }
{ const { root, right } = mkRow(); const align = new El("ph-align-bar"); right.insertBefore(align, right.firstElementChild);
  const bar = new El("ph-snap-bar"); const m1 = s.mountSnap(bar, root, document.body, true);
  // Align's own tick: it wants to be first -- it already is; ours again: nothing moves
  const m2 = s.mountSnap(bar, root, document.body, true);
  out.withAlign = { order: names(right), m1, m2 }; }
{ const { root, right } = mkRow(); const bar = new El("ph-snap-bar"); s.mountSnap(bar, root, document.body, true);
  // Align parks later as first: ours must go right after it, then stay
  const align = new El("ph-align-bar"); right.insertBefore(align, right.firstElementChild);
  const m1 = s.mountSnap(bar, root, document.body, true); const m2 = s.mountSnap(bar, root, document.body, true);
  out.alignLater = { order: names(right), m1, m2 }; }
console.log(JSON.stringify(out));
"""


def run_js(snap_src):
    tmp = tempfile.mkdtemp(prefix="pls_snapdock_")
    try:
        d = os.path.join(tmp, "a", "b", "web", "js")
        os.makedirs(d)
        os.makedirs(os.path.join(tmp, "a", "b", "scripts"))
        open(os.path.join(tmp, "a", "b", "scripts", "app.js"), "w").write(STUB_APP)
        open(os.path.join(tmp, "a", "b", "scripts", "api.js"), "w").write(STUB_API)
        open(os.path.join(tmp, "a", "b", "package.json"), "w").write('{"type": "module"}')
        for n in ("ph_groups_core.js", "ph_group_switch.js", "ph_align.js", "ph_painted_view.js"):   # AMENDED v1716
            shutil.copy(os.path.join(JS, n), d)
        open(os.path.join(d, "uls_vue_views.js"), "w").write("export function registerVueView() {} export function refreshVueView() {}")   # its watch is a timer
        open(os.path.join(d, "ph_snapshot.js"), "w", encoding="utf-8").write(snap_src)
        open(os.path.join(d, "_driver.mjs"), "w").write(DRIVER)
        r = subprocess.run(["node", os.path.join(d, "_driver.mjs")], capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            return None, r.stderr[-600:]
        return json.loads(r.stdout.strip().splitlines()[-1]), None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def problems(o):
    p = []
    if o["def"] != {"x": 100 + 250 - 45, "y": 60}:
        p.append("D1 default %s" % o["def"])
    if o["stored"] != {"x": 400, "y": 250}:
        p.append("D1 stored %s" % o["stored"])
    if o["outside"] != {"x": 100 + 1000 - 90, "y": 50}:
        p.append("D1 outside %s" % o["outside"])
    n = o["noAlign"]
    if not (n["order"] == ["ph-snap-bar", "user"] and n["m1"]["moved"] and not n["m2"]["moved"] and n["parked"] == "1"):
        p.append("D2 no align %s" % n)
    u = o["unpark"]
    if not (u["onBody"] and u["parked"] == "0" and u["m3"]["mode"] == "floating"):
        p.append("D2 unpark %s" % u)
    w = o["withAlign"]
    if not (w["order"] == ["ph-align-bar", "ph-snap-bar", "user"] and not w["m2"]["moved"]):
        p.append("D2 with align %s" % w)
    a = o["alignLater"]
    if not (a["order"] == ["ph-align-bar", "ph-snap-bar", "user"] and not a["m1"]["moved"] and not a["m2"]["moved"]):
        p.append("D2 align parks later %s" % a)
    return p


def main():
    src = open(os.path.join(JS, "ph_snapshot.js"), encoding="utf-8").read()
    o, err = run_js(src)
    if err:
        check(False, "JS did not run: " + err)
    else:
        for q in problems(o):
            check(False, q)
    check('PARK_SETTING = "Polyhedron.Snapshot.ParkInTopBar"' in src, "D3 setting id")
    check('"ph_snap_bar_pos_canvas"' in src and "ph_align_bar_pos_canvas" not in src, "D3 own position key")
    check("if (overRow(ev)) { writeParked(true); remount(bar); return; }" in src, "D3 drop on the tab row parks")
    check('"reset bar position"' in src and "resetButtonPosition();" in src, "D3 reset on the node")   # RE-GROUNDED v1467 (DECLARED): named as Align's
    align = open(os.path.join(JS, "ph_align.js"), encoding="utf-8").read()
    check("Snapshot" not in align and "ph_snap" not in align, "D3 ph_align.js touched")
    muts = [
        ("default top middle", "return barPlace(c, bar, stored || { dx: Math.round(c.width / 4 - (bar.w || 0) / 2), dy: EDGE });",
         "return barPlace(c, bar, stored);"),
        ("always first", "    if (align) {\n", "    if (false) {\n"),
        ("re-insert every tick", "if (!slot.ok) { host.parent.insertBefore(bar, slot.before); moved = true; }",
         "{ host.parent.insertBefore(bar, slot.before); moved = true; }"),
    ]
    for name, a, b in muts:
        if a not in src:
            check(False, "M anchor missing: " + name)
            continue
        mo, merr = run_js(src.replace(a, b))
        check(merr is not None or problems(mo), "M survived: " + name)
    if FAILS:
        print(TAG, "RED", len(FAILS))
        return 1
    print(TAG, "GREEN (D1-D3, M 3/3)")
    return 0


def test_v1465_snapshot_dock():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
