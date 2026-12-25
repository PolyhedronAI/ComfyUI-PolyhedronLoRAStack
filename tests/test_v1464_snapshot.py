#!/usr/bin/env python3
"""
test_v1464_snapshot -- Polyhedron Snapshot (web/js/ph_snapshot.js,
nodes/ph_snapshot.py, tools/snapshot_stitch.py).

Frank 02.12.: a node like Align that sits at the top and takes the whole run
workflow as one picture in high resolution; frame it, zoom in, walk it tile
by tile from top left to bottom right, keep the tiles or sew them, save tile
by tile ("immer ans OOM denken").

  P1  PLAN -- planTiles: the R6 frame 6630 x 7500 at zoom 2 = 13260 x 15000,
      4 x 4 tiles of 4096, row by row from top left, the last ones cut to
      size; max_side 8192 lowers the zoom (long side <= 8192, flagged).
  P2  TARGETS -- whole workflow = one frame around groups and nodes (title
      bar included, padded); each group = the outer groups top to bottom,
      a nested group not twice, the nodes in no group as "loose_nodes";
      selection = the frame of the selected things only.
  P3  DOM -- domRect: a hidden widget (y -100000) or a collapsed node gives
      nothing, a shown one its box in graph units; fitRect keeps the shape.
  S1  STITCH -- ragged tiles (1000 x 700 in 256s) sewn pixel-exact; the
      workflow sits in the PNG as tEXt 'workflow' (ASCII); "one picture"
      removes the tiles, "tiles only" keeps them with layout.json +
      workflow.json and tools/snapshot_stitch.py sews them to the same picture.
  S2  SAFETY -- names lose path parts; rows / cols that do not fit the size
      are refused; a missing tile stays black instead of breaking the shot.
  W   WIRING -- __init__ registers the routes; the JS registers the node,
      puts the view back in a finally, switches Nodes 2.0 back in a finally,
      and has no version number in its UI texts.
  M   MUTATIONS -- three wounds, each must go red.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
JS = os.path.join(ROOT, "web", "js")
sys.path.insert(0, os.path.join(ROOT, "nodes"))
TAG = "[test_v1464_snapshot]"
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print(TAG, "FAIL", msg)


def read(name):
    return open(os.path.join(JS, name), encoding="utf-8").read()


STUB_APP = "export const app = { registerExtension() {}, canvas: null, graph: null, extensionManager: null };\n"
STUB_API = "export const api = { addEventListener() {}, fetchApi: async () => ({ ok: true, json: async () => ({}) }) };\n"

DRIVER = r"""
globalThis.document = { createElement: () => ({ getContext: () => ({}), style: {} }), body: { appendChild() {} } };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.window = { innerWidth: 1800, innerHeight: 1000, addEventListener() {} };
globalThis.LiteGraph = { NODE_TITLE_HEIGHT: 30 };
const s = await import("./ph_snapshot.js");
const out = {};
out.plan = s.planTiles([0, 0, 6630, 7500], 2, 16384);
out.planLow = s.planTiles([0, 0, 6630, 7500], 2, 8192);
const G = (title, x, y, w, h) => ({ title, _bounding: [x, y, w, h] });
const N = (x, y, w, h) => ({ pos: [x, y], size: [w, h], flags: {} });
const groups = [G("low", 0, 2000, 800, 600), G("top", 100, 0, 900, 900), G("inner", 150, 100, 300, 300)];
const nodes = [N(200, 200, 100, 100), N(3000, 3000, 200, 100), N(100, 2100, 100, 100)];
out.whole = s.targetsOf(nodes, groups, "whole workflow", [], 30);
out.each = s.targetsOf(nodes, groups, "each group", [], 30);
out.sel = s.targetsOf(nodes, groups, "selection", [nodes[1]], 30);
const node = { pos: [100, 50], size: [400, 300], flags: {} };
out.domHidden = s.domRect(node, { element: {}, y: -100000, computedHeight: 20 });
out.domNone = s.domRect(node, { y: 40, computedHeight: 20 });
out.domColl = s.domRect({ pos: [0, 0], size: [10, 10], flags: { collapsed: true } }, { element: {}, y: 5, computedHeight: 5 });
out.dom = s.domRect(node, { element: {}, y: 40, computedHeight: 120 });
out.fit = s.fitRect(200, 100, [0, 0, 100, 100]);
out.wanted = [s.snapWanted([{ type: s.SNAP_TYPE, mode: 0 }]), s.snapWanted([{ type: s.SNAP_TYPE, mode: 4 }]), s.snapWanted([])];
console.log(JSON.stringify(out));
"""


def run_js(snap_src):
    tmp = tempfile.mkdtemp(prefix="pls_snap_")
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


def js_problems(o):
    p = []
    pl = o["plan"]
    if not (pl["width"] == 13260 and pl["height"] == 15000 and pl["rows"] == 4 and pl["cols"] == 4 and not pl["lowered"]):
        p.append("P1 plan size %s x %s %s x %s" % (pl["width"], pl["height"], pl["rows"], pl["cols"]))
    t = pl["tiles"]
    if not (t[0]["r"] == 0 and t[0]["c"] == 0 and t[1]["c"] == 1 and t[1]["x"] == 4096 and t[1]["y"] == 0 and t[4]["y"] == 4096 and t[4]["x"] == 0 and t[3]["w"] == 13260 - 3 * 4096 and t[-1]["h"] == 15000 - 3 * 4096):
        p.append("P1 tile order / cut")
    lo = o["planLow"]
    if not (lo["lowered"] and max(lo["width"], lo["height"]) <= 8192 and max(lo["width"], lo["height"]) >= 8190):
        p.append("P1 max_side not honoured %s" % [lo["width"], lo["height"]])
    w = o["whole"]
    if not (len(w) == 1 and w[0]["frame"] == [-40, -40, 3200 + 80, 3100 + 80]):
        p.append("P2 whole frame %s" % (w[0]["frame"] if w else None))
    names = [x["name"] for x in o["each"]]
    if names != ["group_01_top", "group_02_low", "loose_nodes"]:
        p.append("P2 each group %s" % names)
    elif o["each"][2]["frame"] != [3000 - 40, 2970 - 40, 280, 210]:
        p.append("P2 loose frame %s" % o["each"][2]["frame"])
    if not (len(o["sel"]) == 1 and o["sel"][0]["frame"] == [2960, 2930, 280, 210]):
        p.append("P2 selection %s" % o["sel"])
    if o["domHidden"] is not None or o["domNone"] is not None or o["domColl"] is not None:
        p.append("P3 hidden dom gives a box")
    if o["dom"] != [110, 90, 380, 120]:
        p.append("P3 dom box %s" % o["dom"])
    if o["fit"] != [0, 25, 100, 50]:
        p.append("P3 fit %s" % o["fit"])
    if o["wanted"] != [True, False, False]:
        p.append("P3 wanted %s" % o["wanted"])
    return p


def py_checks():
    import numpy as np
    from PIL import Image
    import ph_snapshot as S
    d = tempfile.mkdtemp(prefix="pls_snap_py_")
    try:
        sid, f = S.new_session("../../etc/R6 shot", root=d)
        check(os.path.dirname(os.path.dirname(f)) == os.path.join(d, os.path.basename(os.path.dirname(os.path.dirname(f))))
              and "/etc" not in f.replace(d, "") and os.path.basename(f).endswith("_etc_R6_shot"), "S2 name %s" % f)
        check(os.path.basename(os.path.dirname(f)) == "SNAPSHOT", "S1 folder %s" % f)
        W, H, T = 1000, 700, 256
        full = np.random.default_rng(3).integers(0, 255, (H, W, 3), dtype=np.uint8)
        rows, cols = -(-H // T), -(-W // T)

        def put(folder):
            for r in range(rows):
                for c in range(cols):
                    Image.fromarray(full[r * T:(r + 1) * T, c * T:(c + 1) * T]).save(S.tile_path(folder, r, c))
        put(f)
        wf = {"nodes": [], "title": "⬡ test"}
        res = S.finish(f, rows, cols, T, W, H, wf, True, False)
        im = Image.open(res["file"])
        check(im.size == (W, H) and bool((np.asarray(im.convert("RGB")) == full).all()), "S1 stitch not pixel-exact")
        check(json.loads(im.text.get("workflow", "null")) == wf, "S1 workflow chunk")
        check(res["tiles"] is None, "S1 tiles left after one picture")
        sid2, f2 = S.new_session("tiles", root=d)
        put(f2)
        res2 = S.finish(f2, rows, cols, T, W, H, wf, False, True)
        check(res2["file"] is None and os.path.exists(os.path.join(f2, "tiles", "layout.json"))
              and os.path.exists(os.path.join(f2, "workflow.json")), "S1 tiles-only layout")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "snapshot_stitch.py"), f2], capture_output=True, text=True)
        out = os.path.join(f2, os.path.basename(f2) + ".png")
        check(r.returncode == 0 and os.path.exists(out)
              and bool((np.asarray(Image.open(out).convert("RGB")) == full).all()), "S1 stitch tool: %s" % r.stderr[-300:])
        try:
            S.stitch_tiles(f2, rows + 1, cols, T, W, H, os.path.join(d, "x.png"))
            check(False, "S2 wrong rows accepted")
        except ValueError:
            pass
        os.remove(S.tile_path(f2, 1, 1))
        S.stitch_tiles(f2, rows, cols, T, W, H, os.path.join(d, "y.png"))
        a = np.asarray(Image.open(os.path.join(d, "y.png")))
        check(int(a[T:2 * T, T:2 * T].max()) == 0 and bool((a[:T] == full[:T]).all()), "S2 missing tile")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    src = read("ph_snapshot.js")
    o, err = run_js(src)
    if err:
        check(False, "JS did not run: " + err)
    else:
        for p in js_problems(o):
            check(False, p)
    py_checks()
    init = open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read()
    check("register_snapshot_routes" in init and "register_snapshot_routes()" in init, "W routes not registered")
    check("LG.registerNodeType(SNAP_TYPE" in src, "W node not registered")
    fin = src[src.index("function drawTile"):src.index("// ------------------------------------------------------------- the shot")]
    check("ds.scale = keep.s" in fin[fin.index("} finally {"):] if "} finally {" in fin else False, "W view not put back in finally")
    shot = src[src.index("export async function takeSnapshot"):src.index("function snapNodes")]
    check(re.search(r"finally \{\s*if \(vueBack\)[^\n]*Comfy\.VueNodes\.Enabled\", true", shot) is not None, "W Nodes 2.0 not switched back")
    ui = " ".join(re.findall(r'"([^"\n]{12,})"', src[src.index("export function makeSnapshotClass"):]))
    check(re.search(r"\bv1\d{3}\b", ui) is None, "W version number in UI text")
    # mutations
    muts = [
        ("no max_side", "if (maxSide > 0 && longest > maxSide) s = maxSide / Math.max(fw, fh);", ""),
        ("column order", "tiles.push({ r, c, x: c * tile, y: r * tile,", "tiles.push({ r, c, x: r * tile, y: c * tile,"),
        ("hidden dom drawn", "if (!(y > -1000) || !(h > 0)) return null;", "if (!(h > 0)) return null;"),
    ]
    for name, a, b in muts:
        if a not in src:
            check(False, "M anchor missing: " + name)
            continue
        mo, merr = run_js(src.replace(a, b))
        check(merr is not None or js_problems(mo), "M survived: " + name)
    if FAILS:
        print(TAG, "RED", len(FAILS))
        return 1
    print(TAG, "GREEN (P1-P3, S1-S2, W, M 3/3)")
    return 0


def test_v1464_snapshot():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
