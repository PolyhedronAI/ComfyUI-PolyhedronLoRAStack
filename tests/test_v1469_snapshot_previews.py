#!/usr/bin/env python3
"""
test_v1469_snapshot_previews -- the run previews painted by our own hand, panels as laid out
(web/js/ph_snapshot.js).

Frank 02.12., second shot of his R6 run (v1468) next to the live view: the preview of Image to Stage was still
missing -- "Endergebnisse, die als Grafiken in der Node bzw. auf der Canvas liegen ... mitnehmen".

  V1  previewRects, one image: as the frontend's renderPreview -- fitted into node width x (height - 15 for the
      size line), never enlarged, centred, below the widget's y; without the size line the full height.
  V2  previewRects, several images: the grid (gridOf = the frontend's calculateImageGrid), row by row; a chosen
      imageIndex shows that one alone.
  V3  laidOutRects: every picture of a panel at its own place, scaled from the element's box to the widget's box
      (the zoom on screen cancels out); no layout (0 x 0) = nothing (the caller falls back to the largest picture).
  V4  WIRING -- drawTile calls paintPreviews before paintDom; paintPreviews reads node.imgs and the
      $$canvas-image-preview widget; the wait for the frontend's own deferred painting (v1468) stays.
  M   two mutations red.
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
TAG = "[test_v1469_snapshot_previews]"
STUB_APP = "export const app = { registerExtension() {}, canvas: null, graph: null, extensionManager: null };\n"
STUB_API = "export const api = { addEventListener() {}, fetchApi: async () => ({}) };\n"
DRIVER = r"""
globalThis.document = { createElement: () => ({ style: {} }), body: { appendChild() {} } };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.window = { addEventListener() {} };
globalThis.LiteGraph = { NODE_TITLE_HEIGHT: 30 };
const s = await import("./ph_snapshot.js");
const R = (a) => a.map((r) => r && r.map((v) => Math.round(v * 100) / 100));
console.log(JSON.stringify({
  one: R(s.previewRects([{ w: 1920, h: 792 }], 420, 240, 220, true, undefined, s.gridOf)),
  small: R(s.previewRects([{ w: 100, h: 50 }], 420, 240, 220, true, undefined, s.gridOf)),
  noLine: R(s.previewRects([{ w: 400, h: 400 }], 420, 0, 220, false, undefined, s.gridOf)),
  grid: R(s.previewRects([{ w: 100, h: 100 }, { w: 100, h: 100 }, { w: 100, h: 100 }, { w: 100, h: 100 }], 400, 10, 215, true, undefined, s.gridOf)),
  picked: R(s.previewRects([{ w: 100, h: 100 }, { w: 200, h: 100 }], 400, 10, 215, true, 1, s.gridOf)),
  laid: R(s.laidOutRects({ left: 100, top: 50, width: 200, height: 100 }, [{ left: 110, top: 60, width: 50, height: 40 }, { left: 0, top: 0, width: 0, height: 0 }], [1000, 2000, 400, 200])),
  noLayout: s.laidOutRects({ left: 0, top: 0, width: 0, height: 0 }, [{ left: 0, top: 0, width: 5, height: 5 }], [0, 0, 10, 10]),
}));
"""


def run_js(src):
    tmp = tempfile.mkdtemp(prefix="pls_snapprev_")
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
        open(os.path.join(d, "ph_snapshot.js"), "w", encoding="utf-8").write(src)
        open(os.path.join(d, "_d.mjs"), "w").write(DRIVER)
        r = subprocess.run(["node", os.path.join(d, "_d.mjs")], capture_output=True, text=True, timeout=60)
        return (json.loads(r.stdout.strip().splitlines()[-1]), None) if r.returncode == 0 else (None, r.stderr[-400:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def problems(o):
    p = []
    if o["one"] != [[0, 255.88, 420, 173.25]]:
        p.append("V1 one %s" % o["one"])
    if o["small"] != [[160, 240 + (205 - 50) / 2, 100, 50]]:
        p.append("V1 enlarged %s" % o["small"])
    if o["noLine"] != [[100, 0, 220, 220]]:
        p.append("V1 no size line %s" % o["noLine"])
    if o["grid"] != [[100, 10, 100, 100], [200, 10, 100, 100], [100, 110, 100, 100], [200, 110, 100, 100]]:
        p.append("V2 grid %s" % o["grid"])
    if o["picked"] != [None, [100, 60, 200, 100]]:
        p.append("V2 picked %s" % o["picked"])
    if o["laid"] != [[1020, 2020, 100, 80], None] or o["noLayout"] != []:
        p.append("V3 laid out %s %s" % (o["laid"], o["noLayout"]))
    return p


def main():
    src = open(os.path.join(JS, "ph_snapshot.js"), encoding="utf-8").read()
    f = []
    o, err = run_js(src)
    f += ["JS: " + err] if err else problems(o)
    a, b = src.find("paintPreviews(o, c.graph"), src.find("paintDom(o, c.graph")
    if not (0 < a < b):
        f.append("V4 paintPreviews not before paintDom in drawTile")
    if '"$$canvas-image-preview"' not in src or "const imgs = n.imgs;" not in src:
        f.append("V4 preview source")
    if src.count("await flushDeferred();") < 2:
        f.append("V4 the v1468 wait is gone")
    for name, x, y in (("enlarges", "const k = Math.min(width / m.w, p / m.h, 1);", "const k = Math.min(width / m.w, p / m.h);"),
                       ("ignores the widget's y", "(p - m.h * k) / 2 + y, m.w * k, m.h * k];\n        return out;", "(p - m.h * k) / 2, m.w * k, m.h * k];\n        return out;")):
        if x not in src:
            f.append("M anchor missing: " + name)
            continue
        mo, merr = run_js(src.replace(x, y))
        if not merr and not problems(mo):
            f.append("M survived: " + name)
    for x in f:
        print(TAG, "FAIL", x)
    print(TAG, "RED" if f else "GREEN (V1-V4, M 2/2)")
    return 1 if f else 0


def test_v1469_snapshot_previews():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
