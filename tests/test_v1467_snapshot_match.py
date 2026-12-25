#!/usr/bin/env python3
"""
test_v1467_snapshot_match -- the Snapshot bar and node matched to Align
(web/js/ph_snapshot.js). Frank 02.12. with a screenshot of both parked: "Fast ... bitte sauber abgleichen".

  A1  ICONS -- drawn as Align draws its own: 18 px, stroke #d6d9e2, width 1.3.
  A2  SEPARATOR -- a separator before the park button, 18 px parked / 20 px floating, as in Align.
  A3  HOVER -- styleBar resets every button to #33333a (a remount moved the bar under the pointer, the hover
      blue stuck on the park button).
  A4  SWITCH -- the node's on/off switch as Align's (properties.ph_bar, default on): off hides the bar
      (snapWanted), the texts follow Align's; "reset bar position" as Align names it.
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
TAG = "[test_v1467_snapshot_match]"
STUB_APP = "export const app = { registerExtension() {}, canvas: null, graph: null, extensionManager: null };\n"
STUB_API = "export const api = { addEventListener() {}, fetchApi: async () => ({}) };\n"
DRIVER = r"""
globalThis.document = { createElement: () => ({ style: {} }), body: { appendChild() {} } };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.window = { addEventListener() {} };
globalThis.LiteGraph = { NODE_TITLE_HEIGHT: 30 };
const s = await import("./ph_snapshot.js");
const T = s.SNAP_TYPE;
console.log(JSON.stringify({
  wanted: [s.snapWanted([{ type: T, mode: 0, properties: {} }]), s.snapWanted([{ type: T, mode: 0, properties: { ph_bar: false } }]),
           s.snapWanted([{ type: T, mode: 0 }])],
  texts: [s.barText(true, false, true), s.barText(true, false, false), s.barText(false, false, true), s.barText(true, true, false)],
}));
"""


def run_js(src):
    tmp = tempfile.mkdtemp(prefix="pls_snapmatch_")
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


def main():
    src = open(os.path.join(JS, "ph_snapshot.js"), encoding="utf-8").read()
    align = open(os.path.join(JS, "ph_align.js"), encoding="utf-8").read()
    f = []
    a_svg = '<svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="#d6d9e2" stroke-width="1.3">'
    if a_svg not in align or a_svg not in src or 'stroke="currentColor"' in src:
        f.append("A1 icons differ from Align's")
    if 'sep.className = "ph-snap-sep"' not in src or 'sp.style.height = parked ? "18px" : "20px"' not in src:
        f.append("A2 separator")
    if 'b.style.height = size; b.style.background = "#33333a"; }' not in src:
        f.append("A3 hover not reset")
    if '"reset bar position"' not in src or '"reset bar position"' not in align:
        f.append("A4 reset not named as Align's")
    o, err = run_js(src)
    if err:
        f.append("A4 JS: " + err)
    else:
        if o["wanted"] != [True, False, True]:
            f.append("A4 wanted %s" % o["wanted"])
        if o["texts"] != ["Snapshot bar: on (top bar)", "Snapshot bar: on", "Snapshot bar: off",
                          "Snapshot bar: off (node muted / bypassed)"]:
            f.append("A4 texts %s" % o["texts"])
        mo, merr = run_js(src.replace("&& barOn(n));", ");"))
        if not merr and mo["wanted"] == [True, False, True]:
            f.append("M survived: switch ignored")
    for x in f:
        print(TAG, "FAIL", x)
    print(TAG, "RED" if f else "GREEN (A1-A4, M 1/1)")
    return 1 if f else 0


def test_v1467_snapshot_match():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
