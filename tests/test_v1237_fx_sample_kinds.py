#!/usr/bin/env python3
"""
test_v1237_fx_sample_kinds -- the five sample clips (v1236 + v1237): the pane's preview before a run, and FX
Sample Clip the node. Supersedes test_v1236_fx_sample (the v1236 checks are all here).

  K  the kinds: SAMPLE_KINDS has the five; every kind returns (h, w, 3) in 0..1, loops (frame n == 0,
     frame n/2 differs) and differs from the others; the test card's bars are the seven; the sprite is
     blocky (4 px cells at 320 x 240); the portrait's blink shortens the eye in the second half.

  C  the clip: sample_frame returns (h, w, 3) float64 in 0..1; frame n == frame 0 (the loop) and frame
     n/2 differs; the colour strip holds its eight colours; the sun is where it is said to be; the sky
     is darker at the top than at the horizon; the ball moves between frame 0 and frame n/8.
  P  parity: python == node on 9 frames at four sizes for every kind (45 cases), 0 differing pixels.
  N  the node: widgets frames, width, height, clip (not DYNAMIC); the output is (frames, height, width, 3)
     float32 and equals sample_clip of the kind; the report names the clip and the loop.
  U  the pane module: inSample is true for a fresh node, false once a run item is there, true again
     when toggled; sampleKindOf defaults to synthwave and setSampleKind stores a kind (a junk kind is
     ignored); the Sample button, the clip select and the sample badge exist in ph_fx.js; the worker file is untouched
     (the sample is rendered on the main thread, the effect in the worker as before).

MUTATIONS (each must turn the run red):
  M1 -- python sample: the ball does not bounce (by fixed)   -> P (parity) / C
  M2 -- JS sample: the grid does not roll (u dropped)        -> P (parity)
  M3 -- JS portrait: the blink is dropped                     -> P (parity)
"""
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PLS_FX_ROOT") or Path(__file__).resolve().parents[1])
NAME = "test_v1237_fx_sample_kinds"
INNER = "--inner" in sys.argv
FAILS = []
NODE = shutil.which("node")


def _need(c, m):
    if not c:
        FAILS.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


pkg = types.ModuleType("plsn1237")
pkg.__path__ = [str(ROOT / "nodes")]
sys.modules["plsn1237"] = pkg
FX = importlib.import_module("plsn1237.ph_fx_core")
FXN = importlib.import_module("plsn1237.ph_fx_nodes")
JS_UI = (ROOT / "web" / "js" / "ph_fx.js").read_text(encoding="utf-8")
JS_WORKER = (ROOT / "web" / "js" / "ph_fx_worker.js").read_text(encoding="utf-8")

# ------------------------------------------------------------------ K  the kinds
_need(FX.SAMPLE_KINDS == ["synthwave", "pixel sprite", "portrait", "test card", "clouds", "noir", "film test, black and white", "film test, colour"], "K  the eight kinds")   # AMENDED v1613: + noir; v1685: + the film test pictures
firsts = {}
for k in FX.SAMPLE_KINDS:
    a = FX.sample_frame(0, 24, 120, 160, k)
    firsts[k] = a
    _need(a.shape == (120, 160, 3) and float(a.min()) >= 0.0 and float(a.max()) <= 1.0
          and np.array_equal(FX.sample_frame(24, 24, 120, 160, k), a) and not np.array_equal(FX.sample_frame(12, 24, 120, 160, k), a),
          "K  '%s': (h, w, 3) in 0..1, frame 24 == frame 0, frame 12 differs" % k)
_need(all(not np.array_equal(firsts[a], firsts[b]) for i, a in enumerate(FX.SAMPLE_KINDS) for b in FX.SAMPLE_KINDS[i + 1:]), "K  the kinds differ from each other")
tc = FX.sample_frame(0, 24, 240, 320, "test card")
_need(all(np.allclose(tc[10, int((i + 0.5) / 7.0 * 319)], FX.TEST_BARS[i]) for i in range(7)), "K  the test card's seven bars")
sp = FX.sample_frame(3, 24, 240, 320, "pixel sprite")
_need(np.array_equal(sp[0:4, 0:4], np.broadcast_to(sp[0, 0], (4, 4, 3))) and np.array_equal(sp[100:104, 200:204], np.broadcast_to(sp[100, 200], (4, 4, 3))), "K  the sprite clip is blocky (4 px cells)")
eye = lambda fr: int(((fr[..., 0] > 0.9) & (fr[..., 1] > 0.9) & (fr[..., 2] > 0.9)).sum())   # the eye whites
_need(eye(FX.sample_frame(13, 24, 240, 320, "portrait")) < eye(FX.sample_frame(2, 24, 240, 320, "portrait")) * 0.5, "K  the portrait blinks at frame 13 of 24")

# ------------------------------------------------------------------ C  the clip
f0 = FX.sample_frame(0, 24)
_need(f0.shape == (240, 320, 3) and f0.dtype == np.float64 and float(f0.min()) >= 0.0 and float(f0.max()) <= 1.0, "C  sample_frame: (240, 320, 3) float64 in 0..1")
_need(np.array_equal(FX.sample_frame(24, 24), f0) and not np.array_equal(FX.sample_frame(12, 24), f0), "C  frame 24 == frame 0, frame 12 differs (the loop)")
strip = f0[int(0.9 * 239), :]
cols = [tuple(np.round(strip[int((0.6 + 0.045 * (i + 0.5)) * 319)], 3)) for i in range(8)]
_need(all(np.allclose(cols[i], FX.SAMPLE_STRIP[i], atol=0.01) for i in range(8)), "C  the colour strip holds its eight colours")
# AMENDED v1587: the cool blue look -- the sun is a ringed planet at (0.72, 0.36), the red ball a blue chrome sphere
pl = f0[int(0.36 * 239), int(0.70 * 319)]
_need(pl[2] > pl[0] and pl[2] > 0.3 and float(f0[int(0.36 * 239), int(0.85 * 319)].sum()) < float(pl.sum()) * 0.9 + 1.0,
      "C  the planet sits at (0.72, 0.36), lit blue (%s)" % np.round(pl, 3))
_need(float(f0[2, 160].sum()) < float(f0[int(0.6 * 239), 200].sum()), "C  the sky is darker at the top than at the horizon")
f6 = FX.sample_frame(3, 24)
ball = lambda fr: np.argwhere((fr[:200, :, 2] > 0.55) & (fr[:200, :, 0] < 0.22 * fr[:200, :, 2]))   # the chrome ball (R/B 0.18)
c0, c6 = ball(f0).mean(axis=0), ball(f6).mean(axis=0)
_need(abs(c0[1] - c6[1]) > 40 and abs(c0[0] - c6[0]) > 10, "C  the ball moves between frame 0 and frame 3 (dx %.0f, dy %.0f)" % (c6[1] - c0[1], c6[0] - c0[0]))

# ------------------------------------------------------------------ P  parity
if NODE:
    cases = [[f, 24, 240, 320, k] for k in FX.SAMPLE_KINDS for f in (0, 3, 11, 13, 23)] + [[5, 12, 120, 160, k] for k in FX.SAMPLE_KINDS] + [[2, 0, 64, 96, k] for k in FX.SAMPLE_KINDS] + [[40, 36, 200, 300, k] for k in FX.SAMPLE_KINDS] + [[1, 1, 48, 64, k] for k in FX.SAMPLE_KINDS]
    tmpd = Path(tempfile.mkdtemp(prefix="pls1237js_"))
    try:
        shutil.copy(ROOT / "web" / "js" / "ph_fx_core.js", tmpd / "ph_fx_core.js")
        (tmpd / "cases.json").write_text(json.dumps(cases), encoding="ascii")
        (tmpd / "s.mjs").write_text(r"""
import fs from "node:fs";
const C = await import("./ph_fx_core.js");
const cases = JSON.parse(fs.readFileSync("cases.json", "utf8")); const out = [];
for (const [f, n, h, w, k] of cases) { const a = C.sampleFrameOf(f, n, h, w, k); const b = Buffer.alloc(a.length); for (let i = 0; i < a.length; i++) b[i] = Math.floor(a[i] * 255 + 0.5); out.push(b); }
fs.writeFileSync("out.raw", Buffer.concat(out));
console.log("ok");
""", encoding="ascii")
        rj = subprocess.run([NODE, "s.mjs"], capture_output=True, text=True, timeout=600, cwd=str(tmpd))
        ok = rj.returncode == 0 and (tmpd / "out.raw").exists()
        _need(ok, "P  the JS sample clip runs in node (%s)" % ((rj.stderr or "")[-300:],))
        if ok:
            raw = np.frombuffer((tmpd / "out.raw").read_bytes(), np.uint8)
            pos, bad = 0, []
            for f, n, h, w, k in cases:
                py = (FX.sample_frame(f, n, h, w, k) * 255 + 0.5).astype(np.uint8)
                js = raw[pos:pos + h * w * 3].reshape(h, w, 3)
                pos += h * w * 3
                nd = int((py != js).any(axis=2).sum())
                if nd:
                    bad.append(((k, f, n, h, w), nd))
            _need(not bad, "P  python == node on %d sample frames, 0 differing pixels (bad: %s)" % (len(cases), bad[:4]))
        ui = JS_UI.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {}, graph: { _nodes: [] } };")
        ui = ui.replace('import { api } from "../../scripts/api.js";', "const api = null;")
        (tmpd / "ui.mjs").write_text(ui, encoding="utf-8")
        (tmpd / "u.mjs").write_text(r"""
globalThis.requestAnimationFrame = (fn) => 0;
const M = await import("./ui.mjs");
const r = { fresh: M.inSample({ _fxItem: null }), run: M.inSample({ _fxItem: { filename: "x.png" } }), toggled: M.inSample({ _fxItem: { filename: "x.png" }, _fxSample: true }), span: M.frameSpan({ widgets: [{ name: "loop_frames", value: 0 }], _fxItem: null, type: "ULSFXLook" }) };
const nd = { _fxItem: null, properties: {} }; r.k0 = M.sampleKindOf(nd); M.setSampleKind(nd, "test card"); r.k1 = M.sampleKindOf(nd); M.setSampleKind(nd, "junk"); r.k2 = M.sampleKindOf(nd);
console.log(JSON.stringify(r));
""", encoding="ascii")
        ru = subprocess.run([NODE, "u.mjs"], capture_output=True, text=True, timeout=120, cwd=str(tmpd))
        o = json.loads(ru.stdout.strip().splitlines()[-1]) if ru.returncode == 0 and ru.stdout.strip() else None
        _need(o is not None, "U  the pane module runs in node (%s)" % ((ru.stderr or "")[-300:],))
        if o:
            _need(o["fresh"] is True and o["run"] is False and o["toggled"] is True and o["span"] == 24,
                  "U  inSample: fresh node yes, after a run no, toggled yes; the sample spans 24 frames without a loop")
            _need(o["k0"] == "synthwave" and o["k1"] == "test card" and o["k2"] == "test card", "U  sampleKindOf defaults to synthwave, setSampleKind stores a kind, junk is ignored")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "P  node is needed for the parity check")
_need('mk("Sample"' in JS_UI and "sampleSource(" in JS_UI and "notes.push(\"sample clip '\"" in JS_UI and "C.sampleFrameOf(" in JS_UI and 'createElement("select")' in JS_UI and "C.SAMPLE_KINDS" in JS_UI,
      "U  ph_fx.js carries the Sample button, the clip select, the sample source and the sample badge")
_need("sampleFrame" not in JS_WORKER and "screenRender" in JS_WORKER, "U  the worker renders the effect, not the sample (untouched)")

# ------------------------------------------------------------------ N  the node
it = FXN.ULSFXSampleClip.INPUT_TYPES()
_need(list(it["required"].keys()) == ["frames", "width", "height", "clip"] and "optional" not in it and it["required"]["clip"][0] == FX.SAMPLE_KINDS,
      "N  Sample Clip: widgets frames, width, height, clip (the six kinds)")   # AMENDED v1613
res = FXN.ULSFXSampleClip().apply(6, 96, 64, "portrait")
out = res[0]
out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
_need(out.shape == (6, 64, 96, 3) and out.dtype == np.float32 and np.allclose(out, FX.sample_clip(6, 64, 96, "portrait").astype(np.float32)) and "'portrait'" in res[1] and "frame 6 == frame 0" in res[1],
      "N  the output is (frames, height, width, 3) float32 == sample_clip of the kind; the report names the clip and the loop")
res = FXN.ULSFXSampleClip().apply(2, 48, 32)
out = res[0]
out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
_need(np.allclose(out, FX.sample_clip(2, 32, 48, "synthwave").astype(np.float32)), "N  without a clip (a v1236 workflow) the node renders synthwave")

# ------------------------------------------------------------------ mutations
if INNER:
    print("%s %s" % (NAME, "FAILED" if FAILS else "PASSED"))
    sys.exit(1 if FAILS else 0)


def _mutant(label, path, old, new):
    tmp = Path(tempfile.mkdtemp(prefix="pls1237m_"))
    try:
        for sub in ("nodes", "web/js", "tests"):
            (tmp / sub).mkdir(parents=True, exist_ok=True)
        for f in ("nodes/ph_fx_core.py", "nodes/ph_fx_nodes.py", "web/js/ph_fx_core.js", "web/js/ph_fx.js", "web/js/ph_fx_worker.js"):
            shutil.copy(ROOT / f, tmp / f)
        shutil.copy(Path(__file__).resolve(), tmp / "tests" / Path(__file__).name)
        p = tmp / path
        s = p.read_text(encoding="utf-8")
        if s.count(old) != 1:
            _need(False, "M  %s: mutation site not found once in %s" % (label, path))
            return
        p.write_text(s.replace(old, new), encoding="utf-8")
        env = dict(os.environ, PLS_FX_ROOT=str(tmp))
        r = subprocess.run([sys.executable, str(tmp / "tests" / Path(__file__).name), "--inner"],
                           capture_output=True, text=True, timeout=900, env=env)
        _need(r.returncode != 0, "M  %s turns the run red" % label)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_mutant("M1 python sample: the ball does not bounce", "nodes/ph_fx_core.py",
        "    by = 0.52 - 0.25 * bounce\n", "    by = 0.52\n")
_mutant("M2 JS sample: the grid does not roll", "web/js/ph_fx_core.js",
        "const vz = z * 0.15 + u, fz", "const vz = z * 0.15, fz")
_mutant("M3 JS portrait: the blink is dropped", "web/js/ph_fx_core.js",
        "blink = (u >= 0.5 && u < 0.56) ? 0.15 : 1.0", "blink = 1.0")

print("%s %s (%d checks failed)" % (NAME, "FAILED" if FAILS else "PASSED", len(FAILS)))
sys.exit(1 if FAILS else 0)
