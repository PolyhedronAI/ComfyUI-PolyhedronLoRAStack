#!/usr/bin/env python3
"""
test_v1233_fx_glitch -- E4 of the FX family: FX Glitch, one chain of damage, two runtimes.

  O  off is off: at the defaults glitch_render returns the input bit for bit; every stage at 0 changes
     nothing, at its value changes something.
  D  the DCT: _idct8(_dct8(X)) == X (orthonormal, 1e-9); at quality 100 the JPEG stage keeps a flat block;
     _psin stays within 2e-4 of numpy's sin on [-4 pi, 4 pi]; the pixel sort leaves a line sorted dark to
     light on its bright run and untouched below the threshold.
  L  loop by construction: the random stages and the warp phase give frame n == frame 0 and a different
     frame in between.
  P  parity: python == node on 26 cases (8 presets + every numeric stage alone + ripple, twirl, vertical
     sort), 0 differing pixels; the pane module: KINDS carries FX Glitch, a glitch preset greys the fields,
     the glitch user presets have their own file.
  N  the node: widget order after `preset` == G_FIELDS; `tracks` and `region` optional; a still becomes loop_frames
     frames; an ascii_amount track 0 -> 1 leaves frame 0 untouched and changes the last (the reveal);
     every G preset is complete and clean; TRACK_PARAMS carries the glitch's numeric fields, INT_PARAMS
     its integers.

MUTATIONS (each must turn the run red):
  M1 -- python JPEG forgets the +128 level shift      -> P (corrupted jpeg differs)
  M2 -- JS pixel sort sorts light to dark             -> P (pixel sort differs)
  M3 -- python wave phase ignores the loop            -> L (frame n != frame 0)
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
NAME = "test_v1233_fx_glitch"
INNER = "--inner" in sys.argv
FAILS = []
NODE = shutil.which("node")


def _need(c, m):
    if not c:
        FAILS.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


pkg = types.ModuleType("plsn1233")
pkg.__path__ = [str(ROOT / "nodes")]
sys.modules["plsn1233"] = pkg
FX = importlib.import_module("plsn1233.ph_fx_core")
FXN = importlib.import_module("plsn1233.ph_fx_nodes")
JS_UI = (ROOT / "web" / "js" / "ph_fx.js").read_text(encoding="utf-8")
rng = np.random.default_rng(1233)

VALS = {"warp_amount": 0.5, "warp_scale": 24.0, "jpeg_amount": 0.3, "jpeg_quality": 5.0, "block_amount": 0.4, "block_size": 7,
        "sort_amount": 0.8, "sort_threshold": 0.3, "wave_amount": 0.5, "wave_period": 20.0, "slice_amount": 0.6,
        "slice_height": 5, "band_amount": 0.9, "ascii_amount": 0.7, "ascii_cell": 6}
PAIR = {"warp_scale": ("warp_amount", 0.4), "jpeg_quality": ("jpeg_amount", 0.1), "block_size": ("block_amount", 0.3),
        "sort_threshold": ("sort_amount", 0.9), "wave_period": ("wave_amount", 0.3), "slice_height": ("slice_amount", 0.5),
        "ascii_cell": ("ascii_amount", 1.0)}


def _single(k):
    st = dict(FX.G_DEFAULTS)
    st[k] = VALS[k]
    if k in PAIR:
        st[PAIR[k][0]] = PAIR[k][1]
    return st


# ------------------------------------------------------------------ O  off is off
pic = rng.random((40, 56, 3))
_need(np.array_equal(FX.glitch_render(pic, dict(FX.G_DEFAULTS), 0), pic), "O  the defaults pass the picture through bit for bit")
for k in ("warp_amount", "jpeg_amount", "block_amount", "sort_amount", "wave_amount", "slice_amount", "band_amount", "ascii_amount"):
    _need(not np.array_equal(FX.glitch_render(pic, _single(k), 3), pic), "O  %s at its value changes the picture" % k)

# ------------------------------------------------------------------ D  the maths
blk = rng.random((5, 8, 8)) * 255.0 - 128.0
_need(np.allclose(FX._idct8(FX._dct8(blk)), blk, atol=1e-9), "D  _idct8(_dct8(X)) == X")
flat = np.full((16, 16), 0.5)
_need(np.allclose(FX._jpeg_luma(flat, 100.0, 0.0, 0, 0), flat, atol=2e-3), "D  quality 100 keeps a flat block (within 2/255)")
xs = np.linspace(-4 * np.pi, 4 * np.pi, 4001)
_need(float(np.max(np.abs(FX._psin(xs) - np.sin(xs)))) < 1e-5, "D  _psin within 1e-5 of sin on [-4pi, 4pi]")
line = rng.random((1, 40, 3))
line[0, 10:30] = np.stack([np.linspace(0.9, 0.6, 20)] * 3, 1)      # a bright run, light to dark
line[0, 0:10] = 0.1
line[0, 30:40] = 0.2
srt = FX._sort_lines(line, 0.5, True, 0, 0, 1.0)
L = FX.luma(srt[0])
_need(np.all(np.diff(L[10:30]) >= 0) and np.array_equal(srt[0, :10], line[0, :10]) and np.array_equal(srt[0, 30:], line[0, 30:]),
      "D  pixel sort: the bright run sorted dark to light, the dark parts untouched")

# ------------------------------------------------------------------ L  loop
picL = rng.random((96, 56, 3))        # six 16-row bands, so a 0.5 share can differ between frames
for k in ("jpeg_amount", "block_amount", "sort_amount", "wave_amount", "slice_amount", "band_amount", "warp_amount"):
    st = dict(_single(k), loop_frames=5)
    if k == "band_amount":
        st["band_amount"] = 0.5
    f0, f5, f2 = (FX.glitch_render(picL, st, f) for f in (0, 5, 2))
    _need(np.array_equal(f0, f5) and not np.array_equal(f0, f2), "L  %s: frame 5 == frame 0, frame 2 differs" % k)

# ------------------------------------------------------------------ P  parity
if NODE:
    H, W = 64, 48
    src = (rng.random((H, W, 3)) * 255).astype(np.uint8)
    src[20:40, 10:30] = [250, 240, 230]
    rgb = src.astype(np.float64) / 255.0
    cases = [dict(st, _frame=5) for st in FX.G_PRESETS.values()] + [dict(_single(k), loop_frames=7, _frame=3) for k in FX.G_NUMERIC]
    cases += [dict(FX.G_DEFAULTS, warp_amount=0.6, warp_mode=m, warp_scale=30.0, loop_frames=9, _frame=4) for m in ("ripple", "twirl")]
    cases.append(dict(FX.G_DEFAULTS, sort_amount=1.0, sort_direction="vertical", sort_threshold=0.4, _frame=0))
    labels = list(FX.G_PRESETS) + list(FX.G_NUMERIC) + ["warp ripple", "warp twirl", "sort vertical"]
    tmpd = Path(tempfile.mkdtemp(prefix="pls1233js_"))
    try:
        shutil.copy(ROOT / "web" / "js" / "ph_fx_core.js", tmpd / "ph_fx_core.js")
        (tmpd / "in.raw").write_bytes(src.tobytes())
        (tmpd / "cases.json").write_text(json.dumps(cases), encoding="ascii")
        (tmpd / "d.mjs").write_text(r"""
import fs from "node:fs";
const C = await import("./ph_fx_core.js");
const H = %d, W = %d;
const raw = fs.readFileSync("in.raw"); const rgb = new Float64Array(H * W * 3);
for (let i = 0; i < rgb.length; i++) rgb[i] = raw[i] / 255;
const cases = JSON.parse(fs.readFileSync("cases.json", "utf8")); const out = Buffer.alloc(cases.length * H * W * 3);
cases.forEach((cs, ci) => { const px = C.glitchRender(rgb, H, W, cs, cs._frame); for (let i = 0; i < H * W; i++) { out[ci * H * W * 3 + i * 3] = px[i * 4]; out[ci * H * W * 3 + i * 3 + 1] = px[i * 4 + 1]; out[ci * H * W * 3 + i * 3 + 2] = px[i * 4 + 2]; } });
fs.writeFileSync("out.raw", out);
console.log("ok");
""" % (H, W), encoding="ascii")
        rj = subprocess.run([NODE, "d.mjs"], capture_output=True, text=True, timeout=600, cwd=str(tmpd))
        ok = rj.returncode == 0 and (tmpd / "out.raw").exists()
        _need(ok, "P  the JS glitch core runs in node (%s)" % ((rj.stderr or "")[-300:],))
        if ok:
            js = np.frombuffer((tmpd / "out.raw").read_bytes(), np.uint8).reshape(len(cases), H, W, 3)
            bad = []
            for i, c in enumerate(cases):
                py = (np.clip(FX.glitch_render(rgb, c, c["_frame"]), 0, 1) * 255 + 0.5).astype(np.uint8)
                nd = int((np.abs(py.astype(int) - js[i].astype(int)).max(axis=2) > 0).sum())
                if nd:
                    bad.append((labels[i], nd))
            _need(not bad, "P  python == node on %d glitch cases, 0 differing pixels (bad: %s)" % (len(cases), bad[:4]))
        ui = JS_UI.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {}, graph: { _nodes: [] } };")
        ui = ui.replace('import { api } from "../../scripts/api.js";', "const api = null;")
        (tmpd / "ui.mjs").write_text(ui, encoding="utf-8")
        (tmpd / "u.mjs").write_text(r"""
const M = await import("./ui.mjs");
const C = await import("./ph_fx_core.js");
const W = (n, f) => n.widgets.find((w) => w.name === f);
const node = { type: "ULSFXGlitch", widgets: [{ name: "preset", value: M.P_CUSTOM, options: { values: [M.P_CUSTOM] } }].concat(C.G_FIELDS.map((f) => ({ name: f, value: 0 }))), setDirtyCanvas() {}, size: [300, 200] };
const r = { kinds: Object.keys(M.KINDS), user: Object.keys(M.USER) };
W(node, "preset").value = "ascii mosaic"; M.applyPreset(node);
r.asc = { a: W(node, "ascii_amount").value, dis: W(node, "ascii_amount").disabled, label: W(node, "ascii_amount").label };
W(node, "preset").value = M.P_CUSTOM; M.applyPreset(node); r.free = W(node, "ascii_amount").disabled;
r.gp = Object.keys(M.G_PRESETS).length; r.tp = C.TRACK_PARAMS.includes("jpeg_amount") && C.INT_PARAMS.has("ascii_cell");
console.log(JSON.stringify(r));
""", encoding="ascii")
        ru = subprocess.run([NODE, "u.mjs"], capture_output=True, text=True, timeout=120, cwd=str(tmpd))
        o = json.loads(ru.stdout.strip().splitlines()[-1]) if ru.returncode == 0 and ru.stdout.strip() else None
        _need(o is not None, "P  the pane module runs in node (%s)" % ((ru.stderr or "")[-300:],))
        if o:
            _need("ULSFXGlitch" in o["kinds"] and "glitch" in o["user"], "P  KINDS and USER carry FX Glitch")
            _need(o["asc"]["a"] == 1.0 and o["asc"]["dis"] is True and "preset" in o["asc"]["label"] and o["free"] is False,
                  "P  a glitch preset greys the fields, 'custom' frees them")
            _need(o["gp"] == len(FX.G_PRESETS) and o["tp"] is True, "P  G_PRESETS count, TRACK_PARAMS and INT_PARAMS agree with python")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "P  node is needed for the parity check")

# ------------------------------------------------------------------ N  nodes
it = FXN.ULSFXGlitch.INPUT_TYPES()
_need(list(it["required"].keys()) == ["image", "preset"] + FX.G_FIELDS and list(it["optional"].keys()) == ["tracks", "region"],
      "N  FX Glitch: widget order after preset == G_FIELDS, `tracks` and `region` optional")
_need(all(set(p.keys()) == set(FX.G_FIELDS) and FX.g_sanitize(p) == p for p in FX.G_PRESETS.values()), "N  every G preset is complete and clean")
_need(all(k in FX.TRACK_PARAMS for k in FX.G_NUMERIC) and FX.G_INT <= FX.INT_PARAMS, "N  TRACK_PARAMS / INT_PARAMS carry the glitch's fields")
still = rng.random((1, 24, 32, 3)).astype(np.float32)
gdef = {k: v[1]["default"] for k, v in it["required"].items() if k not in ("image", "preset")}
res = FXN.ULSFXGlitch().apply(still, FX.P_CUSTOM, **dict(gdef, loop_frames=4, slice_amount=0.5))
out = res["result"][0]
out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
_need(out.shape == (4, 24, 32, 3) and out.dtype == np.float32 and res["ui"]["ph_fx"][0]["kind"] == "glitch",
      "N  Glitch: a still becomes loop_frames frames")
tr = {"frames": 3, "tracks": {"ascii_amount": [0.0, 0.5, 1.0]}}
res = FXN.ULSFXGlitch().apply(np.repeat(still, 3, axis=0), FX.P_CUSTOM, tracks=tr, **gdef)
o3 = res["result"][0]
o3 = o3.numpy() if hasattr(o3, "numpy") else np.asarray(o3)
_need(np.array_equal(o3[0], still[0]) and not np.array_equal(o3[2], still[0]) and "tracks: ascii_amount" in res["result"][1],
      "N  an ascii_amount track 0 -> 1: frame 0 untouched, the last revealed")
tmpu = tempfile.mkdtemp(prefix="pls1233u_")
try:
    FXN.user_dir = lambda: tmpu
    full = FXN.save_user_preset("mine", dict(FX.G_DEFAULTS, band_amount=0.3), "glitch")
    _need(FXN.load_user_presets("glitch")[full]["band_amount"] == 0.3 and FXN.load_user_presets("look") == {}
          and os.path.isfile(os.path.join(tmpu, "polyhedron_fx_glitch_presets.json")), "N  glitch user presets live in their own file")
finally:
    shutil.rmtree(tmpu, ignore_errors=True)

# ------------------------------------------------------------------ mutations
if INNER:
    print("%s %s" % (NAME, "FAILED" if FAILS else "PASSED"))
    sys.exit(1 if FAILS else 0)


def _mutant(label, path, old, new):
    tmp = Path(tempfile.mkdtemp(prefix="pls1233m_"))
    try:
        for sub in ("nodes", "web/js", "tests"):
            (tmp / sub).mkdir(parents=True, exist_ok=True)
        for f in ("nodes/ph_fx_core.py", "nodes/ph_fx_nodes.py", "web/js/ph_fx_core.js", "web/js/ph_fx.js"):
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


_mutant("M1 python JPEG forgets the level shift", "nodes/ph_fx_core.py",
        "out = (X + 128.0) / 255.0", "out = X / 255.0")
_mutant("M2 JS pixel sort sorts light to dark", "web/js/ph_fx_core.js",
        ".sort((a, b) => L[idx(li, a)] - L[idx(li, b)]);", ".sort((a, b) => L[idx(li, b)] - L[idx(li, a)]);")
_mutant("M3 python wave phase ignores the loop", "nodes/ph_fx_core.py",
        "shift = np.floor(wv * W * 0.1 * _psin(_TWO_PI * (yy[:, 0] / per + ph)) + 0.5).astype(np.int64)",
        "shift = np.floor(wv * W * 0.1 * _psin(_TWO_PI * (yy[:, 0] / per + f * 0.02)) + 0.5).astype(np.int64)")

print("%s %s (%d checks failed)" % (NAME, "FAILED" if FAILS else "PASSED", len(FAILS)))
sys.exit(1 if FAILS else 0)
