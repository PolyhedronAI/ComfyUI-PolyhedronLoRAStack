#!/usr/bin/env python3
"""
test_v1232_fx_look -- E3 of the FX family: FX Look, one chain of look stages, two runtimes.

  O  off is off: at the defaults look_render returns the input bit for bit; every single stage at 0
     changes nothing, at its value changes something.
  B  the blur: box_blur_1d equals a naive replicated-edge window mean (both axes); _bilinear at integer
     positions returns the pixel, at .5 the mean of the pair.
  L  loop by construction: tracking and grain give frame n == frame 0 and a different frame in between;
     tracking stays inside [0,1].
  P  parity: python == node on 22 cases (7 presets + every numeric stage alone, with a loop and a frame),
     0 differing pixels; the pane module: KINDS carries FX Look, a look preset greys the fields, the
     look user presets have their own file.
  N  the node: widget order after `preset` == L_FIELDS; `tracks` is an optional socket on FX Look AND
     (new) on FX Temporal; a still becomes loop_frames frames; a glow_amount track 0 -> 1 leaves frame 0
     untouched and brightens the last; every L preset is complete and clean; TRACK_PARAMS carries the
     look's numeric fields.

MUTATIONS (each must turn the run red):
  M1 -- python halation tints towards blue instead of red -> P (dreamy halation differs)
  M2 -- JS boxBlur1d pads with zeros instead of the edge -> P (glow / bleed differ)
  M3 -- python vignette forgets the 0.35 flat centre      -> P (vignette differs)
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
NAME = "test_v1232_fx_look"
INNER = "--inner" in sys.argv
FAILS = []
NODE = shutil.which("node")


def _need(c, m):
    if not c:
        FAILS.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


pkg = types.ModuleType("plsn1232")
pkg.__path__ = [str(ROOT / "nodes")]
sys.modules["plsn1232"] = pkg
FX = importlib.import_module("plsn1232.ph_fx_core")
FXN = importlib.import_module("plsn1232.ph_fx_nodes")
JS_UI = (ROOT / "web" / "js" / "ph_fx.js").read_text(encoding="utf-8")
rng = np.random.default_rng(1232)

VALS = {"glow_amount": 0.5, "glow_threshold": 0.3, "glow_radius": 9.0, "halation": 0.5, "aberration": 3.0,
        "aberration_angle": 37.0, "bleed": 0.4, "tracking": 0.7, "scanlines": 0.8, "scanline_period": 2.5,
        "mask": 0.6, "grain": 0.5, "grain_size": 3.0, "vignette": 0.9, "gradient_amount": 0.7}


def _single(k):
    st = dict(FX.L_DEFAULTS)
    st[k] = VALS[k]
    if k in ("glow_threshold", "glow_radius", "halation"):
        st["glow_amount"] = 0.4
    if k == "aberration_angle":
        st["aberration"] = 2.0
        st["aberration_mode"] = "linear"
    if k == "scanline_period":
        st["scanlines"] = 0.5
    if k == "grain_size":
        st["grain"] = 0.4
    return st


# ------------------------------------------------------------------ O  off is off
pic = rng.random((40, 56, 3))
_need(np.array_equal(FX.look_render(pic, dict(FX.L_DEFAULTS), 0), pic), "O  the defaults pass the picture through bit for bit")
for k in ("gradient_amount", "glow_amount", "aberration", "bleed", "tracking", "scanlines", "mask", "grain", "vignette"):
    on = FX.look_render(pic, _single(k), 3)
    _need(not np.array_equal(on, pic), "O  %s at its value changes the picture" % k)

# ------------------------------------------------------------------ B  the blur
x = rng.random((9, 13, 2))
for axis in (0, 1):
    r = 2
    ref = np.empty_like(x)
    n = x.shape[axis]
    for i in range(n):
        idx = np.clip(np.arange(i - r, i + r + 1), 0, n - 1)
        ref[(slice(None),) * axis + (i,)] = np.take(x, idx, axis=axis).mean(axis=axis)
    _need(np.allclose(FX.box_blur_1d(x, r, axis), ref, atol=1e-12), "B  box_blur_1d axis %d == replicated-edge window mean" % axis)
img = rng.random((6, 7, 1))
yy, xx = np.mgrid[0:6, 0:7].astype(np.float64)
_need(np.allclose(FX._bilinear(img, yy, xx), img) and np.allclose(FX._bilinear(img, yy[:, :-1], xx[:, :-1] + 0.5)[..., 0],
                                                                   0.5 * (img[:, :-1, 0] + img[:, 1:, 0])),
      "B  _bilinear: the pixel at integers, the pair's mean at .5")

# ------------------------------------------------------------------ L  loop
for k in ("tracking", "grain"):
    st = dict(_single(k), loop_frames=5)
    f0, f5, f2 = (FX.look_render(pic, st, f) for f in (0, 5, 2))
    _need(np.array_equal(f0, f5) and not np.array_equal(f0, f2) and float(f0.min()) >= 0.0 and float(f0.max()) <= 1.0,
          "L  %s: frame 5 == frame 0, frame 2 differs, inside [0,1]" % k)

# ------------------------------------------------------------------ P  parity
if NODE:
    H, W = 64, 48
    src = (rng.random((H, W, 3)) * 255).astype(np.uint8)
    src[20:40, 10:30] = [250, 240, 230]     # something bright for the glow
    rgb = src.astype(np.float64) / 255.0
    cases = [dict(st, _frame=5) for st in FX.L_PRESETS.values()] + [dict(_single(k), loop_frames=7, _frame=3) for k in FX.L_NUMERIC]
    labels = list(FX.L_PRESETS) + list(FX.L_NUMERIC)
    tmpd = Path(tempfile.mkdtemp(prefix="pls1232js_"))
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
cases.forEach((cs, ci) => { const px = C.lookRender(rgb, H, W, cs, cs._frame); for (let i = 0; i < H * W; i++) { out[ci * H * W * 3 + i * 3] = px[i * 4]; out[ci * H * W * 3 + i * 3 + 1] = px[i * 4 + 1]; out[ci * H * W * 3 + i * 3 + 2] = px[i * 4 + 2]; } });
fs.writeFileSync("out.raw", out);
console.log("ok");
""" % (H, W), encoding="ascii")
        rj = subprocess.run([NODE, "d.mjs"], capture_output=True, text=True, timeout=600, cwd=str(tmpd))
        ok = rj.returncode == 0 and (tmpd / "out.raw").exists()
        _need(ok, "P  the JS look core runs in node (%s)" % ((rj.stderr or "")[-300:],))
        if ok:
            js = np.frombuffer((tmpd / "out.raw").read_bytes(), np.uint8).reshape(len(cases), H, W, 3)
            bad = []
            for i, c in enumerate(cases):
                py = (np.clip(FX.look_render(rgb, c, c["_frame"]), 0, 1) * 255 + 0.5).astype(np.uint8)
                nd = int((np.abs(py.astype(int) - js[i].astype(int)).max(axis=2) > 0).sum())
                if nd:
                    bad.append((labels[i], nd))
            _need(not bad, "P  python == node on %d look cases, 0 differing pixels (bad: %s)" % (len(cases), bad[:4]))
        ui = JS_UI.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {}, graph: { _nodes: [] } };")
        ui = ui.replace('import { api } from "../../scripts/api.js";', "const api = null;")
        (tmpd / "ui.mjs").write_text(ui, encoding="utf-8")
        (tmpd / "u.mjs").write_text(r"""
const M = await import("./ui.mjs");
const C = await import("./ph_fx_core.js");
const W = (n, f) => n.widgets.find((w) => w.name === f);
const node = { type: "ULSFXLook", widgets: [{ name: "preset", value: M.P_CUSTOM, options: { values: [M.P_CUSTOM] } }].concat(C.L_FIELDS.map((f) => ({ name: f, value: 0 }))), setDirtyCanvas() {}, size: [300, 200] };
const r = { kinds: Object.keys(M.KINDS), user: Object.keys(M.USER) };
W(node, "preset").value = "crt monitor"; M.applyPreset(node);
r.crt = { sc: W(node, "scanlines").value, dis: W(node, "scanlines").disabled, label: W(node, "scanlines").label };
W(node, "preset").value = M.P_CUSTOM; M.applyPreset(node); r.free = W(node, "scanlines").disabled;
r.lp = Object.keys(M.L_PRESETS).length; r.tp = C.TRACK_PARAMS.includes("vignette") && C.TRACK_PARAMS.includes("glow_amount");
console.log(JSON.stringify(r));
""", encoding="ascii")
        ru = subprocess.run([NODE, "u.mjs"], capture_output=True, text=True, timeout=120, cwd=str(tmpd))
        o = json.loads(ru.stdout.strip().splitlines()[-1]) if ru.returncode == 0 and ru.stdout.strip() else None
        _need(o is not None, "P  the pane module runs in node (%s)" % ((ru.stderr or "")[-300:],))
        if o:
            _need("ULSFXLook" in o["kinds"] and "look" in o["user"], "P  KINDS and USER carry FX Look")
            _need(o["crt"]["sc"] == 0.7 and o["crt"]["dis"] is True and "preset" in o["crt"]["label"] and o["free"] is False,
                  "P  a look preset greys the fields, 'custom' frees them")
            _need(o["lp"] == len(FX.L_PRESETS) and o["tp"] is True, "P  L_PRESETS count and TRACK_PARAMS agree with python")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "P  node is needed for the parity check")

# ------------------------------------------------------------------ N  nodes
it = FXN.ULSFXLook.INPUT_TYPES()
_need(list(it["required"].keys()) == ["image", "preset"] + FX.L_FIELDS and list(it["optional"].keys()) == ["tracks", "region"],
      "N  FX Look: widget order after preset == L_FIELDS, `tracks` and `region` optional")
_need(list(FXN.ULSFXTemporal.INPUT_TYPES()["optional"].keys()) == ["tracks", "region"], "N  FX Temporal takes `tracks` now (and `region` since v1238)")
_need(all(set(p.keys()) == set(FX.L_FIELDS) and FX.l_sanitize(p) == p for p in FX.L_PRESETS.values()), "N  every L preset is complete and clean")
_need(all(k in FX.TRACK_PARAMS for k in FX.L_NUMERIC), "N  TRACK_PARAMS carries the look's numeric fields")
still = rng.random((1, 24, 32, 3)).astype(np.float32)
ldef = {k: v[1]["default"] for k, v in it["required"].items() if k not in ("image", "preset")}
res = FXN.ULSFXLook().apply(still, FX.P_CUSTOM, **dict(ldef, loop_frames=4, grain=0.3))
out = res["result"][0]
out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
_need(out.shape == (4, 24, 32, 3) and out.dtype == np.float32 and res["ui"]["ph_fx"][0]["kind"] == "look",
      "N  Look: a still becomes loop_frames frames")
tr = {"frames": 3, "tracks": {"glow_amount": [0.0, 0.5, 1.0]}}
res = FXN.ULSFXLook().apply(np.repeat(still, 3, axis=0), FX.P_CUSTOM, tracks=tr, **dict(ldef, glow_threshold=0.2))
o3 = res["result"][0]
o3 = o3.numpy() if hasattr(o3, "numpy") else np.asarray(o3)
_need(np.array_equal(o3[0], still[0]) and float(o3[2].mean()) > float(o3[0].mean()) and "tracks: glow_amount" in res["result"][1],
      "N  a glow_amount track 0 -> 1: frame 0 untouched, the last brighter")
tdef = {k: v[1]["default"] for k, v in FXN.ULSFXTemporal.INPUT_TYPES()["required"].items() if k not in ("image", "preset")}
res = FXN.ULSFXTemporal().apply(np.repeat(still, 2, axis=0), FX.P_CUSTOM, tracks={"frames": 2, "tracks": {"amount": [0.0, 0.0]}}, **tdef)
t2 = res["result"][0]
t2 = t2.numpy() if hasattr(t2, "numpy") else np.asarray(t2)
_need(np.array_equal(t2[1], still[0]) and "tracks: amount" in res["result"][1], "N  Temporal honours an amount track (0 -> pass-through)")

# ------------------------------------------------------------------ mutations
if INNER:
    print("%s %s" % (NAME, "FAILED" if FAILS else "PASSED"))
    sys.exit(1 if FAILS else 0)


def _mutant(label, path, old, new):
    tmp = Path(tempfile.mkdtemp(prefix="pls1232m_"))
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


_mutant("M1 python halation tints towards blue", "nodes/ph_fx_core.py",
        "tint = np.array([1.0, 1.0 - 0.55 * hal, 1.0 - 0.8 * hal])", "tint = np.array([1.0 - 0.8 * hal, 1.0 - 0.55 * hal, 1.0])")
_mutant("M2 JS boxBlur1d pads with zeros", "web/js/ph_fx_core.js",
        "const src = i < r ? 0 : i >= n + r ? n - 1 : i - r; s[i + 1] = s[i] + x[base + src * step];",
        "const src = i - r; s[i + 1] = s[i] + ((src < 0 || src >= n) ? 0 : x[base + src * step]);")
_mutant("M3 python vignette without the flat centre", "nodes/ph_fx_core.py",
        "fall = 1.0 - vg * np.clip(d - 0.35, 0.0, 1.0) / 0.65", "fall = 1.0 - vg * np.clip(d, 0.0, 1.0)")

print("%s %s (%d checks failed)" % (NAME, "FAILED" if FAILS else "PASSED", len(FAILS)))
sys.exit(1 if FAILS else 0)
