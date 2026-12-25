#!/usr/bin/env python3
"""
test_v1238_fx_region -- FX Region (an animated mask) and the `region` socket of the six FX nodes.

  R  region_frame: at rest the mask comes back as it is; region_x / region_y shift it by whole pixels;
     region_scale 2 doubles its extent around its own centre; region_angle 90 turns a wide bar into a
     tall one; feather softens the edge (values strictly between 0 and 1 appear) without moving its
     centre; invert flips it; nothing leaks in from outside the picture (a mask at the border, shifted
     outward, loses area instead of smearing).
  L  loop by construction: drift and pulse give frame n == frame 0, frame n/2 the far end (drift: the
     centre moved by drift_x; pulse: the area grown by (1 + pulse)^2); a track on region_x moves the
     centre frame by frame.
  N  the node: widgets frames, region_x .. pulse, invert (not DYNAMIC); `tracks` optional; the output is
     (frames, H, W) float32, the report names the coverage; every FX node (Dither, Temporal, Look, Glitch,
     Screen, Film) has `region` as its last optional socket, named region because FX Look owns a `mask`
     widget; with a region the effect stays inside (outside bit for bit the input), a shorter mask
     batch cycles, a mask of another size is resized; without a region nothing changes (the v1237
     output bit for bit); the report carries the region line; the ui item carries the mask preview;
     TRACK_PARAMS carries the region's eight fields.
  P  the pane: ph_fx.js mixes the run's mask into the preview (mixMask), loads item.mask, and leaves
     the sample mode alone.

MUTATIONS (each must turn the run red):
  M1 -- region_frame forgets the pulse (sc without the sine)      -> L
  M2 -- the chain ignores the region (masked returns out)         -> N (outside changed)
  M3 -- the pane mixes outside instead of inside (1 - a swapped)  -> P (string pin)
"""
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PLS_FX_ROOT") or Path(__file__).resolve().parents[1])
NAME = "test_v1238_fx_region"
INNER = "--inner" in sys.argv
FAILS = []


def _need(c, m):
    if not c:
        FAILS.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


pkg = types.ModuleType("plsn1238")
pkg.__path__ = [str(ROOT / "nodes")]
sys.modules["plsn1238"] = pkg
FX = importlib.import_module("plsn1238.ph_fx_core")
FXN = importlib.import_module("plsn1238.ph_fx_nodes")
JS_UI = (ROOT / "web" / "js" / "ph_fx.js").read_text(encoding="utf-8")
rng = np.random.default_rng(1238)

H, W = 64, 96
m = np.zeros((H, W))
m[20:44, 30:66] = 1.0           # a 24 x 36 box, centre (31.5, 47.5)
bar = np.zeros((H, W))
bar[28:36, 24:72] = 1.0          # a wide bar 8 x 48


def centre(a):
    ys, xs = np.nonzero(a > 0.5)
    return float(ys.mean()), float(xs.mean())


def st(**kw):
    return FX.r_sanitize(dict(FX.R_DEFAULTS, **kw))


# ------------------------------------------------------------------ R  the transform
_need(np.allclose(FX.region_frame(m, st(), 0), m, atol=1e-9), "R  at rest the mask comes back as it is")
sh = FX.region_frame(m, st(region_x=10.0, region_y=-5.0), 0)
_need(np.allclose(sh, np.roll(np.roll(m, 10, axis=1), -5, axis=0), atol=1e-9), "R  region_x 10 / region_y -5 shift by whole pixels")
sc = FX.region_frame(m, st(region_scale=2.0), 0)
ys, xs = np.nonzero(sc > 0.5)
_need(abs(centre(sc)[0] - 31.5) < 0.6 and abs(centre(sc)[1] - 47.5) < 0.6 and 44 <= (ys.max() - ys.min() + 1) <= 50 and 70 <= (xs.max() - xs.min() + 1) <= 74,
      "R  region_scale 2 doubles the extent around the mask's own centre (%dx%d)" % (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))
rt = FX.region_frame(bar, st(region_angle=90.0), 0)
ys, xs = np.nonzero(rt > 0.5)
_need((ys.max() - ys.min() + 1) >= 46 and (xs.max() - xs.min() + 1) <= 10, "R  region_angle 90 turns the wide bar tall (%dx%d)" % (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))
fe = FX.region_frame(m, st(region_feather=6.0), 0)
mid = (fe > 0.05) & (fe < 0.95)
_need(int(mid.sum()) > 200 and abs(centre(fe)[0] - 31.5) < 0.6 and abs(centre(fe)[1] - 47.5) < 0.6 and float(fe[32, 48]) > 0.99,
      "R  feather 6 softens the edge (%d soft pixels), the centre stays" % int(mid.sum()))
_need(np.allclose(FX.region_frame(m, st(invert=True), 0), 1.0 - m, atol=1e-9), "R  invert flips the mask")
edge = np.zeros((H, W))
edge[20:44, 0:30] = 1.0
out = FX.region_frame(edge, st(region_x=-20.0), 0)
_need(abs(float(out.sum()) - 24 * 10) < 1.0 and float(out[:, 10:].sum()) < 1e-6, "R  shifted outward the mask loses area, nothing leaks in from outside")

# ------------------------------------------------------------------ L  loop
fr = FX.region_frames(m, st(frames=8, drift_x=16.0))
_need(np.allclose(fr[0], m, atol=1e-9) and abs(centre(fr[4])[1] - (47.5 + 16.0)) < 0.6 and abs(centre(fr[2])[1] - (47.5 + 8.0)) < 0.6,
      "L  drift_x 16 over 8 frames: frame 0 in place, frame 4 at +16, frame 2 at +8 (frame 8 == frame 0)")
fp = FX.region_frames(m, st(frames=8, pulse=0.5))
a0, a4 = float(fp[0].sum()), float(fp[4].sum())
_need(abs(a0 - m.sum()) < 1.0 and abs(a4 / a0 - 2.25) < 0.12, "L  pulse 0.5: the area at frame 4 is (1.5)^2 of frame 0 (%.2f)" % (a4 / a0))
tr = {"frames": 4, "tracks": {"region_x": [0.0, 4.0, 8.0, 12.0]}}
ft = FX.region_frames(m, st(frames=4), tr)
_need(all(abs(centre(ft[i])[1] - (47.5 + 4.0 * i)) < 0.6 for i in range(4)), "L  a region_x track moves the centre frame by frame")

# ------------------------------------------------------------------ N  the nodes
it = FXN.ULSFXRegion.INPUT_TYPES()
_need(list(it["required"].keys()) == ["mask"] + FX.R_FIELDS[-1:] + FX.R_FIELDS[:-1] or list(it["required"].keys()) == ["mask", "frames"] + FX.R_NUMERIC + ["invert"],
      "N  FX Region: widgets mask, frames, the eight numeric fields, invert")
_need(list(it["optional"].keys()) == ["tracks"], "N  FX Region: `tracks` optional")
res = FXN.ULSFXRegion().apply(m.astype(np.float32), 6, region_x=0.0, region_y=0.0, region_scale=1.0, region_angle=0.0, region_feather=0.0, drift_x=10.0, drift_y=0.0, pulse=0.0, invert=False)
mk = res[0].numpy() if hasattr(res[0], "numpy") else np.asarray(res[0])
_need(mk.shape == (6, H, W) and mk.dtype == np.float32 and "coverage" in res[1] and "6 masks" in res[1], "N  the node: (frames, H, W) float32, the report names the coverage")
for cls in ("ULSFXDither", "ULSFXTemporal", "ULSFXLook", "ULSFXGlitch", "ULSFXScreen", "ULSFXFilm"):
    o = list(getattr(FXN, cls).INPUT_TYPES()["optional"].keys())
    if cls == "ULSFXFilm" and o[-1] == "bank":     # AMENDED v1578: FX Film's defect-bank socket comes after region
        o = o[:-1]
    _need(o[-1] == "region" and "tracks" in o and getattr(FXN, cls).INPUT_TYPES()["optional"]["region"][0] == "MASK", "N  %s: `region` (MASK) is the last optional socket" % cls)
_need("mask" in FXN.ULSFXLook.INPUT_TYPES()["required"], "N  FX Look keeps its `mask` widget (the socket is `region` for that reason)")
still = rng.random((1, H, W, 3)).astype(np.float32)
sit = FXN.ULSFXScreen.INPUT_TYPES()
sdef = {k: v[1]["default"] for k, v in sit["required"].items() if k not in ("image", "preset")}
plain = FXN.ULSFXScreen().apply(still, "thermal camera", **sdef)["result"][0]
plain = plain.numpy() if hasattr(plain, "numpy") else np.asarray(plain)
res = FXN.ULSFXScreen().apply(still, "thermal camera", region=m.astype(np.float32), **sdef)
o = res["result"][0]
o = o.numpy() if hasattr(o, "numpy") else np.asarray(o)
inside = m > 0.5
_need(np.array_equal(o[0][~inside], still[0][~inside]) and np.allclose(o[0][inside], plain[0][inside], atol=1e-6) and not np.allclose(o[0][inside], still[0][inside]),
      "N  with a region: outside bit for bit the input, inside the effect")
_need("region: 1 mask frame(s)" in res["result"][1] and res["ui"]["ph_fx"][0].get("mask_frames") in (1, None),
      "N  the report carries the region line")
# a shorter batch cycles over the frames; another size is resized
mk2 = np.stack([m, 1.0 - m]).astype(np.float32)
res = FXN.ULSFXScreen().apply(np.repeat(still, 3, axis=0), "thermal camera", region=mk2, **sdef)
o3 = res["result"][0]
o3 = o3.numpy() if hasattr(o3, "numpy") else np.asarray(o3)
_need(np.array_equal(o3[0][~inside], still[0][~inside]) and np.array_equal(o3[1][inside], still[0][inside]) and np.array_equal(o3[2][~inside], still[0][~inside]),
      "N  a 2-mask batch cycles over 3 frames (0: box, 1: outside the box, 2: box)")
small = (m[::2, ::2]).astype(np.float32)
res = FXN.ULSFXScreen().apply(still, "thermal camera", region=small, **sdef)
os_ = res["result"][0]
os_ = os_.numpy() if hasattr(os_, "numpy") else np.asarray(os_)
_need(np.array_equal(os_[0][0:10, 0:10], still[0][0:10, 0:10]) and not np.allclose(os_[0][32, 48], still[0][32, 48]), "N  a mask of another size is resized to the picture")
# every node: without a region unchanged, with a region outside untouched
for cls, preset, extra in (("ULSFXDither", "custom (your settings)", {"algorithm": "ordered: bayer 4x4", "depth": 1}),
                           ("ULSFXTemporal", "custom (your settings)", {"amount": 0.6}),
                           ("ULSFXLook", "custom (your settings)", {"vignette": 0.8, "scanlines": 0.5}),
                           ("ULSFXGlitch", "custom (your settings)", {"band_amount": 1.0}),
                           ("ULSFXFilm", "custom (your settings)", {"burn": 1.0, "fade": 0.5})):
    C = getattr(FXN, cls)
    itc = C.INPUT_TYPES()
    d = {k: v[1]["default"] for k, v in itc["required"].items() if k not in ("image", "preset")}
    d.update(extra)
    a = C().apply(still, preset, **d)["result"][0]
    a = a.numpy() if hasattr(a, "numpy") else np.asarray(a)
    b = C().apply(still, preset, region=m.astype(np.float32), **d)["result"][0]
    b = b.numpy() if hasattr(b, "numpy") else np.asarray(b)
    _need(np.array_equal(b[0][~inside], still[0][~inside]) and np.allclose(b[0][inside], a[0][inside], atol=1e-6) and not np.array_equal(a[0], still[0]),
          "N  %s: outside the region bit for bit the input, inside the effect" % cls)
_need(all(k in FX.TRACK_PARAMS for k in FX.R_NUMERIC), "N  TRACK_PARAMS carries the region's eight fields")

# ------------------------------------------------------------------ P  the pane
_need("function mixMask(node, px, Wd, H)" in JS_UI and "sd[i * 4 + c] * (1 - a) + px[i * 4 + c] * a" in JS_UI and "item.mask && item.mask.filename" in JS_UI
      and "inSample(node) || m.width !== Wd" in JS_UI, "P  ph_fx.js mixes the run's mask into the preview (inside the effect, outside the source), not in sample mode")

# ------------------------------------------------------------------ mutations
if INNER:
    print("%s %s" % (NAME, "FAILED" if FAILS else "PASSED"))
    sys.exit(1 if FAILS else 0)


def _mutant(label, path, old, new):
    tmp = Path(tempfile.mkdtemp(prefix="pls1238m_"))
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


_mutant("M1 region_frame forgets the pulse", "nodes/ph_fx_core.py",
        "    sc = max(sc, 0.01)\n", "    sc = float(st[\"region_scale\"])\n")
_mutant("M2 the chain ignores the region", "nodes/ph_fx_nodes.py",
        "    if mk is None:\n        return out\n    return FX.mask_mix(src, out, mk[i % mk.shape[0]])", "    return out")
_mutant("M3 the pane mixes outside instead of inside", "web/js/ph_fx.js",
        "sd[i * 4 + c] * (1 - a) + px[i * 4 + c] * a", "sd[i * 4 + c] * a + px[i * 4 + c] * (1 - a)")

print("%s %s (%d checks failed)" % (NAME, "FAILED" if FAILS else "PASSED", len(FAILS)))
sys.exit(1 if FAILS else 0)
