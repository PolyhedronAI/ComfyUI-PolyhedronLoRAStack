#!/usr/bin/env python3
"""
test_v1231_fx_time -- E2 of the FX family: parameter tracks, the temporal fields, two new nodes.

  E  easing and tracks: every ease maps 0 -> 0 and 1 -> 1 (hold: 0/1), linear reaches `to` on the last
     frame, ping-pong and wrap give frame n == frame 0 (loop by construction), wrap never reaches `to`
     (palette cycling), apply_tracks rounds the integer fields and wraps the frame.
  F  temporal fields: every pattern lies in [-1,1], loops bit for bit at frame n and moves in between
     (flicker/breathe/scanroll are global or 1-D by design, still per pixel but moving); python ==
     node on 48 cases (8 patterns x loop/no-loop x add/multiply), 0 differing pixels; trackValues and
     applyTracks agree.
  N  nodes: FX Temporal's widget order after `preset` == T_FIELDS, FX Animate's 17 widgets in slot
     order (pinned in the baseline, not DYNAMIC); a still into Temporal gives loop_frames frames, a
     batch keeps its length; Animate repeats a still `frames` times and ships a PH_TRACK with only the
     named params; FX Dither honours a wired track: palette_shift 0 -> 2 (wrap) over 2 frames inverts
     a mono dither on frame 1 and restores it on frame 2; every T preset is complete and clean; your
     temporal presets live in their own file.
  P  the pane module in node: KINDS carry the three nodes, a T preset greys the fields, plotTracks
     builds the curves from the widgets, frameSpan follows loop_frames then the last run's tracks.

MUTATIONS (each must turn the run red):
  M1 -- python ping-pong uses sin instead of cos  -> E (frame n != frame 0)
  M2 -- JS loopNoise never blends the earlier slice -> F parity breaks (drift / turbulence)
  M3 -- python scanroll rolls up instead of down   -> F parity breaks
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
NAME = "test_v1231_fx_time"
INNER = "--inner" in sys.argv
FAILS = []
NODE = shutil.which("node")


def _need(c, m):
    if not c:
        FAILS.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


pkg = types.ModuleType("plsn1231")
pkg.__path__ = [str(ROOT / "nodes")]
sys.modules["plsn1231"] = pkg
FX = importlib.import_module("plsn1231.ph_fx_core")
FXN = importlib.import_module("plsn1231.ph_fx_nodes")
JS_UI = (ROOT / "web" / "js" / "ph_fx.js").read_text(encoding="utf-8")
rng = np.random.default_rng(1231)

# ------------------------------------------------------------------ E  easing and tracks
for e in FX.EASES:
    u0, u1 = FX.ease_u(0.0, e), FX.ease_u(1.0, e)
    ok = (abs(u0) < 1e-12) and (abs(u1 - (0.0 if e == "ping-pong" else 1.0)) < 1e-12)
    _need(ok, "E  ease %s: 0 -> %.3f, 1 -> %.3f" % (e, u0, u1))
lin = FX.track_values(5, 2.0, 4.0, "linear")
_need(lin == [2.0, 2.5, 3.0, 3.5, 4.0], "E  linear reaches `to` on the last frame")
pp = FX.track_values(8, 0.0, 1.0, "ping-pong")
_need(abs(pp[0]) < 1e-12 and abs(pp[4] - 1.0) < 1e-12 and abs(FX.track_values(9, 0, 1, "ping-pong")[0] - pp[0]) < 1e-12
      and abs(FX.ease_u(1.0, "ping-pong") - FX.ease_u(0.0, "ping-pong")) < 1e-12,
      "E  ping-pong: there (middle = to) and back, frame n == frame 0")
wr = FX.track_values(4, 0.0, 8.0, "wrap")
_need(wr == [0.0, 2.0, 4.0, 6.0], "E  wrap runs from -> to exclusive (palette cycling)")
tr = FX.make_tracks(4, [("palette_shift", 0, 4, "wrap"), ("brightness", -1, 0, "ease out"), ("none", 0, 1, "linear"), ("bogus", 0, 1, "x")])
st3 = FX.apply_tracks(dict(FX.DEFAULTS), tr, 5)
_need(sorted(tr["tracks"]) == ["brightness", "palette_shift"] and st3["palette_shift"] == 1 and isinstance(st3["palette_shift"], int)
      and abs(st3["brightness"] - (-1 + 1 * FX.ease_u(1 / 3, "ease out"))) < 1e-12,
      "E  apply_tracks: only named params, ints rounded, the frame wraps")

# ------------------------------------------------------------------ F  temporal fields
for pat in FX.PATTERNS:
    st = dict(FX.T_DEFAULTS, pattern=pat, loop_frames=6)
    f0, f6, f2 = (FX.temporal_field(st, 40, 48, f) for f in (0, 6, 2))
    _need(float(f0.min()) >= -1.0 and float(f0.max()) <= 1.0 and np.array_equal(f0, f6) and not np.array_equal(f0, f2),
          "F  %s in [-1,1], frame 6 == frame 0, frame 2 differs" % pat)
sp = FX.temporal_field(dict(FX.T_DEFAULTS, pattern="sparkle", density=0.05), 64, 64, 0)
_need(0.02 < float(sp.mean()) < 0.08, "F  sparkle lights about `density` of the pixels (%.3f)" % float(sp.mean()))

if NODE:
    H, W = 48, 64
    src = (rng.random((H, W, 3)) * 255).astype(np.uint8)
    rgb = src.astype(np.float64) / 255.0
    cases = []
    for pat in FX.PATTERNS:
        for n, fr in ((8, 3), (8, 8), (0, 5)):
            for mode in FX.T_MODES:
                cases.append(dict(FX.T_DEFAULTS, pattern=pat, loop_frames=n, mode=mode, amount=0.4, scale=13.0, speed=1.7,
                                  density=0.1, pattern_seed=5, _frame=fr))
    tmpd = Path(tempfile.mkdtemp(prefix="pls1231js_"))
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
cases.forEach((cs, ci) => { const px = C.temporalRender(rgb, H, W, cs, cs._frame); for (let i = 0; i < H * W; i++) { out[ci * H * W * 3 + i * 3] = px[i * 4]; out[ci * H * W * 3 + i * 3 + 1] = px[i * 4 + 1]; out[ci * H * W * 3 + i * 3 + 2] = px[i * 4 + 2]; } });
fs.writeFileSync("out.raw", out);
console.log(JSON.stringify({ tv: [C.trackValues(5, 2, 4, "ease in-out"), C.trackValues(4, 0, 8, "wrap"), C.trackValues(8, 0, 1, "ping-pong")],
    at: C.applyTracks({ depth: 2, brightness: 0 }, { frames: 3, tracks: { depth: [1.4, 2.6, 3], brightness: [0, 0.5, 1] } }, 4) }));
""" % (H, W), encoding="ascii")
        rj = subprocess.run([NODE, "d.mjs"], capture_output=True, text=True, timeout=600, cwd=str(tmpd))
        ok = rj.returncode == 0 and (tmpd / "out.raw").exists()
        _need(ok, "F  the JS temporal core runs in node (%s)" % ((rj.stderr or "")[-300:],))
        if ok:
            js = np.frombuffer((tmpd / "out.raw").read_bytes(), np.uint8).reshape(len(cases), H, W, 3)
            bad = []
            for i, c in enumerate(cases):
                o, _ = FX.temporal_render(rgb, c, c["_frame"])
                py = (np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8)
                nd = int((np.abs(py.astype(int) - js[i].astype(int)).max(axis=2) > 0).sum())
                if nd:
                    bad.append((c["pattern"], c["loop_frames"], c["_frame"], c["mode"], nd))
            _need(not bad, "F  python == node on %d temporal cases, 0 differing pixels (bad: %s)" % (len(cases), bad[:4]))
            o = json.loads(rj.stdout.strip().splitlines()[-1])
            _need(o["tv"] == [FX.track_values(5, 2, 4, "ease in-out"), FX.track_values(4, 0, 8, "wrap"), FX.track_values(8, 0, 1, "ping-pong")]
                  and o["at"] == {"depth": 3, "brightness": 0.5}, "F  trackValues / applyTracks agree with python")
        # the pane module
        ui = JS_UI.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {}, graph: { _nodes: [] } };")
        ui = ui.replace('import { api } from "../../scripts/api.js";', "const api = null;")
        (tmpd / "ui.mjs").write_text(ui, encoding="utf-8")
        (tmpd / "u.mjs").write_text(r"""
const M = await import("./ui.mjs");
const C = await import("./ph_fx_core.js");
const W = (n, f) => n.widgets.find((w) => w.name === f);
const mk = (type, fields) => ({ type, widgets: [{ name: "preset", value: M.P_CUSTOM, options: { values: [M.P_CUSTOM] } }].concat(fields.map((f) => ({ name: f, value: 0 }))), setDirtyCanvas() {}, size: [300, 200] });
const r = { kinds: Object.keys(M.KINDS) };
const t = mk("ULSFXTemporal", C.T_FIELDS);
W(t, "preset").value = "dancing dither (loop 12)"; M.applyPreset(t);
r.t = { pat: W(t, "pattern").value, dis: W(t, "pattern").disabled, label: W(t, "pattern").label, lf: W(t, "loop_frames").value };
r.span1 = M.frameSpan(t);
W(t, "preset").value = M.P_CUSTOM; M.applyPreset(t); W(t, "loop_frames").value = 0; t._fxItem = { tracks: { frames: 9, tracks: { amount: [0, 1] } } };
r.span2 = M.frameSpan(t); t._fxItem = null; r.span3 = M.frameSpan(t);
const a = mk("ULSFXAnimate", M.KINDS.ULSFXAnimate.fields);
W(a, "frames").value = 4; W(a, "track1_param").value = "palette_shift"; W(a, "track1_from").value = 0; W(a, "track1_to").value = 4; W(a, "track1_ease").value = "wrap";
W(a, "track2_param").value = "none"; W(a, "track3_param").value = "brightness"; W(a, "track3_from").value = -1; W(a, "track3_to").value = 0; W(a, "track3_ease").value = "linear";
W(a, "track4_param").value = "none";
r.plot = M.plotTracks(a);
r.tp = Object.keys(M.T_PRESETS).length;
console.log(JSON.stringify(r));
""", encoding="ascii")
        ru = subprocess.run([NODE, "u.mjs"], capture_output=True, text=True, timeout=120, cwd=str(tmpd))
        o = json.loads(ru.stdout.strip().splitlines()[-1]) if ru.returncode == 0 and ru.stdout.strip() else None
        _need(o is not None, "P  the pane module runs in node (%s)" % ((ru.stderr or "")[-300:],))
        if o:
            _need(o["kinds"][:2] == ["ULSFXDither", "ULSFXTemporal"] and "ULSFXAnimate" in o["kinds"],
                  "P  KINDS carry the three nodes (v1232 adds FX Look between them)")
            _need(o["t"]["pat"] == "turbulence" and o["t"]["dis"] is True and "preset" in o["t"]["label"] and o["t"]["lf"] == 12,
                  "P  a temporal preset jumps the widgets and greys them")
            _need(o["span1"] == 12 and o["span2"] == 9 and o["span3"] == 24, "P  frameSpan: loop_frames, else the last run's tracks, else 24")
            _need(o["plot"]["frames"] == 4 and sorted(o["plot"]["tracks"]) == ["brightness", "palette_shift"]
                  and o["plot"]["tracks"]["palette_shift"] == [0, 1, 2, 3] and o["plot"]["tracks"]["brightness"][-1] == 0,
                  "P  plotTracks builds the curves from the widgets")
            _need(o["tp"] == len(FX.T_PRESETS), "P  T_PRESETS count equals python")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "F  node is needed for the parity check")

# ------------------------------------------------------------------ N  nodes
it = FXN.ULSFXTemporal.INPUT_TYPES()
_need(list(it["required"].keys()) == ["image", "preset"] + FX.T_FIELDS, "N  FX Temporal widget order after preset == T_FIELDS")
ia = FXN.ULSFXAnimate.INPUT_TYPES()
want = ["image", "frames"] + [("track%d_" % i) + k for i in (1, 2, 3, 4) for k in ("param", "from", "to", "ease")]
_need(list(ia["required"].keys()) == want, "N  FX Animate: 17 widgets in slot order")
import glob as _glob
base = open(sorted(_glob.glob(str(ROOT / "WIDGET_ORDER_baseline_v*.txt")))[-1], encoding="utf-8").read()   # v1232: the newest baseline, not a fixed name
_need("ULSFXAnimate\tframes,track1_param" in base and "DYNAMIC\tULSFXAnimate" not in base, "N  FX Animate is pinned in the baseline, not DYNAMIC")
_need(all(set(p.keys()) == set(FX.T_FIELDS) and FX.t_sanitize(p) == p for p in FX.T_PRESETS.values()), "N  every T preset is complete and clean")
still = rng.random((1, 24, 32, 3)).astype(np.float32)
tdef = {k: v[1]["default"] for k, v in it["required"].items() if k not in ("image", "preset")}
res = FXN.ULSFXTemporal().apply(still, FX.P_CUSTOM, **dict(tdef, loop_frames=5))
out = res["result"][0]
out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
_need(out.shape == (5, 24, 32, 3) and out.dtype == np.float32 and res["ui"]["ph_fx"][0]["kind"] == "temporal",
      "N  Temporal: a still becomes loop_frames frames")
res = FXN.ULSFXTemporal().apply(rng.random((3, 24, 32, 3)).astype(np.float32), FX.P_CUSTOM, **dict(tdef, loop_frames=5))
o2 = res["result"][0]
o2 = o2.numpy() if hasattr(o2, "numpy") else np.asarray(o2)
_need(o2.shape == (3, 24, 32, 3), "N  Temporal: a batch keeps its length")
adef = {k: v[1]["default"] for k, v in ia["required"].items() if k != "image"}
res = FXN.ULSFXAnimate().apply(still, **dict(adef, frames=2, track1_param="palette_shift", track1_from=0, track1_to=2, track1_ease="wrap"))
imgs, tracks = res["result"][0], res["result"][1]
imgs = imgs.numpy() if hasattr(imgs, "numpy") else np.asarray(imgs)
_need(imgs.shape == (2, 24, 32, 3) and tracks["frames"] == 2 and list(tracks["tracks"]) == ["palette_shift"]
      and tracks["tracks"]["palette_shift"] == [0.0, 1.0] and res["ui"]["ph_fx"][0]["kind"] == "animate",
      "N  Animate: a still repeated `frames` times, PH_TRACK with the named params only")
di = FXN.ULSFXDither.INPUT_TYPES()
_need(list(di["optional"].keys()) == ["palette", "shape", "tracks", "region"], "N  FX Dither takes `tracks` (appended socket; `region` since v1238)")
ddef = {k: v[1]["default"] for k, v in di["required"].items() if k not in ("image", "preset")}
three = np.repeat(still, 3, axis=0)
r3 = FXN.ULSFXDither().apply(three, FX.P_CUSTOM, tracks={"frames": 2, "tracks": {"palette_shift": [0.0, 1.0]}}, **ddef)
d3 = r3["result"][0]
d3 = d3.numpy() if hasattr(d3, "numpy") else np.asarray(d3)
_need(np.array_equal(d3[1], 1.0 - d3[0]) and np.array_equal(d3[2], d3[0]) and "tracks: palette_shift" in r3["result"][1]
      and r3["ui"]["ph_fx"][0]["tracks"]["tracks"]["palette_shift"] == [0.0, 1.0],
      "N  Dither honours a wired track: mono + palette_shift 0/1 inverts frame 1, frame 2 == frame 0 (wrap)")
tmpu = tempfile.mkdtemp(prefix="pls1231u_")
try:
    FXN.user_dir = lambda: tmpu
    full = FXN.save_user_preset("mine", dict(FX.T_DEFAULTS, pattern="grain", amount=0.9), "temporal")
    _need(FXN.load_user_presets("temporal")[full]["pattern"] == "grain" and FXN.load_user_presets("dither") == {}
          and os.path.isfile(os.path.join(tmpu, "polyhedron_fx_temporal_presets.json"))
          and FXN.settings_for(full, {}, kind="temporal")[1].startswith("your preset"),
          "N  your temporal presets live in their own file, apart from the dither ones")
finally:
    shutil.rmtree(tmpu, ignore_errors=True)

# ------------------------------------------------------------------ mutations
if INNER:
    print("%s %s" % (NAME, "FAILED" if FAILS else "PASSED"))
    sys.exit(1 if FAILS else 0)


def _mutant(label, path, old, new):
    tmp = Path(tempfile.mkdtemp(prefix="pls1231m_"))
    try:
        for sub in ("nodes", "web/js", "tests"):
            (tmp / sub).mkdir(parents=True, exist_ok=True)
        for f in ("nodes/ph_fx_core.py", "nodes/ph_fx_nodes.py", "web/js/ph_fx_core.js", "web/js/ph_fx.js"):
            shutil.copy(ROOT / f, tmp / f)
        for b in _glob.glob(str(ROOT / "WIDGET_ORDER_baseline_v*.txt")):
            shutil.copy(b, tmp / os.path.basename(b))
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


_mutant("M1 python ping-pong uses sin", "nodes/ph_fx_core.py",
        "return 0.5 - 0.5 * math.cos(2.0 * math.pi * u)", "return 0.5 - 0.5 * math.sin(2.0 * math.pi * u)")
_mutant("M2 JS loopNoise never blends the earlier slice", "web/js/ph_fx_core.js",
        "out[i] = A[i] * (1 - u) + B[i] * u;", "out[i] = A[i];")
_mutant("M3 python scanroll rolls up", "nodes/ph_fx_core.py",
        "d = (yy - pos + scale) % (h + scale) - scale", "d = (yy + pos + scale) % (h + scale) - scale")

print("%s %s (%d checks failed)" % (NAME, "FAILED" if FAILS else "PASSED", len(FAILS)))
sys.exit(1 if FAILS else 0)
