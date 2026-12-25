#!/usr/bin/env python3
"""
test_v1235_fx_screen_film -- E6 of the FX family: FX Screen (SF / broadcast looks) and FX Film (film
damage), two chains, two runtimes.

  O  off is off: at the defaults screen_render and film_render return the input bit for bit; every stage
     at its value changes the picture; every false-colour ramp and every mirror changes it.
  D  the maths: posterize 2 leaves only 0 and 1; solarize 1 folds 0.75 to 0.5; the night-green ramp maps
     luma 0 to its darkest stop and luma 1 to its lightest; mirror 'left' makes the picture left-right
     symmetric, 'kaleido' symmetric both ways; the Sobel of a flat picture is zero and of a vertical
     step a line; barrel 0 is the identity; vroll at frame 0 leaves the rows in place (the bar aside).
  L  loop by construction: the roll, the ghost, flicker, weave, dust, scratches, the leak give frame
     n == frame 0 and a different frame in between.
  P  parity: python == node on 57 cases (13 S presets x 2 frames, every S numeric stage alone, five
     mirrors, five ramps, 5 F presets x 2 frames, every F numeric stage alone), 0 differing pixels; the
     pane module: KINDS carries FX Screen and FX Film, a preset greys the fields, the user presets of
     both have their own file.
  N  the nodes: widget order after `preset` == S_FIELDS / F_FIELDS; `tracks` and `region` optional; a still becomes
     loop_frames frames; a burn track 0 -> 1 leaves frame 0 untouched and darkens the last corner;
     every S and F preset is complete and clean; TRACK_PARAMS carries the numeric fields of both,
     INT_PARAMS their integers.

MUTATIONS (each must turn the run red):
  M1 -- python solarize folds at 0.4 instead of 0.5          -> P (solarize differs) / D
  M2 -- JS interlace shifts the even field                   -> P (interlace differs)
  M3 -- python flicker ignores the loop (frame, not f)       -> L (frame n != frame 0)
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
NAME = "test_v1235_fx_screen_film"
INNER = "--inner" in sys.argv
FAILS = []
NODE = shutil.which("node")


def _need(c, m):
    if not c:
        FAILS.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


pkg = types.ModuleType("plsn1235")
pkg.__path__ = [str(ROOT / "nodes")]
sys.modules["plsn1235"] = pkg
FX = importlib.import_module("plsn1235.ph_fx_core")
FXN = importlib.import_module("plsn1235.ph_fx_nodes")
JS_UI = (ROOT / "web" / "js" / "ph_fx.js").read_text(encoding="utf-8")
rng = np.random.default_rng(1235)

S_VALS = {"posterize": 5, "solarize": 0.7, "false_amount": 0.7, "edge_glow": 0.7, "edge_radius": 3.0, "interlace": 3.0,
          "interlace_dim": 0.5, "vroll": 0.7, "vroll_bar": 10, "ghost": 0.7, "ghost_offset": 9.0, "ghost_angle": 33.0, "barrel": -0.6}
S_PAIR = {"vroll_bar": ("vroll", 0.5), "edge_radius": ("edge_glow", 0.8), "interlace_dim": ("interlace", 2.0),
          "ghost_offset": ("ghost", 0.6), "ghost_angle": ("ghost", 0.6), "false_amount": ("false_colour", "thermal iron")}
F_VALS = {"fade": 0.8, "flicker": 0.8, "weave": 0.8, "dust": 0.8, "dust_size": 3, "scratches": 0.8, "leak": 0.8, "burn": 0.8}
F_PAIR = {"dust_size": ("dust", 0.5)}


def _s1(k, **kw):
    st = dict(FX.S_DEFAULTS)
    st[k] = S_VALS[k]
    if k in S_PAIR:
        st[S_PAIR[k][0]] = S_PAIR[k][1]
    st.update(kw)
    return st


def _f1(k, **kw):
    st = dict(FX.F_DEFAULTS)
    st[k] = F_VALS[k]
    if k in F_PAIR:
        st[F_PAIR[k][0]] = F_PAIR[k][1]
    st.update(kw)
    return st


# ------------------------------------------------------------------ O  off is off
pic = rng.random((40, 56, 3))
TALL = np.random.default_rng(1653).random((540, 56, 3))   # AMENDED v1653
_need(np.array_equal(FX.screen_render(pic, dict(FX.S_DEFAULTS), 0), pic), "O  Screen: the defaults pass the picture through bit for bit")
_need(np.array_equal(FX.film_render(pic, dict(FX.F_DEFAULTS), 0), pic), "O  Film: the defaults pass the picture through bit for bit")
for k in ("posterize", "solarize", "false_amount", "edge_glow", "interlace", "vroll", "ghost", "barrel"):
    _need(not np.array_equal(FX.screen_render(pic, _s1(k, loop_frames=12), 3), pic), "O  Screen %s at its value changes the picture" % k)
for m in FX.MIRRORS[1:]:
    _need(not np.array_equal(FX.screen_render(pic, dict(FX.S_DEFAULTS, mirror=m), 0), pic), "O  mirror %s changes the picture" % m)
for fc in FX.FALSE_COLOURS[1:]:
    _need(not np.array_equal(FX.screen_render(pic, dict(FX.S_DEFAULTS, false_colour=fc, false_amount=1.0), 0), pic), "O  ramp '%s' changes the picture" % fc)
for k in ("fade", "flicker", "weave", "dust", "scratches", "leak", "burn"):
    # AMENDED v1653: weave goes by the frame's size (8 px at 1080 rows) -- on 40 rows it is no pixel, so it gets a taller picture
    pk = TALL if k == "weave" else pic
    _need(not np.array_equal(FX.film_render(pk, _f1(k, loop_frames=12, pattern_seed=4), 3), pk), "O  Film %s at its value changes the picture" % k)

# ------------------------------------------------------------------ D  the maths
p2 = FX.screen_render(pic, dict(FX.S_DEFAULTS, posterize=2), 0)
_need(set(np.unique(p2).tolist()) <= {0.0, 1.0}, "D  posterize 2 leaves only 0 and 1")
sol = FX.screen_render(np.full((2, 2, 3), 0.75), dict(FX.S_DEFAULTS, solarize=1.0), 0)
_need(np.allclose(sol, 0.5), "D  solarize 1 folds 0.75 to 0.5")
ramp = FX.FALSE_RAMPS["night green"]
lo = FX.screen_render(np.zeros((1, 1, 3)), dict(FX.S_DEFAULTS, false_colour="night green", false_amount=1.0), 0)[0, 0]
hi = FX.screen_render(np.ones((1, 1, 3)), dict(FX.S_DEFAULTS, false_colour="night green", false_amount=1.0), 0)[0, 0]
_need(np.allclose(lo, np.array(ramp[0]) / 255.0) and np.allclose(hi, np.array(ramp[-1]) / 255.0), "D  the night-green ramp: luma 0 -> darkest stop, luma 1 -> lightest")
ml = FX.screen_render(pic, dict(FX.S_DEFAULTS, mirror="left"), 0)
mk = FX.screen_render(pic, dict(FX.S_DEFAULTS, mirror="kaleido"), 0)
_need(np.array_equal(ml, ml[:, ::-1]) and np.array_equal(ml[:, :28], pic[:, :28]), "D  mirror 'left' keeps the left half and makes the picture symmetric")
_need(np.array_equal(mk, mk[:, ::-1]) and np.array_equal(mk, mk[::-1]), "D  mirror 'kaleido' is symmetric both ways")
flat = np.full((10, 10), 0.3)
step = np.zeros((10, 10))
step[:, 5:] = 1.0
es = FX._sobel(step)
_need(np.all(FX._sobel(flat) == 0.0) and np.allclose(es[:, 4:6], 0.5) and np.all(es[:, :3] == 0.0) and np.all(es[:, 7:] == 0.0), "D  Sobel: flat -> 0, a vertical step -> a two-pixel line of 0.5 (4/8)")
_need(np.array_equal(FX.screen_render(pic, dict(FX.S_DEFAULTS, barrel=0.0), 0), pic), "D  barrel 0 is the identity")
vr0 = FX.screen_render(pic, dict(FX.S_DEFAULTS, vroll=1.0, vroll_bar=0, loop_frames=8), 0)
vr4 = FX.screen_render(pic, dict(FX.S_DEFAULTS, vroll=1.0, vroll_bar=0, loop_frames=8), 4)
_need(np.array_equal(vr0, pic) and np.array_equal(vr4, np.roll(pic, -20, axis=0)), "D  vroll: frame 0 in place, half the loop = half the height rolled")

# ------------------------------------------------------------------ L  loop
picL = rng.random((64, 56, 3))
for k in ("vroll", "ghost"):
    st = _s1(k, loop_frames=5)
    f0, f5, f2 = (FX.screen_render(picL, st, f) for f in (0, 5, 2))
    _need(np.array_equal(f0, f5) and not np.array_equal(f0, f2), "L  Screen %s: frame 5 == frame 0, frame 2 differs" % k)
for k in ("flicker", "weave", "dust", "scratches", "leak"):
    st = _f1(k, loop_frames=5, pattern_seed=3)
    f0, f5, f2 = (FX.film_render(TALL if k == "weave" else picL, st, f) for f in (0, 5, 2))   # AMENDED v1653 (see O)
    _need(np.array_equal(f0, f5) and not np.array_equal(f0, f2), "L  Film %s: frame 5 == frame 0, frame 2 differs" % k)

# ------------------------------------------------------------------ P  parity
if NODE:
    H, W = 64, 48
    src = (rng.random((H, W, 3)) * 255).astype(np.uint8)
    src[20:40, 10:30] = [250, 240, 230]
    rgb = src.astype(np.float64) / 255.0
    cases, labels = [], []
    for name, p in FX.S_PRESETS.items():
        for fr in (0, 7):
            cases.append(dict(FX.s_sanitize(p), _kind="screen", _frame=fr))
            labels.append("S %s f%d" % (name, fr))
    for k in FX.S_NUMERIC:
        cases.append(dict(_s1(k, loop_frames=12), _kind="screen", _frame=5))
        labels.append("S " + k)
    for m in FX.MIRRORS[1:]:
        cases.append(dict(FX.S_DEFAULTS, mirror=m, _kind="screen", _frame=1))
        labels.append("S mirror " + m)
    for fc in FX.FALSE_COLOURS[1:]:
        cases.append(dict(FX.S_DEFAULTS, false_colour=fc, false_amount=1.0, _kind="screen", _frame=0))
        labels.append("S ramp " + fc)
    for name, p in FX.F_PRESETS.items():
        for fr in (0, 9):
            cases.append(dict(FX.f_sanitize(p), _kind="film", _frame=fr))
            labels.append("F %s f%d" % (name, fr))
    for k in FX.F_NUMERIC:
        cases.append(dict(_f1(k, loop_frames=10, pattern_seed=4), _kind="film", _frame=3))
        labels.append("F " + k)
    tmpd = Path(tempfile.mkdtemp(prefix="pls1235js_"))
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
cases.forEach((cs, ci) => { const px = cs._kind === "screen" ? C.screenRender(rgb, H, W, cs, cs._frame) : C.filmRender(rgb, H, W, cs, cs._frame); for (let i = 0; i < H * W; i++) { out[ci * H * W * 3 + i * 3] = px[i * 4]; out[ci * H * W * 3 + i * 3 + 1] = px[i * 4 + 1]; out[ci * H * W * 3 + i * 3 + 2] = px[i * 4 + 2]; } });
fs.writeFileSync("out.raw", out);
console.log("ok");
""" % (H, W), encoding="ascii")
        rj = subprocess.run([NODE, "d.mjs"], capture_output=True, text=True, timeout=600, cwd=str(tmpd))
        ok = rj.returncode == 0 and (tmpd / "out.raw").exists()
        _need(ok, "P  the JS screen / film cores run in node (%s)" % ((rj.stderr or "")[-300:],))
        if ok:
            js = np.frombuffer((tmpd / "out.raw").read_bytes(), np.uint8).reshape(len(cases), H, W, 3)
            bad = []
            for i, c in enumerate(cases):
                fn = FX.screen_render if c["_kind"] == "screen" else FX.film_render
                py = (np.clip(fn(rgb, c, c["_frame"]), 0, 1) * 255 + 0.5).astype(np.uint8)
                nd = int((np.abs(py.astype(int) - js[i].astype(int)).max(axis=2) > 0).sum())
                if nd:
                    bad.append((labels[i], nd))
            _need(not bad, "P  python == node on %d screen / film cases, 0 differing pixels (bad: %s)" % (len(cases), bad[:4]))
        ui = JS_UI.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {}, graph: { _nodes: [] } };")
        ui = ui.replace('import { api } from "../../scripts/api.js";', "const api = null;")
        (tmpd / "ui.mjs").write_text(ui, encoding="utf-8")
        (tmpd / "u.mjs").write_text(r"""
const M = await import("./ui.mjs");
const C = await import("./ph_fx_core.js");
const W = (n, f) => n.widgets.find((w) => w.name === f);
const node = { type: "ULSFXScreen", widgets: [{ name: "preset", value: M.P_CUSTOM, options: { values: [M.P_CUSTOM] } }].concat(C.S_FIELDS.map((f) => ({ name: f, value: 0 }))), setDirtyCanvas() {}, size: [300, 200] };
const r = { kinds: Object.keys(M.KINDS), user: Object.keys(M.USER) };
W(node, "preset").value = "night vision"; M.applyPreset(node);
r.nv = { a: W(node, "false_amount").value, fc: W(node, "false_colour").value, dis: W(node, "false_amount").disabled, label: W(node, "false_amount").label };
W(node, "preset").value = M.P_CUSTOM; M.applyPreset(node); r.free = W(node, "false_amount").disabled;
r.sp = Object.keys(M.S_PRESETS).length; r.fp = Object.keys(M.F_PRESETS).length;
r.tp = C.TRACK_PARAMS.includes("vroll") && C.TRACK_PARAMS.includes("burn") && C.INT_PARAMS.has("posterize") && C.INT_PARAMS.has("dust_size");
console.log(JSON.stringify(r));
""", encoding="ascii")
        ru = subprocess.run([NODE, "u.mjs"], capture_output=True, text=True, timeout=120, cwd=str(tmpd))
        o = json.loads(ru.stdout.strip().splitlines()[-1]) if ru.returncode == 0 and ru.stdout.strip() else None
        _need(o is not None, "P  the pane module runs in node (%s)" % ((ru.stderr or "")[-300:],))
        if o:
            _need("ULSFXScreen" in o["kinds"] and "ULSFXFilm" in o["kinds"] and "screen" in o["user"] and "film" in o["user"],
                  "P  KINDS and USER carry FX Screen and FX Film")
            _need(o["nv"]["a"] == 1.0 and o["nv"]["fc"] == "night green" and o["nv"]["dis"] is True and "preset" in o["nv"]["label"] and o["free"] is False,
                  "P  a screen preset greys the fields, 'custom' frees them")
            _need(o["sp"] == len(FX.S_PRESETS) and o["fp"] == len(FX.F_PRESETS) and o["tp"] is True,
                  "P  S / F preset counts, TRACK_PARAMS and INT_PARAMS agree with python")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "P  node is needed for the parity check")

# ------------------------------------------------------------------ N  nodes
its = FXN.ULSFXScreen.INPUT_TYPES()
itf = FXN.ULSFXFilm.INPUT_TYPES()
_need(list(its["required"].keys()) == ["image", "preset"] + FX.S_FIELDS and list(its["optional"].keys()) == ["tracks", "region"],
      "N  FX Screen: widget order after preset == S_FIELDS, `tracks` and `region` optional")
# AMENDED v1578 (+ defect_size v1580): FX Film appends defect_bank, defects, gate (the scanned defect bank, backend stage after the chain)
_need(list(itf["required"].keys()) == ["image", "preset"] + FX.F_FIELDS + ["defect_bank", "defects", "gate", "defect_size", "scratch_light", "intermittency", "gate_hair", "clip_lines", "clip_scuffs", "clip_dust", "wear_frequency", "wear_strength", "wear_blend", "clip_line_width", "profile_lines", "profile_scratches", "profile_specks_light", "profile_specks_dark", "profile_mix", "damage",
               "vary_by_seed", "vary_seed", "vary_amount"]   # AMENDED v1590: gate_hair appended; v1592: clip_*; v1593: wear_*; v1594: clip_line_width   # AMENDED v1611: profile_* appended
      and list(itf["optional"].keys()) == ["tracks", "region", "bank"],
      "N  FX Film: widget order after preset == F_FIELDS (+ the v1578 bank fields), `tracks`, `region`, `bank` optional")
_need(all(set(p.keys()) == set(FX.S_FIELDS) and FX.s_sanitize(p) == p for p in FX.S_PRESETS.values()), "N  every S preset is complete and clean")
_need(all(set(p.keys()) == set(FX.F_FIELDS) and FX.f_sanitize(p) == p for p in FX.F_PRESETS.values()), "N  every F preset is complete and clean")
_need(all(k in FX.TRACK_PARAMS for k in FX.S_NUMERIC + FX.F_NUMERIC) and (FX.S_INT | FX.F_INT) <= FX.INT_PARAMS,
      "N  TRACK_PARAMS / INT_PARAMS carry the fields of both")
still = rng.random((1, 24, 32, 3)).astype(np.float32)
sdef = {k: v[1]["default"] for k, v in its["required"].items() if k not in ("image", "preset")}
fdef = {k: (v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0])
        for k, v in itf["required"].items() if k not in ("image", "preset")}
res = FXN.ULSFXScreen().apply(still, FX.P_CUSTOM, **dict(sdef, loop_frames=4, vroll=0.5))
out = res["result"][0]
out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
_need(out.shape == (4, 24, 32, 3) and out.dtype == np.float32 and res["ui"]["ph_fx"][0]["kind"] == "screen" and "vroll" in res["result"][1],
      "N  Screen: a still becomes loop_frames frames, the report names the stage")
res = FXN.ULSFXFilm().apply(still, "burnt reel", **fdef)
out = res["result"][0]
out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
_need(out.shape == (1, 24, 32, 3) and res["ui"]["ph_fx"][0]["kind"] == "film" and res["ui"]["ph_fx"][0]["settings"]["burn"] == 1.0,
      "N  Film: a preset overrides the widgets")
tr = {"frames": 3, "tracks": {"burn": [0.0, 0.5, 1.0]}}
res = FXN.ULSFXFilm().apply(np.repeat(still, 3, axis=0), FX.P_CUSTOM, tracks=tr, **fdef)
o3 = res["result"][0]
o3 = o3.numpy() if hasattr(o3, "numpy") else np.asarray(o3)
_need(np.array_equal(o3[0], still[0]) and float(o3[2, 0, 0].mean()) < float(still[0, 0, 0].mean()) and "tracks: burn" in res["result"][1],
      "N  a burn track 0 -> 1: frame 0 untouched, the last corner darkened")
tmpu = tempfile.mkdtemp(prefix="pls1235u_")
try:
    FXN.user_dir = lambda: tmpu
    fs = FXN.save_user_preset("mine", dict(FX.S_DEFAULTS, barrel=0.3), "screen")
    ff = FXN.save_user_preset("mine", dict(FX.F_DEFAULTS, dust=0.3), "film")
    _need(FXN.load_user_presets("screen")[fs]["barrel"] == 0.3 and FXN.load_user_presets("film")[ff]["dust"] == 0.3
          and FXN.load_user_presets("glitch") == {}
          and os.path.isfile(os.path.join(tmpu, "polyhedron_fx_screen_presets.json"))
          and os.path.isfile(os.path.join(tmpu, "polyhedron_fx_film_presets.json")), "N  screen and film user presets live in their own files")
finally:
    shutil.rmtree(tmpu, ignore_errors=True)

# ------------------------------------------------------------------ mutations
if INNER:
    print("%s %s" % (NAME, "FAILED" if FAILS else "PASSED"))
    sys.exit(1 if FAILS else 0)


def _mutant(label, path, old, new):
    tmp = Path(tempfile.mkdtemp(prefix="pls1235m_"))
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


_mutant("M1 python solarize folds at 0.4", "nodes/ph_fx_core.py",
        "x = x + (np.where(x > 0.5, 1.0 - x, x) * 2.0 - x) * so", "x = x + (np.where(x > 0.4, 1.0 - x, x) * 2.0 - x) * so")
_mutant("M2 JS interlace shifts the even field", "web/js/ph_fx_core.js",
        "for (let y = 1; y < H; y += 2) for (let xx = 0; xx < W; xx++) { const src = (((xx - sh) % W) + W) % W;",
        "for (let y = 0; y < H; y += 2) for (let xx = 0; xx < W; xx++) { const src = (((xx - sh) % W) + W) % W;")
_mutant("M3 python flicker ignores the loop", "nodes/ph_fx_core.py",
        "v = float((_hash_u32(np.uint32(f + 3), np.uint32(17), seed) & np.uint32(0xFFFF))) / 65536.0",
        "v = float((_hash_u32(np.uint32(int(frame) + 3), np.uint32(17), seed) & np.uint32(0xFFFF))) / 65536.0")

print("%s %s (%d checks failed)" % (NAME, "FAILED" if FAILS else "PASSED", len(FAILS)))
sys.exit(1 if FAILS else 0)
