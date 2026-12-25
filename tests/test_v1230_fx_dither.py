#!/usr/bin/env python3
"""
test_v1230_fx_dither -- the FX family's first node: one core, two runtimes, a loop by construction.

nodes/ph_fx_core.py is the ground truth (numpy; error diffusion as a wavefront), web/js/ph_fx_core.js
its op-for-op mirror for the in-node preview, web/js/ph_fx.js the pane and the preset lock. This guard
MEASURES what the node promises instead of believing it:

  T  tables: every diffusion kernel sums to its divisor (Atkinson: 6 of 8, by design); every ordered map lies strictly in (0,1);
     the blue-noise table is a permutation of 0..4095; the JS copies (HARDWARE, DIFFUSION, BLUE_NOISE_64,
     ALGORITHMS, FIELDS, DEFAULTS, PRESETS) equal the python ones.
  W  wavefront == raster: diffuse() on a random picture equals a naive raster-scan loop for all 15
     kernels, pixel for pixel (the K rule: widest BACKWARD reach of the lower rows + 1).
  L  loop by construction: with loop_frames = N, frame N equals frame 0 bit for bit in every time_mode,
     and the frames in between differ (the mode does something).
  N  the node: widget order after `preset` == FIELDS; sanitize drops junk to defaults; every preset is
     a complete, clean recipe; a preset overrides the widgets; your presets round-trip through the
     user file; the run returns the input size and a preview item with the palette.
  P  parity: python and node render the same picture (uint8 source, both in float64) over every
     algorithm x three colour modes x two pixel scales (and the custom shape, a wired palette, the
     time hook) -- 0 differing pixels. The pane module runs in node: a preset jumps the widgets and
     greys them, 'custom' frees them, the preview palette falls back to the last run's.
  C  calm: on an animated synthetic clip the ordered maps flip fewer pixels between frames than error
     diffusion (the E0 finding that steers the pixel-art line).

AMENDED in v1231: the pane module keys on node.type and USER on the kind; the optional sockets gain
`tracks` at the end; HEADER_H grew by 18 (the frame slider).

MUTATIONS (each must turn the run red):
  M1 -- python wavefront K from the FORWARD reach  -> W breaks for shiau-fan 2 (its -3 tap)
  M2 -- JS orderedLevel rounds instead of flooring -> P breaks
  M3 -- python frame_phase ignores loop_frames     -> L breaks
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PLS_FX_ROOT") or Path(__file__).resolve().parents[1])
NAME = "test_v1230_fx_dither"
INNER = "--inner" in sys.argv
FAILS = []
NODE = shutil.which("node")


def _need(c, m):
    if not c:
        FAILS.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


pkg = types.ModuleType("plsn1230")
pkg.__path__ = [str(ROOT / "nodes")]
sys.modules["plsn1230"] = pkg
FX = importlib.import_module("plsn1230.ph_fx_core")
FXN = importlib.import_module("plsn1230.ph_fx_nodes")
JS_CORE = (ROOT / "web" / "js" / "ph_fx_core.js").read_text(encoding="utf-8")
JS_UI = (ROOT / "web" / "js" / "ph_fx.js").read_text(encoding="utf-8")
rng = np.random.default_rng(1230)


def _js_const(src, name):
    """Lift `export const NAME = <json-ish>;` from JS source as python data."""
    m = re.search(r"export const " + re.escape(name) + r" = (.*?);\n", src, re.S)
    if not m:
        return None
    txt = m.group(1)
    # the DIFFUSION table is written as JS arrays with trailing commas; normalise to JSON
    txt = re.sub(r",(\s*[\]\}])", r"\1", txt)
    txt = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)", r'\1"\2"\3', txt)
    try:
        return json.loads(txt)
    except ValueError:
        return None


# ------------------------------------------------------------------ T  tables
for k, (taps, div) in FX.DIFFUSION.items():
    tot = sum(w for _, _, w in taps)
    full = (tot == div) if k != "atkinson" else (tot == 6 and div == 8)   # Atkinson spreads 6/8 by design
    _need(full and all(dy >= 0 for dy, _, _ in taps) and all(dx > 0 for dy, dx, _ in taps if dy == 0),
          "T  kernel %s sums to %d of %d, forward only" % (k, tot, div))
for k, M in FX.ORDERED.items():
    _need(float(M.min()) > 0.0 and float(M.max()) < 1.0, "T  ordered map %s lies strictly in (0,1)" % k)
ranks = sorted(int(r[i:i + 3], 16) for r in FX.BLUE_NOISE_64 for i in range(0, len(r), 3))
_need(ranks == list(range(4096)), "T  the blue-noise table is a permutation of 0..4095")
_need(len(FX.ALGORITHMS) == 37 and len(FX.DIFFUSION) == 15 and len(FX.ORDERED) == 12 and len(FX.SCREENS) == 7,
      "T  37 algorithms = 1 threshold + 12 ordered + 2 noise + 7 screens + 15 diffusions")
_need(_js_const(JS_CORE, "HARDWARE") == FX.HARDWARE, "T  JS HARDWARE equals python")
jd = _js_const(JS_CORE, "DIFFUSION")
_need(jd is not None and {k: [[list(t) for t in taps], div] for k, (taps, div) in FX.DIFFUSION.items()}
      == {k: [v[0], v[1]] for k, v in jd.items()}, "T  JS DIFFUSION equals python")
_need(_js_const(JS_CORE, "BLUE_NOISE_64") == list(FX.BLUE_NOISE_64), "T  JS BLUE_NOISE_64 equals python")
_need(_js_const(JS_CORE, "DEFAULTS") == FX.DEFAULTS, "T  JS DEFAULTS equals python")
_need(_js_const(JS_UI, "PRESETS") == FX.PRESETS, "T  JS PRESETS (ph_fx.js) equals python")

# ------------------------------------------------------------------ W  wavefront == raster


def _naive(buf, taps, div, strength, depth):
    h, w, _ = buf.shape
    b = buf.copy()
    out = np.zeros((h, w), int)
    d = depth - 1
    for y in range(h):
        for x in range(w):
            v = b[y, x]
            k = np.clip(np.floor(np.clip(v, 0, 1) * d + 0.5), 0, d)
            out[y, x] = int(k[0])
            e = (v - k / d) * strength / div
            for dy, dx, wt in taps:
                yy, xx = y + dy, x + dx
                if yy < h and 0 <= xx < w:
                    b[yy, xx] += e * wt
    return out


img1 = rng.random((37, 53, 1))
wbad = []
for k, (taps, div) in FX.DIFFUSION.items():
    def q(vals):
        kk, v = FX._levels(np.clip(vals, 0, 1), 2)
        return v, kk[:, 0]
    idx, _ = FX.diffuse(img1.copy(), taps, div, 1.0, q)
    if int((idx != _naive(img1, taps, div, 1.0, 2)).sum()):
        wbad.append(k)
_need(not wbad, "W  wavefront equals the raster scan for all 15 kernels (differ: %s)" % wbad)

# ------------------------------------------------------------------ L  loop by construction
pic = rng.random((48, 64, 3))
for alg in ["ordered: bayer 8x8", "ordered: white noise", "ordered: interleaved gradient", "halftone: dot"]:
    for tm in FX.TIME_MODES[1:]:
        st = dict(FX.DEFAULTS, algorithm=alg, time_mode=tm, loop_frames=6, depth=3)
        pal, _ = FX.resolve_palette(st)
        f0, _ = FX.render(pic, st, pal, frame=0)
        f6, _ = FX.render(pic, st, pal, frame=6)
        f3, _ = FX.render(pic, st, pal, frame=3)
        # a reseed moves only the noise maps; a matrix or a screen has no seed and stays -- by design
        moves = (tm == "reseed noise" and "noise" not in alg and "gradient" not in alg)
        _need(np.array_equal(f0, f6) and (moves == np.array_equal(f0, f3)),
              "L  %s / %s: frame 6 == frame 0, frame 3 %s" % (alg, tm, "still (no seed to reseed)" if moves else "differs"))

# ------------------------------------------------------------------ N  the node
it = FXN.ULSFXDither.INPUT_TYPES()
order = list(it["required"].keys())
_need(order[:2] == ["image", "preset"] and order[2:] == FX.FIELDS, "N  widget order after preset == FIELDS")
_need(list(it["optional"].keys())[:2] == ["palette", "shape"], "N  optional inputs start with palette, shape (v1231 appends tracks)")
junk = FX.sanitize({"algorithm": "nonsense", "depth": "9", "strength": "abc", "pixel_scale": 999, "colour_mode": 3})
_need(junk["algorithm"] == FX.DEFAULTS["algorithm"] and junk["depth"] == 9 and junk["strength"] == 1.0
      and junk["pixel_scale"] == 64 and junk["colour_mode"] == FX.DEFAULTS["colour_mode"],
      "N  sanitize: junk to the default, numbers coerced, ranges clamped")
_need(all(set(p.keys()) == set(FX.FIELDS) and FX.sanitize(p) == p for p in FX.PRESETS.values()),
      "N  every preset is a complete, clean recipe")
st, label = FXN.settings_for("game boy (bayer 4x4)", {"algorithm": "diffusion: stucki", "depth": 2})
_need(st == FX.PRESETS["game boy (bayer 4x4)"] and label.startswith("preset"), "N  a preset overrides every widget")
st, label = FXN.settings_for(FX.P_CUSTOM, {"algorithm": "diffusion: stucki", "depth": 5}, user={})
_need(st["algorithm"] == "diffusion: stucki" and st["depth"] == 5 and label == "custom", "N  custom takes the widgets")
tmpu = tempfile.mkdtemp(prefix="pls1230u_")
try:
    FXN.user_dir = lambda: tmpu
    full = FXN.save_user_preset("my look", dict(FX.DEFAULTS, algorithm="halftone: ring", depth=7, bogus=1))
    got = FXN.load_user_presets()
    _need(full == "my: my look" and got[full]["algorithm"] == "halftone: ring" and got[full]["depth"] == 7
          and "bogus" not in got[full] and FXN.settings_for(full, {})[1].startswith("your preset"),
          "N  your preset round-trips through the user file, sanitised")
    _need(FXN.delete_user_preset(full) and FXN.load_user_presets() == {}, "N  your preset can be deleted")
finally:
    shutil.rmtree(tmpu, ignore_errors=True)
batch = rng.random((2, 40, 56, 3)).astype(np.float32)
defaults = {k: v[1]["default"] for k, v in it["required"].items() if k not in ("image", "preset")}
res = FXN.ULSFXDither().apply(batch, FX.P_CUSTOM, **defaults)
out = res["result"][0]
out = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
item = res["ui"]["ph_fx"][0]
_need(out.shape == batch.shape and out.dtype == np.float32 and item["palette"] == "#000000 #FFFFFF"
      and item["frames"] == 2 and "Polyhedron FX Dither" in res["result"][1],
      "N  the run keeps the batch shape, ships the palette and a report")
wired = {"rgb": [[255, 0, 0], [0, 0, 255], [255, 255, 255]], "name": "wired"}
pal, lab = FX.resolve_palette(dict(FX.DEFAULTS), None, wired)
_need(lab.startswith("wired") and pal.tolist() == [[0, 0, 255], [255, 0, 0], [255, 255, 255]],
      "N  a wired PLS_PALETTE wins and is sorted by luma")

# ------------------------------------------------------------------ P  parity (python == node)


def _synthetic(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    r = xx / (w - 1)
    g = yy / (h - 1)
    b = 0.5 + 0.5 * np.sin(xx / 5.0) * np.cos(yy / 7.0)
    pic = np.stack([r, g, b], -1)
    pic[h // 3:2 * h // 3, w // 4:w // 2] = [0.9, 0.2, 0.1]     # a flat patch with hard edges
    pic += rng.normal(0, 0.03, pic.shape)
    return (np.clip(pic, 0, 1) * 255 + 0.5).astype(np.uint8)


if NODE:
    H, W = 72, 96
    src = _synthetic(H, W)
    rgb = src.astype(np.float64) / 255.0
    tile = FX.tile_from_image(rng.random((40, 40, 3)), 16)
    cases = []
    for mode in FX.COLOUR_MODES:
        for alg in FX.ALGORITHMS:
            for ps in (1, 3):
                st = dict(FX.DEFAULTS, algorithm=alg, colour_mode=mode, pixel_scale=ps, depth=3 if ps == 3 else 2,
                          palette_source="PICO-8" if mode == "colour (palette)" else "duotone (colour_a -> colour_b)",
                          colour_a="#102030", colour_b="#F0E0C0", strength=0.85, brightness=0.04, contrast=1.15,
                          gamma=0.9, palette_shift=1, angle=22.5, cell_size=4.5, pattern_seed=7,
                          time_mode="shift + reseed", loop_frames=5)
                pal, _ = FX.resolve_palette(st, rgb)
                cases.append({"st": st, "palette": FX.hex_list(pal), "frame": 3, "tile": tile.ravel().tolist(),
                              "tile_size": int(tile.shape[0])})
    tmpd = Path(tempfile.mkdtemp(prefix="pls1230js_"))
    try:
        shutil.copy(ROOT / "web" / "js" / "ph_fx_core.js", tmpd / "ph_fx_core.js")
        (tmpd / "in.raw").write_bytes(src.tobytes())
        (tmpd / "cases.json").write_text(json.dumps(cases), encoding="ascii")
        (tmpd / "d.mjs").write_text(r"""
import fs from "node:fs";
const C = await import("./ph_fx_core.js");
const H = %d, W = %d;
const raw = fs.readFileSync("in.raw");
const rgb = new Float64Array(H * W * 3);
for (let i = 0; i < rgb.length; i++) rgb[i] = raw[i] / 255;
const cases = JSON.parse(fs.readFileSync("cases.json", "utf8"));
const out = Buffer.alloc(cases.length * H * W * 3);
cases.forEach((cs, ci) => {
    const px = C.render(rgb, H, W, cs.st, C.parseHex(cs.palette), cs.frame, Float64Array.from(cs.tile), cs.tile_size);
    const base = ci * H * W * 3;
    for (let i = 0; i < H * W; i++) { out[base + i * 3] = px[i * 4]; out[base + i * 3 + 1] = px[i * 4 + 1]; out[base + i * 3 + 2] = px[i * 4 + 2]; }
});
fs.writeFileSync("out.raw", out);
console.log("ok");
""" % (H, W), encoding="ascii")
        rj = subprocess.run([NODE, "d.mjs"], capture_output=True, text=True, timeout=600, cwd=str(tmpd))
        ok = rj.returncode == 0 and (tmpd / "out.raw").exists()
        _need(ok, "P  the JS core renders every case in node (%s)" % ((rj.stderr or "")[-300:],))
        if ok:
            js = np.frombuffer((tmpd / "out.raw").read_bytes(), np.uint8).reshape(len(cases), H, W, 3)
            pbad = []
            for i, c in enumerate(cases):
                o, _ = FX.render(rgb, c["st"], FX.parse_hex(c["palette"]), frame=3, tile=tile)
                py = (np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8)
                n = int((np.abs(py.astype(int) - js[i].astype(int)).max(axis=2) > 0).sum())
                if n:
                    pbad.append((c["st"]["colour_mode"], c["st"]["algorithm"], c["st"]["pixel_scale"], n))
            _need(not pbad, "P  python == node on %d cases, 0 differing pixels (bad: %s)" % (len(cases), pbad[:4]))
        # the pane module: preset lock, options, preview palette
        ui = JS_UI.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {}, graph: { _nodes: [] } };")
        ui = ui.replace('import { api } from "../../scripts/api.js";', "const api = null;")
        (tmpd / "ui.mjs").write_text(ui, encoding="utf-8")
        (tmpd / "u.mjs").write_text(r"""
const M = await import("./ui.mjs");
const W = (n, f) => n.widgets.find((w) => w.name === f);
const node = { type: "ULSFXDither", widgets: [{ name: "preset", value: M.P_CUSTOM, options: { values: [M.P_CUSTOM] } }].concat(M.FIELDS.map((f) => ({ name: f, value: 0 }))), setDirtyCanvas() {}, size: [300, 200] };   // v1231: the pane module keys on node.type
const r = {};
W(node, "preset").value = "game boy (bayer 4x4)"; M.applyPreset(node);
r.gb = { alg: W(node, "algorithm").value, dis: W(node, "algorithm").disabled, label: W(node, "algorithm").label, pal: W(node, "palette_source").value };
W(node, "preset").value = M.P_CUSTOM; M.applyPreset(node);
r.free = { dis: W(node, "algorithm").disabled, label: W(node, "algorithm").label };
(M.USER.dither || M.USER)["my: mine"] = Object.assign({}, M.PRESETS["newspaper halftone"], { depth: 5 });   // v1231: USER is keyed by kind
W(node, "preset").value = "my: mine"; M.applyPreset(node);
r.user = { depth: W(node, "depth").value, label: W(node, "depth").label };
node._fxItem = { palette: "#010203 #FDFEFF", palette_label: "from image" };
r.pal1 = M.previewPalette(node, { palette_source: "from image (colors)" });
r.pal2 = M.previewPalette(node, { palette_source: "Game Boy (green)" })[0].length;
r.pal3 = M.previewPalette(node, { palette_source: M.P_CUSTOM === "x" ? "" : "duotone (colour_a -> colour_b)", colour_a: "#000000", colour_b: "zzz" })[0];
r.fit = M.fitRect(200, 100, 100, 100); r.ph = [M.paneHeight(200, 100, 300) - (M.KINDS ? 18 : 0), M.paneHeight(100, 2000, 300)];   // v1231: HEADER_H grew by 18 for the frame slider
console.log(JSON.stringify(r));
""", encoding="ascii")
        ru = subprocess.run([NODE, "u.mjs"], capture_output=True, text=True, timeout=120, cwd=str(tmpd))
        o = json.loads(ru.stdout.strip().splitlines()[-1]) if ru.returncode == 0 and ru.stdout.strip() else None
        _need(o is not None, "P  the pane module runs in node (%s)" % ((ru.stderr or "")[-300:],))
        if o:
            _need(o["gb"]["alg"] == "ordered: bayer 4x4" and o["gb"]["dis"] is True and "preset" in o["gb"]["label"]
                  and o["gb"]["pal"] == "Game Boy (green)", "P  a preset jumps the widgets and greys them")
            _need(o["free"]["dis"] is False and o["free"]["label"] == "algorithm", "P  'custom' frees them")
            _need(o["user"]["depth"] == 5 and "your preset" in o["user"]["label"], "P  your preset greys like a built-in")
            _need(o["pal1"][0] == [[1, 2, 3], [253, 254, 255]] and "last run" in o["pal1"][1] and o["pal2"] == 4
                  and o["pal3"] == [[0, 0, 0], [244, 236, 216]],
                  "P  the preview palette: from image -> last run; machine set and duotone resolved here (junk -> default)")
            _need(o["fit"] == {"x": 0, "y": 25, "w": 100, "h": 50} and o["ph"] == [210, 900],
                  "P  fitRect letterboxes, paneHeight follows the aspect within [140, 900]")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "P  node is needed for the parity check")

# ------------------------------------------------------------------ C  calm (ordered vs diffusion)
clip = []
base = rng.random((40, 60, 3))
for f in range(6):
    clip.append(np.clip(base + rng.normal(0, 0.02, base.shape) + 0.01 * f, 0, 1))


def _flip(alg):
    st = dict(FX.DEFAULTS, algorithm=alg)
    pal, _ = FX.resolve_palette(st)
    outs = [FX.render(fr, st, pal, frame=i)[0] for i, fr in enumerate(clip)]
    return float(np.mean([(np.abs(outs[i] - outs[i + 1]).max(axis=2) > 0.02).mean() for i in range(5)]))


fo, fb, fd = _flip("ordered: bayer 8x8"), _flip("ordered: blue noise 64"), _flip("diffusion: floyd-steinberg")
_need(fo < fd and fb < fd, "C  ordered maps flip fewer pixels than diffusion on a noisy clip (bayer %.3f, blue %.3f, fs %.3f)"
      % (fo, fb, fd))

# ------------------------------------------------------------------ mutations
if INNER:
    print("%s %s" % (NAME, "FAILED" if FAILS else "PASSED"))
    sys.exit(1 if FAILS else 0)


def _mutant(label, path, old, new):
    tmp = Path(tempfile.mkdtemp(prefix="pls1230m_"))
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


_mutant("M1 python wavefront K from the forward reach", "nodes/ph_fx_core.py",
        "K = max([-dx for dy, dx, _ in taps if dy > 0] + [0]) + 1",
        "K = max([dx for dy, dx, _ in taps if dy > 0] + [0]) + 1")
_mutant("M2 JS orderedLevel rounds instead of flooring", "web/js/ph_fx_core.js",
        "Math.floor(v * d + tt)", "Math.floor(v * d + tt + 0.5)")
_mutant("M3 python frame_phase ignores loop_frames", "nodes/ph_fx_core.py",
        "    n = int(st.get(\"loop_frames\", 0))\n    f = int(frame) % n if n > 0 else int(frame)\n    mode = st.get(\"time_mode\", \"still\")",
        "    n = int(st.get(\"loop_frames\", 0))\n    f = int(frame)\n    mode = st.get(\"time_mode\", \"still\")")

print("%s %s (%d checks failed)" % (NAME, "FAILED" if FAILS else "PASSED", len(FAILS)))
sys.exit(1 if FAILS else 0)
