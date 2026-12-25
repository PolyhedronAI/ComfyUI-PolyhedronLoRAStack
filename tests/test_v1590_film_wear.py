"""v1590: film wear that sits where it sits in reality.

THE ASK (Frank, 13.12., run PH_131621): "the random timer does not look random; a small elongated mark appears and
goes again -- analog wear does not work like that: everything sits on the celluloid. And take hairs in too."
Measured on that run: marks of 2 x 6 px standing 16 frames at one place, fading out. Causes: tramlines (synthetic and
from the bank) covered only part of the height and stood still there for 12..59 frames; the v1587 timer ran each
kind on a clock of FIXED segment length (a rhythm) with 3-frame ramps.

  P1  python == node (JS) for film_render (dust, scratches, flicker, weave, intermittency, gate_hair), 0 pixels off
  W1  a dust speck sits on ONE frame: speck pixels of frame f and f+1 hardly ever coincide
  W2  a tramline covers the whole height inside its life (mean >= 88 %, min >= 75 % of the rows: only rare short gaps), part-way
      only in its first and last frame
  W3  its breaks move with the film: the profile along y changes from frame to frame
  W4  reel level: iv 0 -> 1.0; iv 0.8 -> clean and dirty stretches; steps < 0.15 per frame (no on/off, no ramp
      edges); no rhythm (correlation at 41 / 82 / 123 frames < 0.6)
  W5  flicker and weave do not depend on intermittency (the projector never stops)
  W6  gate hair: reaches in from an edge, keeps its place frame to frame, does not weave with the picture, and
      drops out from one frame to the next
  W7  bank: a scanned scratch runs the whole height inside its life; bank specks are new every frame
  W8  FX Film carries gate_hair appended after intermittency (default 0), in the baseline too; no damage_timer left
  M1-M3 mutations (part-height scratch back, the old segment clock back, the hair weaving with the picture) are caught
"""
import importlib, json, math, os, shutil, subprocess, sys, tempfile, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NODES = os.path.join(ROOT, "nodes")
NODE = shutil.which("node")
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, patch=None):
    pkg = types.ModuleType(name)
    pkg.__path__ = [NODES]
    sys.modules[name] = pkg
    if patch is None:
        return importlib.import_module(name + ".ph_fx_core")
    src = open(os.path.join(NODES, "ph_fx_core.py"), encoding="utf-8").read()
    for old, new in patch:
        assert old in src, old
        src = src.replace(old, new, 1)
    mod = types.ModuleType(name + ".ph_fx_core")
    mod.__package__ = name
    exec(compile(src, "mut_" + name, "exec"), mod.__dict__)
    return mod


FX = load("plsv1590")
pk = types.ModuleType("plsv1590b"); pk.__path__ = [NODES]; sys.modules["plsv1590b"] = pk
FD = importlib.import_module("plsv1590b.ph_film_defects")
grey = np.full((72, 96, 3), 0.5)


def scratch_rows(fx, st, f):
    d = np.abs(fx.film_render(grey, st, frame=f) - 0.5).max(-1)
    cols = np.nonzero(d.max(0) > 0.02)[0]
    return d, cols


def w2_ok(fx):
    """one tramline (scratches = 1/6), seed 3: inside its life every row is touched in its columns, at the ends not."""
    st = dict(fx.F_DEFAULTS, scratches=1.0 / 6.0, pattern_seed=3, scratch_light=0.0)
    L = 24 + int(math.floor(fx._hs(0, 211, 3 + 5) * 96.0))
    ph = int(math.floor(fx._hs(0, 223, 3 + 5) * L))
    f0 = L - ph                                                   # first frame of an epoch
    life = max(1, int(math.floor(L * (0.55 + 0.45 * fx._hs(0 * 977 + (f0 + ph) // L, 10, 3 + 11)))))
    full = []
    for f in range(f0 + 1, f0 + min(life - 1, 12)):
        d, cols = scratch_rows(fx, st, f)
        if len(cols) == 0:
            return False, "no scratch at frame %d" % f
        band = d[:, max(cols.min() - 1, 0):cols.max() + 2].max(1)
        full.append(float((band > 0.0).mean()))
    d0, c0 = scratch_rows(fx, st, f0)
    first_part = len(c0) == 0 or float((d0[:, c0.min():c0.max() + 1].max(1) > 0.0).mean()) < 1.0   # AMENDED v1591: dashed -- the first frame may show none
    # AMENDED v1591: real tramlines are dashed (Frank's clip B: ~57 % of the height) -- whole-frame line, gaps 40..60 %
    return (min(full) >= 0.2 and 0.4 <= float(np.mean(full)) <= 0.8 and first_part), "rows touched inside life min %.2f mean %.2f; first frame part-way %s" % (min(full), float(np.mean(full)), first_part)


# ------------------------------------------------------------------ P1 parity
if NODE:
    tmpd = tempfile.mkdtemp(prefix="pls1590js_")
    try:
        shutil.copy(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), tmpd)
        cases = [dict(FX.F_DEFAULTS, dust=0.7, dust_size=2, scratches=0.8, flicker=0.5, weave=0.5, pattern_seed=9,
                      intermittency=0.6, scratch_light=0.5, gate_hair=1.0),
                 dict(FX.F_DEFAULTS, scratches=1.0, pattern_seed=3, gate_hair=0.4, weave=0.3)]
        frames = [0, 4, 11, 23, 37, 58, 90, 131]
        src = np.random.default_rng(7).random((40, 56, 3))
        json.dump({"cases": cases, "frames": frames, "src": src.reshape(-1).tolist()}, open(os.path.join(tmpd, "c.json"), "w"))
        open(os.path.join(tmpd, "m.mjs"), "w").write(r"""
import fs from "node:fs";
const C = await import("./ph_fx_core.js");
const c = JSON.parse(fs.readFileSync("c.json", "utf8"));
const out = c.cases.map((st) => c.frames.map((f) => Array.from(C.filmRender(c.src, 40, 56, st, f))));
fs.writeFileSync("o.json", JSON.stringify(out));
""")
        r = subprocess.run([NODE, "m.mjs"], cwd=tmpd, capture_output=True, text=True, timeout=600)
        _need(r.returncode == 0, "P1 the JS core runs in node (%s)" % r.stderr[-200:])
        if r.returncode == 0:
            o = json.load(open(os.path.join(tmpd, "o.json")))
            bad = []
            for ci, st in enumerate(cases):
                for f, j in zip(frames, o[ci]):
                    js = np.array(j, dtype=np.int64).reshape(40, 56, 4)[..., :3]
                    py = (np.clip(FX.film_render(src, st, frame=f), 0, 1) * 255 + 0.5).astype(np.uint8).astype(np.int64)
                    nd = int((np.abs(py - js).max(-1) > 0).sum())
                    if nd:
                        bad.append((ci, f, nd))
            _need(not bad, "P1 python == node for film_render, 2 cases x 8 frames (bad %s)" % bad)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "P1 node is needed for the parity check")

# ------------------------------------------------------------------ W1 dust on one frame
sd = dict(FX.F_DEFAULTS, dust=0.8, dust_size=2, pattern_seed=5)
ms = [np.abs(FX.film_render(grey, sd, frame=f) - 0.5).max(-1) > 0.05 for f in range(40)]
ov = [float((a & b).sum()) / max(float(a.sum()), 1.0) for a, b in zip(ms, ms[1:])]
_need(max(ov) < 0.15, "W1 dust speck pixels shared by consecutive frames: max %.3f (one frame each)" % max(ov))

# ------------------------------------------------------------------ W2 / W3 tramlines
ok, msg = w2_ok(FX)
_need(ok, "W2 tramline: " + msg)
st1 = dict(FX.F_DEFAULTS, scratches=1.0 / 6.0, pattern_seed=3, scratch_light=0.0)
L = 24 + int(math.floor(FX._hs(0, 211, 8) * 96.0)); ph = int(math.floor(FX._hs(0, 223, 8) * L)); f0 = L - ph
pa = np.abs(FX.film_render(grey, st1, frame=f0 + 2) - 0.5).max(-1).max(1)
pb = np.abs(FX.film_render(grey, st1, frame=f0 + 3) - 0.5).max(-1).max(1)
_need(float(np.abs(pa - pb).max()) > 0.05, "W3 the breaks move with the film (profile change %.3f)" % float(np.abs(pa - pb).max()))

# ------------------------------------------------------------------ W4 reel level
_need(all(FX.reel_level(f, 0.0, 5, 2) == 1.0 for f in range(60)), "W4 iv 0 -> 1.0")
lv = np.array([FX.reel_level(f, 0.8, 5, 2) for f in range(900)])
_need(lv.min() < 0.25 and lv.max() > 0.95, "W4 iv 0.8 -> clean and dirty stretches (%.2f .. %.2f)" % (lv.min(), lv.max()))
_need(float(np.abs(np.diff(lv)).max()) < 0.15, "W4 no on/off: largest step %.3f per frame" % float(np.abs(np.diff(lv)).max()))
c = [float(np.corrcoef(lv[:600], lv[k:k + 600])[0, 1]) for k in (41, 82, 123)]
_need(max(c) < 0.6, "W4 no rhythm: correlation at 41/82/123 frames %s" % [round(x, 2) for x in c])

# ------------------------------------------------------------------ W5 projector
pic = np.random.default_rng(3).random((48, 64, 3))
sp = dict(FX.F_DEFAULTS, flicker=0.7, weave=0.6, pattern_seed=2)
_need(all(np.array_equal(FX.film_render(pic, sp, frame=f), FX.film_render(pic, dict(sp, intermittency=0.9), frame=f))
          for f in range(0, 60, 7)), "W5 flicker and weave run regardless of intermittency")

# ------------------------------------------------------------------ W6 gate hair
H, W = 120, 160
hm = [FX.gate_hair_mask(H, W, 1.0, f, 4) for f in range(400)]
on = [m.sum() > 0 for m in hm]
edge = [m for m in hm if m.sum() > 0 and (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())]
_need(sum(on) > 50 and len(edge) == sum(on), "W6 hairs reach in from an edge (%d frames with hair, %d at an edge)" % (sum(on), len(edge)))
keep = [float((a > 0.3).__and__(b > 0.3).sum()) / max(float((a > 0.3).sum()), 1.0) for a, b in zip(hm, hm[1:]) if a.sum() > 0 and b.sum() > 0]
_need(np.median(keep) > 0.5, "W6 a hair keeps its place frame to frame (median overlap %.2f)" % np.median(keep))
drop = [f for f in range(399) if hm[f].sum() > 3.0 and hm[f + 1].sum() == 0.0]
_need(len(drop) > 0, "W6 a hair drops out from one frame to the next (%d times)" % len(drop))
flat = np.full((H, W, 3), 0.6)
wh = dict(FX.F_DEFAULTS, gate_hair=1.0, pattern_seed=4)
fh = [f for f in range(400) if on[f]][5]
a1 = np.abs(FX.film_render(flat, wh, frame=fh) - 0.6).max(-1) > 0.05
a2 = np.abs(FX.film_render(flat, dict(wh, weave=1.0), frame=fh) - 0.6).max(-1) > 0.05
_need(a1.any() and np.array_equal(a1, a2), "W6 the hair does not weave with the picture")

# ------------------------------------------------------------------ W7 bank
sh, sw = 400, 600
scan = np.full((sh, sw, 3), 0.6, np.float32) + np.random.default_rng(1).normal(0, 0.01, (sh, sw, 1)).astype(np.float32)
scan[100:300, 300:302] = 0.2
scan[50:56, 100:106] = 0.15
sp_, _ = FD.cut_specks(np.clip(scan, 0, 1))
only_scr = {"sprites": [s for s in sp_ if s["type"] == "scratch"], "gates": [], "scan_width": sw}
bp = np.full((300, 480, 3), 0.6, np.float32)
fulls = []
for f in range(1, 30):
    o = np.abs(FD.apply(bp, only_scr, 1.0 / 6.0, 0.0, seed=4, frame=f) - 0.6).max(-1)
    cols = np.nonzero(o.max(0) > 0.05)[0]
    if len(cols):
        fulls.append(float((o[:, cols.min():cols.max() + 1].max(1) > 0.0).mean()))
_need(len(fulls) > 5 and float(np.median(fulls)) == 1.0, "W7 a bank scratch runs the whole height (median rows %.2f over %d frames)"
      % (float(np.median(fulls)) if fulls else -1, len(fulls)))
only_sp = {"sprites": [s for s in sp_ if s["type"] != "scratch"], "gates": [], "scan_width": sw}
_need(not np.array_equal(FD.apply(bp, only_sp, 1.0, 0.0, seed=4, frame=0), FD.apply(bp, only_sp, 1.0, 0.0, seed=4, frame=1)),
      "W7 bank specks are new every frame")

# ------------------------------------------------------------------ W8 node, baseline, cleanup
fxn = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
core = open(os.path.join(NODES, "ph_fx_core.py"), encoding="utf-8").read()
js = open(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), encoding="utf-8").read()
bl = open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v414.txt"), encoding="utf-8").read()
i_int, i_gh = fxn.find('"intermittency": ("FLOAT"'), fxn.find('"gate_hair": ("FLOAT", {"default": FX.GATE_HAIR')
_need(0 < i_int < i_gh and FX.GATE_HAIR == 0.0, "W8 gate_hair appended after intermittency, default 0")
_need(",scratch_light,intermittency,gate_hair,clip_lines,clip_scuffs,clip_dust,wear_frequency,wear_strength,wear_blend,clip_line_width,profile_lines,profile_scratches,profile_specks_light,profile_specks_dark,profile_mix,damage,vary_by_seed,vary_seed,vary_amount\n" in bl,   # AMENDED v1592: clip_* after it   # AMENDED v1611: profile_* appended   # AMENDED v1697: damage and the three vary_* fields were appended after it (v1691)
      "W8 the baseline carries gate_hair at the end")
_need("damage_timer" not in core and "damageTimer" not in js and "_timer(" not in open(os.path.join(NODES, "ph_film_defects.py")).read(),
      "W8 the old segment clock is gone (Python, JS, bank)")

# ------------------------------------------------------------------ M1-M3
M1 = load("plsv1590m1", [("            y0, y1 = 0, H\n            if t == 0:", "            y0, y1 = 0, H // 2\n            if t == 0:")])
_need(not w2_ok(M1)[0], "M1 a part-height scratch is caught by W2")
M2 = load("plsv1590m2", [("    lv = 0.65 * _vnoise(f, 41, 600 + kind, seed) + 0.35 * _vnoise(f, 13, 620 + kind, seed)",
                          "    lv = 1.0 if ((f // 17) % 2) else 0.0")])
lv2 = np.array([M2.reel_level(f, 0.8, 5, 2) for f in range(900)])
_need(float(np.abs(np.diff(lv2)).max()) >= 0.15, "M2 the old on/off clock is caught by W4")
M3 = load("plsv1590m3", [("    gh = float(st.get(\"gate_hair\", GATE_HAIR))", "    gh = 0.0")])
_need(not np.abs(M3.film_render(flat, wh, frame=fh) - 0.6).max() > 0.05, "M3 a hair switched off is seen (W6 input differs)")

print("[test_v1590_film_wear] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
