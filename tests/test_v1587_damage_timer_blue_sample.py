#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1587 -- a random timer for the film damage, the sample clip in a cool blue vector look.

THE ASK (Frank, 12.12., run PH_173259 of r16): "for the imperfections node we need a random timer -- showing
everything at the same time here is nonsense" (R16_4: flicker, weave, dust, every scratch and the bank specks
all on in every frame). And the pane's sample clip "breaks my look: it has to stay a cool blue, a bit of raster
or a bit of 3D like the video games, Elite ... match the function with a great look".

  T1  intermittency 0 = the old picture bit for bit (FX Film widget appended, default 0)
  T2  damage_timer: iv 0 -> 1.0 always; iv 0.6 -> off for a good part of 240 frames, on for another part, the
      on/off edges ramp (values between 0 and 1 occur); every kind runs its own clock (dust != flicker)
  T3  FX Film with iv 0.6: dust frames with no specks exist next to frames with specks; the tramlines sit out
      lives (fewer scratch pixels summed over 120 frames than with iv 0)
  T4  python == node (JS) for film_render with iv 0.6 on 6 frames, 0 differing pixels
  T5  defect bank: intermittency 0.6 -> frames without bank specks exist; 0 -> the v1585 output
  S1  the sample clip is cool blue: blue dominates red in the mean, the old orange sun is gone (no pixel with
      R > 0.9 and B < 0.7 outside the colour strip)
  S2  the colour strip keeps its exact eight colours on every row (no scanline on it); scanlines elsewhere
  S3  HUD corner brackets sit in all four corners; python == node (JS) for the sample on 4 cases

MUTATIONS (must turn the run red), run 12.12. on v1587:
  M1 damage_timer ignores iv (always 1.0)          -> T2, T3
  M2 JS damageTimer ramps over 2 frames            -> T4
  M3 the bank timer is left out                    -> T5
  M4 scanlines over the strip too                  -> S2
  M5 the old sun colour back                       -> S1

Script-style: exit 0 = pass.
"""
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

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


pkg = types.ModuleType("plsv1587")
pkg.__path__ = [NODES]
sys.modules["plsv1587"] = pkg
FX = importlib.import_module("plsv1587.ph_fx_core")
FD = importlib.import_module("plsv1587.ph_film_defects")
FXN_src = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()

# ------------------------------------------------------------------ T1
rng = np.random.default_rng(1587)
pic = rng.random((60, 80, 3))
st = dict(FX.F_DEFAULTS, dust=0.6, scratches=0.6, flicker=0.5, weave=0.4, pattern_seed=5)
_need(all(np.array_equal(FX.film_render(pic, st, frame=f), FX.film_render(pic, dict(st, intermittency=0.0), frame=f))
          for f in (0, 7, 31)), "T1 intermittency 0 = the old picture")
_need('"intermittency": ("FLOAT", {"default": FX.INTERMITTENCY' in FXN_src and FX.INTERMITTENCY == 0.0,
      "T1 FX Film carries intermittency, default 0")
bl = open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v413.txt"), encoding="utf-8").read()
_need(",defect_size,scratch_light,intermittency,gate_hair,clip_lines,clip_scuffs,clip_dust,wear_frequency,wear_strength,wear_blend,clip_line_width,profile_lines,profile_scratches,profile_specks_light,profile_specks_dark,profile_mix,damage,vary_by_seed,vary_seed,vary_amount\n" in bl, "T1 appended in the baseline (AMENDED v1590: gate_hair after it; v1592: clip_*)")   # AMENDED v1611: profile_* appended   # AMENDED v1697: damage and the three vary_* fields were appended after it (v1691)

# ------------------------------------------------------------------ T2 (AMENDED v1590: the segment clock became the reel curve)
_need(all(FX.reel_level(f, 0.0, 5, 2) == 1.0 for f in range(50)), "T2 iv 0 -> always 1.0")
d = np.array([FX.reel_level(f, 0.6, 5, 2) for f in range(240)])
_need(float(d.min()) < 0.6 and float(d.max()) > 0.95, "T2 iv 0.6 -> cleaner and dirtier stretches (%.2f .. %.2f)" % (d.min(), d.max()))
_need(float(np.abs(np.diff(d)).max()) < 0.15, "T2 no hard on/off edges")

# ------------------------------------------------------------------ T3
grey = np.full((60, 80, 3), 0.5)
sd = dict(FX.F_DEFAULTS, dust=0.8, dust_size=2, pattern_seed=5, intermittency=0.6)
specks = [int((np.abs(FX.film_render(grey, sd, frame=f) - 0.5).max(-1) > 0.05).sum()) for f in range(240)]
_need(min(specks) < 0.7 * max(specks), "T3 dust: fewer specks on clean stretches (min %d, max %d)" % (min(specks), max(specks)))
ss = dict(FX.F_DEFAULTS, scratches=1.0, pattern_seed=5, scratch_light=0.0)
on = sum(int((np.abs(FX.film_render(grey, ss, frame=f) - 0.5).max(-1) > 0.02).sum()) for f in range(0, 120, 3))
off = sum(int((np.abs(FX.film_render(grey, dict(ss, intermittency=0.6), frame=f) - 0.5).max(-1) > 0.02).sum()) for f in range(0, 120, 3))
_need(off < 0.8 * on, "T3 tramlines sit out stretches of film (%d -> %d scratch pixels)" % (on, off))

# ------------------------------------------------------------------ T4 / S3 parity
S_CASES = [(0, 24, 240, 320), (5, 24, 240, 320), (13, 24, 240, 320), (3, 24, 120, 213)]
if NODE:
    tmpd = tempfile.mkdtemp(prefix="pls1587js_")
    try:
        shutil.copy(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), tmpd)
        fst = dict(FX.F_DEFAULTS, dust=0.7, dust_size=2, scratches=0.7, flicker=0.5, weave=0.5, pattern_seed=9,
                   intermittency=0.6, scratch_light=0.5)
        frames = [0, 4, 11, 23, 37, 58]
        src = np.random.default_rng(7).random((40, 56, 3))
        json.dump({"st": fst, "frames": frames, "src": src.reshape(-1).tolist(), "sc": S_CASES}, open(os.path.join(tmpd, "c.json"), "w"))
        open(os.path.join(tmpd, "m.mjs"), "w").write(r"""
import fs from "node:fs";
const C = await import("./ph_fx_core.js");
const c = JSON.parse(fs.readFileSync("c.json", "utf8"));
const film = c.frames.map((f) => Array.from(C.filmRender(c.src, 40, 56, c.st, f)));
const samp = c.sc.map(([f, n, h, w]) => Array.from(C.sampleFrame(f, n, h, w)));
fs.writeFileSync("o.json", JSON.stringify({ film, samp }));
""")
        r = subprocess.run([NODE, "m.mjs"], cwd=tmpd, capture_output=True, text=True, timeout=600)
        _need(r.returncode == 0, "T4 the JS core runs in node (%s)" % r.stderr[-200:])
        if r.returncode == 0:
            o = json.load(open(os.path.join(tmpd, "o.json")))
            bad = []                                  # filmRender gives RGBA uint8 (Uint8ClampedArray), as test_v1235 reads it
            for f, j in zip(frames, o["film"]):
                js = np.array(j, dtype=np.int64).reshape(40, 56, 4)[..., :3]
                py = (np.clip(FX.film_render(src, fst, frame=f), 0, 1) * 255 + 0.5).astype(np.uint8).astype(np.int64)
                nd = int((np.abs(py - js).max(-1) > 0).sum())
                if nd:
                    bad.append((f, nd))
            _need(not bad, "T4 python == node for film_render with intermittency 0.6 (bad frames %s)" % bad)
            sb = [cs for cs, j in zip(S_CASES, o["samp"]) if not np.array_equal(FX.sample_frame(*cs).reshape(-1), np.array(j))]
            _need(not sb, "S3 python == node for the blue sample clip (bad %s)" % sb)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "T4 node is needed for the parity check")

# ------------------------------------------------------------------ T5 bank
sh, sw = 300, 400
scan = np.full((sh, sw, 3), 0.6, np.float32) + np.random.default_rng(1).normal(0, 0.01, (sh, sw, 1)).astype(np.float32)
for k in range(12):
    scan[20 + k * 22:26 + k * 22, 30 + k * 25:36 + k * 25] = 0.15
sp, _ = FD.cut_specks(np.clip(scan, 0, 1))
bank = {"sprites": sp, "gates": [], "scan_width": sw}
flat = np.full((120, 160, 3), 0.6, np.float32)
cnt = [int((np.abs(FD.apply(flat, bank, 0.5, 0.0, seed=3, frame=f, intermittency=0.6) - 0.6).max(-1) > 0.1).sum()) for f in range(80)]
_need(min(cnt) < 0.6 * max(cnt), "T5 the bank specks follow the reel: fewer on clean stretches (min %d, max %d) -- AMENDED v1590" % (min(cnt), max(cnt)))
_need(np.array_equal(FD.apply(flat, bank, 0.5, 0.0, seed=3, frame=4), FD.apply(flat, bank, 0.5, 0.0, seed=3, frame=4, intermittency=0.0)),
      "T5 intermittency 0 -> the v1585 output")

# ------------------------------------------------------------------ S1 / S2 / S3 the sample
f0 = FX.sample_frame(0, 24, 240, 320)
X = np.arange(320) / 319.0
Y = np.arange(240) / 239.0
stripm = (Y[:, None] >= 0.88) & (Y[:, None] < 0.95) & (X[None, :] >= 0.6) & (X[None, :] < 0.96)
_need(float(f0[..., 2].mean()) > 1.5 * float(f0[..., 0].mean()), "S1 blue dominates (B %.3f, R %.3f)" % (f0[..., 2].mean(), f0[..., 0].mean()))
warm = (f0[..., 0] > 0.9) & (f0[..., 2] < 0.7) & ~stripm
_need(int(warm.sum()) == 0, "S1 no warm sun outside the strip (%d px)" % int(warm.sum()))
rows = [y for y in range(240) if 0.88 <= Y[y] < 0.95]
ok = all(np.allclose(f0[y, int((0.6 + 0.045 * (i + 0.5)) * 319)], FX.SAMPLE_STRIP[i]) for y in rows for i in range(8))
_need(ok, "S2 the strip keeps its exact colours on every row")
_need(float(f0[11, 160].sum()) < float(f0[10, 160].sum()) or float(f0[1, 100].sum()) < float(f0[0, 100].sum()),
      "S2 scanlines elsewhere (odd rows darker)")
M = int(np.floor(240 * 0.04))
corners = [f0[M, M + 2], f0[M, 319 - M - 2], f0[239 - M, M + 2], f0[239 - M, 319 - M - 2]]
_need(all(c[2] > 0.8 and c[1] > 0.7 for c in corners), "S3 HUD brackets in all four corners")

if _fails:
    print("test_v1587 FAILED (%d checks failed)" % len(_fails))
    sys.exit(1)
print("test_v1587 passed")
