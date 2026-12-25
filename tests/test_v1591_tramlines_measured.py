"""v1591: tramlines after Frank's real clips (13.12.).

Measured on clip B (312 frames, md5 b093ce25): a long line shows on ~57 % of the height (dashed), its brightness
changes from frame to frame by ~40 % (smooth over a few frames), it jumps 1..3 px now and then; beside the few long
lines a field of short streaks flashes for 1..6 frames anywhere across the width.

  F1  flash streaks: over 60 frames more than 15 births (lit > 6 px from anything lit the frame before), most gone again
      within 7 frames
  F2  a long line flickers: its mean strength varies frame to frame (cv > 0.15), but not as white noise
  F3  python == node with the flash field on (several frames, 0 pixels off)
  M1  flash streaks removed -> F1 red;  M2 flicker removed -> F2 red
"""
import importlib, json, math, os, shutil, subprocess, sys, tempfile, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
NODE = shutil.which("node"); _fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, patch=None):
    pkg = types.ModuleType(name); pkg.__path__ = [NODES]; sys.modules[name] = pkg
    if patch is None:
        return importlib.import_module(name + ".ph_fx_core")
    src = open(os.path.join(NODES, "ph_fx_core.py"), encoding="utf-8").read()
    for old, new in patch:
        assert old in src, old
        src = src.replace(old, new, 1)
    mod = types.ModuleType(name + ".ph_fx_core"); mod.__package__ = name
    exec(compile(src, "mut_" + name, "exec"), mod.__dict__)
    return mod


grey = np.full((72, 120, 3), 0.5)


def f1(fx):
    """births: columns that light up more than 6 px away from anything lit in the frame before (a long line moves
    <= ~3 px per frame); returns (births over 60 frames, share of them gone again within 6 frames)."""
    st = dict(fx.F_DEFAULTS, scratches=0.8, pattern_seed=6, scratch_light=0.0)
    L = np.array([np.abs(fx.film_render(grey, st, frame=f) - 0.5).max(-1).max(0) > 0.02 for f in range(60)])
    births, gone = 0, 0
    for f in range(1, 60):
        prev = np.nonzero(L[f - 1])[0]
        for c in np.nonzero(L[f])[0]:
            if len(prev) == 0 or np.abs(prev - c).min() > 6:
                births += 1
                later = L[f + 1:f + 8, max(c - 3, 0):c + 4].any(1) if f + 1 < 60 else np.array([False])
                if not later.all():
                    gone += 1
    return births, (gone / births if births else 0.0)


def f2(fx):
    st = dict(fx.F_DEFAULTS, scratches=1.0 / 6.0, pattern_seed=3, scratch_light=0.0)
    L = 24 + int(math.floor(fx._hs(0, 211, 8) * 96.0)); ph = int(math.floor(fx._hs(0, 223, 8) * L)); f0 = L - ph
    amps = []
    for f in range(f0 + 1, f0 + 13):
        d = np.abs(fx.film_render(grey, st, frame=f) - 0.5).max(-1)
        cols = np.nonzero(d.max(0) > 0.02)[0]
        if len(cols):
            amps.append(float(d[:, cols].max(1).max()))
    a = np.array(amps)
    return (float(a.std() / max(a.mean(), 1e-9)) if len(a) > 5 else 0.0), len(a)


FX = load("plsv1591")
d, sh = f1(FX)
_need(d > 15 and sh > 0.5, "F1 flash streaks across the width: %d births in 60 frames, %.0f %% gone within 7 frames" % (d, sh * 100))
cv, n = f2(FX)
_need(cv > 0.15 and n >= 10, "F2 a long line flickers frame to frame (cv %.2f over %d frames)" % (cv, n))

if NODE:
    tmpd = tempfile.mkdtemp(prefix="pls1591js_")
    try:
        shutil.copy(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), tmpd)
        st = dict(FX.F_DEFAULTS, scratches=1.0, dust=0.4, weave=0.4, pattern_seed=11, intermittency=0.5, scratch_light=0.3)
        frames = [0, 3, 9, 17, 29, 44, 61]
        src = np.random.default_rng(9).random((48, 64, 3))
        json.dump({"st": st, "frames": frames, "src": src.reshape(-1).tolist()}, open(os.path.join(tmpd, "c.json"), "w"))
        open(os.path.join(tmpd, "m.mjs"), "w").write(r"""
import fs from "node:fs";
const C = await import("./ph_fx_core.js");
const c = JSON.parse(fs.readFileSync("c.json", "utf8"));
fs.writeFileSync("o.json", JSON.stringify(c.frames.map((f) => Array.from(C.filmRender(c.src, 48, 64, c.st, f)))));
""")
        r = subprocess.run([NODE, "m.mjs"], cwd=tmpd, capture_output=True, text=True, timeout=600)
        _need(r.returncode == 0, "F3 the JS core runs in node (%s)" % r.stderr[-200:])
        if r.returncode == 0:
            o = json.load(open(os.path.join(tmpd, "o.json"))); bad = []
            for f, j in zip(frames, o):
                js = np.array(j, dtype=np.int64).reshape(48, 64, 4)[..., :3]
                py = (np.clip(FX.film_render(src, st, frame=f), 0, 1) * 255 + 0.5).astype(np.uint8).astype(np.int64)
                nd = int((np.abs(py - js).max(-1) > 0).sum())
                if nd:
                    bad.append((f, nd))
            _need(not bad, "F3 python == node with flash streaks and flicker (bad %s)" % bad)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
else:
    _need(False, "F3 node is needed for the parity check")

M1 = load("plsv1591m1", [("        kf = int(math.floor(sc * 10.0 + 0.5))", "        kf = 0")])
d1, _ = f1(M1)
_need(d1 <= 15, "M1 flash streaks removed -> F1 sees it (%d births)" % d1)
M2 = load("plsv1591m2", [("* (0.35 + 0.65 * _vnoise(f, 3, 7000 + key, seed))", "* 1.0")])
c2, _ = f2(M2)
_need(c2 <= 0.15, "M2 flicker removed -> F2 sees it (cv %.2f)" % c2)
print("[test_v1591_tramlines_measured] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
