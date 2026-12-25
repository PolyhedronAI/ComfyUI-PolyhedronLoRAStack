"""v1594: clip_line_width thins the overlay clip's running lines (Frank 13.12.: "die Laufstreifen ... muessten
duenner werden"; measured: clip B lines 3 px wide at 720 px, scaled up 1.87x onto 1344 px).

  L1  width 1 == v1593, bit-exact
  L2  width 0.5 halves the breadth of a soft line (FWHM ratio 0.4..0.6), its peak stays (within 5 %)
  L3  only the running lines thin: scuffs and dust are unchanged
  L4  width 0.3 still leaves a line (peak kept), sub-pixel narrowing does not wipe it out
  L6  a resized clip rings slightly below 0 / above 1: thinning gives no NaN and stays in 0..1
  L5  FX Film: clip_line_width appended after wear_blend (0.2..1, default 1), baseline, passed to the bank
  M1  the peak normalisation removed -> L2 red (the peak would sink)
"""
import importlib.util, os, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, patch=None):
    src = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
    for old, new in (patch or []):
        assert old in src, old
        src = src.replace(old, new, 1)
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(NODES, "ph_film_defects.py")
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


def fwhm(prof, p):
    half = prof[p] / 2.0
    l = r = p
    while l > 0 and prof[l - 1] > half:
        l -= 1
    while r < len(prof) - 1 and prof[r + 1] > half:
        r += 1
    # sub-pixel: linear edges
    lf = l - (prof[l] - half) / max(prof[l] - prof[l - 1], 1e-9) if l > 0 else l
    rf = r + (prof[r] - half) / max(prof[r] - prof[r + 1], 1e-9) if r < len(prof) - 1 else r
    return rf - lf


H, W = 64, 256
xs = np.arange(W, dtype=np.float32)


def track():
    t = np.zeros((H, W), np.float32)
    for cx, sig, a in ((60, 2.0, 0.8), (140, 3.0, 0.6), (200, 1.5, 0.9)):
        t += a * np.exp(-((xs - cx) ** 2) / (2 * sig * sig))[None, :]
    return np.clip(t, 0, 1)


tmp = tempfile.mkdtemp()
try:
    FD = load("plsv1594")
    t = track()
    # L2 / L4 on the function itself
    th = FD.thin_lines(t, 0.5)
    ok, peaks = True, True
    for cx in (60, 140, 200):
        r = fwhm(th[10], cx) / fwhm(t[10], cx)
        ok &= 0.4 <= r <= 0.6
        peaks &= abs(th[10, cx] - t[10, cx]) <= 0.05 * t[10, cx]
        print("    line at %d: FWHM %.2f -> %.2f (x%.2f)" % (cx, fwhm(t[10], cx), fwhm(th[10], cx), r))
    _need(ok, "L2 width 0.5 halves the breadth of each soft line")
    _need(peaks, "L2 each line keeps its peak")
    t3 = FD.thin_lines(t, 0.3)
    _need(all(t3[10, cx] > 0.95 * t[10, cx] for cx in (60, 140, 200)), "L4 width 0.3 keeps the lines (peaks)")
    _need(FD.thin_lines(t, 1.0) is t, "L1 thin_lines(width 1) returns the track untouched")
    ring = t.copy(); ring[:, 55:58] = -0.02; ring[:, 61] = 1.03
    tr = FD.thin_lines(ring, 0.5)
    _need(np.isfinite(tr).all() and tr.min() >= 0.0 and tr.max() <= 1.0, "L6 ringing input: no NaN, stays in 0..1")
    # L1 / L3 through apply_clip with a real bank
    frames = []
    for f in range(4):
        a = np.zeros((H, W, 3), np.float32)
        a[..., 0] = a[..., 1] = a[..., 2] = 0.0
        a[:, 60 + 3 * (f % 2):63 + 3 * (f % 2)] = 0.9
        for y in range(6, H, 14):
            a[y:y + 3, 100 + 5 * f:103 + 5 * f] = 0.9
        frames.append(a)
    bank = FD.build_clip(frames, os.path.join(tmp, "b"))
    grey = np.full((H, W, 3), 0.5, np.float32)
    _need(np.array_equal(FD.apply_clip(grey, bank, 0.8, 3, 1), FD.apply_clip(grey, bank, 0.8, 3, 1, line_width=1.0)),
          "L1 apply_clip with width 1 == default (v1593)")
    a_lines0 = FD.apply_clip(grey, bank, 0.8, 3, 1, lines=0.0)
    a_lines0_thin = FD.apply_clip(grey, bank, 0.8, 3, 1, lines=0.0, line_width=0.4)
    _need(np.array_equal(a_lines0, a_lines0_thin), "L3 scuffs and dust are not touched by the width")
    # L5
    fxn = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
    i1, i2 = fxn.find('"wear_blend": ('), fxn.find('"clip_line_width": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 1.0')
    _need(0 < i1 < i2, "L5 clip_line_width appended after wear_blend (0.2..1, default 1)")
    _need("clip_line_width=float(clip_line_width)" in fxn, "L5 passed to the bank")
    bl = [l for l in open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v414.txt"), encoding="utf-8").read().split("\n")
          if l.startswith("ULSFXFilm\t")]
    _need(bl and bl[0].endswith(",wear_blend,clip_line_width,profile_lines,profile_scratches,profile_specks_light,profile_specks_dark,profile_mix,damage,vary_by_seed,vary_seed,vary_amount"), "L5 widget baseline extended")   # AMENDED v1611: profile_* appended   # AMENDED v1697: damage and the three vary_* fields were appended after it (v1691)
    src = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
    _need("float(wear_strength), wear_blend, float(clip_line_width))" in src, "L5 FD.apply hands it to apply_clip")
    # M1
    M1 = load("plsv1594m1", [("    out[nz] = m[nz] * np.power(t[nz] / m[nz], p)", "    out[nz] = np.power(t[nz], p)")])
    tm = M1.thin_lines(t, 0.5)
    _need(not all(abs(tm[10, cx] - t[10, cx]) <= 0.05 * t[10, cx] for cx in (60, 140, 200)),
          "M1 peak normalisation removed -> L2 sees the peaks sink")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("[test_v1594_line_width] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
