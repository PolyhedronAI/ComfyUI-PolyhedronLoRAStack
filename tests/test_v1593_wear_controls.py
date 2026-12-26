"""v1593: wear_frequency / wear_strength / wear_blend on the overlay-clip playback (Frank 13.12.: "Haeufigkeit" and
"Staerke" of the imperfections as controls, with multiply or another automatic blend).

A synthetic clip bank (lines at fixed columns in every frame, dust dots, a slanted scuff) on a grey picture:

  W1  defaults (1, 1, auto) == the v1592 formula, bit-exact
  W2  strength scales the lift linearly (0.5 -> half the lift over a dark ground, within 2 %)
  W3  frequency 0.2: over 120 frames most frames show no or one line, a line that shows stays for >= 12 frames
      and fades in / out (no jump from 0 to full in one frame); frequency 0 = untouched
  W4  frequency thins the one-frame tracks (dust share ~ frequency, +-0.12)
  W5  blends: light lifts the dust too, dark darkens the lines, soft light leaves mid-grey nearly alone where
      nothing is and moves less than auto
  W6  the same seed and frame give the same picture; another seed gives other bands
  W7  FX Film: three widgets appended after clip_dust, baseline, passed to the bank, one source of the choices
  M1  band epochs removed (on every frame drawn anew) -> W3 red;  M2 strength ignored -> W2 red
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


H, W, N = 96, 384, 8
COLS = list(range(12, W, 24))                      # 16 lines, one per 24 px


def frame(f):
    a = np.zeros((H, W, 3), np.float32)
    for x in COLS:                                 # jumping 3 px frame to frame: not mistaken for a film edge
        a[:, x + 3 * (f % 2):x + 2 + 3 * (f % 2)] = 0.9
    for y in range(8, H, 16):
        for x in range(6, W, 20):
            a[y:y + 3, x + (f % 3):x + 3 + (f % 3)] = 0.9
    for t in range(80):
        a[60 + int(t * 0.3), 100 + t] = 0.8
    return a


def v1592(x, bank, amount, seed, f, lines=1.0, scuffs=1.0, dust=1.0):
    c = FD.clip_cover(FD.clip_frame(bank, int(f) + int(seed)), *x.shape[:2])
    lt = np.clip(amount * (lines * c[..., 0] + scuffs * c[..., 1]), 0.0, 1.0)[..., None]
    dk = np.clip(amount * dust * c[..., 2], 0.0, 1.0)[..., None]
    x = 1.0 - (1.0 - x) * (1.0 - lt)
    return x * (1.0 - dk)


tmp = tempfile.mkdtemp()
try:
    FD = load("plsv1593")
    bank = FD.build_clip([frame(f) for f in range(N)], os.path.join(tmp, "b"), name="w")
    dark = np.full((H, W, 3), 0.05, np.float32)
    grey = np.full((H, W, 3), 0.5, np.float32)
    # W1
    same = all(np.array_equal(FD.apply_clip(grey, bank, 0.7, 5, f), v1592(grey, bank, 0.7, 5, f)) for f in range(4))
    _need(same, "W1 defaults (1, 1, auto) == v1592, bit-exact")
    # W2
    full = FD.apply_clip(dark, bank, 0.5, 5, 0) - dark
    half = FD.apply_clip(dark, bank, 0.5, 5, 0, strength=0.5) - dark
    r = half[full > 0.01].sum() / max(full[full > 0.01].sum(), 1e-9)
    _need(abs(r - 0.5) < 0.01, "W2 strength 0.5 -> half the lift (%.3f)" % r)

    # W3: the band weights over time (the mechanism), then one integration probe
    def w3(mod):
        cx = ((np.arange(mod.WEAR_BANDS) + 0.5) * 1344 / mod.WEAR_BANDS).astype(int)
        P = np.array([mod.wear_band_weights(1344, f, 5, 0.2)[cx] for f in range(240)])
        on = P > 0.05
        runs = []
        for k in range(P.shape[1]):
            r = 0
            for f in range(240):
                if on[f, k]:
                    r += 1
                elif r:
                    runs.append(r); r = 0
        step = np.abs(np.diff(P, axis=0)).max()
        return on.mean(), runs, step
    share, runs, step = w3(FD)
    _need(0.1 < share < 0.3, "W3 frequency 0.2: ~a fifth of the bands showing (%.2f)" % share)
    _need(len(runs) > 0 and np.median(runs) >= 12, "W3 a showing band stays (median run %s frames)" % (np.median(runs) if runs else 0))
    _need(step <= 1.0 / FD.WEAR_FADE + 1e-6, "W3 bands fade in / out, no jump (largest step %.3f)" % step)
    bw = FD.wear_band_weights(W, 30, 5, 0.2)
    y = FD.apply_clip(dark, bank, 1.0, 5, 30, freq=0.2, scuffs=0.0, dust=0.0)
    y1 = FD.apply_clip(dark, bank, 1.0, 5, 30, scuffs=0.0, dust=0.0)
    zero, live = bw == 0.0, bw > 0.9
    _need(zero.any() and np.allclose(y[:, zero], dark[:, zero], atol=1e-6) and
          np.allclose(y[:, live], y1[:, live], atol=0.12),
          "W3 a line under a band that is off is gone, under a band that is on it stays")
    _need(np.array_equal(FD.apply_clip(grey, bank, 0.7, 5, 3, freq=0.0), grey), "W3 frequency 0 leaves the picture untouched")
    # W4
    d1 = (FD.apply_clip(grey, bank, 1.0, 5, 2, lines=0, scuffs=0) < 0.45).mean()
    d3 = (FD.apply_clip(grey, bank, 1.0, 5, 2, lines=0, scuffs=0, freq=0.3) < 0.45).mean()
    _need(d1 > 0 and abs(d3 / d1 - 0.3) < 0.12, "W4 dust thinned with frequency (share %.2f at 0.3)" % (d3 / d1 if d1 else 0))
    # W5
    li = FD.apply_clip(grey, bank, 1.0, 5, 2, lines=0, scuffs=0, blend="light (screen)")
    _need(li.max() > 0.6 and li.min() >= 0.5, "W5 light: dust lifts instead of darkening")
    dk = FD.apply_clip(grey, bank, 1.0, 5, 2, dust=0, scuffs=0, blend="dark (multiply)")
    _need(dk.min() < 0.3 and dk.max() <= 0.5 + 1e-6, "W5 dark: lines darken")
    au = FD.apply_clip(grey, bank, 1.0, 5, 2)
    so = FD.apply_clip(grey, bank, 1.0, 5, 2, blend="soft light")
    _need(np.abs(so - grey).mean() < np.abs(au - grey).mean() and np.abs(so - grey).max() > 0.05,
          "W5 soft light moves less than auto but still marks")
    # W6
    a1 = FD.apply_clip(dark, bank, 1.0, 5, 40, freq=0.3); a2 = FD.apply_clip(dark, bank, 1.0, 5, 40, freq=0.3)
    bw5 = FD.wear_band_weights(W, 40, 5, 0.3); bw9 = FD.wear_band_weights(W, 40, 9, 0.3)
    _need(np.array_equal(a1, a2) and not np.array_equal(bw5, bw9), "W6 deterministic; another seed, other bands")
    # W7
    fxn = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
    idx = [fxn.find('"%s": (' % k) for k in ("clip_dust", "wear_frequency", "wear_strength", "wear_blend")]
    _need(0 < idx[0] < idx[1] < idx[2] < idx[3], "W7 wear_frequency / wear_strength / wear_blend appended after clip_dust")
    _need("wear_frequency=float(wear_frequency)" in fxn and "wear_blend=str(wear_blend)" in fxn, "W7 passed to the bank")
    _need('from . import ph_film_defects as _FD\n        return list(_FD.WEAR_BLENDS)' in fxn, "W7 one source of the blend choices")
    lit_fb = [l for l in fxn.split("\n") if l.strip().startswith('return ["auto (scratches light')]
    import ast
    _need(lit_fb and ast.literal_eval(lit_fb[0].strip()[len("return "):]) == FD.WEAR_BLENDS,
          "W7 the import fallback equals WEAR_BLENDS")
    bl = [l for l in open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v415.txt"), encoding="utf-8").read().split("\n")
          if l.startswith("ULSFXFilm\t")]
    _need(bl and bl[0].endswith(",clip_dust,wear_frequency,wear_strength,wear_blend,clip_line_width,profile_lines,profile_scratches,profile_specks_light,profile_specks_dark,profile_mix,damage,vary_by_seed,vary_seed,vary_amount"), "W7 widget baseline extended")   # AMENDED v1594   # AMENDED v1611: profile_* appended   # AMENDED v1697: damage and the three vary_* fields were appended after it (v1691)
    # M1 / M2
    M1 = load("plsv1593m1", [("    on = _h01(k * 977 + ep, 9, s) < freq", "    on = _h01(k * 977 + int(frame), 9, s) < freq")])
    _s1, r1, _st1 = w3(M1)
    _need(not r1 or np.median(r1) < 12, "M1 bands drawn anew every frame -> W3 sees it (median run %s)" % (np.median(r1) if r1 else 0))
    M2 = load("plsv1593m2", [("    a = amount * strength\n", "    a = amount\n")])
    bank2 = M2.load(os.path.join(tmp, "b"))
    h2 = M2.apply_clip(dark, bank2, 0.5, 5, 0, strength=0.5) - dark
    _need(abs(h2[full > 0.01].sum() / full[full > 0.01].sum() - 0.5) > 0.2, "M2 strength ignored -> W2 sees it")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("[test_v1593_wear_controls] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
