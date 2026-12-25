"""v1592: a defect bank from an overlay clip (damage on black, frame by frame) -- filtered, sorted, played.

A synthetic overlay stands in for Frank's clips (Vecteezy / social-media scratch clips, md5 + origin only, never in the
repo): a perforation strip at both sides that stays put, a slow haze, one vertical tramline, one slanted scuff, a few
dots of dust -- moving from frame to frame.

  C1  the perforation strip is found and cut off (bank narrower than the clip, no strip left in the frames)
  C2  the tramline lands in R, the slanted scuff in G, the dust dots in B (each mostly in its own track)
  C3  the haze is gone (an empty region of the clip stays black in all three tracks)
  C4  played frame by frame: frame f and f+1 differ, frame f + n == frame f (the clip loops), seed shifts the start
  C5  the switches: clip_lines 0 removes the tramline, clip_dust 0 removes the darkening, defects 0 = untouched
  C6  a portrait clip on a landscape picture keeps its aspect (a 2 px line stays thin, not stretched)
  C7  an old bank (sprites, no clip) stays bit-exact through apply with the new arguments
  C8  FX Film: clip_lines / clip_scuffs / clip_dust appended after gate_hair, in the widget baseline, passed to apply
  C9  Defect Bank: the kind "overlay clip" asks for save_as and frames
  M1  edge detection off -> C1 red;  M2 the vertical opening off -> C2 red
"""
import importlib.util, json, os, re, shutil, sys, tempfile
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


H, W, N = 180, 320, 12
LINE_X, DOTS = 150, [(40, 100), (130, 230), (90, 260)]


def overlay(f):
    a = np.zeros((H, W), np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    a += 0.18 * np.exp(-((xx - 160 - 6 * f) ** 2) / (2 * 70.0 ** 2))          # slow haze
    for x0 in (8, W - 20):                                                      # perforation holes, fixed
        for y0 in range(4, H, 18):
            a[y0:y0 + 9, x0:x0 + 10] = 0.9
    a[:, LINE_X + (f % 2):LINE_X + 2 + (f % 2)] += 0.7                           # tramline
    for t in range(60):                                                         # slanted scuff
        y, x = 120 + int(t * 0.35) - f, 60 + t
        a[y, x] += 0.6
    for (y, x) in DOTS:                                                         # dust
        a[y + f % 3:y + 3 + f % 3, x:x + 3] += 0.8
    return np.repeat(np.clip(a, 0, 1)[..., None], 3, -1)


tmp = tempfile.mkdtemp()
try:
    FD = load("plsv1592")
    frames = [overlay(f) for f in range(N)]
    bank = FD.build_clip(frames, os.path.join(tmp, "b1"), name="synthetic")
    cl = bank["clip"]
    c0 = FD.clip_frame(bank, 0)
    # C1
    _need(cl["width"] < W - 30 and cl["edge_columns"] >= 30, "C1 perforation strip cut (bank %d of %d px, %d cut)"
          % (cl["width"], W, cl["edge_columns"]))
    _need(float(np.max([FD.clip_frame(bank, i)[:, :3].max() for i in range(N)])) < 0.2,
          "C1 no strip left at the left border of the frames")
    # locate the tramline in the bank frame by the strongest column of R
    R, G, B = c0[..., 0], c0[..., 1], c0[..., 2]
    lc = int(np.argmax(R.sum(0)))
    rs = R.sum(); gs = G.sum(); bs = B.sum()
    line_r = R[:, lc - 3:lc + 4].sum() / max(rs, 1e-6)
    _need(line_r > 0.7, "C2 the tramline sits in R (%.2f of R in its columns)" % line_r)
    sc = G[100:150].sum() / max(gs, 1e-6)
    _need(sc > 0.6 and G[:, lc - 1:lc + 2].sum() < 0.2 * R[:, lc - 1:lc + 2].sum(),
          "C2 the slanted scuff sits in G (%.2f of G in its rows), not the tramline" % sc)
    dot_b = sum(B[y - 2:y + 6, :].sum() for (y, _x) in DOTS) / max(bs, 1e-6)
    _need(dot_b > 0.6 and bs > 0.5, "C2 the dust sits in B (%.2f of B at the dots, B sum %.1f)" % (dot_b, bs))
    # C3: rows 150..175 around the haze's centre, away from line / scuff / dots
    empty = c0[150:176, 10:lc - 8].max()
    _need(empty < 0.05, "C3 haze removed (empty region max %.3f)" % empty)
    # C4
    base = np.full((90, 160, 3), 0.4, np.float32)
    a0 = FD.apply_clip(base, bank, 0.8, 0, 0); a1 = FD.apply_clip(base, bank, 0.8, 0, 1)
    an = FD.apply_clip(base, bank, 0.8, 0, N); as1 = FD.apply_clip(base, bank, 0.8, 1, 0)
    _need(np.abs(a0 - a1).max() > 0.05, "C4 frame f and f+1 differ")
    _need(np.array_equal(a0, an), "C4 frame f + n == frame f (the clip loops)")
    _need(np.array_equal(as1, a1), "C4 seed shifts the start of the clip")
    # C5
    nl = FD.apply_clip(base, bank, 0.8, 0, 0, lines=0.0)
    lcol = int(round(lc * 160.0 / cl["width"]))
    _need(nl[:, lcol - 2:lcol + 3].max() < a0[:, lcol - 2:lcol + 3].max() - 0.2, "C5 clip_lines 0 removes the tramline")
    nd = FD.apply_clip(base, bank, 0.8, 0, 0, dust=0.0)
    _need(a0.min() < 0.35 and nd.min() >= 0.4 - 1e-6, "C5 clip_dust 0 removes the darkening (%.3f -> %.3f)"
          % (a0.min(), nd.min()))
    _need(np.array_equal(FD.apply_clip(base, bank, 0.0, 0, 0), base), "C5 defects 0 leaves the picture untouched")
    # C6 portrait clip
    pf = np.zeros((320, 180, 3), np.float32); pf[:, 90:92] = 0.9
    pb = FD.build_clip([pf, pf], os.path.join(tmp, "b2"))
    out = FD.apply_clip(np.zeros((90, 160, 3), np.float32), pb, 1.0, 0, 0)
    width = int((out[45, :, 0] > 0.3).sum())
    _need(1 <= width <= 3, "C6 portrait clip on landscape keeps a thin line thin (%d px)" % width)
    # C7 old bank regression
    rng = np.random.RandomState(4)
    old = {"kind": FD.BANK_KIND, "version": 1, "scan_width": 1280, "gates": [], "sprites": []}
    pic = rng.rand(48, 64, 3).astype(np.float32)
    r1 = FD.apply(pic, old, 0.6, 0.0, 3, 7)
    r2 = FD.apply(pic, old, 0.6, 0.0, 3, 7, clip_lines=0.0, clip_scuffs=2.0, clip_dust=0.0)
    _need(np.array_equal(r1, r2), "C7 a bank without clip ignores the clip arguments (bit-exact)")
    src = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
    _need("if bank.get(\"clip\") and defects > 0.0:" in src, "C7 the clip step only runs for a clip bank")
    # C8
    fxn = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
    i_gh, i_cl = fxn.find('"gate_hair": ("FLOAT"'), fxn.find('"clip_lines": ("FLOAT"')
    i_cs, i_cd = fxn.find('"clip_scuffs": ("FLOAT"'), fxn.find('"clip_dust": ("FLOAT"')
    _need(0 < i_gh < i_cl < i_cs < i_cd, "C8 clip_lines / clip_scuffs / clip_dust appended after gate_hair")
    _need("clip_lines=float(clip_lines), clip_scuffs=float(clip_scuffs)" in fxn and "clip_dust=float(clip_dust)" in fxn,
          "C8 FX Film passes the three to the bank")
    bl = [l for l in open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v413.txt"), encoding="utf-8").read().split("\n")
          if l.startswith("ULSFXFilm\t")]
    _need(bl and bl[0].endswith(",gate_hair,clip_lines,clip_scuffs,clip_dust,wear_frequency,wear_strength,wear_blend,clip_line_width,profile_lines,profile_scratches,profile_specks_light,profile_specks_dark,profile_mix,damage,vary_by_seed,vary_seed,vary_amount"), "C8 widget baseline extended")   # AMENDED v1593   # AMENDED v1611: profile_* appended   # AMENDED v1697: damage and the three vary_* fields were appended after it (v1691)
    # C9
    _need(any(k.startswith("overlay clip") for k in FD.KINDS), "C9 Defect Bank offers the kind overlay clip")
    _need("give it a name in save_as" in src and "connect the clip's frames" in src, "C9 it asks for save_as and frames")
    # M1 / M2
    M1 = load("plsv1592m1", [("    bad = side & (g > max(0.02, 4.0 * float(np.median(g))))",
                              "    bad = side & (g > 99.0)")])
    b1 = M1.build_clip(frames, os.path.join(tmp, "m1"))
    _need(b1["clip"]["width"] == W, "M1 edge detection off -> C1 sees the full width")
    M2 = load("plsv1592m2", [("    lines = _slide(_slide(T, 15, 0, np.minimum), 15, 0, np.maximum)",
                              "    lines = T * 0.0")])
    b2 = M2.build_clip(frames, os.path.join(tmp, "m2"))
    _need(M2.clip_frame(b2, 0)[..., 0].sum() < 1e-6, "M2 vertical opening off -> no tramline in R (C2 would fail)")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("[test_v1592_overlay_clip_bank] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
