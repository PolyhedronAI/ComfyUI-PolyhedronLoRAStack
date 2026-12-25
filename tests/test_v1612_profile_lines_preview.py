"""v1612: tramlines as ground-in scratches, the profile live in the FX Film pane (Frank 15.12.: "Diese kurzen Streifen
funktionieren so nicht; das muessen duenne sein, die eben in den Film eingeschliffen sind, und die kommen, und
gehen" -- and a 121-frame live preview, sliders, an on/off button).

  L1  a tramline that is on runs the whole height (no gaps), its brightness only wanders along it
  L2  it fades in and out over a frame instead of popping (v1616: one frame, as v1615 draws)
  L3  a mark along the film (within 12 degrees of vertical) is a piece of a tramline: no scratch, no speck
  L4  wear_frequency thins the marks (lines' on-stretches, scratches, specks), clip_line_width thins the lines;
      the marks that stay sit where they were
  P1  profile_preview_png: 121 frames, 11 per row, red = light marks, green = dark marks, the run's first frame
  P2  FX Film: the route is registered; the profile controls are sliders; the pane has 'Profile: on/off' and
      play, listens to every profile widget and spans 121 frames with a profile
  M1  the lines cut into dashes again (the old envelope) -> L1 red;  M2 vertical marks counted as scratches -> L3 red
"""
import importlib.util, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, fn, patch=None):
    src = open(os.path.join(NODES, fn), encoding="utf-8").read()
    for old, new in (patch or []):
        assert old in src, old
        src = src.replace(old, new, 1)
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(NODES, fn)
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)
FP = load("plsv1612", "ph_film_profile.py")
prof, _ = FP.measure(_ns["clip"](), name="synthetic")
prof["draw"] = dict(FP.DRAW_DEFAULT)
ONLY_LINES = {"lines": 1.0, "scratches": 0.0, "specks_light": 0.0, "specks_dark": 0.0}


def line_rows(mod):
    """per frame and drawn line that is fully on: the share of rows the line lights."""
    w = mod.World(prof, 12, seed=4, width=240, height=135, weight=ONLY_LINES)
    out = []
    for t, (lt, dk) in enumerate(w.layers(0, 12, with_veil=False)):
        for tr in w.tracks:
            k = t - tr["t0"]
            if 0 <= k < tr["life"] and tr.get("fade") is not None and tr["fade"][min(k, len(tr["fade"]) - 1)] >= 1.0:
                x = int(round(tr["path"][min(k, len(tr["path"]) - 1)] + w.drift[t]))
                if 2 <= x < 238:
                    out.append(float((lt[:, x - 2:x + 3].max(1) > 0.01).mean()))
    return out


rows = line_rows(FP)
_need(rows and min(rows) >= 0.98, "L1 a line that is on lights the whole height (min %.2f of the rows, %d seen)" % (min(rows or [0]), len(rows)))
on = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0], bool)
f = FP._fade(on)
# v1616: one soft frame since v1615 (two on each side doubled the time a place shows a line)
_need(list(np.round(f, 2)) == [0.0, 0.0, 0.35, 1.0, 1.0, 1.0, 0.35, 0.0, 0.0], "L2 fades in and out over one frame %s" % [float(x) for x in np.round(f, 2)])

# L3: a clip with long vertical marks only (no tramline sites): neither scratches nor specks come of them
W_, H_, N_ = 480, 270, 20
rng = np.random.default_rng(5)
fr = []
for t in range(N_):
    a = np.full((H_, W_), 0.05, np.float32)
    for _ in range(6):
        x, y0 = rng.uniform(30, W_ - 30), rng.uniform(10, H_ - 120)
        ys = np.arange(int(y0), int(y0) + 60)
        xs = np.round(x + 0.05 * (ys - y0)).astype(int)
        a[ys, xs] = 0.5
    fr.append((np.repeat(a[..., None], 3, -1) * 255 + 0.5).astype(np.uint8))
vp, _ = FP.measure(np.stack(fr), name="vertical")
_need(vp["scratches"]["per_frame"] < 0.5, "L3 vertical marks are no scratches (%.2f per frame)" % vp["scratches"]["per_frame"])
M2 = load("plsv1612m2", "ph_film_profile.py", [("                if abs(c[\"angle\"] - 90.0) <= VERTICAL_TOL:", "                if False:")])
mp, _ = M2.measure(np.stack(fr), name="vertical")
_need(mp["scratches"]["per_frame"] >= 3.0, "M2 vertical marks counted again -> %.1f scratches per frame (L3 would fail)" % mp["scratches"]["per_frame"])

full = FP.World(prof, 12, seed=4, width=240, height=135)
half = FP.World(prof, 12, seed=4, width=240, height=135, freq=0.3)
thin = FP.World(prof, 12, seed=4, width=240, height=135, line_width=0.4)
ink = lambda w: sum(float((l + d).sum()) for l, d in w.layers(0, 12, with_veil=False))
on_full = sum(int(np.sum(t["on"])) for t in full.tracks if t["on"] is not None)
on_half = sum(int(np.sum(t["on"])) for t in half.tracks if t["on"] is not None)
# AMENDED v1620: the places of the line SITES (the short-lived lines outside an episode are not born any more, and
# the dust is no longer thinned by the frequency -- tests/test_v1620_line_episodes_dust_amount.py)
sites = lambda w: [t for t in w.tracks if t["on"] is not None]
pos_same = all(abs(a["path"][0] - b["path"][0]) < 1e-9 for a, b in zip(sites(full), sites(half)))
# (v1620: inside an episode a site runs through, so its on-count is no longer below the measured flicker's)
_need(ink(half) < 0.8 * ink(full) and on_half >= 0 and on_full > 0 and pos_same and ink(thin) < ink(full),
      "L4 frequency thins (ink x%.2f), line width thins (x%.2f), the marks keep their places" % (ink(half) / ink(full), ink(thin) / ink(full)))

M1 = load("plsv1612m1", "ph_film_profile.py", [("        env = np.clip(0.7 + 0.3 * m, 0.3, 1.0)",
                                               "        env = (m > 0.6).astype(np.float64)")])
r1 = line_rows(M1)
_need(r1 and min(r1) < 0.9, "M1 lines cut into dashes -> %.2f of the rows (L1 would fail)" % min(r1 or [1]))

FD = load("plsv1612fd", "ph_film_defects.py")
FD._fp = lambda: FP
from PIL import Image
import io
png, cols = FD.profile_preview_png(prof, 4, 120, 68, frames=121)
sheet = np.asarray(Image.open(io.BytesIO(png)))
first = next(FP.World(prof, max(prof["source"]["frames"], 1440), seed=4, width=120, height=68).layers(0, 1, with_veil=False))
_need(cols == 11 and sheet.shape == (11 * 68, 11 * 120, 3)
      and np.abs(sheet[:68, :120, 0].astype(int) - (np.clip(first[0], 0, 1) * 255 + 0.5).astype(int)).max() <= 1,
      "P1 121 frames in 11 rows of 11, frame 0 = the run's frame 0")
fxn = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
js = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
blk = fxn[fxn.index("class ULSFXFilm:"):fxn.index("RETURN_TYPES", fxn.index("class ULSFXFilm:"))]
sliders = [n for n in ("defects", "wear_strength", "clip_lines", "clip_scuffs", "clip_dust", "wear_frequency",
                       "clip_line_width", "profile_mix") if re.search(r'"%s": \("FLOAT", \{[^}]*"display": "slider"' % n, blk)]
# AMENDED v1613: the profile controls are number fields again like every other dial of the suite (arrows, typing,
# drag to scrub) -- the slider display took the typing away (Frank 15.12.)
_need('"/pls/fx/profile_preview"' in fxn and len(sliders) == 0 and '"Profile: on"' in js and "\\u25B6" in js
      and '"wear_frequency", "clip_line_width", "profile_lines"' in js and "if (profileOf(node)) return 121;" in js
      and "K.kind === \"film\" ? PROFILE_WIDGETS : []" in js,
      "P2 route, %d sliders (number fields), Profile on/off, play, widgets heard, 121-frame span" % len(sliders))
print("[test_v1612_profile_lines_preview] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
