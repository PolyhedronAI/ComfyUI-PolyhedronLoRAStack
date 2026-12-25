"""v1611: FX Film plays a measured profile (P1) and every layer can be laid on light or dark.

  K1  the drawing as measured is untouched: no polarity given = the clip's own (lines, scratches, light dust light;
      dark dust dark), and frames() is the light layer less the dark one
  K2  a picture only gets lighter with every layer light, only darker with every layer dark
  K3  mixed lays some marks light and some dark
  K4  the light/dark choice leaves the marks where they are (same marks, auto and all dark)
  K5  playing frame 5 after 0..4 gives the same frame as starting at 5
  K6  FX Film: profiles in the defect_bank list, five profile_* widgets after clip_line_width, a profile handed
      to the bank renderer; load_profile refuses a file that is no profile
  M1  the light/dark choice ignored in the drawing (all into the light layer) -> K2 red
  M2  the player never restarts (always the next frame) -> K5 red
"""
import importlib.util, json, os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, fn, patch=None, extra=None):
    src = open(os.path.join(NODES, fn), encoding="utf-8").read()
    for old, new in (patch or []):
        assert old in src, old
        src = src.replace(old, new, 1)
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(NODES, fn)
    mod.__dict__.update(extra or {})
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)

FP = load("plsv1611", "ph_film_profile.py")
prof, _ = FP.measure(_ns["clip"](), name="synthetic")
prof["draw"] = dict(FP.DRAW_DEFAULT)
ALL = lambda v: {k: v for k in FP.LAYERS}


def frames(mod, light=None, n=6):
    return list(mod.World(prof, n, seed=4, width=240, height=135, light=light).layers(with_veil=False))


a0 = list(FP.World(prof, 6, seed=4, width=240, height=135).frames())
a1 = list(FP.World(prof, 6, seed=4, width=240, height=135, light=dict(FP.POLARITY_AUTO)).frames())
lay = list(FP.World(prof, 6, seed=4, width=240, height=135).layers())
_need(all(np.array_equal(x, y) for x, y in zip(a0, a1))
      and all(np.array_equal(x, np.clip(np.clip(l, 0, 1) - d, 0, 1).astype(np.float32)) for x, (l, d) in zip(a0, lay)),
      "K1 no polarity = the clip's own; frames() = light layer less dark layer")

FD = load("plsv1611fd", "ph_film_defects.py", extra={"_fp": None})
FD._fp = lambda: FP
grey = np.full((135, 240, 3), 0.5, np.float32)


def play(fd, pol, f=0, mix=0.5):
    fd._PLAY.clear()
    return fd.apply_profile(grey, prof, 1.0, 4, f, pol, mix)


lt = [play(FD, ALL("light"), f) for f in range(3)]
dk = [play(FD, ALL("dark"), f) for f in range(3)]
_need(all(x.min() >= 0.5 - 1e-6 for x in lt) and any(x.max() > 0.55 for x in lt)
      and all(x.max() <= 0.5 + 1e-6 for x in dk) and any(x.min() < 0.45 for x in dk),
      "K2 all light only lifts (max %.2f), all dark only presses (min %.2f)" % (max(x.max() for x in lt), min(x.min() for x in dk)))
mx = [play(FD, ALL("mixed"), f, 0.5) for f in range(3)]
_need(any(x.max() > 0.55 for x in mx) and any(x.min() < 0.45 for x in mx), "K3 mixed lays marks both ways")
au, ad = frames(FP), frames(FP, ALL(0.0))
_need(all(np.array_equal((l1 + d1) > 0, (l2 + d2) > 0) for (l1, d1), (l2, d2) in zip(au, ad)),
      "K4 the same marks, auto and all dark")


def in_order(fd):
    fd._PLAY.clear()
    for f in range(5):
        fd.apply_profile(grey, prof, 1.0, 4, f, None)
    seq = fd.apply_profile(grey, prof, 1.0, 4, 5, None)
    fd._PLAY.clear()
    return seq, fd.apply_profile(grey, prof, 1.0, 4, 5, None)


s5, f5 = in_order(FD)
_need(np.array_equal(s5, f5), "K5 frame 5 after 0..4 = frame 5 started cold")
FX = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
UD = open(os.path.join(NODES, "ph_userdata.py"), encoding="utf-8").read()
order = [l for l in open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v414.txt"), encoding="utf-8").read().split("\n")
         if l.startswith("ULSFXFilm\t")]
tmp = tempfile.mkdtemp(prefix="pls1611_")
bad = os.path.join(tmp, "x.json")
open(bad, "w").write(json.dumps({"kind": "something else"}))
try:
    FD.load_profile(bad)
    refused = False
except ValueError:
    refused = True
good = os.path.join(tmp, "p.json")
open(good, "w").write(json.dumps(prof))
_need('["profile: " + n for n in _UD.defect_profile_names()]' in FX and "def defect_profile_names" in UD
      and order and order[0].endswith(",clip_line_width,profile_lines,profile_scratches,profile_specks_light,profile_specks_dark,profile_mix,damage,vary_by_seed,vary_seed,vary_amount")   # AMENDED v1697: damage and the three vary_* fields were appended after it (v1691)
      and "profile_polarity=pol" in FX and refused and FD.load_profile(good)["profile"]["kind"] == FP.PROFILE_KIND,
      "K6 profiles listed, widgets appended, handed on, a wrong file refused")

M1 = load("plsv1611m1", "ph_film_profile.py", [("self._line(dmg if tr[\"lit\"] else dark, tr, t)", "self._line(dmg, tr, t)"),
                                               ("self._draw_scratch(dmg if s[\"lit\"] else dark, s)", "self._draw_scratch(dmg, s)"),
                                               ("self._draw_speck(dmg if s[\"lit\"] else dark, s)", "self._draw_speck(dmg, s)")])
FD._fp = lambda: M1
m1 = [play(FD, ALL("dark"), f) for f in range(3)]
_need(any(x.max() > 0.5 + 1e-6 for x in m1), "M1 choice ignored -> all dark still lifts (K2 would fail)")
FD._fp = lambda: FP
M2 = load("plsv1611m2", "ph_film_defects.py", [("    if ent[\"next\"] != f:\n", "    if ent[\"gen\"] is None:\n")])
M2._fp = lambda: FP
M2._PLAY.clear()
for f in (0, 1, 2):
    M2.apply_profile(grey, prof, 1.0, 4, f, None)
jump = M2.apply_profile(grey, prof, 1.0, 4, 0, None)       # asks frame 0 again, gets frame 3
M2._PLAY.clear()
cold0 = M2.apply_profile(grey, prof, 1.0, 4, 0, None)
_need(not np.array_equal(jump, cold0), "M2 never restarting -> asking frame 0 again gives another frame (K5 would fail)")
print("[test_v1611_profile_playback] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
