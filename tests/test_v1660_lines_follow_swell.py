"""v1660: running lines come back where the reel is bad -- measured on alb_vdbk0307 with a line tracker.

alb_vdbk0307 (no doubled frames, 15.6 lines a frame): the ink of its running lines follows itself 0.86 from frame to
frame and 0.32 six frames on; a line stays away 11 frames (median); a single line goes hard on and off and its
strength is new in every frame. v1659 at "badly scratched": 0.68, 0.01, 15 frames.

  L1  a running line's time away is shorter where the swell is high (gaps against the swell at their place: the
      correlation is clearly negative), and every line keeps its number of frames
  L2  the ink of the lines of a film made fresh ("badly scratched", one seed, 360 frames) follows itself six frames
      on by at least 0.15 (v1659: about 0)
  L3  time "even" stays the film of v1647 (no swell, nothing changed): guarded by test_v1648 T4
  M   mutation: LINE_SWELL 0 -> L1 and L2 red
"""
import importlib.util, json, os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
import ph_userdata as UD
UD.user_root = lambda: tempfile.mkdtemp(prefix="pls1660_")
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(patch=()):
    src = open(os.path.join(NODES, "ph_film_recipe.py"), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("ph_film_recipe", loader=None))
    m.__file__ = os.path.join(NODES, "ph_film_recipe.py")
    sys.modules["ph_film_recipe"] = m
    exec(compile(src, "ph_film_recipe", "exec"), m.__dict__)
    return m


SEED = 2094697661


def film(RC, W=320, H=180):
    b = RC.bank_of(text=json.dumps({"v": 2, "picks": [], "level": "badly scratched", "seed": SEED, "fresh": True}))
    return RC.world(b, 1440, SEED, W, H, 1.0)


def l1(RC):
    wd = film(RC)
    by = {}
    for e in wd.events:
        if e["kind"] == "line" and "place" in e:
            by.setdefault(e["place"], []).append(e)
    gaps, sw, ok = [], [], True
    for evs in by.values():
        evs.sort(key=lambda e: e["t"])
        for a, b in zip(evs, evs[1:]):
            g = b["t"] - (a["t"] + a["n"])
            if 0 < g < 400:
                gaps.append(np.log(g)); sw.append(np.log(wd.swell[(a["t"] + a["n"]) % wd.n]))
    r = float(np.corrcoef(gaps, sw)[0, 1]) if len(gaps) > 20 else 0.0
    _need(r < -0.3, "L1 a line stays away shorter where the reel is bad (log gap against log swell: %.2f, %d gaps)" % (r, len(gaps)))
    plain = RC.bank_of(text=json.dumps({"v": 2, "picks": [], "level": "badly scratched", "seed": SEED, "fresh": True, "time": "even"}))
    ev = RC.world(plain, 1440, SEED, 320, 180, 1.0)
    tot = lambda w: sum(e["n"] for e in w.events if e["kind"] == "line")
    _need(tot(wd) == tot(ev) > 0, "L1 every line keeps its frames (%d line frames, as with time even)" % tot(wd))


def l2(RC):
    import cv2
    wd = film(RC)
    wd.events = [e for e in wd.events if e["kind"] == "line"]
    wd._made = {}
    li = []
    for lt, dk in wd.layers(0, 360):
        f = (1 - 0.65 * (1 - lt)) * (1 - dk)
        li.append(float(np.abs(f - cv2.blur(f, (15, 1))).mean(0).sum()))
    li = np.array(li)
    c6 = float(np.corrcoef(li[:-6], li[6:])[0, 1])
    _need(c6 >= 0.15, "L2 the lines' ink six frames on: %.2f (alb_vdbk0307 0.32, v1659 about 0)" % c6)


RC = load()
_need(RC.LINE_SWELL == 2.5, "L0 LINE_SWELL 2.5 (measured)")
l1(RC)
l2(RC)
base = list(_fails)
QUIET[0] = True
_fails.clear()
try:
    M = load([("LINE_SWELL = 2.5 ", "LINE_SWELL = 0.0 ")])
    l1(M); l2(M)
except Exception as e:
    _fails.append("raised %s" % e)
print(("  ok    " if len(_fails) >= 2 else "  FAIL  ") + "M LINE_SWELL 0 -> L1 and L2 red (%d red)" % len(_fails))
if len(_fails) < 2:
    base.append("M")
load()
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1660_lines_follow_swell")
sys.exit(1 if base else 0)
