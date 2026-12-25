# -*- coding: utf-8 -*-
"""v1714: the window's edge -- no rectangle around a picture on a wall, and the same film twice.

Found 25.12. in Frank's colour fox: around the projected picture stood a faint rectangle, about 4 of 255 brighter than
the wall. The window's border has a tone (up to 0.04 for a projected one): it let the picture's rim shine through as far
as its box reached. And two runs of one film differed by up to 6 of 255 at the window's edge: the drawn window was kept
by quarter pixels, but drawn where the first frame of that quarter pixel happened to stand.

  E  a white and a dark picture on a wall: from its box to the wall no step above 1 of 255
  T  every other window keeps its tone
  R  the frames of a film are the same in any order, and from a gate that took a dead one's place in memory
  M  mutations
"""
import importlib, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
GT, R = importlib.import_module("ph_film_gate"), importlib.import_module("ph_film_recipe")
fails = []
W, H = 672, 384


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


GATES = [dict(GT.make(np.random.default_rng(s), "projected"), tone=0.04) for s in range(8)]


def edge():
    """the biggest step from one pixel to the next at the picture's box, of 255"""
    worst = 0.0
    for k, g in enumerate(GATES):
        for x in (1.0, 0.1):
            y = 255.0 * R.window(np.full((H, W, 3), x, np.float32), {"gates": [{"made": g}]}, 1.0, 5, k * 7)
            b = [int(round(v)) for v in GT.box(g, W, H, *GT.stand(g, k * 7, 5, 0))]
            for lo, hi, full, ax in ((b[1] - 18, b[1], H, 0), (b[3], b[3] + 18, H, 0), (b[0] - 18, b[0], W, 1), (b[2], b[2] + 18, W, 1)):
                lo, hi = max(lo, 0), min(hi, full)           # from the box outwards; past the frame there is no edge to see
                if hi - lo > 1:
                    v = np.take(y, range(lo, hi), axis=ax)
                    worst = max(worst, float(np.abs(np.diff(v, axis=ax)).max()))
    return worst


e = edge()
ok("E  no rectangle around the picture on a wall", e < 1.0, "biggest step %.2f of 255" % e)
g0 = GT.make(np.random.default_rng(3), "rounded gate")
ok("T  every other window keeps its tone", GT.tone_of(g0) == g0["tone"] and abs(float(GT.draw(dict(g0, tone=0.1), W, H)[0, 0]) - 0.1) < 0.02 and GT.tone_of(GATES[0]) == 0.0)


def repeat():
    x = np.full((H, W, 3), 0.8, np.float32)
    off = 0.0
    for g in (g0, GATES[1]):
        GT._drawn.clear()
        a = {f: GT.lay(x, g, 1.0, 9, f) for f in range(90)}
        GT._drawn.clear()
        for f in reversed(range(90)):
            off = max(off, float(np.abs(GT.lay(x, g, 1.0, 9, f) - a[f]).max()))
    return off


r = repeat()
ok("R1 the same film in any order of its frames", r == 0.0, r)


def stranger():
    """the kept window belongs to another gate at the same address"""
    x = np.full((H, W, 3), 0.8, np.float32)
    GT._drawn.clear()
    want = GT.lay(x, g0, 1.0, 9, 0)
    for k in list(GT._drawn):
        GT._drawn[k] = (GATES[0], np.zeros((H, W), np.float32))
    return float(np.abs(GT.lay(x, g0, 1.0, 9, 0) - want).max())


ok("R2 a kept window is only used for its own gate", stranger() == 0.0)

keep = GT.tone_of
GT.tone_of = lambda g: float(g["tone"])
GT._drawn.clear()
ok("M1 a border that lets the picture through is caught", edge() > 2.0)
GT.tone_of = keep
SRC = open(os.path.join(ROOT, "nodes", "ph_film_gate.py"), encoding="utf-8").read()
old = "draw(g, W, H, qx / (4.0 * W), qy / (4.0 * H))"
assert SRC.count(old) == 1
keep = GT
GT = type(sys)("mut_gate")
GT.__file__ = keep.__file__
exec(compile(SRC.replace(old, "draw(g, W, H, dx, dy)"), "mut_gate", "exec"), GT.__dict__)
ok("M2 a window drawn wherever the first frame stood is caught", repeat() > 0.0)
GT = keep
print("FAILED: %s" % fails if fails else "PASS")
sys.exit(1 if fails else 0)
