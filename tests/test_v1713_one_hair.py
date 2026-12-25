# -*- coding: utf-8 -*-
"""v1713: the hair in the gate -- one at a time, grown (a second bend), and on a wall part of the projected picture.

THE ASK (Frank, 25.12., both foxes, seed 2094697665): "the hairs are still not right ... a slightly diffuse hair looks
half all right in black and white, not in the colour film ... two hairs sticking at the same time is very unrealistic."
What was there: gate_hair 0.5, varied by the seed to 0.71, gave two; on the wall they were laid over everything (blacker
than the wall itself), razor sharp in a soft picture, and began at the lit edge -- cut off straight, in the open picture.

  O  one hair at most, at any gate_hair, with and without vary; more gate_hair = more often
  C  a second bend: the line crosses its own chord on most hairs (a bracket never does)
  W  on a wall: never darker than the wall without the projector's light; softer; its root lies where the light is gone
  F  FX Film's run: the wall's hair is laid in the window, once; every other window keeps the hair on top
  M  mutations
"""
import importlib, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
FX, GT, R = (importlib.import_module(m) for m in ("ph_fx_core", "ph_film_gate", "ph_film_recipe"))
SRC = open(os.path.join(ROOT, "nodes", "ph_fx_nodes.py"), encoding="utf-8").read()
S0 = 2094697661
fails = []


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


def pieces(m):
    """how many separate lines a mask holds"""
    on = m > 0.05
    seen, n = np.zeros_like(on), 0
    for y, x in zip(*np.nonzero(on)):
        if seen[y, x]:
            continue
        n += 1
        todo = [(y, x)]
        seen[y, x] = True
        while todo:
            a, b = todo.pop()
            for c in range(max(a - 2, 0), min(a + 3, on.shape[0])):
                for d in range(max(b - 2, 0), min(b + 3, on.shape[1])):
                    if on[c, d] and not seen[c, d]:
                        seen[c, d] = True
                        todo.append((c, d))
    return n


def share(gh, n=40):
    return float(np.mean([FX.gate_hair_mask(48, 64, gh, f, s).any() for s in range(n) for f in range(0, 1500, 50)]))


most = max(pieces(FX.gate_hair_mask(192, 336, gh, f, s, v)) for s in range(S0, S0 + 6) for gh in (0.5, 0.71, 1.0)
           for v in (None, (s, 1.0)) for f in range(0, 600, 30))
ok("O1 one hair at most", most == 1, most)
q = [share(g) for g in (0.0, 0.25, 0.5, 1.0)]
ok("O2 more gate_hair: more often", q[0] == 0 and q[0] < q[1] < q[2] < q[3] and 0.25 < q[2] < 0.45 and q[3] > 0.6, [round(x, 2) for x in q])


def bends():
    """share of hairs that lie on both sides of the straight line from root to tip"""
    n = both = 0
    for s in range(120):
        m = FX.gate_hair_mask(480, 640, 1.0, 40, s)
        ys, xs = np.nonzero(m > 0.3)
        if len(ys) < 60:
            continue
        H, W = m.shape
        edge = np.minimum(np.minimum(ys, H - 1 - ys), np.minimum(xs, W - 1 - xs))
        r = np.array([ys[edge == edge.min()].mean(), xs[edge == edge.min()].mean()])
        d = np.hypot(ys - r[0], xs - r[1])
        t = np.array([ys[d.argmax()], xs[d.argmax()]], float)
        u = (t - r) / np.hypot(*(t - r))
        side = (ys - r[0]) * u[1] - (xs - r[1]) * u[0]
        n += 1
        both += side.max() > 3.0 and side.min() < -3.0
    return both / float(max(n, 1)), n


b = bends()
ok("C  a second bend: most hairs lie on both sides of their chord", b[1] > 40 and b[0] > 0.5, "%.2f of %d" % b)

H, W = 384, 672
gp = GT.make(np.random.default_rng(7), "projected")
bank = R.bank_of(text='{"v": 2, "picks": [], "level": "worn print", "seed": 5, "fresh": true, "gate": "projected", "leak": "none", "slip": "none", "screen": "on a wall"}')
bank = dict(bank, gates=[{"made": gp}])
sf = [(s, f) for s in range(S0, S0 + 40) for f in range(0, 200, 40) if FX.gate_hair_mask(H, W, 1.0, f, s).max() > 0.3][:12]


def wall(s, f, x=0.6, hair=True):
    y = np.full((H, W, 3), x, np.float64)
    dark = np.full((H, W, 3), 0.08)                          # the room's veil on the wall
    m = FX.gate_hair_wall(H, W, 1.0, f, s, None, *R.window_box(bank, 1.0, W, H, s, f))
    return R.window(y + 0.08, bank, 1.0, s, f, 0, 0.0, (m, dark) if hair else None), R.window(dark, bank, 1.0, s, f, 0, 0.0), m


def on_wall():
    low = drop = 0.0
    for s, f in sf:
        a, w0, m = wall(s, f)
        n, _w, _m = wall(s, f, hair=False)
        low = max(low, float((w0 - a).max()))
        drop = max(drop, float((n - a).max()))
        if float((a - n).max()) > 1e-6:
            return False, "the hair adds light"
        a, w0, m = wall(s, f, 0.02)                          # ... nor in a dark scene, where there is hardly any light to take
        low = max(low, float((w0 - a).max()))
    return low < 1e-6 and drop > 0.1, "below the wall by %.1e, takes up to %.2f" % (low, drop)


ok("W1 never darker than the wall, and still seen", *on_wall())


def soft():
    a = [float(FX.gate_hair_mask(H, W, 1.0, f, s).max()) for s, f in sf]
    b = [float(FX.gate_hair_mask(H, W, 1.0, f, s, None, FX.HAIR_SOFT).max()) for s, f in sf]
    return np.median(b) < 0.8 * np.median(a), "deepest %.2f, on a wall %.2f" % (np.median(a), np.median(b))


ok("W2 softer and paler on a wall", *soft())


def root():
    """the light left in the window where the hair begins"""
    worst = 0.0
    for s, f in sf:
        _a, _w, m = wall(s, f)
        lit, rim = R.window_box(bank, 1.0, W, H, s, f)
        dx, dy = GT.stand(gp, f, s, 0)
        al = (GT.draw(gp, W, H, dx, dy) - gp["tone"]) / (1.0 - gp["tone"])
        worst = max(worst, float(al[m > 0.05].min()))
    return worst < 0.25, "%.2f of the light at most" % worst


ok("W3 its root lies where the light is nearly gone, not in the open picture", *root())
ok("F  FX Film lays the wall's hair in the window, once", SRC.count("gate_hair_wall(") == 1 and SRC.count("gate_hair_lay(") == 1 and "is not None:\n                    return y " in SRC and "rl, dm, hair)" in SRC)


def mut(name, attr, val, check):
    old = getattr(FX, attr)
    setattr(FX, attr, val)
    try:
        bad = not check()[0]
    finally:
        setattr(FX, attr, old)
    ok("M  %s is caught" % name, bad)


def film():
    """without a wall: how much darker than the picture beside it the hair is, over six greys"""
    d = []
    for s, f in sf:
        for x in (0.1, 0.5, 0.9):
            y = FX.gate_hair_lay(np.full((H, W, 3), x), 1.0, f, s)
            d.append(1.0 - float(y.min()) / x)
    return 0.12 < min(d) and max(d) < 0.42, "%.2f .. %.2f darker" % (min(d), max(d))


ok("P  v1717: soft and pale without a wall too", *film())
mut("the dark line of v1690 in black and white", "HAIR_SOFT", 1.0, film)
mut("full density without a wall", "HAIR_PALE", 1.0, film)
mut("a bracket", "HAIR_CURL", (0.0, 0.0), lambda: (bends()[0] > 0.5,))
mut("as sharp as on the film", "HAIR_SOFT", 1.0, soft)
mut("a root at the lit edge", "HAIR_WALL_ROOT", 0.0, root)
keep = R.window
R.window = lambda x, bank, g, s, f, lf=0, dmg=1.0, hair=None: keep(x, bank, g, s, f, lf, dmg) * (1.0 - (hair[0][..., None] if hair is not None else 0.0))
ok("M  a black hair over the wall is caught", not on_wall()[0])
R.window = keep
print("FAILED: %s" % fails if fails else "PASS")
sys.exit(1 if fails else 0)
