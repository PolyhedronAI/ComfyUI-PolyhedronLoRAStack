"""v1669: the perforation as a scan shows it, and specks with a shape.

  P1  the hole goes with the film: lay(film=0.2) moves the hole by a fifth of the height; where the recipe's
      picture has slipped, window() moves the hole as far (and leaves it alone where the film runs true)
  P2  every picture shows another hole: the hole's outline changes from picture to picture, its size hardly; the
      same picture and seed give the same hole
  P3  the light through the hole flickers by PERF_FLICKER and never leaves 0..1; it spills: just outside the hole
      the glow is the halo's strength (and the rim), a halo's reach further out it has fallen to about 1/e
  P4  what sits in the gate stays: inside the hole's light the dark marks of two pictures in a row are the same in
      most pairs, and they are other marks much later
  P5  windows without a perforation are untouched (lay = the picture times the window, to the bit); a perforation
      on one side works on that side only
  P6  the floor: a dense dust is a fine dust (FLOOR_DENSE), specks above FLOOR_SHAPED get a shape (the constants
      are there and used); "super 8 violet" takes its timing's floor again
  M   mutations: lay() dropping `film` -> P1 red; the hole seeded without the picture -> P2 red; the gate's dirt
      new in every picture -> P4 red
AMENDED v1683: the pinned line of the hole's seed counts a strip's holes a picture (one: the same numbers).
"""
import importlib.util, json, os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(patch=()):
    src = open(os.path.join(NODES, "ph_film_gate.py"), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("ph_film_gate_t", loader=None))
    m.__file__ = os.path.join(NODES, "ph_film_gate.py")
    exec(compile(src, "ph_film_gate_t", "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1669_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC
import ph_film_gate as GT0
SEED = 2094697661
W, H = 400, 300
S8 = GT0.make(np.random.default_rng([SEED, 1649]), "super 8")
cyo = lambda m: float((m.sum(1) * np.arange(m.shape[0])).sum() / max(m.sum(), 1e-6))


def p1(GT):
    x = np.full((H, W, 3), 0.3, np.float32)
    a = GT.perf_look(S8, W, H, 0.0, 0.0, SEED, 5, 0, 0.0)["hole"]; b = GT.perf_look(S8, W, H, 0.0, 0.0, SEED, 5, 0, 0.2)["hole"]
    _need(abs((cyo(b) - cyo(a)) / H - 0.2) < 0.01, "P1 the hole stands off with the film (%.3f of the height for 0.2)" % ((cyo(b) - cyo(a)) / H))
    hole = lambda y: cyo((y.mean(-1) > 0.75).astype(np.float32))
    y0, y1 = GT.lay(x, S8, 1.0, SEED, 5, 0, 0.0), GT.lay(x, S8, 1.0, SEED, 5, 0, 0.2)
    _need(abs((hole(y1) - hole(y0)) / H - 0.2) < 0.015, "P1 lay() lays it there")
    import ph_film_slip as SL
    real = sys.modules.get("ph_film_gate"); sys.modules["ph_film_gate"] = GT
    try:
        b = RC.bank_of(text=json.dumps({"v": 2, "picks": [], "level": "worn print", "seed": SEED, "fresh": True, "gate": "super 8", "leak": "none", "slip": 30}))
        eps, n = RC.slips(b, 1.0, SEED, 0)
        ep = [e for e in eps if not e["roll"]][0]
        f_on, f_off = ep["t"] + 1, (ep["t"] - 3) % n
        s = SL.shift(ep, f_on, n)
        yo, yf = RC.window(x, b, 1.0, SEED, f_on, 0), RC.window(x, b, 1.0, SEED, f_off, 0)
        want = (-s * (1 + SL.LINE)) % (1 + SL.LINE)
        got = ((hole(yo) - hole(yf)) / H) % (1 + SL.LINE)
        _need(any(SL.shift(e, f_off, n) is not None for e in eps) is False and min(abs(got - want), abs(got - want + 1 + SL.LINE), abs(got - want - 1 - SL.LINE)) < 0.03,
              "P1 where the picture has slipped by %.2f the hole stands off as far (%.2f, wanted %.2f)" % (s, got, want))
    finally:
        sys.modules["ph_film_gate"] = real if real is not None else GT0


def p2(GT):
    keep, GT.PERF_TREMBLE = GT.PERF_TREMBLE, 0.0             # the hole's standing aside: its outline alone
    try:
        ps = [GT.perf_look(S8, W, H, 0.0, 0.0, SEED, f) for f in range(12)]
        again = GT.perf_look(S8, W, H, 0.0, 0.0, SEED, 3)
    finally:
        GT.PERF_TREMBLE = keep
    hs = [(p["hole"] > 0.5).astype(np.float32) for p in ps]  # the outline alone (AMENDED v1670: the light in the hole leans anew in every picture by design and hid the mutation)
    ar = np.array([p["hole"].sum() for p in ps])
    diff = [float(np.abs(a - b).sum()) for a, b in zip(hs[:-1], hs[1:])]
    _need(sum(1 for v in diff if v > 2.0) >= 8 and ar.std() / ar.mean() < 0.03, "P2 another hole in every picture, of the same size (area +-%.1f %%)" % (100 * ar.std() / ar.mean()))
    _need(np.array_equal(ps[3]["hole"], again["hole"]) and np.array_equal(ps[3]["dark"], again["dark"]), "P2 the same picture, the same hole")


def p3(GT):
    L = np.array([GT.perf_look(S8, 200, 150, 0.0, 0.0, SEED, f)["level"] for f in range(240)])
    rel = L.std() / S8["perf"]["light"]
    _need(0.6 * GT.PERF_FLICKER < rel < 1.5 * GT.PERF_FLICKER and L.min() >= 0 and L.max() <= 1, "P3 the light flickers by %.3f (PERF_FLICKER %.3f)" % (rel, GT.PERF_FLICKER))
    pf = S8["perf"]; hh = pf["hole_h"] * H; cx = int((pf["outer"] + 0.5 * pf["hole_w"]) * H)
    near, far = [], []
    for f in range(16):
        p = GT.perf_look(S8, W, H, 0.0, 0.0, SEED, f)
        top = int(np.argmax(p["hole"][:, cx] > 0.5))
        near.append(p["glow"][max(0, top - 4), cx]); far.append(p["glow"][max(0, top - 4 - int(GT.PERF_HALO[1] * hh)), cx])
    n_, f_ = float(np.median(near)), float(np.median(far))
    _need(0.6 * GT.PERF_HALO[0] < n_ < GT.PERF_HALO[0] + GT.PERF_RIM + 0.05 and 0.2 < f_ / GT.PERF_HALO[0] < 0.55, "P3 the light spills: %.2f at the edge, %.2f a reach on (halo %.2f)" % (n_, f_, GT.PERF_HALO[0]))


def p4(GT):
    core = None
    same, tot, sets = 0, 0, []
    for f in range(40):
        p = GT.perf_look(S8, W, H, 0.0, 0.0, SEED + 3, f)
        if core is None:
            import numpy as _n
            h = GT.holes(S8, W, H) > 0.99
            core = h & _n.roll(h, 12, 0) & _n.roll(h, -12, 0) & _n.roll(h, 12, 1) & _n.roll(h, -12, 1)
        sets.append((p["dark"] * core > 0.3))
    for a, b in zip(sets[:-1], sets[1:]):
        tot += 1; same += bool(np.array_equal(a, b))
    late = GT.perf_look(S8, W, H, 0.0, 0.0, SEED + 3, 4000)["dark"] * core > 0.3
    _need(same >= 0.85 * tot and any(s.any() for s in sets), "P4 what sits in the gate stays (%d of %d pairs the same)" % (same, tot))
    _need(not np.array_equal(late, sets[0]) or not sets[0].any(), "P4 and it is another much later")


def p5(GT):
    x = np.random.default_rng(1).random((120, 160, 3)).astype(np.float32)
    g = GT.make(np.random.default_rng([SEED, 1649]), "worn gate")
    dx, dy = GT.stand(g, 7, SEED, 0)
    _need(np.array_equal(GT.lay(x, g, 0.8, SEED, 7), x * (1.0 - 0.8 + 0.8 * GT.seen_at(g, 160, 120, dx, dy)[..., None])), "P5 a window without a perforation is the picture times the window")
    p = GT.perf_look(S8, W, H, 0.0, 0.0, SEED, 2)
    _need(float(p["glow"][:, W // 2 + 40:].max()) == 0.0 and float(p["dark"][:, W // 2 + 40:].max()) == 0.0 and p["hole"].shape == (H, W), "P5 a perforation on one side works on that side only")


def p6(GT):
    src = open(os.path.join(NODES, "ph_film_recipe.py"), encoding="utf-8").read()
    _need("FLOOR_MAX * min(1.0, math.sqrt(FLOOR_DENSE / max(per, 1.0)))" in src and "if d[i] > FLOOR_SHAPED:" in src and RC.FLOOR_SHAPED > 1 and RC.FLOOR_DENSE > 1,
          "P6 a dense dust is a fine dust, larger specks have a shape")
    _need(RC.LOOKS["super 8 violet"]["floor"] == "auto", "P6 'super 8 violet' takes its timing's floor")


def mutations():
    QUIET[0] = True
    for name, patch, fn in (("lay() dropping film", ("p = perf_look(g, W, H, dx, dy, seed, frame, loop_frames, film)", "p = perf_look(g, W, H, dx, dy, seed, frame, loop_frames, 0.0)"), p1),
                            ("the hole seeded without the picture", ("rh = np.random.default_rng([sd, gs, int(frame) * int(pf.get(\"n\", 1)) - int(k) + 8 * int(pf.get(\"n\", 1)), 1670])", "rh = np.random.default_rng([sd, gs, 8, 1670])"), p2),
                            ("the gate's dirt new in every picture", ("(f + int(r0.integers(0, stays))) // stays, 1673])", "f, 1673])"), p4)):
        n0 = len(_fails)
        fn(load((patch,)))
        red = len(_fails) > n0
        del _fails[n0:]
        QUIET[0] = False
        _need(red, "M  mutation '%s' turns the guard red" % name)
        QUIET[0] = True
    QUIET[0] = False


if __name__ == "__main__":
    for f in (p1, p2, p3, p4, p5, p6):
        f(GT0)
    mutations()
    print("FAILED: " + "; ".join(_fails) if _fails else "PASS test_v1669_perforation_as_scanned")
    sys.exit(1 if _fails else 0)
