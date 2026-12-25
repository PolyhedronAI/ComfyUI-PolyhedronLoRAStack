"""v1651: light leaks made from numbers (ph_film_leak) -- defect generator D6, second part.

  K1  a plan is numbers inside what was measured (length, share, edge, flicker, one in five sharp / travelling); as
      many a minute as asked; the same seed the same plan; none at 0
  K2  the fogged area: its share of the frame as planned, its edge as soft as planned, nothing outside the episode,
      it comes and goes over a few frames, flickers, and a travelling one moves along the film by 1.9 % a frame
  K3  laid on: light only adds; warm is red over green over blue, white is even
  K4  FX Film itself: a film made fresh with leaks is the film without them plus light in the episodes' frames only;
      damage scales how often; "leak": "none" and damage 0 give none; the reports name them
  M   mutation: the recipe's path without the light -> K4 red
"""
import importlib, importlib.util, json, os, shutil, sys, tempfile, types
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


import ph_film_leak as L
SEED = 2094697661


def k1():
    eps = [e for s in range(40) for e in L.plan(1440, SEED + s, 6.0)]
    ln = np.array([e["n"] for e in eps]); sh = np.array([e["share"] for e in eps]); so = np.array([e["soft"] for e in eps])
    _need(len(eps) == 240 and 12 <= ln.min() and ln.max() <= 101 and 22 <= np.median(ln) <= 34, "K1 240 episodes, 12 to 101 frames long, median %d (measured 28)" % np.median(ln))
    _need(0.16 <= sh.min() and sh.max() <= 0.56 and all((0.23 <= v <= 0.27) or v == L.SOFT_SHARP for v in so) and all(0.057 <= e["flicker"] <= 0.077 for e in eps), "K1 share, edge and flicker inside what was measured")
    _need(0.1 < np.mean(so == L.SOFT_SHARP) < 0.32 and 0.1 < np.mean([e["travel"] != 0 for e in eps]) < 0.32, "K1 about one in five is sharp, one in five travels (%.2f, %.2f)" % (np.mean(so == L.SOFT_SHARP), np.mean([e["travel"] != 0 for e in eps])))
    c = [len(L.plan(1440, SEED + s, 1.5)) for s in range(200)]
    _need(set(c) == {1, 2} and abs(np.mean(c) - 1.5) < 0.12 and len(L.plan(480, SEED, 3.0)) == 1 and L.plan(1440, SEED, 0.0) == [], "K1 as many a minute as asked (1.5 -> %.2f); none at 0" % np.mean(c))
    _need(L.plan(1440, SEED, 3.0) == L.plan(1440, SEED, 3.0) != L.plan(1440, SEED + 1, 3.0) and len(json.dumps(L.plan(1440, SEED, 1.0))) < 900, "K1 the same seed the same plan; a plan is a few numbers")
    _need(L.per_minute("faint (barely visible)") == 0 and L.per_minute("light wear") < L.per_minute("heavily worn") < L.per_minute("badly scratched"), "K1 more wear, more leaks")


def k2():
    eps = [dict(e, flicker=0.0) for s in range(6) for e in L.plan(1440, SEED + s, 4.0)][:16]
    es, eo = [], []
    for e in eps:
        f = L.field(e, 480, 270, e["t"] + e["n"] // 2, 1440) / e["peak"]
        gy, gx = np.gradient(f); g = np.hypot(gy, gx) * 270; band = (f > 0.2) & (f < 0.8)
        es.append(abs((f > 0.5).mean() - e["share"])); eo.append(0.6 / np.median(g[band]) / e["soft"])
    _need(max(es) < 0.03, "K2 the area has its share of the frame (off by %.3f at most)" % max(es))
    _need(0.55 < min(eo) and max(eo) < 1.7 and 0.8 < np.median(eo) < 1.25, "K2 the edge is as soft as planned (%.2f to %.2f of it, median %.2f)" % (min(eo), max(eo), np.median(eo)))
    e = next(x for x in eps if x["n"] > 12)
    _need(L.field(e, 96, 54, e["t"] - 1, 1440) is None and L.field(e, 96, 54, e["t"] + e["n"], 1440) is None and L.field(e, 96, 54, e["t"], 1440) is not None, "K2 nothing outside the episode")
    m = [float(L.field(e, 96, 54, e["t"] + k, 1440).max()) for k in range(e["n"])]
    _need(m[0] < 0.4 * max(m) and m[-1] < 0.4 * max(m) and abs(m[len(m) // 2] - e["peak"]) < 0.02, "K2 it comes and goes over a few frames")
    f = dict(e, flicker=0.07); m = np.array([float(L.field(f, 96, 54, e["t"] + k, 1440).max()) for k in range(4, e["n"] - 4)]) / e["peak"]
    _need(0.03 < m.std() < 0.12 if len(m) > 6 else True, "K2 it flickers from frame to frame (%.3f)" % m.std())
    t = dict(e, travel=L.TRAVEL, side="left", n=40)
    a, b = L.field(t, 96, 270, t["t"] + 10, 1440), L.field(t, 96, 270, t["t"] + 20, 1440)
    sh = max(range(-80, 81), key=lambda s: float((np.roll(a, s, 0) * b).sum()))
    _need(abs(sh - 0.19 * 270) < 4, "K2 a travelling one moves along the film: %d rows in 10 frames of 270 (1.9 %% a frame = 51)" % sh)


def k3():
    e = dict(L.plan(1440, SEED, 4.0)[0], flicker=0.0); x = np.full((54, 96, 3), 0.3, np.float32); fr = e["t"] + e["n"] // 2
    w = L.lay(x, [e], fr, 1440, 1.0, "warm"); wh = L.lay(x, [e], fr, 1440, 1.0, "white"); d = (w - x).reshape(-1, 3).max(0)
    _need(float((w - x).min()) >= -1e-6 and float(w.max()) <= 1.0 and d[0] > d[1] > d[2] > 0, "K3 light only adds; warm is red over green over blue")
    _need(np.allclose(wh[..., 0], wh[..., 1]) and L.lay(x, [e], fr, 1440, 0.0) is x and L.lay(x, [], fr, 1440) is x and L.lay(x, [e], e["t"] - 2, 1440) is x, "K3 white is even; nothing at strength 0, without episodes, outside them")


def pack(pk, tmp, patch=()):
    for m in (pk, pk + ".nodes"):
        q = types.ModuleType(m)
        q.__path__ = [ROOT if m == pk else NODES]
        sys.modules[m] = q
    importlib.import_module(pk + ".nodes.ph_userdata").user_root = lambda: tmp
    if patch:
        src = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
        for a, b in patch:
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        m = types.ModuleType(pk + ".nodes.ph_fx_nodes")
        m.__file__ = os.path.join(NODES, "ph_fx_nodes.py"); m.__package__ = pk + ".nodes"
        sys.modules[pk + ".nodes.ph_fx_nodes"] = m
        exec(compile(src, "ph_fx_nodes", "exec"), m.__dict__)
    return importlib.import_module(pk + ".nodes.ph_fx_nodes"), importlib.import_module(pk + ".nodes.ph_film_recipe"), importlib.import_module(pk + ".nodes.ph_film_defects")


def k4(FXN, R, FD, rest=True):
    import torch
    TXT = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "light wear", "seed": SEED, "fresh": True, "slip": "none"}, **k))   # AMENDED v1652: no slip in here
    it = FXN.ULSFXFilm.INPUT_TYPES()["required"]
    base = {k: v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0] for k, v in it.items() if k != "image"}
    img = torch.full((48, 54, 96, 3), 0.3)

    def film(text, **kw):
        q = FXN.ULSFXFilm().apply(img, **dict(base, bank=R.bank_of(text=text), loop_frames=48, pattern_seed=SEED, **kw))["result"]
        return q[0].numpy(), q[1]
    on, ron = film(TXT(leak=30))
    off, roff = film(TXT(leak="none"))
    eps, n, tone = R.leaks(R.bank_of(text=TXT(leak=30)), 1.0, SEED, 48)
    lit = np.zeros(48, bool)
    for e in eps:
        lit[[(e["t"] + k) % 48 for k in range(e["n"])]] = True
    d = (on - off).reshape(48, -1)
    _need(len(eps) == 1 and n == 48 and lit.any() and not lit.all() and np.abs(d[~lit]).max() < 1e-6 and d[lit].min() > -1e-6 and d[lit].max(1).mean() > 0.1,
          "K4 FX Film: the film without leaks plus light in the episode's %d frames only (up to +%.2f)" % (lit.sum(), d.max()))
    _need("light leak" in ron and "from frame" in ron and "light leak" not in roff, "K4 FX Film's report names the leak")
    if not rest:
        return
    none, _ = film(TXT(leak=30), damage=0.0)
    _need(np.allclose(none, 0.3, atol=1e-6) and R.leaks(R.bank_of(text=TXT(leak=30)), 0.0, SEED, 48)[0] == [] and len(R.leaks(R.bank_of(text=TXT(leak=30)), 2.0, SEED, 48)[0]) == 2,
          "K4 damage 0: none; damage 2: twice as often")
    p = R.parse(TXT())
    # AMENDED v1654: the default colour is "auto" (white on black and white, warm on colour)
    _need(p["leak"] == L.per_minute("light wear") and p["leak_tone"] == "auto" and R.parse(TXT(leak="none"))["leak"] == 0 and R.parse(TXT(leak=4, leak_tone="White"))["leak_tone"] == "white"
          and R.bank_of(text=json.dumps({"v": 2, "level": "light wear", "seed": 3}))["recipe"].get("leak") is None, "K4 the recipe: by the wear level, a number, none, a tone; a library recipe has none")
    _, _, rep = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=TXT())
    _, _, rep2 = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=TXT(leak="none"))
    _need("light leaks: about 0.5 a minute" in rep and "set, not measured" in rep and "light leaks: none" in rep2, "K4 the Defect Bank's report names them, and that how often is set")


k1(); k2(); k3()
base = list(_fails)
if importlib.util.find_spec("torch"):
    tmp = tempfile.mkdtemp(prefix="pls1651_")
    k4(*pack("plsn1651", tmp))
    base = list(_fails)
    QUIET[0] = True
    _fails.clear()
    try:
        k4(*pack("plsm1651", tmp, [("y = _RC.slip(_RC.light(y, recipe, dm, rs, frame, rl), recipe, dm, rs, frame, rl)", "y = _RC.slip(y, recipe, dm, rs, frame, rl)")]), rest=False)
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M the recipe's path without the light -> red")
    if not _fails:
        base.append("M")
    shutil.rmtree(tmp, ignore_errors=True)
else:
    print("  skip  K4 (no torch)")
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1651_light_leak")
sys.exit(1 if base else 0)
