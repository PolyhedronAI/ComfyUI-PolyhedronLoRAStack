"""v1646: the scene of a film made fresh -- how its marks lie together (ph_film_recipe.World, scene).

  C1  a recipe that is not made fresh is planned exactly as in v1645 (the same events, by digest)
  C2  made fresh: most scratches run one main direction (the fullest 15-degree bin holds more than without the
      scene, and at least 45 %); some bring companions, and a companion lies near a scratch of the same frames
      running the same way
  C3  debris gathers (the count per field of the frame varies more than without the scene) and specks come many
      small and few large, within 0.5 to 2.5 times their size
      AMENDED v1647: 0.65 to 3 times, the median near 1 (the wear levels are calibrated on full-size specks)
  C4  the Defect Bank marks a made-fresh bank for the scene and says so; a draw from the library is not marked; FX
      Film's pane takes the same; the running sheet of marks made fresh is a sample (48 loops)
  C5  the same seed the same film
  M   mutations: no main direction -> C2 red; a flat field -> C3 red
"""
import hashlib, importlib.util, json, math, os, shutil, sys, tempfile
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


def load(name, file, patch=()):
    src = open(os.path.join(NODES, file), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    m.__file__ = os.path.join(NODES, file)
    sys.modules[name] = m
    exec(compile(src, name, "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1646_")
UD.user_root = lambda: tmp
FRESH = json.dumps({"v": 2, "picks": [], "level": "heavily worn", "seed": 2094697661, "fresh": True})
BLEND = "auto (scratches light, dirt dark)"


def world(RC, bank, scene, n=1440, seed=2094697661):
    RC._worlds.clear()
    return RC.world(dict(bank, recipe=dict(bank["recipe"], scene=scene)), n, seed, 1280, 720, 1.0, 1.0, 1.0, BLEND)


def heads(wd, es):
    return [((wd._heading(e["p"], e["flip"]) + e["turn"]) % 180.0, e) for e in es if wd._heading(e["p"], e["flip"]) is not None]


def c1(RC, LB):
    LB.listing()
    b = RC.bank_of(json.dumps({"v": 2, "level": "heavily worn", "seed": 5, "sets": ["polyhedron_starter"]}))
    RC._worlds.clear()
    wd = RC.world(b, 480, 2094697661, 640, 360, 1.0, 1.0, 1.0, BLEND)
    s = json.dumps([[e["p"]["id"], e["t"], e["n"], round(e["x"], 3), round(e["y"], 3), round(e["amp"], 5), e["flip"], round(e.get("turn", 0), 3),
                     round(e.get("k", 0), 4)] for e in wd.events])
    _need(not wd.scene and "scene" not in b["recipe"] and len(wd.events) == 248 and hashlib.sha1(s.encode()).hexdigest() == "7d38c6b96b90cc95e2ef21dc7f1b8f67b93275ff",
          "C1 a draw from the library is planned as in v1645 (%d events)" % len(wd.events))


def c2(RC, bank):
    top = []
    for scene in (False, True):
        wd = world(RC, bank, scene)
        h = np.histogram([d for d, _ in heads(wd, [e for e in wd.events if e["kind"] == "scratch"])], bins=12, range=(0, 180))[0]
        top.append(h.max() / float(max(h.sum(), 1)))
    _need(top[1] >= 0.45 and top[1] > top[0] + 0.08, "C2 scratches in the fullest 15-degree bin: %.0f %% with the scene, %.0f %% without" % (100 * top[1], 100 * top[0]))
    sc = heads(wd, [e for e in wd.events if e["kind"] == "scratch"])
    comp = [(d, e) for d, e in sc if e.get("bundle")]
    lead = [(d, e) for d, e in sc if not e.get("bundle")]
    near = 0
    for d, e in comp:
        near += any(abs(e["t"] - f["t"]) <= 1 and math.hypot(e["x"] - f["x"], e["y"] - f["y"]) < 0.3 * 1280 and min(abs(d - g), 180 - abs(d - g)) < 15 for g, f in lead)
    _need(len(comp) >= 20 and near >= 0.9 * len(comp), "C2 %d companions, %d of them beside a scratch of the same frames running the same way" % (len(comp), near))
    _need(not any(e.get("bundle") for e in world(RC, bank, False).events), "C2 no companions without the scene")


def c3(RC, bank):
    cv, ks = [], None
    for scene in (False, True):
        wd = world(RC, bank, scene)
        du = [e for e in wd.events if e["kind"] in ("dust", "dirt")]
        q = np.histogram2d([e["x"] for e in du], [e["y"] for e in du], bins=(8, 6), range=((0, 1280), (0, 720)))[0]
        cv.append(float(q.std() / q.mean()))
        ks = np.array([e["k"] for e in du])
    _need(cv[1] > 1.3 * cv[0], "C3 debris gathers: the count per field varies %.2f with the scene, %.2f without" % (cv[1], cv[0]))
    _need(0.8 < float(np.median(ks)) < 1.1 and float(np.percentile(ks, 90)) > 1.8 and ks.min() >= 0.65 and ks.max() <= 3.0,
          "C3 specks many small, few large (median %.2f, 90th %.2f, %.2f to %.2f)" % (np.median(ks), np.percentile(ks, 90), ks.min(), ks.max()))


def c4(RC, FD):
    bank, sheet, rep = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=FRESH)
    _need(bank["recipe"].get("scene") is True and "laid as on film" in rep, "C4 a made-fresh bank is marked for the scene and the report says so")
    _need(RC.bank_of(text=FRESH)["recipe"].get("scene") is True, "C4 FX Film's pane takes the same")
    _need("on the sheet: %d of %d" % (FD.FRESH_SHEET, len(bank["pieces"])) in rep and FD.FRESH_SHEET == 48, "C4 the running sheet is a sample of %d loops" % FD.FRESH_SHEET)
    lib, _, rep2 = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=json.dumps({"v": 2, "level": "light wear", "seed": 3}))
    _need("scene" not in lib["recipe"] and "laid as on film" not in rep2, "C4 a draw from the library is not marked")
    return bank


def c5(RC, bank):
    key = lambda wd: [(e["p"]["id"], e["t"], round(e["x"], 2), round(e.get("turn", 0), 2)) for e in wd.events]
    a, b, c = key(world(RC, bank, True)), key(world(RC, bank, True)), key(world(RC, bank, True, seed=2094697662))
    _need(a == b and a != c, "C5 the same seed the same film, another seed another")


try:
    import torch  # noqa: F401
except Exception:
    torch = None
RC = load("ph_film_recipe", "ph_film_recipe.py")
LB = load("ph_film_library", "ph_film_library.py")
c1(RC, LB)
if torch is not None:
    import ph_film_defects as FD
    bank = c4(RC, FD)
else:
    print("  skip  C4 (no torch)")
    bank = RC.bank_of(text=FRESH)
c2(RC, bank)
c3(RC, bank)
c5(RC, bank)
base = list(_fails)
QUIET[0] = True
for name, run in (("no main direction", lambda: c2(load("ph_film_recipe", "ph_film_recipe.py", [("SCENE_MAIN = 0.6 ", "SCENE_MAIN = 0.0 ")]), bank)),
                  ("a flat field", lambda: c3(load("ph_film_recipe", "ph_film_recipe.py", [("            f = np.exp(SCENE_FIELD * rs.normal(0, 1, (6, 8)))", "            f = np.ones((6, 8))")]), bank))):
    _fails.clear()
    try:
        run()
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
    if not _fails:
        base.append("M " + name)
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1646_scene")
sys.exit(1 if base else 0)
