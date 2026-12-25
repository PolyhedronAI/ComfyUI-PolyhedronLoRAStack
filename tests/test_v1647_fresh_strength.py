"""v1647: marks made fresh are made as strong marks -- the wear levels were calibrated on a library draw, which takes
the strongest marks of a set.

  P1  strengthen() lifts a weak mark into FRESH_PEAK of its kind (a stroke by its strengths, an outline by its
      levels), never lowers a strong one, and never goes above 1
  P2  every mark of a made-fresh level lies at or above the lower end of its kind's range; four running lines in
      five stand 8 frames or longer
  P3  played over a grey frame, "heavily worn" made fresh marks at least half as many pixels as the same level
      drawn from the pack's set, and "badly scratched" shows a mark in nearly every frame
  M   mutations: strengthen() left out -> P2 red
"""
import importlib.util, json, os, shutil, sys, tempfile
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
tmp = tempfile.mkdtemp(prefix="pls1647_")
UD.user_root = lambda: tmp
BLEND = "auto (scratches light, dirt dark)"


def p1(SY):
    rng = np.random.default_rng(1)
    weak = {"type": "scratch", "peak": 0.2, "ink": 1e-6, "shape": {"form": "stroke", "path": [[0, 0], [0, 0.01]], "w": [0.001, 0.001], "a": [0.2, 0.1]}}
    out = SY.strengthen(json.loads(json.dumps(weak)), rng)
    lo, hi = SY.FRESH_PEAK["scratch"]
    _need(lo <= out["peak"] <= hi and abs(out["shape"]["a"][1] / out["shape"]["a"][0] - 0.5) < 0.01 and out["ink"] > weak["ink"], "P1 a weak stroke is lifted (peak %.2f), its form kept" % out["peak"])
    strong = dict(weak, peak=0.99, shape=dict(weak["shape"], a=[0.99, 0.5]))
    _need(SY.strengthen(json.loads(json.dumps(strong)), rng)["shape"]["a"] == [0.99, 0.5], "P1 a strong one is left as it is")
    blob = {"type": "dirt", "peak": 0.3, "ink": 1e-6, "shape": {"form": "outline", "soft": 0.0, "levels": [{"a": 0.1, "rings": []}, {"a": 0.3, "rings": []}]}}
    o = SY.strengthen(json.loads(json.dumps(blob)), rng)
    _need(SY.FRESH_PEAK["dirt"][0] <= o["peak"] <= 1.0 and all(lv["a"] <= 1.0 for lv in o["shape"]["levels"]) and o["shape"]["levels"][1]["a"] > 0.6, "P1 an outline is lifted by its levels (peak %.2f)" % o["peak"])


def p2(SY):
    SY._fresh.clear()
    ps = SY.fresh("light wear", 77)
    low = [p for p in ps if p["peak"] < SY.FRESH_PEAK[p["type"]][0] - 0.02]
    _need(not low, "P2 every mark is at or above its kind's lower end (%d below of %d)" % (len(low), len(ps)))
    st = []
    for seed in range(6):
        SY._fresh.pop(("faint (barely visible)", seed), None)
        st += [p["time"]["frames"] >= 8 for p in SY.fresh("faint (barely visible)", seed) if p["type"] == "line"]
    _need(0.6 <= np.mean(st) <= 0.95, "P2 %.0f %% of the running lines stand 8 frames or longer (%d lines)" % (100 * np.mean(st), len(st)))


def p3(RC, LB):
    LB.listing()
    W, H, n = 640, 480, 96
    x = np.full((H, W), 0.3, np.float32)
    got = {}
    for name, lv, extra in (("set", "heavily worn", {"sets": ["polyhedron_wear"]}), ("fresh", "heavily worn", {"fresh": True, "picks": []}),
                            ("worst", "badly scratched", {"fresh": True, "picks": []})):
        px = []
        for seed in (2094697661, 2094697662, 2094697663):
            b = RC.bank_of(json.dumps(dict({"v": 2, "level": lv, "seed": seed}, **extra)))
            RC._worlds.clear()
            wd = RC.world(b, n, seed + 5, W, H, 1.0, 1.0, 1.0, BLEND)
            px += [int((np.abs((1 - (1 - x) * (1 - lt)) * (1 - dk) - x) > 20 / 255).sum()) for lt, dk in wd.layers(0, n)]
        got[name] = (float(np.mean(px)), float(np.mean([p > 12 for p in px])))
    _need(got["fresh"][0] >= 0.5 * got["set"][0], "P3 heavily worn: %.0f marked pixels per frame made fresh, %.0f drawn from the set" % (got["fresh"][0], got["set"][0]))
    _need(got["worst"][1] >= 0.9, "P3 badly scratched made fresh shows a mark in %.0f %% of the frames" % (100 * got["worst"][1]))


import ph_film_synth as SY
RC = load("ph_film_recipe", "ph_film_recipe.py")
LB = load("ph_film_library", "ph_film_library.py")
p1(SY)
p2(SY)
p3(RC, LB)
base = list(_fails)
QUIET[0] = True
_fails.clear()
try:
    p2(load("ph_film_synth", "ph_film_synth.py", [("            out.append(PC.clean(strengthen(p, rng), FRESH_SET))", "            out.append(PC.clean(p, FRESH_SET))")]))
except Exception as e:
    _fails.append("raised %s" % e)
print(("  ok    " if _fails else "  FAIL  ") + "M strengthen() left out -> red")
if not _fails:
    base.append("M strengthen left out")
load("ph_film_synth", "ph_film_synth.py")
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1647_fresh_strength")
sys.exit(1 if base else 0)
