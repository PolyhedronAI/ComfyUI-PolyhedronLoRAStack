"""v1668: the floor of fine dust -- what is on every picture of a colour clip, as part of the timing recipe.

  F1  "episodes" and "even" bring no floor (floor_of None; their films are untouched); "steady" brings one; the
      switch says otherwise: "none" takes it away, "some" and "much" set their own
  F2  with a floor EVERY picture carries fine marks, light and dark; more with "much" than with "some"
  F3  the dust is new in every picture (two pictures share almost nothing) and the same for the same seed and frame
  F4  the wear level steers it (light wear < heavily worn < badly scratched) and so does the dust row (often 0: none)
  F5  FRESH has "floor"; the browser's FRESH and LOOKS = Python's and it has the row; every look names a floor; the
      console takes --floor; the Defect Bank's report says the floor
  (AMENDED v1669: the mutation takes the reel's seed from the floor altogether -- shaped specks draw from it too)
  M   mutations: the floor without the reel's seed -> F3 red; the level not asked -> F4 red;
      "episodes" given steady's floor -> F1 red
"""
import importlib.util, json, os, re, subprocess, sys, tempfile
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
    src = open(os.path.join(NODES, "ph_film_recipe.py"), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("ph_film_recipe_t", loader=None))
    m.__file__ = os.path.join(NODES, "ph_film_recipe.py"); m.__package__ = ""
    exec(compile(src, "ph_film_recipe_t", "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1668_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC0
SEED = 2094697661
W, H = 256, 192


def maps(RC, frames=(0, 1, 2, 3, 30, 31, 60, 90), seed=SEED, **k):
    k = dict({"level": "heavily worn", "gate": "none", "leak": "none", "slip": "none"}, **k)
    lv = k.pop("level")
    b = RC.bank_of(text=RC.fresh_text(level=lv, seed=seed, **k)) if "kinds" not in k else RC.bank_of(text=json.dumps(dict({"v": 2, "picks": [], "level": lv, "seed": seed, "fresh": True}, **k)))
    w = RC.world(b, 240, seed, W, H)
    return [next(w.layers(f, 1)) for f in frames], w


def cover(ms):
    return float(np.mean([((lt > 0.03) | (dk > 0.03)).mean() for lt, dk in ms]))


def f1(RC):
    fo = lambda **r: RC.floor_of(r)
    _need(fo(time="episodes") is None and fo(time="even") is None and fo(time="steady") == RC.TIMINGS["steady"]["floor"] and fo(time="steady", floor="none") is None
          and fo(time="episodes", floor="some") == RC.FLOORS["some"] and fo(time="leader", floor="much") == RC.FLOORS["much"], "F1 the timing brings its floor, the switch says otherwise")
    a, wa = maps(RC, time="episodes"); b, wb = maps(RC, time="steady", floor="none")
    _need(wa.floor is None and wb.floor is None and cover(maps(RC, time="steady")[0]) > 3 * cover(b), "F1 'episodes' and 'none' make no dust, 'steady' does")


def f2(RC):
    st, _ = maps(RC, time="steady"); so, _ = maps(RC, time="episodes", floor="some"); mu, _ = maps(RC, time="episodes", floor="much")
    _need(all((lt > 0.03).sum() > 20 and (dk > 0.03).sum() > 20 for lt, dk in st), "F2 every picture carries fine marks, light and dark")
    _need(cover(mu) > 2.5 * cover(so) > 0, "F2 'much' is more than 'some' (%.4f against %.4f of the picture)" % (cover(mu), cover(so)))


def f3(RC):
    w = RC.World([], None, 240, SEED, W, H, scene=True, time="steady", floor=(85, 96))
    a, b = next(w.layers(10, 1))[0], next(w.layers(11, 1))[0]
    c = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    w2 = RC.World([], None, 240, SEED, W, H, scene=True, time="steady", floor=(85, 96))
    w3 = RC.World([], None, 240, SEED + 1, W, H, scene=True, time="steady", floor=(85, 96))
    w3._field, w3.swell = w._field, w.swell                 # another seed, the same reel otherwise
    _need(a.max() > 0 and c < 0.2 and np.array_equal(a, next(w2.layers(10, 1))[0]) and not np.array_equal(a, next(w3.layers(10, 1))[0]),
          "F3 new in every picture (two pictures agree by %.2f), the same for the same seed" % c)


def f4(RC):
    c = [cover(maps(RC, level=lv, time="steady")[0]) for lv in ("light wear", "heavily worn", "badly scratched")]
    K = lambda often: {"line": {"often": 0, "strong": 0.5, "stay": 1.0}, "scratch": {"often": 0, "strong": 1.0}, "hair": {"often": 0, "strong": 1.0},
                       "dust": {"often": often, "strong": 1.0}, "dirt": {"often": 0, "strong": 1.0}, "abrasion": {"often": 0, "strong": 1.0}}
    z = cover(maps(RC, time="steady", kinds=K(0))[0]); n = cover(maps(RC, time="steady", kinds=K(45))[0])
    _need(c[0] < 0.6 * c[1] and c[1] < 0.9 * c[2], "F4 the wear level steers the floor (%.4f < %.4f < %.4f)" % tuple(c))
    _need(z == 0.0 and n > 0.001, "F4 the dust row steers it: often 0 leaves none")


def f5(RC):
    js = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
    fj = json.loads(re.search(r"export const FRESH = (\{.*?\});", js).group(1)); lj = json.loads(re.search(r"export const LOOKS = (\{.*?\}\});", js).group(1))
    _need(RC.FRESH["floor"] == ["auto", "none", "some", "much"] and fj == RC0.FRESH and lj == RC0.LOOKS and '["floor", "fine dust"' in js, "F5 FRESH and LOOKS: Python = browser, the row is there")
    _need(all(v.get("floor") in RC.FRESH["floor"] for v in RC.LOOKS.values()), "F5 every look names a floor")
    r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "fresh", "--floor", "much"], capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    _need(r.returncode == 0 and '"floor":"much"' in r.stdout and RC.bank_of(text=r.stdout.strip().splitlines()[-1])["recipe"]["floor"] == "much", "F5 the console and the bank carry it")
    d = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
    _need("fine dust on every picture: " in d and 'bank["recipe"]["floor"] = rec.get("floor", "auto")' in d, "F5 the Defect Bank's report says the floor")


def mutations():
    QUIET[0] = True
    for name, patch, fn in (("the floor without the reel's seed", ("self._fseed = int(seed) & 0x7FFFFFFF", "self._fseed = 7"), f3),
                            ("the level not asked", ("FLOOR_RANGE = (0.25, 2.0)", "FLOOR_RANGE = (1.0, 1.0)"), f4),
                            ("'episodes' given a floor", ('for _k, _v in (("steady", (85, 96)),', 'for _k, _v in (("episodes", (85, 96)), ("steady", (85, 96)),'), f1)):
        n0 = len(_fails)
        fn(load((patch,)))
        red = len(_fails) > n0
        del _fails[n0:]
        QUIET[0] = False
        _need(red, "M  mutation '%s' turns the guard red" % name)
        QUIET[0] = True
    QUIET[0] = False


if __name__ == "__main__":
    for f in (f1, f2, f3, f4, f5):
        f(RC0)
    mutations()
    print("FAILED: " + "; ".join(_fails) if _fails else "PASS test_v1668_fine_dust_floor")
    sys.exit(1 if _fails else 0)
