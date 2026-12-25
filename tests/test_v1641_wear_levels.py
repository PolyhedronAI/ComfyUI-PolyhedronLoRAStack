"""v1641: wear levels -- recipes drawn at random from the library by fixed rules, from barely visible to badly scratched.

  W1  the levels: the same names in the browser and in Python, weakest first; "worn print" is the defaults; per kind
      how often and how strong never fall from one level to the next, the number of different defects grows
  W2  a recipe with a level and nothing picked is drawn at run time: the same seed the same defects, another seed
      others, a named set only from that set; an unknown level says so
  W3  the starter mix is unchanged (the same draw as v1636 through the new mix())
  W4  Defect Bank run and FX Film's pane take the same draw; the report names the level
  W5  more wear, more marks: on a dark frame the marked pixels grow level by level
  W6  the browser asks the server (/uls/defects/mix) and the route is registered
  M   mutations: the level's numbers ignored -> W5 red; sets ignored -> W2 red; a level missing in the browser -> W1 red
"""
import importlib.util, json, os, re, shutil, sys, tempfile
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
tmp = tempfile.mkdtemp(prefix="pls1641_")
UD.user_root = lambda: tmp
JS = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
ROUTES = open(os.path.join(NODES, "ph_film_routes.py"), encoding="utf-8").read()   # public build: the film routes live in ph_film_routes.py


def w1(RC, js):
    m = re.search(r"export const WEAR = \[(.*?)\];", js)
    jl = re.findall(r'"([^"]+)"', m.group(1)) if m else []
    names = list(RC.WEAR)
    ok = jl == names and RC.WEAR_DEFAULT == "worn print" and RC.wear_kinds("worn print") == RC.kinds_of(None)
    ks = [RC.wear_kinds(n) for n in names]
    for k in RC.KINDS:
        for f in ("often", "strong"):
            v = [x[k][f] for x in ks]
            ok &= all(b >= a for a, b in zip(v, v[1:]))
    fs = [RC.WEAR[n]["picks"] for n in names]
    ok &= all(b > a for a, b in zip(fs, fs[1:]))
    _need(ok, "W1 %d levels, browser = Python, worn print = defaults, never weaker upward" % len(names))


def w2(RC, LB):
    rec = RC.parse(json.dumps({"v": 2, "level": "heavily worn", "seed": 7}))
    a, how = RC.picks_of(rec)
    b, _ = RC.picks_of(RC.parse(json.dumps({"v": 2, "level": "heavily worn", "seed": 7})))
    c, _ = RC.picks_of(RC.parse(json.dumps({"v": 2, "level": "heavily worn", "seed": 8})))
    d, _ = RC.picks_of(RC.parse(json.dumps({"v": 2, "level": "heavily worn", "seed": 7, "sets": ["other_set"]})))
    ok = how == "level" and a == b and a != c and len(a) == sum(int(round(n * 1.5)) for n in LB.STARTER_MIX.values())
    ok &= len(d) > 0 and all(p["set"] == "other_set" for p in d) and any(p["set"] == LB.STARTER for p in a)
    try:
        RC.parse(json.dumps({"v": 2, "level": "shiny"}))
        ok = False
    except ValueError as e:
        ok &= "unknown wear level" in str(e)
    _need(ok, "W2 drawn at run time: %d defects, seed-stable, sets kept, unknown level refused" % len(a))


def w3(LB):
    import random
    d = LB.listing(); rnd = random.Random(0)
    items = [q for q in d["items"] if q["set"] == LB.STARTER and not q["hidden"]]
    old = []
    for k, n in LB.STARTER_MIX.items():
        c = [q for q in items if q["type"] == k]
        if k == "line":
            l = [q for q in c if q.get("stay", 0) >= 8]; c = l if len(l) >= n else c
        if k in ("hair", "scratch"):
            l = [q for q in c if q["stroke"]]; c = l if len(l) >= n else c
        c = sorted(c, key=lambda q: (-(q["fit"] + 0.3 * q["peak"]), q["id"]))[:n * 3]
        for _ in range(min(n, len(c))):
            q = c.pop(rnd.randrange(len(c))); old.append({"set": q["set"], "id": q["id"]})
    _need(LB.starter_mix() == old and len(old) == 39, "W3 the starter mix is the v1636 draw (39 defects)")


def w4(RC, FD):
    text = json.dumps({"v": 2, "level": "light wear", "seed": 2094697661})
    bank, _, rep = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=text)
    pane = RC.bank_of(text=text)
    _need([p["id"] for p in bank["pieces"]] == [p["id"] for p in pane["pieces"]] and "wear level 'light wear'" in rep,
          "W4 run and pane take the same %d defects, the report names the level" % len(bank["pieces"]))


def w5(RC, FD):
    H, W, n = 180, 240, 96
    x = np.full((H, W), 0.12, np.float32)
    px = []
    for lv in RC.WEAR:
        bank, _, _ = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=json.dumps({"v": 2, "level": lv, "seed": 2094697661}))
        RC._worlds.clear()
        wd = RC.world(bank, n, 2094697662, W, H, 1.0, 1.0, 1.0, "auto (scratches light, dirt dark)")
        s = 0
        for lt, dk in wd.layers(0, n):
            y = (1 - (1 - x) * (1 - lt)) * (1 - dk)
            s += int((np.abs(y - x) > 20 / 255).sum())
        px.append(s)
    _need(all(b > a for a, b in zip(px, px[1:])), "W5 marked pixels grow level by level %s" % px)


def w6(js, routes):
    ok = '"/uls/defects/mix?level="' in js and 'button("random draw"' in js
    ok &= '("GET", "/uls/defects/mix", handle_defects_mix)' in routes and "async def handle_defects_mix" in routes
    _need(ok, "W6 the browser's random draw asks /uls/defects/mix, the route is registered")


def setup(LB, SY):
    LB.listing()                                           # brings the starter set in
    o = os.path.join(tmp, "defects", "other_set")
    os.makedirs(o, exist_ok=True)
    ps, _ = SY.make_set(seed=99, per_kind=6, name="other_set")
    SY.write_set(ps, o, "other_set")
    os.remove(os.path.join(o, "starter.json"))


try:
    import torch  # noqa: F401
except Exception:
    torch = None
import ph_film_synth as SY
RC = load("ph_film_recipe", "ph_film_recipe.py")
LB = load("ph_film_library", "ph_film_library.py")
setup(LB, SY)
w1(RC, JS)
w2(RC, LB)
w3(LB)
if torch is not None:
    import ph_film_defects as FD
    w4(RC, FD)
    w5(RC, FD)
else:
    print("  skip  W4 / W5 (no torch)")
w6(JS, ROUTES)
base = list(_fails)
QUIET[0] = True
muts = [("sets ignored", lambda: w2(RC, load("ph_film_library", "ph_film_library.py", [("    want = set(sets) if sets else None", "    want = None")]))),
        ("a level missing in the browser", lambda: w1(RC, JS.replace('"heavily worn", ', '')))]
if torch is not None:
    muts.insert(0, ("the level's numbers ignored", lambda: (load("ph_film_recipe", "ph_film_recipe.py", [('"kinds": kinds_of(given) if given else wear_kinds(lv),', '"kinds": kinds_of(given),')]), w5(sys.modules["ph_film_recipe"], FD))))
for name, run in muts:
    _fails.clear()
    try:
        run()
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
    if not _fails:
        base.append("M " + name)
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1641_wear_levels")
sys.exit(1 if base else 0)
