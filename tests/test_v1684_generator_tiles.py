"""v1684: the generator's marks as tiles in the Defect Bank's browser, one of them kept by a double click.

  G1  made() lists exactly the marks the run takes for that recipe (ids and order), kinds and varieties left out are
      not there; a recipe without a generator says so; nothing is written
  G2  every listed mark has a running thumbnail; an unknown id has none
  G3  keep() writes one file into the set "from_generator", twice is still one, it resolves as a pick with the same
      shape; it works after the server forgot the tiles; an id the recipe does not make, or no id at all: nothing
  J1  madeKey: another level, seed, kind or variety left out = other marks; numbers and switches = the same ones
  J2  the browser: tiles of the generator carry no library cross, a double click keeps; the routes are there, keeping
      is refused from outside like every writing route
  M   mutations: the kinds left out ignored -> G1; kept under another set -> G3; the seed not in the key -> J1
"""
import json, os, re, shutil, subprocess, sys, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1684_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC
import ph_film_library as LB0
_fails, QUIET = [], [False]
SEED = 2094697661
R = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "faint (barely visible)", "seed": SEED, "fresh": True}, **k))
JS = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
RT = open(os.path.join(NODES, "ph_film_routes.py"), encoding="utf-8").read()   # public build: the film routes live in ph_film_routes.py


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def patched(a, b):
    src = open(os.path.join(NODES, "ph_film_library.py"), encoding="utf-8").read()
    assert src.count(a) == 1, a
    m = types.ModuleType("lb_t"); m.__file__ = os.path.join(NODES, "ph_film_library.py"); m.__package__ = ""
    exec(compile(src.replace(a, b), "lb_t", "exec"), m.__dict__)
    return m


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def g1(LB):
    t = R(off=["dirt", "hair"], shape={"dust": {"no": ["compact, hard edge"]}})
    a = LB.made(t); run = [p["id"] for _d, p in RC.pieces_of(RC.parse(t))[0]]
    _need([q["id"] for q in a["items"]] == run and len(run) > 5 and {q["type"] for q in a["items"]} == {"line", "scratch", "dust", "abrasion"}, "G1 the tiles are the run's marks (%d)" % len(run))
    _need(raises(lambda: LB.made("")) and raises(lambda: LB.made('{"v":2,"picks":[]}')) and not os.path.isdir(os.path.join(LB.root(), "from_generator")), "G1 no generator: said so; nothing written")
    return a["items"]


def g2(LB, items):
    th = [LB.made_thumb(q["id"]) for q in items[:4]]
    _need(all(b and b[:4] == b"RIFF" and b[8:12] == b"WEBP" for b in th) and LB.made_thumb("dust_0000000000") is None, "G2 running thumbnails; none for an unknown id")


def g3(LB, items):
    t = R(off=["dirt", "hair"], shape={"dust": {"no": ["compact, hard edge"]}})
    d = os.path.join(LB.root(), "from_generator"); q = items[-1]
    k = LB.keep(q["id"], t); k2 = LB.keep(q["id"], t)
    LB._made.clear(); r = LB.keep(items[0]["id"], t)
    files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
    found, miss = LB.resolve([{"set": "from_generator", "id": q["id"]}])
    src = [p for _d, p in RC.pieces_of(RC.parse(t))[0] if p["id"] == q["id"]][0]
    _need(k == k2 and k["set"] == "from_generator" and r and files == sorted([q["id"] + ".json", items[0]["id"] + ".json"]) and not miss
          and found[0][1]["shape"] == src["shape"] and any(i["id"] == q["id"] and i["set"] == "from_generator" for i in LB.listing()["items"]), "G3 kept once, picked like any other, the same shape")
    bad = [None, "x", "../../evil", "dust_0000000000", "dust_00000000zz"]
    _need(all(LB.keep(b, t) is None for b in bad) and len(os.listdir(d)) == len(files), "G3 no such mark: nothing written")


def j1(src):
    node = shutil.which("node")
    if not node:
        print("  skip  J1 (no node binary)")
        return
    d = tempfile.mkdtemp(dir=tmp)
    open(os.path.join(d, "b.mjs"), "w").write(src.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {} };").replace('import { api } from "../../scripts/api.js";', "const api = {};"))
    v = [R(), R(seed=5), R(level="worn print"), R(off=["dust"]), R(shape={"dust": {"no": ["compact, hard edge"]}}), R(gate="super 8", leak=3), R(shape={"dust": {"size": 2}}), ""]
    open(os.path.join(d, "d.mjs"), "w").write('import * as B from "./b.mjs";\nconsole.log(JSON.stringify(%s.map(B.madeKey)));\n' % json.dumps(v))
    q = subprocess.run([node, "d.mjs"], cwd=d, capture_output=True, text=True, timeout=60)
    k = json.loads(q.stdout) if q.returncode == 0 else [q.stderr[-200:]] * 8
    _need(len(set(k[:5])) == 5 and k[5] == k[0] and k[6] == k[0] and k[7] == "", "J1 madeKey: level, seed, kinds and varieties; not switches or sizes")


def j2():
    ok = "if (!q.made) t.append(x);" in JS and "if (q.made) this.keepMade(q); else this.enlist(q);" in JS and '"made=1"' in JS
    keep = RT[RT.index("async def handle_defects_keep"):RT.index("async def handle_defects_hide")]
    _need(ok and '"/uls/defects/made"' in RT and '"/uls/defects/keep"' in RT and "_lan_deny(request)" in keep, "J2 tiles, double click, routes; keeping is guarded")


it = g1(LB0); g2(LB0, it); g3(LB0, it); j1(JS); j2()
base = list(_fails); QUIET[0] = True
shutil.rmtree(os.path.join(LB0.root(), "from_generator"))
for name, fn in (("kinds left out ignored", lambda: g1(patched('skip=rec.get("off"), drop', 'skip=None, drop'))),
                 ("kept under another set", lambda: g3(patched('d = os.path.join(base or root(), KEPT_SET)', 'd = os.path.join(base or root(), "polyhedron_wear")'), it)),
                 ("the seed not in the key", lambda: j1(JS.replace("JSON.stringify([f.level, f.seed,", "JSON.stringify([f.level, 0,")))):
    _fails.clear()
    try:
        fn()
    except Exception as e:
        _fails.append(str(e))
    print(("  ok    " if _fails else "  FAIL  ") + "mutation '%s' is caught" % name)
    if not _fails:
        base.append("mutation " + name)
shutil.rmtree(tmp, ignore_errors=True)
print("test_v1684: %s" % ("RED: " + "; ".join(base) if base else "all green"))
sys.exit(1 if base else 0)
