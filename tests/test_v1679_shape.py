"""v1679: the shape of a kind -- its size and which varieties the generator makes.

  S1  "shape" is held to what there is: a size within 0.25..4 (1 is not kept), only varieties of the kind, kinds
      at their defaults dropped; a look overrides it
  S2  varieties left out are not made, the others keep their proportions; all of a kind's varieties out = the kind
      is not made; without a shape the marks are the ones of v1676
  S3  size at draw time: dust twice as large covers about three to four times the area (small specks stay under a pixel), a line twice as wide twice; other
      kinds are untouched; the plan (when and where) is the same film
  S4  the text keeps the shape (Python and browser), the bank's recipe carries it, the preview's key knows it
  S5  the pane (run in node): varieties = Python; a size is held and 1 dropped; a variety off and on; the last
      variety stays; a look holds it
  S6  the console: --shape
  M   mutations: the size not applied when drawing -> S3 red; dropped varieties made all the same -> S2 red
"""
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys, tempfile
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


def load(file, patch=()):
    src = open(os.path.join(NODES, file), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(file[:-3] + "_t", loader=None))
    m.__file__ = os.path.join(NODES, file); m.__package__ = ""
    exec(compile(src, file[:-3] + "_t", "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1679_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC0
import ph_film_synth as SY0
SEED = 2094697661
JSM = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
JSB = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
BASE = {"v": 2, "picks": [], "level": "heavily worn", "seed": SEED, "fresh": True, "leak": "none", "slip": "none", "gate": "none"}
T = lambda **k: json.dumps(dict(BASE, **k))
NO = ["straight hairline", "dashed (3+ pieces)"]


def s1(RC):
    sh = RC.parse(T(shape={"scratch": {"size": 9, "no": NO + ["compact, hard edge", "x"]}, "dust": {"size": 1.0}, "hair": {"size": 0.1}, "nonsense": {"size": 2}}))["shape"]
    _need(sh == {"scratch": {"size": 4.0, "no": NO}, "hair": {"size": 0.25}}, "S1 held to what there is (%s)" % sh)
    _need(RC.parse(T(look="super 8 home movie", shape={"dust": {"size": 2}}))["shape"] == {} and RC.parse(T())["shape"] == {}, "S1 a look overrides it; none = none")


def bare(o):
    """AMENDED v1687/v1688: the running lines are drawn straight since v1687 -- the digests hold everything but how a line
    wanders (its x, its bend, the id made from them); the values were computed with v1686's code."""
    o = json.loads(json.dumps(o))
    for p in o:
        if p["type"] == "line":
            p.pop("id", None); p.pop("bend", None); p["shape"]["path"] = [q[1] for q in p["shape"]["path"]]
    return o


def s2(RC, SY):
    SY._fresh.clear()
    b = RC.pieces_of(RC.parse(T(shape={"scratch": {"no": NO}})))[0]
    sc = [p["source"]["variety"] for _f, p in b if p["type"] == "scratch"]
    want = SY.fresh_counts("heavily worn")
    _need(len(sc) == want["scratch"] and not set(sc) & set(NO) and len(set(sc)) >= 3, "S2 the varieties left out are not made, the count stays (%d scratches of %d varieties)" % (len(sc), len(set(sc))))
    allno = [n for n, _s in RC.varieties_of("dirt")]
    c = [p["type"] for _f, p in RC.pieces_of(RC.parse(T(shape={"dirt": {"no": allno}})))[0]]
    _need("dirt" not in c and c.count("dust") == want["dust"], "S2 all of a kind's varieties out: the kind is not made")
    plain = [p for _f, p in RC.pieces_of(RC.parse(T(level="worn print")))[0]]
    _need(hashlib.md5(json.dumps(bare(plain), sort_keys=True).encode()).hexdigest() == "0cc1b7cb31dbdff8f4220a03ae95c92f", "S2 without a shape: the marks of v1676")
    others = [p for _f, p in b if p["type"] != "scratch"]
    _need(others == [p for _f, p in RC.pieces_of(RC.parse(T()))[0] if p["type"] != "scratch"], "S2 the other kinds are the same marks")


def s3(RC):
    area = lambda bank, k: float(sum((l > 0.02).sum() + (d > 0.02).sum() for l, d in RC.world(bank, 240, SEED, 320, 240).layers(0, 240, show={"made:" + k})))
    b0, b2 = RC.bank_of(text=T()), RC.bank_of(text=T(shape={"dust": {"size": 2}, "line": {"size": 2}}))
    rd, rl, rh = area(b2, "dust") / area(b0, "dust"), area(b2, "line") / area(b0, "line"), area(b2, "hair") / area(b0, "hair")
    _need(2.3 < rd < 5.0 and 1.5 < rl < 2.6 and rh == 1.0, "S3 dust x2 covers %.1f times the area, lines x2 %.1f times, hair %.2f" % (rd, rl, rh))
    w0, w2 = RC.world(b0, 240, SEED, 320, 240), RC.world(b2, 240, SEED, 320, 240)
    _need(w0 is not w2 and [(e["kind"], e["t"], e["n"], round(e["x"], 3)) for e in w0.events] == [(e["kind"], e["t"], e["n"], round(e["x"], 3)) for e in w2.events], "S3 the plan is the same film")


def s4(RC):
    shp = {"scratch": {"size": 1.5, "no": ["wavy or S-shaped"]}}
    t = RC.fresh_text(RC.parse(T(shape=shp)))
    _need(json.loads(t)["shape"] == shp and "shape" not in json.loads(RC.fresh_text(RC.parse(T()))) and RC.bank_of(text=t)["recipe"]["shape"] == shp, "S4 the text and the bank keep the shape")
    _need(RC._switches(RC.bank_of(text=t)) != RC._switches(RC.bank_of(text=T())), "S4 the preview's key knows it")
    m = re.search(r"export const recipeText = .*?;\n(export function parseFresh.*?\n})", JSB, re.S)
    code = m.group(0).replace("export ", "") + "\nconst t = %s; const fr = parseFresh(t); console.log(JSON.stringify([fr.shape, JSON.parse(recipeText([], {}, fr)).shape, parseFresh(%s).shape === undefined]));" % (json.dumps(t), json.dumps(T(look="super 8 home movie", shape=shp)))
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    _need(json.loads(r.stdout or "[]") == [shp, shp, True], "S4 the browser keeps it when it writes the recipe (a look drops it)")


def s5(RC, src=None):
    J = src or JSM
    a = re.search(r"export const recipeText = .*?;\n(export function parseFresh.*?\n})", JSB, re.S)
    p = re.search(r"export function parsePicks.*?\n}", JSB, re.S)
    m = re.search(r"// -+ plain logic\n(.*?)// -+ the graph", J, re.S)
    k = re.search(r"export const KINDS = .*?const PROP = ", J, re.S)
    code = (a.group(0) + "\n" + p.group(0) + "\n" + k.group(0) + '"x";\n' + m.group(1)).replace("export ", "") + """
const J = (o) => JSON.stringify(o), t = J({v:2, picks:[], level:"light wear", seed:7, fresh:true});
const a = shapeSet(t, "scratch", "size", 9), b = shapeSet(J(Object.assign({v:2, picks:[]}, a.fresh, {fresh:true})), "scratch", "size", 1);
const c = shapeSet(t, "dust", "var:ring or hollow", false), d = shapeSet(J(Object.assign({v:2, picks:[]}, c.fresh, {fresh:true})), "dust", "var:ring or hollow", true);
let last = t; for (const n of VARIETIES.line.slice(0, -1)) last = J(Object.assign({v:2, picks:[]}, shapeSet(last, "line", "var:" + n, false).fresh, {fresh:true}));
console.log(J({V: VARIETIES, S: SIZE, a: a.fresh.shape, b: b.fresh.shape === undefined, c: c.fresh.shape, d: d.fresh.shape === undefined, last: shapeSet(last, "line", "var:" + VARIETIES.line[VARIETIES.line.length - 1], false),
  look: shapeSet(J({v:2, picks:[], level:"worn print", seed:7, fresh:true, look:"super 8 home movie"}), "dust", "size", 2), bad: shapeSet(t, "dust", "var:nonsense", false), st: stateOf(J(Object.assign({v:2, picks:[]}, c.fresh, {fresh:true}))).shape}));"""
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    try:
        o = json.loads(r.stdout or "{}")
    except Exception:
        o = {}
    if not _need(bool(o), "S5 the pane's logic runs in node (%s)" % (r.stderr or "")[-200:].strip()):
        return
    _need(o["V"] == {k: [n for n, _s in RC.varieties_of(k)] for k in RC.KINDS} and tuple(o["S"]) == RC.SIZE, "S5 varieties and size limits: pane = Python")
    _need(o["a"] == {"scratch": {"size": 4}} and o["b"] is True and o["c"] == {"dust": {"no": ["ring or hollow"]}} and o["d"] is True and o["st"] == o["c"], "S5 a size is held, 1 is dropped; a variety off and on again")
    _need(o["last"] is None and o["look"] is None and o["bad"] is None, "S5 the last variety stays; a look holds the shape; unknown varieties mean nothing")
    _need('shapeSet(src.text, k, "size", num.value)' in J and 'shapeSet(src.text, k, "var:" + name, c.checked)' in J, "S5 the rows write through it")


def s6():
    r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "fresh", "--level", "light wear", "--seed", "7", "--shape", '{"dust": {"size": 2, "no": ["ring or hollow"]}}'], capture_output=True, text=True, timeout=120)
    d = json.loads((r.stdout or "{}").strip().splitlines()[-1])
    _need(d.get("shape") == {"dust": {"size": 2.0, "no": ["ring or hollow"]}}, "S6 the console: --shape (%s)" % d.get("shape"))


s1(RC0); s2(RC0, SY0); s3(RC0); s4(RC0); s5(RC0); s6()
base = list(_fails)
QUIET[0] = True
def mut_s2():
    SY = load("ph_film_synth.py", [("if left[kind] is None:", "if True:")])
    RC = load("ph_film_recipe.py")
    RC._mod = lambda n: SY if n == "ph_film_synth" else RC0._mod(n)
    s2(RC, SY)
for name, fn in (("the size not applied when drawing -> S3 red", lambda: s3(load("ph_film_recipe.py", [('size=e["k"] * self._sz.get(e["kind"], 1.0)', 'size=e["k"]')]))),
                 ("dropped varieties made all the same -> S2 red", mut_s2)):
    _fails.clear()
    try:
        fn()
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M " + name)
    if not _fails:
        base.append("M " + name)
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1679_shape")
sys.exit(1 if base else 0)
