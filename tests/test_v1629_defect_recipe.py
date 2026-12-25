"""v1629: picked defects played over a film as a recipe.

  P1  text: the plain list of v1628 is a recipe with the standard numbers; numbers are held in their limits; broken is said
  W1  counts: a kind comes as often as it says, however many of it are picked; damage scales it; 0 is clean
  W2  spread: the marks of a kind are spread over the film, none of its stretches is empty
  W3  one more hair moves no line (each kind has its own chance); another seed is another film
  W4  any frame alone is the frame of the run; the film closes its loop; pane and run plan the same marks
  W5  a line runs the whole height and stays as long as in its clip, at most 60 frames; stay scales it
  W6  light marks lift, dark ones press; the strength per kind and per defect multiplies
  W7  per defect: often 0 never comes, 3 comes more often than 1
  S1  saved with its shapes: plays without the library; loads back as the same selection; no path from outside
  N1  FX Film: damage is appended; a recipe from the socket or by name is the one source of dirt; a lost name is said
  N2  without a recipe the node gives the same picture as before, whatever damage says
  J1  the pane's numbers are the server's; text and starter mix; what FX Film takes from the socket or the list
  M   mutations: the count from the selection -> W1 red; no spread -> W2 red; one chance for all kinds -> W3 red;
      the line not drawn out -> W5 red; dark laid as light -> W6 red; dust left on with a recipe -> N1 red
"""
import json, os, re, shutil, subprocess, sys, tempfile, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
JSD = os.path.join(ROOT, "web", "js")
sys.path.insert(0, NODES)
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(name, patch=(), file="ph_film_recipe.py"):
    src = open(os.path.join(NODES, file), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    m.__file__ = os.path.join(NODES, file)
    exec(compile(src, name, "exec"), m.__dict__)
    return m


import ph_film_pieces as PC
import ph_userdata as UD

tmp = tempfile.mkdtemp(prefix="pls1629_")
UD.user_root = lambda: tmp


def blot(kind, r, light, seed):
    t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    ring = [[round(float(r * (1 + 0.1 * np.sin(seed * a)) * np.cos(a)), 7), round(float(r * np.sin(a)), 7)] for a in t]
    return {"type": kind, "light": light, "peak": 0.8, "extent": 2 * r, "length": 0.0, "fit": 0.95, "ink": r * r, "bend": 0.0,
            "source": {"file": "synthetic.png", "width": 1000}, "shape": {"form": "outline", "soft": r / 10, "levels": [{"a": 0.8, "rings": [ring]}]}}


def line(stay, w=0.004, seed=1):
    y = np.linspace(-0.28, 0.28, 17)
    return {"type": "line", "light": True, "peak": 0.8, "extent": 0.56, "length": 0.56, "fit": 0.9, "ink": 1e-3, "bend": 0.01, "place": 0.4,
            "source": {"file": "synthetic.mp4", "frame": 3, "width": 1000}, "time": {"frames": stay, "fps": 24.0, "at_least": False},
            "shape": {"form": "stroke", "path": [[round(0.01 * seed * float(v), 6), round(float(v), 6)] for v in y], "w": [w] * 4, "a": [0.8] * 64}}


SRC = [line(20), line(200, seed=2)] + [blot("dust", 0.004 + 0.001 * i, True, i + 2) for i in range(6)] + [blot("dirt", 0.006, False, 2)] + \
      [blot("hair", 0.01 + 0.001 * i, False, i + 2) for i in range(3)]
PC.save_set(SRC, os.path.join(tmp, "defects", "s"), "s")
IDS = [PC.piece_id(p) for p in SRC]
W, H = 320, 240


def text(which, kinds=None, **per):
    return json.dumps({"v": 2, "picks": [dict({"set": "s", "id": IDS[i]}, **per.get("p%d" % i, {})) for i in which], "kinds": kinds or {}})


def count(R, which, kinds=None, damage=1.0, seed=3, n=1440, **per):
    w = R.world(R.bank_of(text=text(which, kinds, **per)), n, seed, W, H, damage)
    out = {}
    for e in w.events:
        out[e["kind"]] = out.get(e["kind"], 0) + 1
    return w, out


DUST = range(2, 8)


def check_count(R):
    _, a = count(R, [2], {"dust": {"often": 10}})
    _, b = count(R, DUST, {"dust": {"often": 10}})
    _, c = count(R, DUST, {"dust": {"often": 10}}, damage=2)
    _, z = count(R, DUST, {"dust": {"often": 10}}, damage=0)
    _need(abs(a["dust"] - 60) <= 1 and abs(b["dust"] - 60) <= 1 and abs(c["dust"] - 120) <= 1 and z == {}, "W1 as often as it says: one picked %s, six picked %s, damage 2 %s, 0 %s" % (
        a.get("dust"), b.get("dust"), c.get("dust"), z or 0))


def check_spread(R):
    worst = 99
    for s in range(6):
        w, _ = count(R, DUST, {"dust": {"often": 4}}, seed=s)
        t = np.array([e["t"] for e in w.events])
        worst = min(worst, int(np.histogram(t, bins=12, range=(0, 1440))[0].min()))
    _need(worst >= 1, "W2 no stretch of 120 frames without one (at least %d)" % worst)


def check_apart(R):
    a, _ = count(R, [0, 9])
    b, _ = count(R, [0, 9, 10, 11], {"hair": {"often": 9}})
    c, _ = count(R, [0, 9], seed=4)
    k = lambda w: [(e["t"], round(e["x"], 3)) for e in w.events if e["kind"] == "line"]
    _need(k(a) == k(b) and k(a) != k(c), "W3 more hairs move no line, another seed does")


def check_line(R):
    w, _ = count(R, [0], {"line": {"often": 8, "strong": 1}})
    e = w.events[0]
    lt, dk = next(w.layers(e["t"] + 2, 1))
    cover = float((lt.max(1) > 0.1).mean())
    long_, _ = count(R, [1])
    half, _ = count(R, [0], {"line": {"stay": 0.5}})
    _need(cover > 0.97 and dk.max() == 0, "W5 a line crosses the whole height (%.2f)" % cover)
    _need(e["n"] == 20 and long_.events[0]["n"] == 60 and half.events[0]["n"] == 10, "W5 it stays 20, a 200 one 60, half 10 (%d, %d, %d)" % (
        e["n"], long_.events[0]["n"], half.events[0]["n"]))


def check_tone(R):
    out = []
    g = np.full((H, W, 3), 0.5, np.float32)
    for which, kinds, per in (([2], {}, {}), ([8], {}, {}), ([8], {"dirt": {"strong": 0.5}}, {}), ([8], {"dirt": {"strong": 0.5}}, {"p8": {"strong": 0.5}})):
        b = R.bank_of(text=text(which, kinds, **per))
        e = R.world(b, 1440, 3, W, H).events[1]
        y = R.lay(g, b, 3, e["t"])
        out.append(float(y.max() - 0.5 if which == [2] else y.min() - 0.5))
    _need(out[0] > 0.15 and out[1] < -0.15 and 1.6 < out[1] / out[2] < 2.4 and 1.6 < out[2] / out[3] < 2.4, "W6 light lifts, dark presses, the strengths multiply (%s)" % np.round(out, 3))


try:
    R = load("plsr1629")
    r = R.parse(json.dumps([{"set": "s", "id": IDS[0]}]))
    r2 = R.parse(text([0], {"line": {"often": 9999, "strong": -1, "stay": "x"}, "dust": 7}))
    _need(r["kinds"] == R.KINDS and len(r["picks"]) == 1 and r2["kinds"]["line"] == {"often": 400.0, "strong": 0.0, "stay": 1.0} and
          r2["kinds"]["dust"] == R.KINDS["dust"] and R.parse("")["picks"] == [], "P1 the v1628 list, the limits, nothing")
    try:
        R.parse("{broken")
        _need(False, "P1 broken is said")
    except ValueError as e:
        _need("pick the defects again" in str(e), "P1 broken is said")
    check_count(R)
    check_spread(R)
    check_apart(R)

    b = R.bank_of(text=text(range(len(SRC)), {"dust": {"often": 60}, "line": {"often": 10}}))
    w = R.world(b, 48, 5, W, H)
    run = list(w.layers(0, 48))
    alone = [next(R.World(b["pieces"], b["recipe"]["kinds"], 48, 5, W, H).layers(f, 1)) for f in (0, 17, 47)]
    _need(all(np.array_equal(run[f][0], q[0]) and np.array_equal(run[f][1], q[1]) for f, q in zip((0, 17, 47), alone)), "W4 a frame alone is the frame of the run")
    x = np.full((H, W, 3), 0.5, np.float32)
    _need(np.array_equal(R.lay(x, b, 5, 3, 48), R.lay(x, b, 5, 51, 48)) and any(e["t"] + e["n"] > 48 for e in w.events), "W4 the loop closes")
    big = R.world(b, 1440, 5, 960, 720)
    small = R.world(b, 1440, 5, W, H)
    _need([(e["t"], e["kind"], round(e["x"] / 960, 5)) for e in big.events] == [(e["t"], e["kind"], round(e["x"] / W, 5)) for e in small.events], "W4 pane and run plan the same marks")
    png, cols, n = R.preview_png(b, 5, 160, 120, frames=24)
    import io
    from PIL import Image
    sh = np.asarray(Image.open(io.BytesIO(png)))
    _need(sh.shape == (3 * 120, 11 * 160, 3) and n == 24 and sh[..., 0].max() > 60 and sh[..., 2].max() == 0, "W4 the pane's sheet: light in red, dark in green")
    check_line(R)
    check_tone(R)
    w7, _ = count(R, [2, 3, 4], {"dust": {"often": 60}}, p2={"often": 0}, p3={"often": 3})
    c = {i: sum(e["p"]["id"] == IDS[i] for e in w7.events) for i in (2, 3, 4)}
    _need(c[2] == 0 and 2.5 < c[3] / max(1, c[4]) < 3.5, "W7 never, three times as often, once (%s)" % c)

    t = text([0, 2, 8], {"dust": {"often": 33}}, p2={"often": 2.0})
    name, n, missing = R.save("My Noir: 1/..\\x", t)
    _need(name in R.names() and os.sep not in name and n == 3 and not missing and os.listdir(os.path.join(tmp, "defect_recipes")) == [name + ".json"], "S1 saved as '%s'" % name)
    shutil.rmtree(os.path.join(tmp, "defects"))
    bk = R.load(name)
    _need(len(bk["pieces"]) == 3 and json.loads(R.as_text(bk))["picks"] == json.loads(t)["picks"] and bk["recipe"]["kinds"]["dust"]["often"] == 33
          and R.load("../defect_recipes/" + name) is None and R.load("none") is None, "S1 plays without the library, the same selection, no path from outside")
    PC.save_set(SRC, os.path.join(tmp, "defects", "s"), "s")

    try:
        import torch
    except ImportError:
        torch = None
        print("  skip  N1 / N2 (no torch)")
    if torch is not None:
        sys.path.insert(0, ROOT)
        pk = "plsn1629"
        import types
        for m in (pk, pk + ".nodes"):
            q = types.ModuleType(m)
            q.__path__ = [ROOT if m == pk else NODES]
            sys.modules[m] = q
        import importlib
        FXN = importlib.import_module(pk + ".nodes.ph_fx_nodes")
        importlib.import_module(pk + ".nodes.ph_userdata").user_root = lambda: tmp
        it = FXN.ULSFXFilm.INPUT_TYPES()["required"]
        _need(list(it)[list(it).index("profile_mix"):][:2] == ["profile_mix", "damage"] and it["damage"][1]["default"] == 1.0 and ("recipe: " + name) in it["defect_bank"][0], "N1 damage is appended, the recipe is in the list")
        base_w = {k: v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0] for k, v in it.items() if k not in ("image",)}
        img = torch.full((40, 120, 160, 3), 0.5)

        def film(**kw):
            q = FXN.ULSFXFilm().apply(img, **dict(base_w, **kw))["result"]
            return q[0].numpy(), q[1]

        def check_film():
            a, ra = film(bank=R.bank_of(text=text(range(len(SRC)), {"dust": {"often": 80}})), dust=1.0, scratches=1.0, defects=0.5)
            c, _ = film(bank=R.bank_of(text=text(range(len(SRC)), {"dust": {"often": 80}})))
            n_, rn = film(defect_bank="recipe: " + name)
            _need(np.array_equal(a, c) and np.abs(a - 0.5).max() > 0.1 and "one source of dirt" in ra and "'%s'" % name in rn, "N1 socket and name play, synthetic dust stays off")
        check_film()
        lost, rl = film(defect_bank="recipe: gone")
        _need(np.abs(lost - 0.5).max() < 1e-6 and "not found" in rl, "N1 a lost recipe is said")
        a, _ = film(dust=0.6, scratches=0.5)
        b2, _ = film(dust=0.6, scratches=0.5, damage=2.5)
        _need(np.array_equal(a, b2), "N2 without a recipe damage does nothing")

    js = open(os.path.join(JSD, "ph_defect_browser.js"), encoding="ascii").read()
    fx = open(os.path.join(JSD, "ph_fx.js"), encoding="ascii").read()
    grab = lambda n: {k: ({f: ([float(x) for x in v] if isinstance(v, list) else float(v)) for f, v in q.items()} if isinstance(q, dict) else [float(x) for x in q])
                      for k, q in json.loads(re.search(r"export const %s = (\{.*\});" % n, js).group(1)).items()}
    _need(grab("RECIPE") == R.KINDS and grab("LIMITS") == {k: list(v) for k, v in R.LIMITS.items()} and grab("EACH") == {k: list(v) for k, v in R.EACH.items()}, "J1 the pane's numbers are the server's")
    node = shutil.which("node")
    if node:
        d_ = tempfile.mkdtemp(prefix="pls1629js_")
        try:
            open(os.path.join(d_, "b.mjs"), "w").write(js.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {} };").replace(
                'import { api } from "../../scripts/api.js";', "const api = {};"))
            m = re.search(r"const RECIPE_PREFIX = .*?\nexport function damageSource\(node\) \{.*?\n\}\n", fx, re.S).group(0)
            open(os.path.join(d_, "f.mjs"), "w").write("const W = (n, k) => (n.widgets || []).find((w) => w.name === k); const SRC_PROFILE_ONLY = [];\n" + m)
            open(os.path.join(d_, "d.mjs"), "w").write(r'''
import * as B from "./b.mjs"; import * as F from "./f.mjs";
const items = []; for (const k in B.STARTER) for (let i = 0; i < 40; i++) items.push({ id: k + "_" + i, set: "s", type: k, light: true, size: 1, peak: .5, fit: .8 + i / 400, hidden: i === 39, stay: k === "line" ? i : undefined, stroke: i % 2 === 0 });
const mix = B.starterMix(items), per = {}; for (const p of mix) { const k = p.id.split("_")[0]; per[k] = (per[k] | 0) + 1; }
const t = B.recipeText([{ set: "s", id: "a", often: 2 }], B.parseKinds('{"kinds":{"dust":{"often":999}}}'));
const bank = (kind, picks) => ({ widgets: [{ name: "kind", value: kind }, { name: "picks", value: picks }] });
const film = (v, from) => ({ widgets: [{ name: "defect_bank", value: v }], inputs: [{ name: "bank", link: from ? 5 : null }], getInputNode: () => from });
const S = (v, f) => [F.damageSource(film(v, f)), F.recipeSource(film(v, f))];
console.log(JSON.stringify({ per, bad: mix.filter((p) => p.id.endsWith("_39") || (/hair|scratch/.test(p.id) && +p.id.split("_")[1] % 2) || (p.id.startsWith("line") && +p.id.split("_")[1] < 8)).length,
  starter: B.STARTER, back: B.parsePicks(t), dust: B.parseKinds(t).dust, old: B.parsePicks('[{"set":"s","id":"a"}]').length, none: B.recipeText([], {}),
  s: [S("none"), S("recipe: x"), S("profile: x"), S("b"), S("profile: x", bank("library (pick in the browser)", "T")), S("none", bank("auto", "T"))] }));
''')
            q = subprocess.run([node, "d.mjs"], cwd=d_, capture_output=True, text=True, timeout=60)
            g = json.loads(q.stdout) if q.returncode == 0 else {"error": q.stderr}
        finally:
            shutil.rmtree(d_, ignore_errors=True)
        _need(g.get("per") == g.get("starter", 0) and g.get("bad") == 0 and g.get("back") == [{"set": "s", "id": "a", "often": 2}] and g.get("dust", {}).get("often") == 400
              and g.get("old") == 1 and g.get("none") == "", "J1 starter mix, text there and back %s" % g.get("error", ""))
        _need(g.get("s") == [["synthetic", None], ["recipe", {"name": "x"}], ["profile", None], ["bank", None], ["recipe", {"picks": "T"}], ["synthetic", None]], "J1 what FX Film takes: the browser on the socket before the list")
    else:
        print("  skip  J1 (no node binary)")

    base = list(_fails)
    QUIET[0] = True
    muts = [("the count from the selection", check_count, [('want = kinds[k]["often"] * o', 'want = len(ps) * kinds[k]["often"] * o')]),
            ("no spread", check_spread, [("t = (i + 0.08 + 0.84 * rng.random()) / m * self.n", "t = rng.random() * self.n")]),
            ("one chance for all kinds", check_apart, [("        for j, k in enumerate(KINDS):", "        one = np.random.default_rng(int(seed))\n        for j, k in enumerate(reversed(KINDS)):"),
                                                       ("rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, j, 1629])", "rng = one")]),
            ("the line not drawn out", check_line, [("need * 1.04 / max(L, 1e-6)", "1.0")]),
            ("dark laid as light", check_tone, [("o = lt if e[\"light\"] else dk", "o = lt")])]
    for nm, run_, patch in muts:
        _fails.clear()
        try:
            run_(load("plsm", patch))
        except Exception:
            _fails.append("raised")
        print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % nm)
        base += [] if _fails else ["M " + nm]
    if torch is not None:
        src = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
        a = "if prof_src or recipe is not None else {}"
        assert src.count(a) == 1
        exec(compile(src.replace(a, "if prof_src else {}"), FXN.__file__, "exec"), FXN.__dict__)
        _fails.clear()
        check_film()
        print(("  ok    " if _fails else "  FAIL  ") + "M dust left on with a recipe -> red")
        base += [] if _fails else ["M dust left on"]
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1629_defect_recipe")
sys.exit(1 if base else 0)
