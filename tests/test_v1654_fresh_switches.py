"""v1654: the switches of a film made fresh -- in the Defect Bank's browser AND from a console; light leaks coloured by
the picture ("auto"); a film made fresh saved by name.

  F1  FRESH of the browser = FRESH of nodes/ph_film_recipe.py (keys, choices, order; the first is the default)
  F2  the browser: recipeText writes a switch only when it is not the default (v1645's shape stays as it was),
      parseFresh reads every switch back, a value it does not know falls to the default
  F3  Python reads the browser's text: gate / leak / leak_tone / slip / time arrive in the bank; fresh_text() writes
      exactly the browser's text again (the same characters)
  F4  leak colour "auto": white on a black and white picture, warm on a colour one; a named tone wins; the default of
      a recipe without leak_tone is "auto"
  F5  saved by name: save() keeps level, seed and switches of a film made fresh; load() gives the same bank as the
      text (window, leaks, slips, marks); as_text() gives the text back; FX Film plays it by name (torch)
  F6  the browser has the switch row, shows it only for a film made fresh, keeps the switches when "made fresh" is
      pressed again, loads and saves a film made fresh by name
  F7  the console: fresh --save, list, show
  M   mutations: a choice dropped from the browser's FRESH -> F1 red; auto tone always warm -> F4 red
"""
import importlib.util, json, os, re, shutil, subprocess, sys, tempfile, types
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
tmp = tempfile.mkdtemp(prefix="pls1654_")
UD.user_root = lambda: tmp
JS0 = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
SEED = 2094697661


def js_fresh(js):
    m = re.search(r"export const FRESH = (\{.*?\});", js)
    return json.loads(m.group(1)) if m else None


def f1(js, RC):
    _need(js_fresh(js) == RC.FRESH, "F1 FRESH of the browser = FRESH of ph_film_recipe (%s)" % ", ".join(RC.FRESH))


def node_js(js, body):
    m = re.search(r"export const recipeText = .*?;\n(export function parseFresh.*?\n})", js, re.S)
    if not m or shutil.which("node") is None:
        return None
    r = subprocess.run(["node", "-e", m.group(0).replace("export ", "") + "\n" + body], capture_output=True, text=True, timeout=60)
    return json.loads(r.stdout or "null")


def f2(js):
    out = node_js(js, """
const plain = JSON.parse(recipeText([], {}, {level: "worn print", seed: 9, gate: "auto", leak: "auto", time: "episodes"}));
const t = recipeText([], {}, {level: "heavily worn", seed: 42, gate: "worn gate", leak: "2", leak_tone: "white", slip: "none", time: "even"});
console.log(JSON.stringify({plain: Object.keys(plain).sort(), t, back: parseFresh(t),
  odd: parseFresh(recipeText([], {}, {level: "light wear", seed: 1, gate: "a door", leak: 99, time: "never"}))}));""")
    if not _need(out is not None, "F2 recipeText / parseFresh found, node there"):
        return None
    _need(out["plain"] == ["fresh", "level", "picks", "seed", "v"], "F2 defaults are not written: %s" % out["plain"])
    _need(out["back"] == {"level": "heavily worn", "seed": 42, "gate": "worn gate", "leak": 2, "leak_tone": "white", "slip": "none", "time": "even"},
          "F2 every switch read back: %s" % out["back"])
    # AMENDED v1658: a number of one's own for leaks and slips stays (held to 0..60 as the recipe holds it)
    _need(out["odd"] == {"level": "light wear", "seed": 1, "leak": 60}, "F2 values the browser does not offer fall to the default; a number for leaks stays, held to 60")
    return out["t"]


def f3(RC, t):
    r = RC.parse(t)
    b = RC.bank_of(text=t)
    rc = b["recipe"]
    _need(r["gate"] == "worn gate" and [g["made"]["variety"] for g in b["gates"]] == ["worn gate"], "F3 the window the browser chose is made")
    _need(rc["leak"] == 2.0 and rc["leak_tone"] == "white" and rc["slip"] == 0.0 and rc["time"] == "even", "F3 leaks, colour, slips and time arrive in the bank")
    _need(RC.fresh_text(r) == t, "F3 fresh_text() writes the browser's text again")
    d = RC.bank_of(text=json.dumps({"v": 2, "picks": [], "level": "badly scratched", "seed": SEED, "fresh": True}))["recipe"]
    _need(d["leak"] == 3.0 and d["slip"] == 2.0 and d["leak_tone"] == "auto" and d["time"] == "episodes", "F3 nothing set: by the wear level, colour auto")


def f4(LK):
    grey = np.full((60, 80, 3), 0.4, np.float32)
    col = grey.copy(); col[..., 0] = 0.7; col[..., 2] = 0.2
    # AMENDED v1662: on a colour picture "auto" is the burn's run of colours (was the one tone "warm")
    _need(LK.tone_of(grey, "auto") == "white" and LK.tone_of(col, "auto") == LK.ON_COLOUR and LK.tone_of(grey, "red") == "red", "F4 auto: white on black and white, burn on colour; a named tone wins")
    eps = LK.plan(240, SEED, 60.0)
    on = [k for k in range(240) if any(LK.field(e, 80, 60, k, 240) is not None for e in eps)]
    if not _need(bool(on), "F4 a leak is on in some frame"):
        return
    y = LK.lay(grey, eps, on[0], 240)
    onc = [k for k in range(240) if any(LK.field_colour(e, 80, 60, k, 240) is not None for e in eps)]   # AMENDED v1662: on colour film the light comes in flashes
    c = LK.lay(col, eps, onc[0] if onc else on[0], 240)
    _need(float(np.abs(y[..., 0] - y[..., 2]).max()) < 1e-6 and float((y - grey).max()) > 0.05, "F4 lay() on a black and white picture by default: grey light, it stays black and white")
    li = (c - col) / (1.0 - col)                               # AMENDED v1662: the light itself (the picture is red already)
    _need(float(li[..., 0].max()) > float(li[..., 2].max()) + 0.02, "F4 on a colour picture: warm light")


def f5(RC, t):
    stem, n, _ = RC.save("Noir Made Fresh", t)
    b = RC.load(stem)
    a = RC.bank_of(text=t)
    _need(stem in RC.names() and n == len(a["pieces"]) > 0, "F5 saved by name (%s, %d marks)" % (stem, n))
    same = b is not None and [p["id"] for p in b["pieces"]] == [p["id"] for p in a["pieces"]] and b["gates"][0]["made"] == a["gates"][0]["made"] \
        and all(b["recipe"][k] == a["recipe"][k] for k in ("leak", "leak_tone", "slip", "time", "scene"))
    _need(same and b["recipe"]["name"] == stem, "F5 load() gives the bank of the text")
    _need(b is not None and RC.as_text(b) == t, "F5 as_text() gives the text back (the browser loads it)")
    if not importlib.util.find_spec("torch"):
        print("  skip  F5 FX Film (no torch)")
        return
    import torch
    for m in ("pls1654", "pls1654.nodes"):
        q = types.ModuleType(m)
        q.__path__ = [ROOT if m == "pls1654" else NODES]
        sys.modules[m] = q
    importlib.import_module("pls1654.nodes.ph_userdata").user_root = lambda: tmp
    FXN = importlib.import_module("pls1654.nodes.ph_fx_nodes")
    it = FXN.ULSFXFilm.INPUT_TYPES()["required"]
    base = {k: v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0] for k, v in it.items() if k != "image"}
    names = it["defect_bank"][0]
    _need("recipe: " + stem in names, "F5 FX Film lists it in defect_bank")
    img = torch.full((4, 90, 160, 3), 0.5)
    q = FXN.ULSFXFilm().apply(img, **dict(base, defect_bank="recipe: " + stem, damage=0.0, gate=1.0))["result"]
    o = q[0].numpy()
    _need(float(o[:, 45, 0].mean()) < 0.15 and "frame window: worn gate" in q[1], "F5 FX Film plays it by name: the worn window is laid")


def f6(js):
    ok = all(s in js for s in ('this.freshRow', 'this.freshRow.style.display = fr ? "" : "none"', 'Object.assign({}, was, { level:',
                                'const fr = parseFresh(t);', 'const made = !this.picks.length && parseFresh(', 'freshSet(k, v)'))
    _need(ok, "F6 the switch row, shown only for a film made fresh; made fresh keeps the switches; load and save by name")
    _need(all(k in js for k in ('["gate", "window"', '["leak", "light leaks"', '["leak_tone", "leak colour"', '["slip", "slips"', '["time", "time"')),
          "F6 one switch per key, each with its help")


def f7():
    d = os.path.join(tmp, "console")
    cmd = [sys.executable, os.path.join(NODES, "ph_film_recipe.py")]
    a = subprocess.run(cmd + ["fresh", "--level", "light wear", "--seed", "5", "--gate", "none", "--leak", "1", "--save", "cons", "--folder", d],
                       capture_output=True, text=True, timeout=300)
    b = subprocess.run(cmd + ["list", "--folder", d], capture_output=True, text=True, timeout=120)
    c = subprocess.run(cmd + ["show", "cons", "--folder", d], capture_output=True, text=True, timeout=300)
    t = a.stdout.strip().splitlines()[-1] if a.stdout.strip() else ""
    _need(a.returncode == 0 and t == '{"v":2,"picks":[],"level":"light wear","seed":5,"fresh":true,"gate":"none","leak":1}', "F7 fresh prints the widget's text: %s" % t)
    _need(b.stdout.split() == ["cons"] and c.returncode == 0 and c.stdout.startswith(t), "F7 list and show")


RC = load("rc1654", "ph_film_recipe.py")
LK = load("ph_film_leak", "ph_film_leak.py")
f1(JS0, RC)
t = f2(JS0)
if t:
    f3(RC, t)
    f5(RC, t)
f4(LK)
f6(JS0)
f7()
base = list(_fails)
QUIET[0] = True
for what, run in (("a choice dropped from the browser's FRESH -> F1 red",
                   lambda: f1(JS0.replace(', "projected"], "leak"', '], "leak"', 1), RC)),   # AMENDED v1657 / v1663 / v1673: the list's last window
                  ("auto tone always warm -> F4 red",
                   lambda: f4(load("ph_film_leak", "ph_film_leak.py", [('    if tone in TONES:\n        return tone', '    if True:\n        return "warm"')])))):
    _fails.clear()
    try:
        run()
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M " + what)
    if not _fails:
        base.append("M " + what)
load("ph_film_leak", "ph_film_leak.py")
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1654_fresh_switches")
sys.exit(1 if base else 0)
