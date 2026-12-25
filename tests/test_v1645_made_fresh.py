"""v1645: a wear level made fresh at run time -- the marks come from the two cores by seed, no set is read.

  F1  a recipe {"level", "seed", "fresh": true} with nothing picked: pieces_of() hands marks of all six kinds, as many
      per kind as fresh_counts() says; the same seed the same marks, another seed others; every mark carries an id
      from its shape and names its variety
  F2  no file of the library is touched: it works with an empty library and with the library's resolve() forbidden
  F3  picks win: a recipe with picks plays them, fresh or not; without "fresh" the level is drawn from the library
      as in v1641
  F4  Defect Bank run and FX Film's pane take the same marks; the report says they were made at run time; played
      over a dark frame the marks show
  F5  the browser: "made fresh" writes the level and a seed and nothing else, reads it back, and says so in its
      summary line
  M   mutations: "fresh" not read from the recipe -> F1 red; the seed left out of the making -> F1 red
"""
import importlib.util, json, os, re, shutil, subprocess, sys, tempfile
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
tmp = tempfile.mkdtemp(prefix="pls1645_")
UD.user_root = lambda: tmp
JS = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
TXT = lambda seed=2094697661, lv="light wear", **k: json.dumps(dict({"v": 2, "picks": [], "level": lv, "seed": seed, "fresh": True}, **k))


def f1(RC, SY):
    import ph_film_pieces as PC
    found, missing, how = RC.pieces_of(RC.parse(TXT()))
    ps = [p for _, p in found]
    want = SY.fresh_counts("light wear")
    cnt = {k: sum(1 for p in ps if p["type"] == k) for k in PC.TYPES}
    _need(how == "fresh" and not missing and cnt == want, "F1 made at run time: %s" % cnt)
    _need(all(f is None for f, _ in found) and all(PC.piece_id(p) == p["id"] and p["source"].get("variety") for p in ps), "F1 every mark has its id from its shape and names its variety")
    again = [p["id"] for _, p in RC.pieces_of(RC.parse(TXT()))[0]]
    SY._fresh.clear()
    cold = [p["id"] for _, p in RC.pieces_of(RC.parse(TXT()))[0]]
    other = [p["id"] for _, p in RC.pieces_of(RC.parse(TXT(seed=2094697662)))[0]]
    _need(again == cold == [p["id"] for p in ps], "F1 the same seed the same marks (kept and made again)")
    _need(not set(other) & set(cold), "F1 another seed: none of the same marks (%d against %d)" % (len(other), len(cold)))
    hv = SY.fresh_counts("badly scratched")
    _need(all(hv[k] > want[k] for k in want), "F1 a heavier level makes more different marks")


def f2(RC, LB):
    keep = LB.resolve
    LB.resolve = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("the library was read"))
    try:
        found, _, how = RC.pieces_of(RC.parse(TXT(seed=7)))
        _need(how == "fresh" and len(found) > 20 and not os.path.isdir(os.path.join(tmp, "defects")), "F2 no set is read, the library folder is not even made")
    except RuntimeError as e:
        _need(False, "F2 %s" % e)
    finally:
        LB.resolve = keep


def f3(RC, LB):
    LB.listing()                                           # brings the pack's sets in
    pk = LB.mix("light wear", 3)
    r = RC.parse(json.dumps({"v": 2, "picks": pk[:5], "level": "light wear", "seed": 1, "fresh": True}))
    found, _, how = RC.pieces_of(r)
    _need(how == "picked" and [p["id"] for _, p in found] == [e["id"] for e in pk[:5]], "F3 picks win over made fresh")
    found, _, how = RC.pieces_of(RC.parse(json.dumps({"v": 2, "level": "light wear", "seed": 3})))
    _need(how == "level" and [p["id"] for _, p in found] == [e["id"] for e in pk], "F3 without fresh the level is drawn from the library as before")


def f4(RC, FD):
    bank, sheet, rep = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=TXT())
    pane = RC.bank_of(text=TXT())
    _need([p["id"] for p in bank["pieces"]] == [p["id"] for p in pane["pieces"]] and "made new from numbers at run time" in rep
          and "wear level 'light wear'" in rep, "F4 run and pane take the same %d marks, the report says how they came" % len(bank["pieces"]))
    _need(sheet.shape[0] > 1 and sheet.shape[-1] == 3, "F4 the running sheet shows them")
    H, W, n = 180, 240, 96
    x = np.full((H, W), 0.12, np.float32)
    RC._worlds.clear()
    wd = RC.world(bank, n, 2094697662, W, H, 3.0, 1.0, 1.0, "auto (scratches light, dirt dark)")
    s = sum(int((np.abs((1 - (1 - x) * (1 - lt)) * (1 - dk) - x) > 20 / 255).sum()) for lt, dk in wd.layers(0, n))
    _need(s > 300, "F4 played over a dark frame the marks show (%d marked pixels in %d frames)" % (s, n))


def f5(js):
    ok = 'button("made fresh"' in js and "fresh() {" in js and "parseFresh" in js and 'button("random draw"' in js
    _need(ok, "F5 the browser has made fresh beside random draw")
    m = re.search(r"export const recipeText = .*?;\n(export function parseFresh.*?\n})", js, re.S)
    if not _need(bool(m) and shutil.which("node") is not None, "F5 recipeText / parseFresh found, node there"):
        return
    code = m.group(0).replace("export ", "") + """
const t = recipeText([], {}, {level: "heavily worn", seed: 42});
const o = JSON.parse(t);
console.log(JSON.stringify({keys: Object.keys(o).sort(), back: parseFresh(t), none: recipeText([], {}), picked: parseFresh(recipeText([{id: "dust_0000000000", set: "s"}], {}, {level: "x", seed: 1})),
  plain: parseFresh('{"v":2,"level":"worn print","seed":3}')}));"""
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60).stdout or "{}")
    _need(out.get("keys") == ["fresh", "level", "picks", "seed", "v"] and out.get("back") == {"level": "heavily worn", "seed": 42}, "F5 made fresh writes the level and a seed and reads them back")
    _need(out.get("none") == "" and out.get("picked") is None and out.get("plain") is None, "F5 nothing picked stays empty; picks or a plain level are not fresh")


try:
    import torch  # noqa: F401
except Exception:
    torch = None
import ph_film_synth as SY
RC = load("ph_film_recipe", "ph_film_recipe.py")
LB = load("ph_film_library", "ph_film_library.py")
f1(RC, SY)
f2(RC, LB)
f3(RC, LB)
if torch is not None:
    import ph_film_defects as FD
    f4(RC, FD)
else:
    print("  skip  F4 (no torch)")
f5(JS)
base = list(_fails)
QUIET[0] = True


def m_seed():
    S2 = load("ph_film_synth", "ph_film_synth.py", [("        rng = np.random.default_rng([key[1], j, 1645])", "        rng = np.random.default_rng([0, j, 1645])")])
    f1(load("ph_film_recipe", "ph_film_recipe.py"), S2)


muts = [("fresh not read from the recipe", lambda: f1(load("ph_film_recipe", "ph_film_recipe.py", [('"fresh": bool(d.get("fresh"))}', '"fresh": False}')]), SY)),
        ("the seed left out of the making", m_seed)]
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
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1645_made_fresh")
sys.exit(1 if base else 0)
