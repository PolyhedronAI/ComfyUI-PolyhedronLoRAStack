# -*- coding: utf-8 -*-
"""v1692: the Defect Generator shows its marks and lets them be picked by hand.

  R  a mark has a name (kind, seed, try, capped); made again from its name it is the same mark
  H  a selection plays instead of the seed's stock -- through the node, through a Film Composer, with kinds left out
  O  random_seed wired: its stock plays, the selection rests
  T  the pane's tiles: the seed's marks with their names, the selection's tiles from any seed
  C  compose: Python = JS with a selection; the pane's plain logic
  N  the node's fields (picks appended, random_seed an input only); nothing picked = the node of before
  M  mutations
"""
import importlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
R = importlib.import_module("ph_film_recipe")
SY = importlib.import_module("ph_film_synth")
GN = importlib.import_module("ph_film_generator")
MO = importlib.import_module("ph_film_monitor")
fails = []


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


ids = lambda ps: [p["id"] for p in ps]
pool = SY.fresh("light wear", 31, cap=True)
raw = SY.fresh("light wear", 31)
refs = [SY.ref_of(p, True) for p in pool if p["type"] in ("hair", "line")][:6] + [SY.ref_of(p) for p in raw if p["type"] == "dust"][:3]
want = [p["id"] for p in pool if p["type"] in ("hair", "line")][:6] + [p["id"] for p in raw if p["type"] == "dust"][:3]

# ---- R
got, lost = SY.picked(refs)
ok("R1 made again from its name: the same marks, in the order picked", ids(got) == want and lost == 0)
SY._picked.clear(); SY._fresh.clear()
ok("R2 ... from nothing remembered too", ids(SY.picked(refs)[0]) == want)
ok("R3 a name that makes nothing is counted, not played", SY.picked(refs + [{"k": "hair", "s": 31, "t": 99999, "c": 1}])[1] == 1)
ok("R4 names are held to what a name may be", SY.refs_of([{"k": "x", "s": 1, "t": 1}, {"k": "hair"}, "a", {"k": "hair", "s": 1, "t": 2, "c": 5}, {"k": "hair", "s": 1, "t": 2, "c": 1}]) == [{"k": "hair", "s": 1, "t": 2, "c": 1}])
ok("R5 the stock of before is untouched", ids(SY.fresh("light wear", 31)) == ids(raw) and ids(SY.fresh("light wear", 31, cap=True)) == ids(pool))

# ---- H, O
G = GN.ULSDefectGenerator()
b = G.make(5, "normal", True, "", json.dumps(refs))[0]
ok("H1 the node: the selection plays, whatever the seed", ids(b["pieces"]) == want and b["recipe"]["gen"]["made"] == SY.refs_of(refs))
film = MO.ULSFilmMonitor().show(wear="light wear", film='{"v":1,"off":["dust"]}', generator=b)["result"][0]
ok("H2 through the composer; a kind left out there is left out", ids(film["pieces"]) == [i for i in want if not i.startswith("dust")] and film["recipe"]["wear"] == "light wear")
plain = G.make(5, "some", True, "", "")[0]
ok("H3 nothing picked: the seed's stock, as before", ids(plain["pieces"]) == ids(SY.fresh("light wear", 5, cap=True)) and "made" not in plain["recipe"]["gen"])
o = G.make(5, "some", True, "", json.dumps(refs), random_seed=2 ** 40 + 3)
ok("O1 random_seed wired: its stock plays, the selection rests", ids(o[0]["pieces"]) == ids(SY.fresh("light wear", (2 ** 40 + 3) % GN.SEEDS, cap=True)) and "rests" in o[2] and "made" not in o[0]["recipe"]["gen"])
try:
    G.make(5, "some", True, "", json.dumps([{"k": "hair", "s": 31, "t": 99999, "c": 1}]))
    ok("H4 a selection of which nothing can be made is said", False)
except ValueError:
    ok("H4 a selection of which nothing can be made is said", True)

# ---- T
t = GN.tiles({"seed": 31, "variety": "some", "cap": True, "shape": {}, "picks": refs})
ok("T1 the seed's marks as tiles with their names", [q["id"] for q in t["items"]] == ids(pool) and all(q["ref"] == SY.ref_of(p, True) for q, p in zip(t["items"], pool)))
ok("T2 the selection's tiles, of any seed and cap", [q["id"] for q in t["picked"]] == want and [q["ref"] for q in t["picked"]] == SY.refs_of(refs) and t["lost"] == 0)
LB = importlib.import_module("ph_film_library")
ok("T3 their running thumbnails are there", all(LB.made_thumb(i) for i in want[:2] + ids(pool)[:1]))
init = open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read()
ok("T4 the route", "for _reg in (_reg_film_generator, _reg_film_monitor," in init and '"/pls/film/generator"' in open(os.path.join(ROOT, "web", "js", "ph_defect_generator.js"), encoding="utf-8").read())

# ---- C
cut = lambda s: "\n".join(("const %s = { registerExtension() {}, apiURL: (u) => u };" % l.split("{")[1].split("}")[0].strip()) if "../../scripts/" in l else l for l in s.split("\n"))
with tempfile.TemporaryDirectory() as d:
    for f in ("ph_film_compose", "ph_defect_browser", "ph_fx_core", "ph_film_monitor", "ph_defect_generator"):
        s = cut(open(os.path.join(ROOT, "web", "js", f + ".js"), encoding="utf-8").read())
        for g in ("ph_film_compose", "ph_defect_browser", "ph_fx_core", "ph_film_monitor"):
            s = s.replace('"./%s.js"' % g, '"./%s.mjs"' % g)
        open(os.path.join(d, f + ".mjs"), "w", encoding="utf-8").write(s)
    open(os.path.join(d, "a.mjs"), "w").write("""
import * as C from "./ph_film_compose.mjs";
import * as G from "./ph_defect_generator.mjs";
const refs = %s, W = (name, value) => ({ name, value });
const gen = (linked) => ({ type: "ULSDefectGenerator", widgets: [W("seed", 5), W("variety", "some"), W("cap", true), W("shape", ""), W("picks", JSON.stringify(refs))],
    inputs: [{ name: "random_seed", link: linked ? 3 : null }], getInputNode: () => ({ widgets: [W("seed", 77)], outputs: [{ name: "seed" }] }), getInputLink: () => ({ origin_slot: 0 }) });
const a = C.genSpec(gen(false)), b = C.genSpec(gen(true));
const one = G.togglePick([], refs[0]), two = G.togglePick(one, refs[1]);
console.log(JSON.stringify({ text: C.composeText(null, a, '{"off":["dirt"]}', "worn print", 1), a, b, keys: refs.map(G.refKey).length === new Set(refs.map(G.refKey)).size,
    toggle: [one.length, two.length, G.togglePick(two, refs[0]).length, G.picksText([]), G.picksOf("x").length, G.picksOf(JSON.stringify(refs)).length],
    req: [G.requestOf({ seed: 5, variety: "some", cap: true, shape: '{"hair":{"size":3,"no":["single arc"]}}', picks: "" }), G.requestOf({ seed: 5, random: 2147483650, picks: "" }).seed, G.requestOf({ seed: 5, picks: JSON.stringify(refs) }, new Set([G.refKey(refs[0])])).picks.length],
    shape: [G.setShape("", "hair", "size", 9), G.setShape("", "dust", "var:" + "ring or hollow", false)] }));
""" % json.dumps(refs))
    r = subprocess.run(["node", os.path.join(d, "a.mjs")], capture_output=True, text=True)
j = json.loads(r.stdout) if r.returncode == 0 else None
ok("C0 node runs", j is not None, r.stderr[-500:])
if j:
    py = R.compose(None, R.gen_spec("some", 5, None, True, refs), '{"off":["dirt"]}', "worn print", 1)
    ok("C1 compose with a selection: Python = JS", json.loads(py) == json.loads(j["text"]) and R.parse(py)["made"] == SY.refs_of(refs))
    ok("C2 the pane's source: the selection, or the wired seed", j["a"]["made"] == refs and j["a"]["seed"] == 5 and "made" not in j["b"] and j["b"]["seed"] == 77 and j["b"]["random"] is True)
    ok("C3 click in, click out", j["toggle"] == [1, 2, 1, "", 0, len(refs)] and j["keys"])
    ok("C4 what the pane asks", j["req"][0] == {"seed": 5, "variety": "some", "cap": True, "shape": {"hair": {"no": ["single arc"]}}, "picks": []} and j["req"][1] == 2147483650 % GN.SEEDS and j["req"][2] == len(refs) - 1)
    ok("C5 size held, a variety left out", json.loads(j["shape"][0]) == {"hair": {"size": 4}} and json.loads(j["shape"][1]) == {"dust": {"no": ["ring or hollow"]}})

# ---- N
it = GN.ULSDefectGenerator.INPUT_TYPES()
ok("N1 fields: picks appended, random_seed an input only", list(it["required"]) == ["seed", "variety", "cap", "shape", "picks"] and it["optional"]["random_seed"][1].get("forceInput") is True)
js = open(os.path.join(ROOT, "web", "js", "ph_defect_generator.js"), encoding="utf-8").read()
ok("N2 the pane: tiles that run under the pointer, buttons instead of ticks", "hoverTile(img, true, true)" in js and 'type = "checkbox"' not in js and "/uls/defects/thumb?made=1&id=" in js)


# ---- M
def mut(name, mod, attr, val, check):
    old = getattr(mod, attr)
    setattr(mod, attr, val)
    SY._picked.clear()
    try:
        bad = not check()
    except Exception:
        bad = True
    finally:
        setattr(mod, attr, old)
        SY._picked.clear()
    ok("M  %s is caught" % name, bad)


mut("a name that forgets whether it was capped", SY, "ref_of", lambda p, cap=False, no=None: {"k": p["type"], "s": int(p["source"]["seed"][0]), "t": int(p["source"]["seed"][2]), "c": 0},
    lambda: ids(SY.picked(refs)[0]) == want)
mut("a selection that the seed's stock replaces", SY, "refs_of", lambda v: [], lambda: ids(G.make(5, "normal", True, "", json.dumps(refs))[0]["pieces"]) == want)

print("FAILED: %s" % fails if fails else "PASS")
sys.exit(1 if fails else 0)
