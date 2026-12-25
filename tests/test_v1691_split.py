# -*- coding: utf-8 -*-
"""v1691: two sources and a composer -- Defect Bank and Defect Generator say what the marks look like, the Film Composer
how damaged the film is, how often each kind comes and what else happens to it.

  E  the film of a recipe of v1690, set apart into generator + composer, is the same film frame for frame
  L  a composer with nothing set and no generator hands the Defect Bank's own recipe on (a workflow of before)
  C  compose: Python = JS (web/js/ph_film_compose.js), for every way of wiring
  T  on top: wear and damage are the composer's; the generator's variety does not move the numbers
  V  vary_by_seed moves the kinds against each other -- their product stays, wear and damage are not touched
  K  the generator's cap: no extreme form is kept, a seed's uncapped marks are what they were
  S  a kind's size is the generator's own marks' only
  N  the nodes: fields, sockets, outputs; the pane's source functions
  M  mutations
"""
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
R = importlib.import_module("ph_film_recipe")
SY = importlib.import_module("ph_film_synth")
MO = importlib.import_module("ph_film_monitor")
GN = importlib.import_module("ph_film_generator")
fails = []


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


OLD = {"v": 2, "picks": [], "level": "light wear", "seed": 77, "fresh": True, "shape": {"hair": {"size": 3}, "dust": {"size": 1.5}},
       "gate": "rounded gate", "leak": 6, "slip": "none", "time": "running lines", "film": "black and white",
       "kinds": {"line": {"often": 2.5, "strong": 0.5, "stay": 1.5}, "dust": {"often": 50, "strong": 1.2}}}
GEN = R.gen_spec("some", 77, OLD["shape"], False)
FILM = json.dumps({"v": 1, "gate": "rounded gate", "leak": 6, "slip": "none", "time": "running lines", "film": "black and white", "kinds": OLD["kinds"]})


def frames(bank, n=6, seed=5):
    x = np.full((96, 128, 3), 0.4, np.float32)
    return np.stack([R.frame(x, bank, seed, f * 7, 0, float((bank.get("recipe") or {}).get("damage", 1.0))) for f in range(n)])


# ---- E, L
old = R.bank_of(text=json.dumps(OLD))
new = R.bank_of(text=R.compose(None, GEN, FILM, "light wear"))
ok("E1 set apart, the same film", np.array_equal(frames(old), frames(new)))
ok("E2 the same window", json.dumps(old["gates"], sort_keys=True, default=str) == json.dumps(new["gates"], sort_keys=True, default=str))
ob = dict(old, recipe=dict(old["recipe"], text=json.dumps(OLD)))
b, how = R.composed(ob, None, "", "badly scratched", 1.0)
ok("L1 nothing set, no generator: the bank as it is", how == "as it is" and b["pieces"] is ob["pieces"] and b["recipe"]["kinds"] == old["recipe"]["kinds"])
gb = dict(new, recipe=dict(new["recipe"], gen=GEN))
b2, how2 = R.composed(None, gb, FILM, "light wear", 1.0)
ok("L2 a generator composes", how2 == "composed" and np.array_equal(frames(b2), frames(old)))
b3, _ = R.composed(gb, None, FILM, "light wear", 1.0)
ok("L3 either socket takes either source", np.array_equal(frames(b3), frames(old)))
try:
    R.composed(None, None, FILM)
    ok("L4 nothing wired is said", False)
except ValueError:
    ok("L4 nothing wired is said", True)

# ---- C
PICKS = json.dumps({"v": 2, "picks": [{"set": "polyhedron_starter", "id": "hair_a14fce809b"}, {"set": "", "id": "dust_x", "on": False}], "kinds": {}})
cases = [(None, GEN, FILM, "light wear", 1.0), (PICKS, GEN, FILM, "heavily worn", 0.5), (PICKS, None, FILM, "faint (barely visible)", 2.0),
         (PICKS, GEN, json.dumps({"play": "made", "off": ["dirt", "line"], "floor": "some"}), "worn print", 1.0),
         (PICKS, GEN, json.dumps({"look": "hollywood studio print, light", "gate": "none"}), "badly scratched", 1.0),
         (None, R.gen_spec("very many", 2 ** 31 + 9, None, True), "", "no such level", 9.0), ("", None, FILM, "worn print", 1.0), ("[]", None, "", "worn print", 1.0)]
js = """
import * as C from "./ph_film_compose.mjs";
console.log(JSON.stringify(%s.map((c) => C.composeText(c[0], c[1], c[2], c[3], c[4]))));
"""
with tempfile.TemporaryDirectory() as t:
    for f in ("ph_film_compose", "ph_defect_browser", "ph_fx_core"):
        s = open(os.path.join(ROOT, "web", "js", f + ".js"), encoding="utf-8").read()
        for g in ("ph_defect_browser", "ph_fx_core"):
            s = s.replace('"./%s.js"' % g, '"./%s.mjs"' % g)
        s = "\n".join(("const %s = { registerExtension() {} };" % l.split("{")[1].split("}")[0].strip()) if "../../scripts/" in l else l for l in s.split("\n"))   # the browser's own modules: stubs
        open(os.path.join(t, f + ".mjs"), "w", encoding="utf-8").write(s)
    open(os.path.join(t, "a.mjs"), "w").write(js % json.dumps(cases))
    r = subprocess.run(["node", os.path.join(t, "a.mjs")], capture_output=True, text=True)
got = json.loads(r.stdout) if r.returncode == 0 else None
ok("C0 node runs", got is not None, r.stderr[-400:])
if got:
    py = [R.compose(*c) for c in cases]
    same = [(a is None and b is None) or (a is not None and b is not None and json.loads(a) == json.loads(b)) for a, b in zip(py, got)]
    ok("C1 Python = JS, text for text", all(same), same)
    ok("C2 nothing to put together is None", py[-1] is None and py[-2] is None and py[0] is not None)
    ok("C3 what parse reads of it", all(R.parse(a)["kinds"] == R.parse(b)["kinds"] and R.parse(a)["wear"] == R.parse(b)["wear"] for a, b in zip(py[:6], got[:6])))

# ---- T
p = R.parse(R.compose(None, R.gen_spec("very many", 1), "", "faint (barely visible)", 0.5))
ok("T1 the numbers are the composer's wear level", p["kinds"] == R.wear_kinds("faint (barely visible)") and p["level"] == "badly scratched" and p["damage"] == 0.5)
ok("T2 leaks by the composer's wear", p["leak"] == R.leak_of(None, "faint (barely visible)"))
few, many = (R.bank_of(text=R.compose(None, R.gen_spec(v, 3), "", "worn print")) for v in ("few", "very many"))
ok("T3 variety: more different marks, the same numbers", len(many["pieces"]) > 2 * len(few["pieces"]) and many["recipe"]["kinds"] == few["recipe"]["kinds"])
ok("T4 damage goes with the film", abs(R.bank_of(text=R.compose(None, GEN, FILM, "light wear", 0.5))["recipe"]["damage"] - 0.5) < 1e-9)
pk = R.bank_of(text=R.compose(json.dumps([{"set": "polyhedron_starter", "id": q["id"]} for q in importlib.import_module("ph_film_library").starter_mix()[:6]]), None, FILM, "light wear"))
ok("T5 picked defects alone take the composer's constellation", pk["recipe"].get("scene") is True and pk["recipe"]["time"] == "running lines" and len(pk["pieces"]) == 6 and bool(pk["gates"]))

# ---- V
gm = lambda b, n: math.exp(sum(math.log(b["recipe"]["kinds"][k][n]) for k in R.KINDS) / len(R.KINDS))
vs = [R.varied(new, 1000 + i, 0, 1.0) for i in range(0, 200, 9)]
ok("V1 how often: the kinds move, their product stays", max(abs(gm(v, "often") - gm(new, "often")) for v in vs) < 1e-6 and len({v["recipe"]["kinds"]["dust"]["often"] for v in vs}) > 15)
ok("V2 how strong too", max(abs(gm(v, "strong") - gm(new, "strong")) for v in vs) < 1e-6)
ok("V3 varied once: FX Film leaves a composer's variation alone", R.varied(vs[0], 5, 9, 2.0) is vs[0])
ok("V4 wear and damage are not touched", all(v["recipe"]["wear"] == "light wear" and v["recipe"]["damage"] == 1.0 for v in vs))

# ---- K
raw = SY.fresh("badly scratched", 11)
cap = SY.fresh("badly scratched", 11, cap=True)
ok("K1 capped: none beyond the bounds", all(SY.within_cap(p) for p in cap) and len(cap) == len(raw))
ok("K2 uncapped: some are", 0 < sum(not SY.within_cap(p) for p in raw) < 0.25 * len(raw), sum(not SY.within_cap(p) for p in raw))
ok("K3 the uncapped marks are what they were", [p["id"] for p in SY.fresh("badly scratched", 11)] == [p["id"] for p in raw])
ok("K4 the cap goes through the recipe", [p["id"] for p in R.bank_of(text=R.compose(None, R.gen_spec("very many", 11, None, True), "", "worn print"))["pieces"]] == [p["id"] for p in cap])

# ---- S
mixed = R.bank_of(text=R.compose(json.dumps([{"set": "polyhedron_starter", "id": q["id"]} for q in importlib.import_module("ph_film_library").starter_mix()]), R.gen_spec("few", 4, {"dust": {"size": 3}}), "", "worn print"))
wd = R.world(mixed, 240, 1, 128, 96)
sz = {(e["p"].get("set") == SY.FRESH_SET): wd._size(e) for e in wd.events if e["kind"] == "dust"}
ok("S  size 3 is the made dust's, picked dust keeps 1", sz == {True: 3.0, False: 1.0}, sz)

# ---- N
it = MO.ULSFilmMonitor.INPUT_TYPES()
ok("N1 composer: fields in order", list(it["required"]) == ["wear", "damage", "vary_by_seed", "vary_seed", "vary_amount", "film"] and list(it["optional"]) == ["bank", "generator", "image"])
ok("N2 composer: film out", MO.ULSFilmMonitor.RETURN_TYPES == ("DEFECT_BANK", "STRING") and MO.ULSFilmMonitor.RETURN_NAMES[0] == "film")
ok("N3 generator: fields and outputs",   # AMENDED v1692: picks appended
    list(GN.ULSDefectGenerator.INPUT_TYPES()["required"])[:4] == ["seed", "variety", "cap", "shape"] and GN.ULSDefectGenerator.RETURN_TYPES[0] == "DEFECT_BANK")
init = open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read()
ok("N4 registered; the composer keeps its id", 'NODE_CLASS_MAPPINGS["ULSDefectGenerator"]' in init and 'NODE_CLASS_MAPPINGS["ULSFilmMonitor"]' in init and "Polyhedron Film Composer" in init)
out = MO.ULSFilmMonitor().show(wear="light wear", film=FILM, generator=gb, vary_by_seed=True, vary_seed=5)
ok("N5 the node runs and reports", out["result"][0]["recipe"].get("vary") and "varied by seed 5" in out["result"][1] and "pls_film_monitor" in out["ui"])
jm = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
jf = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
ok("N6 the panes read the composed film", "composerSource(node)" in jm and "app.phFilmSource" in jf and "vary_base" in jm and "vary_base" in jf)
ok("N7 GEN_VARIETY: Python = JS", json.dumps(R.GEN_VARIETY) == json.dumps(json.loads(open(os.path.join(ROOT, "web", "js", "ph_film_compose.js"), encoding="utf-8").read().split("export const GEN_VARIETY = ")[1].split(";")[0])))


# ---- M
def mut(name, mod, attr, val, check):
    old_ = getattr(mod, attr)
    setattr(mod, attr, val)
    R._worlds.clear()
    try:
        bad = not check()
    except Exception:
        bad = True
    finally:
        setattr(mod, attr, old_)
        R._worlds.clear()
    ok("M  %s is caught" % name, bad)


mut("a cap that keeps everything", SY, "CAP", {}, lambda: all(SY.within_cap(p) for p in raw) is False)
def _sizes():
    R._worlds.clear()
    w = R.world(mixed, 240, 1, 128, 96)
    return {(e["p"].get("set") == SY.FRESH_SET): w._size(e) for e in w.events if e["kind"] == "dust"} == {True: 3.0, False: 1.0}


mut("a size that takes the picked defects too", R.World, "_size", lambda self, e: self._sz.get(e["kind"], 1.0), _sizes)
mut("a composer that forgets its wear level", R, "WEAR_DEFAULT", "badly scratched", lambda: R.parse(R.compose(None, GEN, "", "no such level"))["wear"] == "worn print")

print("FAILED: %s" % fails if fails else "PASS")
sys.exit(1 if fails else 0)
