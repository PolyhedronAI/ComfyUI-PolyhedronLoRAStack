# -*- coding: utf-8 -*-
"""v1694: a measured clip sets the Film Composer.

  D  the film's main scratch direction: read off a profile, a key of the recipe, Python = JS, seen in the measure
  S  the settings of a search state stay within a film's rows; what is beyond them, damage carries
  R  round trip: a film of ours is measured, the search finds settings whose film measures nearer than the first guess
  J  the pane's plain logic (settings laid in, the generator's scratch size, the line)
  N  the route, the pane's select; a film without "main" is the film of before
  M  mutations
"""
import importlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
R = importlib.import_module("ph_film_recipe")
MT = importlib.import_module("ph_film_match")
FP = importlib.import_module("ph_film_profile")
fails = []


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


def hist(b):
    h = [0.0] * 12
    h[b] = 1.0
    return h


# ---- D
ok("D1 the direction off a profile: across, along, none", abs(MT.main_of(hist(0)) - 97.5) < 0.2 and abs(MT.main_of(hist(6)) - 7.5) < 0.2 and MT.main_of([1 / 12.0] * 12) is None
   and MT.main_of(None) is None and abs(MT.main_of([0.5] + [0] * 10 + [0.5]) - 90.0) < 0.2)
G = R.gen_spec("normal", 1694, {"scratch": {"size": 3}}, True)
F0 = {"time": "episodes", "floor": "none", "off": ["hair", "abrasion", "line", "dust", "dirt"], "kinds": {"scratch": {"often": 400, "strong": 1}}, "gate": "none", "leak": "none", "slip": "none"}
t0, t1 = R.compose(None, G, json.dumps(F0), "worn print", 3), R.compose(None, G, json.dumps(dict(F0, main=90)), "worn print", 3)
ok("D2 a key of the recipe; none given, none written", "main" not in json.loads(t0) and json.loads(t1)["main"] == 90.0 and R.parse(t1)["main"] == 90.0 and R.parse(t0)["main"] is None
   and R.bank_of(text=t1)["recipe"]["main"] == 90.0 and "main" not in R.bank_of(text=t0)["recipe"])
w0, w1 = R.world(R.bank_of(text=t0), 12, 5, 960, 540, 3), R.world(R.bank_of(text=t1), 12, 5, 960, 540, 3)
ok("D3 the world runs its scratches that way", abs(w1._main - 180.0) < 1e-6 and abs(w0._main - 180.0) > 1.0, (w0._main, w1._main))


def scratch_hist(text, n=12):
    bank = R.bank_of(text=text)
    x = np.full((540, 960, 3), 0.5, np.float32)
    return FP.measure([np.asarray(R.frame(x, bank, 1694, k, 0, 3), np.float32) for k in range(n)], "x", width=960)[0]["scratches"]["angle_hist"]


h1 = scratch_hist(t1)
ok("D4 measured: most scratches lie across", h1[0] + h1[11] > 0.3, [round(v, 2) for v in h1])

# ---- S
lim = R.LIMITS["often"][1]
f, d = MT.settings(dict(MT.GUESS, line=3 * lim, scratch=10.0, floor=40.0), "leader", 90.0)
ok("S1 beyond a row's stop: damage carries it", d == 3.0 and f["kinds"]["line"]["often"] == lim and abs(f["kinds"]["scratch"]["often"] - 10.0 / 3) < 0.01 and f["floor"] == "much" and f["main"] == 90.0
   and f["off"] == ["hair", "abrasion"] and all(0 <= v["strong"] <= R.LIMITS["strong"][1] for v in f["kinds"].values()), (f, d))
f, d = MT.settings(dict(MT.GUESS, floor=0.01), "episodes")
ok("S2 hardly a speck: no fine dust, no direction", f["floor"] == "none" and f["kinds"]["dust"]["often"] == 0 and "main" not in f and d == 1.0)
ok("S3 the timing nearest to the clip's", MT.timing_of(0, 0) == "episodes" and MT.timing_of(R.TIMINGS["leader"]["on"], R.TIMINGS["leader"]["off"]) == "leader")
ok("S4 a text the composer takes", R.parse(R.compose(None, R.gen_spec("normal", 1, MT.shape_of(MT.GUESS), True), json.dumps(f), "worn print", d))["composed"] is True)

# ---- R
A, AD = MT.settings({"line": 30.0, "scratch": 380.0, "floor": 0.5, "s_line": 0.9, "s_scratch": 1.4, "s_speck": 1.3, "size": 3.0}, "episodes", 90.0)
prof = FP.measure(MT.film_frames(A, AD, 20, 960, 540, seed=77, shape={"scratch": {"size": 3.0}}), "ours", width=960)[0]
said = []


def trip():
    said.clear()
    return MT.match(prof, rounds=2, frames=20, say=said.append)


m = trip()
ok("R1 the search comes nearer than its first guess", m["error"] < 0.75 * m["first"] and len(said) == 3, (m["first"], m["error"]))
ok("R2 what it hands back", abs(m["film"]["main"] - 90.0) < 20 and set(m["film"]["kinds"]) == {"line", "scratch", "dust", "dirt"} and len(m["table"]) == 9 and m["shape"]["scratch"]["size"] > 1.5
   and R.SIZE[0] <= m["shape"]["scratch"]["size"] <= R.SIZE[1] and any("clip" in t for t in MT.describe(m, "x")), (m["film"], m["shape"]))

# ---- J
with tempfile.TemporaryDirectory() as dd:
    cut = lambda t: "\n".join(("const %s = { registerExtension() {}, apiURL: (u) => u };" % l.split("{")[1].split("}")[0].strip()) if "../../scripts/" in l else l for l in t.split("\n"))
    for f in ("ph_film_compose", "ph_defect_browser", "ph_fx_core"):
        t = cut(open(os.path.join(ROOT, "web", "js", f + ".js"), encoding="utf-8").read())
        for g in ("ph_film_compose", "ph_defect_browser", "ph_fx_core"):
            t = t.replace('"./%s.js"' % g, '"./%s.mjs"' % g)
        open(os.path.join(dd, f + ".mjs"), "w", encoding="utf-8").write(t)
    open(os.path.join(dd, "a.mjs"), "w", encoding="utf-8").write("""
import * as C from "./ph_film_compose.mjs";
const m = %s;
const F = { look: "orange dust", gate: "rounded gate", leak: 12, kinds: { hair: { often: 9 } }, off: ["dust"], main: 3 };
const did = C.applyMeasured(F, m), G = {}; C.applyMeasured(G, Object.assign({}, m, { film: Object.assign({}, m.film, { main: undefined, off: [] }) }));
console.log(JSON.stringify({ did, F, G, none: C.applyMeasured({}, {}), shape: [C.shapeWith('{"hair":{"size":3}}', m), C.shapeWith("", { shape: { scratch: { size: 1 } } }), C.shapeWith("x", {})], line: C.measuredLine(m),
    text: C.composeText(null, { level: "worn print", seed: 1, cap: true }, JSON.stringify(F), "worn print", 2) }));
""" % json.dumps(m))
    r = subprocess.run(["node", os.path.join(dd, "a.mjs")], capture_output=True, text=True)
j = json.loads(r.stdout) if r.returncode == 0 else None
ok("J0 node runs", j is not None, r.stderr[-600:])
if j:
    ok("J1 laid into the film: the look goes, the window and the leaks stay", j["did"] and "look" not in j["F"] and j["F"]["gate"] == "rounded gate" and j["F"]["leak"] == 12 and j["F"]["kinds"] == m["film"]["kinds"]
       and j["F"]["off"] == m["film"]["off"] and j["F"]["main"] == m["film"]["main"] and j["F"]["time"] == m["film"]["time"] and "main" not in j["G"] and "off" not in j["G"] and j["none"] is False)
    ok("J2 the generator's scratch size, the rest of its shape kept", json.loads(j["shape"][0]) == {"hair": {"size": 3}, "scratch": {"size": m["shape"]["scratch"]["size"]}} and j["shape"][1] == "" and j["shape"][2] is None)
    ok("J3 the line names the clip and ours", "lines" in j["line"] and "scratches" in j["line"] and "specks" in j["line"])
    if j["text"]:
        py = R.compose(None, {"level": "worn print", "seed": 1, "cap": True}, json.dumps(j["F"]), "worn print", 2)
        ok("J4 compose with a direction: Python = JS", json.loads(py) == json.loads(j["text"]), {k: (json.loads(py).get(k), json.loads(j["text"]).get(k)) for k in set(json.loads(py)) | set(json.loads(j["text"])) if json.loads(py).get(k) != json.loads(j["text"]).get(k)})

# ---- N
mo = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
ini = open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read()
ok("N1 the route is registered, the pane asks it", "register_match_routes" in ini and '"/pls/film/match"' in mo and "applyMeasured(F, m)" in mo and 'sel("measured"' in mo)
ok("N2 kept beside the profile, made once", "film.json" in open(os.path.join(ROOT, "nodes", "ph_film_match.py"), encoding="utf-8").read() and MT.VERSION >= 2)


# ---- M
def mut(name, mod, attr, val, check):
    old = getattr(mod, attr)
    setattr(mod, attr, val)
    R._worlds.clear()
    try:
        bad = not check()
    except Exception:
        bad = True
    finally:
        setattr(mod, attr, old)
        R._worlds.clear()
    ok("M  %s is caught" % name, bad)


mut("a direction the recipe drops", R, "main_of", lambda v: None, lambda: (lambda h: h[0] + h[11] > 0.3)(scratch_hist(R.compose(None, G, json.dumps(dict(F0, main=90)), "worn print", 3))))
mut("a search that does not move", MT, "STEP", (1.0, 1.0), lambda: (lambda q: q["error"] < 0.75 * q["first"])(trip()))

print("FAILED: %s" % fails if fails else "PASS")
