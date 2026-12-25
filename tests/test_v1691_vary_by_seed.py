# -*- coding: utf-8 -*-
"""v1691: the run's seed varies the film -- a little from one seed to the next, altogether after sixteen.

  O  off (and amount 0) is the film of v1690, frame for frame; the bank handed in is never touched
  D  the same seed gives the same film, asked for in any order; the seed is taken whole (64 bit)
  N  neighbours: most marks are the same ones, shifted by a few pixels, yet the picture is another one
  F  sixteen seeds on none of the marks is left
  W  the walk: mean 0, spread 1, bounded, small steps
  J  Python = JS: the walk, the factors, the hair in the gate
  P  the monitor's block, the pane's sheet and the run take the same bank
  M  mutations: a film re-drawn at every seed, a film that never changes, marks that do not shift -- caught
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
FX = importlib.import_module("ph_fx_core")
PICKS = json.dumps({"v": 2, "picks": [], "level": "light wear", "seed": 5, "fresh": True, "gate": "rounded gate", "leak": 6, "slip": 4,
                    "time": "running lines", "film": "black and white", "kinds": {"dust": {"often": 50, "strong": 1.2}, "hair": {"often": 6}}})
BASE, S, N = 2094697661, 2094697661, 1440
BANK = R.bank_of(text=PICKS)
fails = []


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


def film(s, amount=1.0):
    return R.world(R.varied(BANK, s, BASE, amount), N, BASE, 320, 240)


def marks(wd):
    return {(e["kind"], e["p"]["id"], e["seed"]): (e["x"], e["y"], e["t"]) for e in wd.events}


def picture(s, f=40, amount=1.0):
    x = np.full((240, 320, 3), 0.4, np.float32)
    return R.frame(x, R.varied(BANK, s, BASE, amount) if s is not None else BANK, BASE, f)


def neighbours():
    """-> (share of marks kept from seed to seed, their mean shift in pixels of 320, share of marks kept 16 seeds on)"""
    k, d, far = [], [], []
    for q in range(0, 40, 4):
        a, b, c = marks(film(S + q)), marks(film(S + q + 1)), marks(film(S + q + 16))
        both = set(a) & set(b)
        k.append(len(both) / len(a))
        d += [math.hypot(a[m][0] - b[m][0], a[m][1] - b[m][1]) for m in both]
        far.append(len(set(a) & set(c)) / len(a))
    return float(np.mean(k)), float(np.mean(d)) if d else 0.0, float(np.max(far))


# ---- O
before = json.dumps(BANK["recipe"], sort_keys=True, default=str)
ok("O1 amount 0 is the bank itself", R.varied(BANK, S, BASE, 0.0) is BANK)
film(S)
ok("O2 the bank handed in is not touched", json.dumps(BANK["recipe"], sort_keys=True, default=str) == before)
ok("O3 a hair without vary as before", np.array_equal(FX.gate_hair_mask(120, 160, 1.0, 30, 7), FX.gate_hair_mask(120, 160, 1.0, 30, 7, None)))

# ---- D
p1 = picture(S + 3)
picture(S + 900)
R._worlds.clear()
ok("D1 the same seed, the same film", np.array_equal(p1, picture(S + 3)))
ok("D2 64-bit seeds are taken whole", R.varied(BANK, 2 ** 63 + 5, BASE)["recipe"]["kinds"] != R.varied(BANK, 5, BASE)["recipe"]["kinds"])

# ---- N, F
keep, shift, far = neighbours()
ok("N1 most marks stay from seed to seed", 0.75 <= keep <= 0.97, "%.2f" % keep)
ok("N2 ... and shift a little", 0.5 <= shift <= 6.0, "%.2f px of 320" % shift)
ok("N3 no two neighbours show the same film", all(any(not np.array_equal(picture(S + i, f=f), picture(S + i + 1, f=f)) for f in range(0, 96, 8)) for i in range(5)))
ok("F  sixteen seeds on nothing is left", far == 0.0, far)
kd = [R.varied(BANK, S + i, BASE)["recipe"]["kinds"]["dust"]["often"] for i in range(400)]
ok("F2 the numbers go round the recipe's", 40 < float(np.median(kd)) < 62 and min(kd) > 20 and max(kd) < 120, "%.0f %.0f %.0f" % (min(kd), np.median(kd), max(kd)))
wide = [R.varied(BANK, S + i, BASE, 2.0)["recipe"]["kinds"]["dust"]["often"] for i in range(400)]
ok("F3 amount 2 goes further", np.std(np.log(wide)) > 1.6 * np.std(np.log(kd)))
lk = [json.dumps(R.leaks(R.varied(BANK, S + i, BASE), 1.0, BASE)[0]) for i in range(12)]
ok("F4 light leaks vary too", len(set(lk)) > 3, len(set(lk)))

# ---- W
z = np.array([[FX.vary_walk(S + i, BASE, s) for i in range(300)] for s in range(80)])
ok("W1 mean 0, spread 1", abs(z.mean()) < 0.1 and 0.9 < z.std() < 1.1, "%.3f %.3f" % (z.mean(), z.std()))
ok("W2 bounded", abs(z).max() <= FX.VARY_MOST + 1e-9, abs(z).max())
ok("W3 small steps", abs(np.diff(z)).mean() < 0.25 and abs(np.diff(z)).max() < 1.0, abs(np.diff(z)).max())

# ---- J
seeds = [0, 1, S, S + 1, S + 7, 2 ** 40 + 3, 2 ** 52 + 11]
js = """
import * as C from %s;
const S = %s, B = %d, o = { walk: [], fac: [], hair: [] };
for (const s of S) {
    o.walk.push([3, 40, 6011, 25001].map((q) => C.varyWalk(s, B, q)));
    o.fac.push(C.varyFactors(s, B, 1.3));
    for (const f of [5, 60, 200]) o.hair.push(Array.from(C.gateHairMask(48, 64, 1.0, f, B, [s, 1.0])));
}
const W = (name, value) => ({ name, value });
const seedNode = { widgets: [W("seed", 77)], outputs: [{ name: "seed" }] };
const node = (on, link) => ({ widgets: [W("vary_by_seed", on), W("vary_seed", 5), W("vary_amount", 1)], inputs: [{ name: "vary_seed", link }],
    getInputNode: () => seedNode, getInputLink: () => ({ origin_slot: 0 }) });
o.of = [C.varyOf(node(true, null)), C.varyOf(node(true, 9)), C.varyOf(node(false, 9))];
console.log(JSON.stringify(o));
"""
with tempfile.TemporaryDirectory() as t:
    core = os.path.join(t, "core.mjs")
    open(core, "w", encoding="utf-8").write(open(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), encoding="utf-8").read())
    open(os.path.join(t, "a.mjs"), "w").write(js % (json.dumps("./core.mjs"), json.dumps(seeds), BASE))
    r = subprocess.run(["node", os.path.join(t, "a.mjs")], capture_output=True, text=True)
    o = json.loads(r.stdout) if r.returncode == 0 else None
ok("J0 node runs", o is not None, r.stderr[:300])
if o:
    ok("J1 the walk", np.allclose(o["walk"], [[FX.vary_walk(s, BASE, q) for q in (3, 40, 6011, 25001)] for s in seeds], atol=1e-12, rtol=0))
    ok("J2 the factors", all(abs(a[k] - b[k]) < 1e-12 for a, b in zip(o["fac"], [FX.vary_factors(s, BASE, 1.3) for s in seeds]) for k in b))
    hp = [FX.gate_hair_mask(48, 64, 1.0, f, BASE, (s, 1.0)).ravel() for s in seeds for f in (5, 60, 200)]
    ok("J3 the hair", np.allclose(o["hair"], hp, atol=1e-9, rtol=0) and max(float(h.max()) for h in hp) > 0.15)
    ok("J4 the pane reads the wired seed", o["of"] == [[5, 1], [77, 1], None], o["of"])
h = [FX.gate_hair_mask(240, 320, 1.0, 60, BASE, (S + i, 1.0)) for i in range(40)]
ok("J5 the hair varies with the seed", len({x.tobytes() for x in h}) > 30)

# ---- P
MO = importlib.import_module("ph_film_monitor")
q = {"picks": PICKS, "w": 160, "h": 120, "seed": BASE, "start": 0, "count": 2, "total": 24, "back": "grey"}
a, b, c = (MO.render_block(dict(q, **v))[0] for v in ({}, {"vary": [S, 1]}, {"vary": [S + 9, 1]}))
ok("P1 the monitor shows the varied film", len({a, b, c}) == 3)
ok("P2 the pane's sheet too", len({R.preview_png(x, BASE, 80, 60, frames=22, extra=True)[0] for x in (BANK, R.varied(BANK, S, BASE), R.varied(BANK, S + 9, BASE))}) == 3)

# ---- M
def caught(name, patch):
    old = {k: getattr(m, k) for m, k, _ in patch}
    for m, k, v in patch:
        setattr(m, k, v)
    R._worlds.clear()
    try:
        ke, sh, fa = neighbours()
        bad = not (0.75 <= ke <= 0.97 and 0.5 <= sh <= 6.0 and fa == 0.0)
    finally:
        for m, k, _ in patch:
            setattr(m, k, old[k])
        R._worlds.clear()
    ok("M  %s is caught" % name, bad, "%.2f %.2f %.2f" % (ke, sh, fa))


caught("a film drawn anew at every seed", [(FX, "VARY_SPAN", 1)])
caught("a film that never changes over", [(R, "_turns", lambda k, slot, u: False), (FX, "VARY_SPAN", 10 ** 9)])
caught("marks that do not shift", [(R, "VARY_SHIFT", {"x": 0.0, "y": 0.0, "t": 0.0, "turn": 0.0})])

print("FAILED: %s" % fails if fails else "PASS")
sys.exit(1 if fails else 0)
