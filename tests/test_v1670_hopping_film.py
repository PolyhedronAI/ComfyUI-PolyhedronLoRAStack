"""v1670: the film hops (as followed on a Super 8 clip), one row of holes, a break with corners, three kinds of specks.

  H1  plan_hops(): about 100 hops a minute (50 to 150), away for one or two pictures, by 13 % of the height at the
      median (3 to 38 %), up and down alike; busy stretches and calm ones (a rest of two seconds and more occurs);
      the first busy stretch starts within two seconds
  H2  the recipe: "slip": "hopping" -> hops, no slips; slips() gives the hops, none at damage 0; any other "slip"
      makes the film it made (no hops); the report says it
  H3  the hole hops: in a hop frame window() moves the hole by the hop; AMENDED v1672: the picture stands
  H4  one row of holes: "16 mm one side" shows holes a pitch apart, none twice (v1669 drew the frame line's hole
      twice, a frame line's width apart)
  H5  FRESH's slip has "hopping"; browser = Python (FRESH, LOOKS); the two Super 8 looks hop
  H6  specks: fibres, flakes and crumbs (FLOOR_KINDS sums below 1; the branch is there)
  M   mutations: two rows of holes again -> H4 red; the recipe's hops not asked -> H2 red; hops that never end
      their stretch (no calm) -> H1 red
"""
import importlib.util, json, os, re, sys, tempfile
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
tmp = tempfile.mkdtemp(prefix="pls1670_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC0
import ph_film_slip as SL0
import ph_film_gate as GT0
SEED = 2094697661
T = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "worn print", "seed": SEED, "fresh": True, "leak": "none"}, **k))


def h1(SL):
    rate, med, gaps, first, ups = [], [], [], [], []
    for s in range(8):
        e = SL.plan_hops(1440 * 4, SEED + s)
        rate.append(len(e) / 4.0); med.append(np.median([abs(x["by"]) for x in e])); ups.append(np.mean([x["by"] > 0 for x in e]))
        t = np.array([x["t"] for x in e]); gaps.append(int(np.diff(t).max())); first.append(int(t.min()))
        if not all(x["n"] in (1, 2) and SL.HOP[1] <= abs(x["by"]) <= SL.HOP[2] and not x["roll"] for x in e):
            _need(False, "H1 a hop is one or two pictures within the measured range"); return
    _need(50 <= np.mean(rate) <= 150 and 0.09 <= np.mean(med) <= 0.17 and 0.35 < np.mean(ups) < 0.65, "H1 %.0f hops a minute, %.0f %% of the height at the median, up and down alike" % (np.mean(rate), 100 * np.mean(med)))
    _need(min(gaps) >= 48 and max(first) < 48, "H1 busy stretches and calm ones (the longest rest %d frames and more), the first hop within two seconds" % min(gaps))


def h2(RC):
    r = RC.parse(T(slip="hopping"))
    b = RC.bank_of(text=T(slip="hopping", gate="super 8"))
    eps, n = RC.slips(b, 1.0, SEED, 0)
    _need(r["hops"] is True and r["slip"] == 0.0 and b["recipe"]["hops"] is True and len(eps) > 20 and all(e.get("hop") for e in eps), "H2 'hopping' makes hops and no slips (%d in a minute)" % len(eps))
    _need(RC.slips(b, 0.0, SEED, 0)[0] == [], "H2 no hops at damage 0")
    b2 = RC.bank_of(text=T(slip=2, gate="super 8"))
    e2 = RC.slips(b2, 1.0, SEED, 0)[0]
    _need(b2["recipe"]["hops"] is False and e2 and not any(e.get("hop") for e in e2) and RC.parse(T())["hops"] is False, "H2 any other slip makes the film it made")
    d = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
    _need("the PERFORATION HOPS: away for one or two pictures and back" in d and 'bank["recipe"]["hops"] = bool(rec.get("hops"))' in d, "H2 the report says it")


def h3(RC):
    W, H = 400, 300
    x = np.full((H, W, 3), 0.3, np.float32)
    b = RC.bank_of(text=T(slip="hopping", gate="super 8"))
    eps, n = RC.slips(b, 1.0, SEED, 0)
    ep = [e for e in eps if abs(e["by"]) > 0.1][0]
    hole = lambda y: float(((y.mean(-1) > 0.75).sum(1) * np.arange(H)).sum() / max((y.mean(-1) > 0.75).sum(), 1))
    busy = {f for e in eps for f in range(e["t"], e["t"] + e["n"])}
    f_off = next(f for f in range(ep["t"] - 1, -1, -1) if f not in busy) if ep["t"] > 0 else next(f for f in range(ep["t"] + 3, n) if f not in busy)
    got = (hole(RC.window(x, b, 1.0, SEED, ep["t"], 0)) - hole(RC.window(x, b, 1.0, SEED, f_off, 0))) / H
    want = -SL0.shift(ep, ep["t"], n) * (1 + SL0.LINE)
    _need(abs(got - want) < 0.03, "H3 in a hop the hole stands off by the hop (%.3f, wanted %.3f)" % (got, want))
    # AMENDED v1672: the picture stands in a hop -- slip() leaves the frame as it is, in every frame; a slip by number still moves it
    ramp = np.repeat(np.linspace(0.1, 0.9, H, dtype=np.float32)[:, None, None], W, 1).repeat(3, 2)
    _need(all(np.array_equal(RC.slip(ramp, b, 1.0, SEED, f, 0), ramp) for f in sorted(busy)[:40]), "H3 the picture stands in every hop (v1672)")
    b2 = RC.bank_of(text=T(slip=4, gate="super 8")); e2, n2 = RC.slips(b2, 1.0, SEED, 0)
    _need(not np.array_equal(RC.slip(ramp, b2, 1.0, SEED, e2[0]["t"] + 1, 0), ramp), "H3 a slip by number still moves the picture")


def h4(GT):
    g = GT.make(np.random.default_rng([SEED, 1649]), "16 mm one side")
    c = GT._centres(g["perf"], 400, 300, 0.0)
    ys = sorted(v[1] for v in c)
    pitch = 300 * (1 + GT.FRAME_LINE)
    _need(len(ys) == 2 and abs(ys[0] + 0.5 * 300 * GT.FRAME_LINE) < 1e-6 and abs(ys[1] - ys[0] - pitch) < 1e-6 and len({v[2] for v in c}) == len(c), "H4 one row of holes, a pitch apart (%s)" % [round(v, 1) for v in ys])
    c8 = GT._centres(GT.make(np.random.default_rng([SEED, 1649]), "super 8")["perf"], 400, 300, 0.0)
    _need(len(c8) == 1 and abs(c8[0][1] - 150) < 1e-6, "H4 Super 8: the one hole beside the middle")


def h5(RC):
    js = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
    fj = json.loads(re.search(r"export const FRESH = (\{.*?\});", js).group(1)); lj = json.loads(re.search(r"export const LOOKS = (\{.*?\}\});", js).group(1))
    _need(RC.FRESH["slip"][-1] == "hopping" and fj == RC0.FRESH and lj == RC0.LOOKS and "hopping = the perforation hops" in js, "H5 FRESH and LOOKS: Python = browser, the tip says it")
    _need(RC.LOOKS["super 8 home movie"]["slip"] == "hopping" == RC.LOOKS["super 8 violet"]["slip"], "H5 the two Super 8 looks hop")


def h6(RC):
    src = open(os.path.join(NODES, "ph_film_recipe.py"), encoding="utf-8").read()
    _need(0 < sum(RC.FLOOR_KINDS) < 1 and "if kind < FLOOR_KINDS[0]:" in src and "flake = kind < FLOOR_KINDS[0] + FLOOR_KINDS[1]" in src, "H6 fibres, flakes and crumbs")


def mutations():
    QUIET[0] = True
    for name, fn in (("two rows of holes again", lambda: h4(load("ph_film_gate.py", [('        for k in (-2, -1, 0, 1, 2):', '        out.append((cx, float(H) + off, 9))\n        for k in (-2, -1, 0, 1, 2):')]))),
                     ("the recipe's hops not asked", lambda: h2(load("ph_film_recipe.py", [('hops = bool((bank.get("recipe") or {}).get("hops")) and float(damage) > 0.0', 'hops = False')]))),
                     ("the picture hopping too (v1672)", lambda: h3(load("ph_film_recipe.py", [('    eps = [e for e in eps if not e.get("hop")]', '    pass')]))),
                     ("no calm stretches", lambda: h1(load("ph_film_slip.py", [("t = end + int(rs.integers(HOP_CALM[0], HOP_CALM[1]))", "t = end")])))):
        n0 = len(_fails)
        fn()
        red = len(_fails) > n0
        del _fails[n0:]
        QUIET[0] = False
        _need(red, "M  mutation '%s' turns the guard red" % name)
        QUIET[0] = True
    QUIET[0] = False


if __name__ == "__main__":
    h1(SL0); h2(RC0); h3(RC0); h4(GT0); h5(RC0); h6(RC0)
    mutations()
    print("FAILED: " + "; ".join(_fails) if _fails else "PASS test_v1670_hopping_film")
    sys.exit(1 if _fails else 0)
