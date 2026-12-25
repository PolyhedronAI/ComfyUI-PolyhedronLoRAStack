"""v1639: a recipe's marks follow FX Film's wear_blend; strokes thinner than a pixel keep a floor of their strength.

  B1  tone(): auto = lines, scratches, hairs, rub marks light, dust as found, dirt dark; light / dark = all so;
      as found (and soft light) = as harvested
  B2  the plan does not move with the blend: the same marks at the same frames and places, only light or dark changes
  B3  draw(): floor 0 is the old drawing bit for bit; a sub-pixel stroke with floor 0.6 keeps 0.6 of its strength,
      a stroke wider than a pixel is not touched; the recipe draws with THIN_FLOOR
  B4  FX Film hands wear_blend to the recipe and to its pane's preview; the pane no longer locks wear_blend with a
      recipe and sends it; WEAR_BLENDS ends in "as found"
  M   mutations: auto as found -> B1 red; the floor ignored -> B3 red; the blend not handed on -> B4 red
"""
import importlib.util, os, re, sys, tempfile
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
UD.user_root = lambda: tempfile.mkdtemp(prefix="pls1639_")
AUTO = "auto (scratches light, dirt dark)"


def check_tone(RC):
    t = RC.tone
    ok = [t(k, False, AUTO) for k in ("line", "scratch", "hair", "abrasion")] == [True] * 4
    ok &= t("dust", True, AUTO) and not t("dust", False, AUTO) and not t("dirt", True, AUTO)
    ok &= all(t(k, f, "light (screen)") for k in ("dust", "dirt") for f in (0, 1)) and not any(t(k, f, "dark (multiply)") for k in ("line", "hair") for f in (0, 1))
    ok &= [t("hair", f, b) for b in (RC.AS_FOUND, "soft light") for f in (False, True)] == [False, True, False, True]
    _need(ok, "B1 auto / light / dark / as found as said")


def pieces():
    import ph_film_synth as SY
    rng = np.random.default_rng(5)
    out = []
    for k in ("line", "scratch", "hair", "dust", "dirt", "abrasion"):
        for i in range(3):
            p = SY.make_one(k, rng)
            p["id"] = "%s_%010d" % (k, i)
            p["light"] = bool(i % 2)
            out.append(p)
    return out


def check_plan(RC, ps):
    a = RC.World(ps, None, 240, 7, 320, 240, 1.0, 1.0, 1.0, RC.AS_FOUND)
    b = RC.World(ps, None, 240, 7, 320, 240, 1.0, 1.0, 1.0, AUTO)
    same = [(e["kind"], e["t"], e["x"], e["y"], e["p"]["id"]) for e in a.events] == [(e["kind"], e["t"], e["x"], e["y"], e["p"]["id"]) for e in b.events]
    flips = sum(ea["light"] != eb["light"] for ea, eb in zip(a.events, b.events))
    ok = all(eb["light"] == RC.tone(eb["kind"], eb["p"]["light"], AUTO) for eb in b.events)
    _need(same and flips > 0 and ok and len(a.events) > 10, "B2 the same %d marks at the same frames and places, %d change light/dark" % (len(a.events), flips))


def check_floor(PC, RC):
    thin = {"type": "scratch", "shape": {"form": "stroke", "path": [[0, -0.05], [0, 0.05]], "w": [0.0004, 0.0004], "a": [0.5, 0.5]}}
    wide = {"type": "scratch", "shape": {"form": "stroke", "path": [[0, -0.05], [0, 0.05]], "w": [0.004, 0.004], "a": [0.5, 0.5]}}
    a0 = PC.draw(thin, 1024); a6 = PC.draw(thin, 1024, floor=0.6); w0 = PC.draw(wide, 1024); w6 = PC.draw(wide, 1024, floor=0.6)
    sg = 0.0004 * 1024 / 2.355
    _need(abs(a0.max() / 0.5 - sg / 0.42) < 0.03 and abs(a6.max() / 0.5 - 0.6) < 0.03 and np.array_equal(w0, w6) and RC.THIN_FLOOR == 0.6,
          "B3 sub-pixel stroke %.2f -> %.2f of its strength, a wide one untouched, recipe floor %.1f" % (a0.max() / 0.5, a6.max() / 0.5, RC.THIN_FLOOR))
    src = open(os.path.join(NODES, "ph_film_recipe.py"), encoding="utf-8").read()
    _need(src.count("floor=THIN_FLOOR") == 2, "B3 the recipe draws marks and lines with the floor")


def check_wiring(fx, js, fd):
    ok = 'rb = str(wear_blend)' in fx and "recipe, rs, frame, rl, dm, rz, rw, rb)" in fx and 'blend=str(q.get("blend") or _RC.AS_FOUND)' in fx
    m = re.search(r"const SRC_OFF_WITH_RECIPE = \[(.*?)\]", js, re.S)
    ok &= bool(m) and "wear_blend" not in m.group(1)
    ok &= 'blend: String(v("wear_blend", ""))' in js and "loop: P.loop, blend: P.blend" in js
    ok &= fd.WEAR_BLENDS[-1].startswith("as found") and fd.WEAR_BLENDS[0].startswith("auto")
    _need(ok, "B4 wear_blend handed to the recipe and the pane, not locked, 'as found' the last choice")


fx = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
js = open(os.path.join(ROOT, "web", "js", "ph_fx.js"), encoding="utf-8").read()
import ph_film_defects as FD
import ph_film_pieces as PC0
RC = load("ph_film_recipe", "ph_film_recipe.py")
check_tone(RC)
ps = pieces()
check_plan(RC, ps)
check_floor(PC0, RC)
check_wiring(fx, js, FD)
base = list(_fails)
QUIET[0] = True
muts = [("auto as found", lambda: check_tone(load("ph_film_recipe", "ph_film_recipe.py", [('    if b.startswith("auto"):', '    if False:')]))),
        ("the floor ignored", lambda: check_floor(load("ph_film_pieces", "ph_film_pieces.py", [("np.maximum(sg / thin, float(floor))", "(sg / thin)")]), RC)),
        ("the blend not handed on", lambda: check_wiring(fx.replace("recipe, rs, frame, rl, dm, rz, rw, rb)", "recipe, rs, frame, rl, dm, rz, rw)"), js, FD))]
for name, run in muts:
    _fails.clear()
    try:
        run()
    except Exception:
        _fails.append("raised")
    print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
    if not _fails:
        base.append("M " + name)
sys.modules["ph_film_pieces"] = PC0
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1639_recipe_blend")
sys.exit(1 if base else 0)
