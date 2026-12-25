"""v1687: running lines run straight, stand for seconds, and the look "hollywood studio print" plays them.

  S1  a made running line is straight (within STRAIGHT_MAX of the width); about one in fifty wanders as measured before
  S2  the pack's set is remade: lines straight, the other five kinds as many as before, version 1687
  T1  timing "running lines": they stand far longer than in "episodes", differ in strength, and a straight line drifts
      in one curve along the film (from picture to picture less than a pixel or so at 1024)
  L1  the look: Python = browser, its numbers per kind reach the plan, and parseFresh hands them to the rows; custom keeps them
  M   mutations: every line wandering again -> S1; the drift left out -> T1; the look's numbers left out -> L1
"""
import glob, json, math, os, re, shutil, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes"); sys.path.insert(0, NODES)
import ph_film_recipe as RC, ph_film_strokes as ST, ph_film_synth as SY
JB = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
_fails, QUIET, LOOK, SEED = [], [False], "hollywood studio print", 2094697663
span = lambda p: float(np.ptp(np.asarray(p["shape"]["path"], float)[:, 0]))


def _need(c, m):
    if not c: _fails.append(m)
    if not QUIET[0]: print(("  ok    " if c else "  FAIL  ") + m)


def s1():
    rng = np.random.default_rng(1687); q = [span(ST.make("line", rng)) for _ in range(600)]
    wavy = sum(v > ST.STRAIGHT_MAX for v in q)
    _need(2 <= wavy <= 26 and float(np.median(q)) < 0.0015, "S1 %d of 600 made lines wander, the median leaves its straight by %.2f %% of the width" % (wavy, 100 * np.median(q)))


def s2():
    d = os.path.join(ROOT, "defects", SY.WEAR); n = {k: len(glob.glob(os.path.join(d, k + "_*.json"))) for k in RC.KINDS}
    wavy = sum(span(json.load(open(f, encoding="utf-8"))) > ST.STRAIGHT_MAX for f in glob.glob(os.path.join(d, "line_*.json")))
    _need(set(n.values()) == {96} and wavy <= 6 and SY._version(d) == SY.WEAR_VERSION >= 1687, "S2 the pack's set: 96 of each kind, %d wavy lines, version %s" % (wavy, SY._version(d)))


def plan(**k):
    b = RC.bank_of(text=json.dumps(dict({"v": 2, "picks": [], "level": "heavily worn", "seed": SEED, "fresh": True}, **k)))
    RC._worlds.clear()
    return b, RC.world(b, RC.HORIZON, SEED, 1024, 768)


def t1():
    lines = lambda w: [e for e in w.events if e["kind"] == "line"]
    a, b = lines(plan(time="episodes")[1]), lines(plan(look=LOOK)[1])
    stay = [float(np.median([e["n"] for e in q])) for q in (a, b)]
    amp = [e["amp"] for e in b]
    W = plan(look=LOOK)[1]
    e = max((q for q in lines(W) if span(q["p"]) <= ST.STRAIGHT_MAX and q["n"] >= 60), key=lambda q: q["n"])
    mid = []
    for i in range(60):
        o = np.zeros((768, 1024), np.float32); W._line(o, e, i); r = o.sum(0); mid.append(float((r * np.arange(1024)).sum() / max(r.sum(), 1e-6)))
    step, way = float(np.abs(np.diff(mid)).max()), float(np.ptp(np.convolve(mid, np.ones(9) / 9, "valid")))
    _need(stay[1] > 8 * stay[0] and max(amp) > 2.0 * min(amp) and step < 3.0 and way > 0.35,
          "T1 lines stand %g pictures (episodes %g), strength %.2f to %.2f, drift %.1f px over 60 pictures, %.1f px at most from one to the next" % (stay[1], stay[0], min(amp), max(amp), way, step))


def l1():
    L = RC.LOOKS[LOOK]; r = RC.parse(json.dumps({"v": 2, "picks": [], "level": "worn print", "seed": 1, "fresh": True, "look": LOOK}))
    lj = json.loads(re.search(r"export const LOOKS = (\{.*?\});\n", JB).group(1))
    ok = lj == RC.LOOKS and r["kinds"]["line"] == L["kinds"]["line"] and r["kinds"]["dust"] == RC.WEAR["heavily worn"]["kinds"]["dust"] and r["time"] == "running lines"
    node = shutil.which("node")
    if node:
        js = JB.replace('import { app } from "../../scripts/app.js";', "const app = { registerExtension() {} };").replace('import { api } from "../../scripts/api.js";', "const api = {};")
        js += '\nconst t = (o) => JSON.stringify(Object.assign({v: 2, picks: [], level: "heavily worn", seed: 1, fresh: true}, o));\nconst a = parseFresh(t({look: "%s"})); const c = Object.assign({}, a); delete c.look;\nconsole.log(JSON.stringify([a.kinds.line, a.time, JSON.parse(recipeText([], null, a)), JSON.parse(recipeText([], null, c)).kinds.line]));\n' % LOOK
        q = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
        try:
            g = json.loads(q.stdout); ok = ok and g[0] == L["kinds"]["line"] and g[1] == "running lines" and g[2].get("look") == LOOK and "kinds" not in g[2] and g[3] == L["kinds"]["line"]
        except Exception:
            ok = False; print(q.stderr[-400:])
    _need(ok, "L1 the look's numbers: Python = browser, on the rows, kept by custom")


for f in (s1, s2, t1, l1): f()
base = list(_fails); QUIET[0] = True


def m_wave():
    k, ST.WAVY_LINE = ST.WAVY_LINE, 1.0
    try: s1()
    finally: ST.WAVY_LINE = k


def m_drift():
    k, ST.STRAIGHT_MAX = ST.STRAIGHT_MAX, -1.0
    try: W = plan(look=LOOK)[1]; ST.STRAIGHT_MAX = k; e = max((q for q in W.events if q["kind"] == "line"), key=lambda q: q["n"]); ST.STRAIGHT_MAX = -1.0; W._line(np.zeros((768, 1024), np.float32), e, 0); _need("drift" in e, "T1 no drift")
    finally: ST.STRAIGHT_MAX = k


def m_look():
    k = RC.LOOKS[LOOK].pop("kinds"); RC.LOOKS[LOOK]["kinds"] = {"line": dict(k["line"], often=1.0)}
    try: l1()
    finally: RC.LOOKS[LOOK]["kinds"] = k


for name, fn in (("every line wanders", m_wave), ("no drift", m_drift), ("the look's numbers differ", m_look)):
    _fails.clear()
    try: fn()
    except Exception as e: _fails.append(str(e))
    print(("  ok    " if _fails else "  FAIL  ") + "mutation '%s' is caught" % name)
    if not _fails: base.append("mutation " + name)
print("test_v1687: %s" % ("RED: " + "; ".join(base) if base else "all green")); sys.exit(1 if base else 0)
