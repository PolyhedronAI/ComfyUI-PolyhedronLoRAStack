"""v1688: the calm look "hollywood studio print, light" -- far fewer marks than "hollywood studio print".

  C1  Python = browser; it differs from the worn look only in the wear level and the numbers of the lines
  C2  over six seeds of 383 pictures: under one running line a picture, more than half of the pictures without one, never
      more than three at once; at most half as many other marks as the worn look
  M   mutation: the light look with the worn look's lines -> C2
"""
import json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, "nodes"))
import ph_film_recipe as RC
_fails, QUIET, HEAVY, LIGHT, N = [], [False], "hollywood studio print", "hollywood studio print, light", 383


def _need(c, m):
    if not c: _fails.append(m)
    if not QUIET[0]: print(("  ok    " if c else "  FAIL  ") + m)


def c1():
    js = json.loads(re.search(r"export const LOOKS = (\{.*?\});\n", open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()).group(1))
    a, b = RC.LOOKS[HEAVY], RC.LOOKS[LIGHT]
    _need(js == RC.LOOKS and set(a) == set(b) and {k for k in a if a[k] != b[k]} == {"level", "kinds"}, "C1 Python = browser; only the level and the lines differ from the worn look")


def count(look):
    ln, other = [], 0
    for s in range(2094697661, 2094697667):
        b = RC.bank_of(text=json.dumps({"v": 2, "picks": [], "level": "light wear", "seed": s, "fresh": True, "look": look})); RC._worlds.clear()
        W = RC.world(b, RC.HORIZON, s, 1024, 768); c = np.zeros(W.n, int)
        for e in W.events:
            if e["kind"] == "line": np.add.at(c, (e["t"] + np.arange(e["n"])) % W.n, 1)
            elif e["t"] < N: other += 1
        ln.append(c[:N])
    return np.array(ln), other


def c2():
    a, na = count(HEAVY); b, nb = count(LIGHT)
    _need(b.mean() < 1.0 < 2.0 < a.mean() and (b == 0).mean() > 0.5 and b.max() <= 3 and nb <= 0.5 * na,
          "C2 lines a picture %.2f (worn look %.2f), %d %% of the pictures without, %d at once at most; other marks %d (worn %d)" % (b.mean(), a.mean(), 100 * (b == 0).mean(), b.max(), nb, na))


c1(); c2(); base = list(_fails); QUIET[0] = True; _fails.clear()
k = RC.LOOKS[LIGHT]["kinds"]; RC.LOOKS[LIGHT]["kinds"] = RC.LOOKS[HEAVY]["kinds"]
try: c2()
finally: RC.LOOKS[LIGHT]["kinds"] = k
print(("  ok    " if _fails else "  FAIL  ") + "mutation 'the worn look's lines' is caught")
if not _fails: base.append("mutation")
print("test_v1688: %s" % ("RED: " + "; ".join(base) if base else "all green")); sys.exit(1 if base else 0)
