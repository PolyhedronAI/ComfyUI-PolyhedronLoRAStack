"""v1620: a profile's running lines come in episodes, its dust goes by amount. Field run PH_124825: with
wear_frequency 0.08 two thirds of the frames still carried a line (each short on-stretch of every line was kept or
dropped on its own -- an even flicker all through), and next to no dust was left: one field thinned both.

  E1  frequency below 1: line sites are on only inside the episodes, the episodes cover about the frequency's share
  E2  between the episodes no line is drawn at all (sites and short-lived lines)
  E3  inside an episode at most three sites run, each comes in and goes over EPISODE_RAMP frames
  E4  frequency 1: as before -- no plan, the measured on / off
  D1  the dust goes by the layer weight as an AMOUNT (0.25 -> about a quarter of the specks, 0 -> none)
  D2  the frequency does not thin the dust; a speck is as bright as before whatever the weight
  M1  the episode plan out (the old thinning back) -> E2 red
"""
import importlib, os, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, patch=None):
    pkg = types.ModuleType(name)
    pkg.__path__ = [NODES]
    sys.modules[name] = pkg
    if patch:
        src = open(os.path.join(NODES, "ph_film_profile.py"), encoding="utf-8").read()
        for old, new in patch:
            assert old in src, old
            src = src.replace(old, new, 1)
        mod = types.ModuleType(name + ".ph_film_profile")
        mod.__package__ = name
        mod.__file__ = os.path.join(NODES, "ph_film_profile.py")
        sys.modules[name + ".ph_film_profile"] = mod
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
        return mod
    return importlib.import_module(name + ".ph_film_profile")


FP = load("plsv1620")
_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)
prof, _ = FP.measure(_ns["clip"](), name="synthetic")
prof["draw"] = dict(FP.DRAW_DEFAULT)
W, H, N = 240, 135, 480
NOSPECK = {"scratches": 0.0, "specks_light": 0.0, "specks_dark": 0.0}


def site_on(w):
    on = np.zeros(w.n, int)
    for t in w.tracks:
        if t["on"] is not None:
            on += (np.asarray(t["fade"]) > 0).astype(int)
    return on


print("E1 the sites run inside the episodes only")
w = FP.World(prof, N, seed=7, width=W, height=H, freq=0.3, weight=NOSPECK)
inside = np.zeros(N, bool)
for a, b in w.episodes:
    inside[a:b] = True
on = site_on(w)
_need(len(w.episodes) >= 1 and not (on[~inside] > 0).any(), "%d episodes %s, no site on outside them" % (len(w.episodes), w.episodes))
shares = []
for s in range(12):
    ws = FP.World(prof, N, seed=s, width=W, height=H, freq=0.3, weight=NOSPECK)
    shares.append(sum(b - a for a, b in ws.episodes) / float(N))
_need(0.2 < float(np.mean(shares)) < 0.4, "the episodes cover %.2f of the time over 12 seeds (frequency 0.3)" % float(np.mean(shares)))

print("E2 clean film between")
gap = [t for t in range(N) if not inside[max(0, t - 8): t + 8].any()][:6]
ink = [float(np.asarray(l).sum() + np.asarray(d).sum()) for t in gap for l, d in [next(w.layers(t, 1, False))]]
_need(len(gap) == 6 and max(ink) == 0.0, "no line ink on frames %s between the episodes (max %.4f)" % (gap, max(ink) if ink else -1))

print("E3 an episode")
_need(1 <= on[inside].max() <= 3, "at most %d sites at once" % on[inside].max())
tr = [t for t in w.tracks if t["on"] is not None and np.any(t["on"])][0]
f = np.asarray(tr["fade"])
a0 = int(np.flatnonzero(f > 0)[0])
_need(abs(f[a0] - 1.0 / FP.EPISODE_RAMP) < 1e-9 and f.max() == 1.0, "it comes in over %d frames (first %.3f, full 1)" % (FP.EPISODE_RAMP, f[a0]))

print("E4 frequency 1 as before")
w1 = FP.World(prof, 60, seed=7, width=W, height=H)
_need(not hasattr(w1, "episodes") and sum(int(np.sum(t["on"])) for t in w1.tracks if t["on"] is not None) > 0, "no plan, the measured on / off")

print("D1 the dust by amount")


def specks(weight, freq=1.0):
    ww = FP.World(prof, 40, seed=3, width=W, height=H, freq=freq, weight=dict({"lines": 0.0, "scratches": 0.0}, **weight))
    px, top = 0, 0.0
    for l, d in ww.layers(0, 40, False):
        l = np.asarray(l)
        px += int((l > 0.02).sum())
        top = max(top, float(l.max()))
    return px, top


full, top_full = specks({"specks_light": 1.0, "specks_dark": 1.0})
quart, top_q = specks({"specks_light": 0.25, "specks_dark": 0.25})
none, _ = specks({"specks_light": 0.0, "specks_dark": 0.0})
_need(full > 0 and 0.12 < quart / float(full) < 0.42, "weight 0.25 -> %.2f of the speck pixels" % (quart / float(max(full, 1))))
_need(none == 0, "weight 0 -> none (%d)" % none)

print("D2 not thinned by the frequency, not dimmed by the weight")
low, _ = specks({"specks_light": 1.0, "specks_dark": 1.0}, freq=0.1)
_need(0.8 < low / float(full) < 1.25, "frequency 0.1 -> %.2f of the speck pixels" % (low / float(full)))
_need(top_q > 0.6 * top_full, "a speck at weight 0.25 is as bright (%.2f against %.2f)" % (top_q, top_full))

print("M1 the plan out -> E2 red")
M = load("plsv1620m", [("        plan = self._episode_plan(ns, each, n) if self.freq < 1.0 else None   # v1620",
                        "        plan = None; self.episodes = []"),
                       ("            if plan is not None:                         # v1620",
                        "            if self.freq < 1.0:\n                on = self._thin(on)\n            if plan is not None:                         # v1620")])
wm = M.World(prof, N, seed=7, width=W, height=H, freq=0.3, weight=NOSPECK)
inkm = [float(np.asarray(l).sum()) for t in range(0, N, 16) for l, d in [next(wm.layers(t, 1, False))]]
_need(sum(1 for v in inkm if v > 0) > 0.4 * len(inkm), "the old thinning: a line on %d of %d sampled frames" % (sum(1 for v in inkm if v > 0), len(inkm)))

print("[test_v1620_line_episodes_dust_amount] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
