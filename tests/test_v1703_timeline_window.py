# -*- coding: utf-8 -*-
"""v1703: a block on the timeline is a WINDOW on the film's own plan -- blocks and recipes are congruent.

  G  a block over the whole clip at strength 1 is the recipe: every track, every timing recipe, the rendered frames
  W  inside a block the marks are the recipe's own, at their times; outside nothing; an empty block gets one
  S  strength thins and adds
  T  the Defect Generator's marks and a Defect Bank's picked ones in the same blocks; the timeline tells them apart
  E  light leaks and slips: the recipe's own episodes in their blocks
  M  mutations
"""
import importlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
RC = importlib.import_module("ph_film_recipe")
SY = importlib.import_module("ph_film_synth")
LB = importlib.import_module("ph_film_library")
fails = []
SEED, W, H, CLIP = 2094697664, 160, 120, 120
FULL = {k: [[0.0, 1.0, 1]] for k in RC.TRACKS}


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


def bank(tl=None, clip=CLIP, level="heavily worn", **sw):
    return RC.with_clip(RC.bank_of(text=RC.fresh_text(level=level, seed=SEED, timeline=tl, **sw)), clip)


def counts(b, total=CLIP):
    t = RC.timeline(b, SEED, total, 0, 1.0, W, H)["tracks"]
    return {k: t[k]["count"] for k in RC.TRACKS}


def clear():
    RC._worlds.clear(); RC._leaks.clear(); RC._slips.clear()


# ---- G
same = {}
for tm in RC.TIMINGS:
    same[tm] = counts(bank(None, time=tm, leak=30, slip=30)) == counts(bank(FULL, time=tm, leak=30, slip=30))
ok("G1 a block over the whole clip at strength 1 = the recipe, on every track, for each of the six timing recipes", all(same.values()) and len(same) == 6, same)
yy, xx = np.mgrid[0:H, 0:W]
PIC = np.stack([0.25 + 0.5 * xx / W, 0.3 + 0.4 * yy / H, 0.5 + 0 * xx], -1).astype(np.float32)
b0, b1 = bank(None, time="bursts", leak=30, slip=30), bank(FULL, time="bursts", leak=30, slip=30)
FR = (0, 7, 17, 44, 60, 63, 101, 119)
ok("G2 ... and its rendered frames are the recipe's, value for value", all(np.array_equal(RC.frame(PIC, b0, SEED, f, 0, 1.0), RC.frame(PIC, b1, SEED, f, 0, 1.0)) for f in FR)
   and any(float(np.abs(RC.frame(PIC, b0, SEED, f, 0, 1.0) - PIC).max()) > 0.05 for f in FR))
un = lambda c: float(np.std(np.array(c["dust"]).reshape(-1, 12).sum(1)))
ok("G3 the timing recipes stay different films under a block (v1700 made them one)", len({json.dumps(counts(bank(FULL, time=tm))["dust"]) for tm in RC.TIMINGS}) >= 5)

# ---- W
TL = {"scratch": [[0.2, 0.6, 1]], "dust": [[0.1, 0.5, 1], [0.75, 1.0, 1]], "abrasion": [[0.0, 0.05, 1]]}
c0, c1 = counts(bank(None)), counts(bank(TL))
inb = lambda k, f: any(RC.block_frames(a, e, CLIP)[0] <= f < RC.block_frames(a, e, CLIP)[1] for a, e, _ in TL[k])
ok("W1 inside a block at strength 1 the marks are the recipe's own, frame for frame; outside there are none",
   all(c1[k][f] == (c0[k][f] if inb(k, f) else 0) for k in ("scratch", "dust") for f in range(CLIP)) and sum(c1["scratch"]) > 3 and sum(c1["dust"]) > 3
   and sum(c0["scratch"]) > sum(c1["scratch"]), (sum(c0["scratch"]), sum(c1["scratch"])))
ok("W2 a block the plan leaves empty gets one mark; the tracks without blocks are the recipe's", sum(c0["abrasion"][:6]) == 0 and sum(c1["abrasion"][:6]) >= 1 and sum(c1["abrasion"][6:]) == 0
   and all(c1[k] == c0[k] for k in ("line", "hair", "dirt")))
wd = RC.world(bank(TL), RC.HORIZON, SEED, W, H)
w0 = RC.world(bank(None), RC.HORIZON, SEED, W, H)
key = lambda e: (e["kind"], e["t"], e["n"], e["seed"], round(e["x"], 3))
ok("W3 a mark in a block keeps its time, place and picture; marks after the clip's end are not touched", {key(e) for e in wd.events if e["kind"] == "scratch" and "win" in e and e["slot"][1] < 100000} <= {key(e) for e in w0.events}
   and {key(e) for e in w0.events if e["kind"] == "scratch" and e["t"] >= CLIP and (e["t"] + e["n"]) <= RC.HORIZON} <= {key(e) for e in wd.events if "win" not in e})
lines_in = lambda: [f for f in range(CLIP) for _j, e, _i in RC.world(bank({"line": [[0.75, 0.85, 1]]}, time="running lines"), RC.HORIZON, SEED, W, H).at(f) if e["kind"] == "line"]
lp = counts(bank(None, time="running lines"))["line"]
ok("W4 a line that stands for seconds is seen through its block only: there as the recipe has it, cut at both edges", set(lines_in()) <= set(range(90, 102)) and len(lines_in()) == sum(lp[90:102]) and sum(lp[:90]) + sum(lp[102:]) > 0 and sum(lp[90:102]) > 0,
   (sum(lp[:90]), sum(lp[90:102]), sum(lp[102:])))

# ---- S
half, tri = counts(bank({"dust": [[0.0, 1.0, 0.5]]})), counts(bank({"dust": [[0.0, 1.0, 3]]}))
ok("S1 strength below 1 thins the recipe's marks (none is added), above 1 adds marks between them", all(h <= c for h, c in zip(half["dust"], c0["dust"])) and 0 < sum(half["dust"]) < sum(c0["dust"])
   and all(t >= c for t, c in zip(tri["dust"], c0["dust"])) and sum(tri["dust"]) > 2.2 * sum(c0["dust"]), (sum(half["dust"]), sum(c0["dust"]), sum(tri["dust"])))
amp = lambda st: max(e["amp"] for e in RC.world(bank({"dust": [[0.0, 1.0, st]]}), RC.HORIZON, SEED, W, H).events if e["kind"] == "dust" and "win" in e)
ok("S2 ... and scales how strong they are; strength 1 leaves them as they are", amp(3) > 1.3 * amp(1) and amp(0.5) < amp(1) and amp(1) == max(e["amp"] for e in w0.events if e["kind"] == "dust" and e["t"] < CLIP))

# ---- T
ids = sorted(n[:-5] for n in os.listdir(os.path.join(LB.root(), SY.WEAR)) if n.endswith(".json"))
PK = [{"set": SY.WEAR, "id": i} for k in ("dust", "scratch", "dirt") for i in [n for n in ids if n.startswith(k)][:6]]
gen = RC.gen_spec("normal", SEED)
BL = {"scratch": [[0.2, 0.6, 1]], "dirt": [[0.5, 1.0, 2]]}


def both(film):
    return RC.with_clip(RC.bank_of(text=RC.compose(json.dumps({"v": 2, "picks": PK}), gen, json.dumps(film), "heavily worn", 1.0)), CLIP)


def split(b):
    t = RC.timeline(b, SEED, CLIP, 0, 1.0, W, H)["tracks"]
    return {k: (sum(t[k]["made"]), sum(t[k]["count"]) - sum(t[k]["made"])) for k in RC.KINDS}


s0, s1 = split(both({"v": 1})), split(both({"v": 1, "timeline": BL}))
ok("T1 made and picked marks play together in a block, as the film without blocks mixes them", s1["scratch"][0] > 0 and s1["scratch"][1] > 0 and s1["dirt"][0] > 0 and s1["dirt"][1] > 0 and s0["scratch"][0] > 0 and s0["scratch"][1] > 0, (s0, s1))
ok("T2 the composer's 'play' holds in blocks: made alone, picked alone", split(both({"v": 1, "timeline": BL, "play": "made"}))["scratch"][1] == 0 and split(both({"v": 1, "timeline": BL, "play": "picked"}))["scratch"][0] == 0
   and split(both({"v": 1, "timeline": BL, "play": "picked"}))["scratch"][1] > 0)
bb = both({"v": 1, "timeline": BL})
wb = RC.world(bb, RC.HORIZON, SEED, W, H)
tb = RC.timeline(bb, SEED, CLIP, 0, 1.0, W, H)["tracks"]
ok("T3 the timeline tells made from picked as the film does", all(tb[k]["made"][f] == sum(1 for _j, e, _i in wb.at(f) if e["kind"] == k and e["p"].get("set") == SY.FRESH_SET) for k in ("scratch", "dirt", "dust") for f in range(0, CLIP, 3))
   and all(m <= c for k in RC.TRACKS for m, c in zip(tb[k]["made"], tb[k]["count"])))

# ---- E
e0 = RC.leaks(bank(None, leak=30), 1.0, SEED)[0]
e1 = RC.leaks(bank({"leak": [[0.25, 0.75, 1]]}, leak=30), 1.0, SEED)[0]
ins = [e for e in e0 if 30 <= e["t"] and e["t"] + e["n"] <= 90]
ok("E1 a leak of the recipe that lies in its block is the recipe's own; one that reaches over the block's edge is cut there; none lies outside",
   all(any(c is e for c in e1) for e in ins) and all(30 <= c["t"] and c["t"] + c["n"] <= 90 for c in e1) and len(e1) >= 1, (len(e0), len(ins), len(e1)))
ok("E2 a block without an episode of the recipe gets one; strength 0 none", len(RC.leaks(bank({"leak": [[0.4, 0.6, 1]]}, leak="none"), 1.0, SEED)[0]) == 1 and RC.leaks(bank({"leak": [[0.4, 0.6, 0]]}, leak=30), 1.0, SEED)[0] == [])


# ---- M
def mut(name, obj, attr, val, check):
    old = getattr(obj, attr)
    setattr(obj, attr, val)
    clear()
    try:
        bad = not check()
    except Exception:
        bad = True
    finally:
        setattr(obj, attr, old)
        clear()
    ok("M  %s is caught" % name, bad)


_at = RC.World.at


def at_blind(self, f):
    f %= self.n
    return [(j, e, (f - e["t"]) % self.n) for j, e in enumerate(self.events) if (f - e["t"]) % self.n < min(e["n"], self.n)]


full_is_recipe = lambda: counts(bank(None, time="bursts")) == counts(bank(FULL, time="bursts")) and all(np.array_equal(RC.frame(PIC, b0, SEED, f, 0, 1.0), RC.frame(PIC, bank(FULL, time="bursts", leak=30, slip=30), SEED, f, 0, 1.0)) for f in FR)
mut("a film that shows a block's marks outside it", RC.World, "at", at_blind, lambda: set(lines_in()) <= set(range(90, 102)))
_bl = RC.World._blocks


def replanned(self, tl, clip, seed):
    _bl(self, tl, clip, seed)
    for e in self.events:
        if "win" in e:
            e["t"] = (e["t"] + 1) % self.n


mut("a block that sets the marks anew instead of showing the recipe's", RC.World, "_blocks", replanned, full_is_recipe)
mut("a block that leaves its strength out", RC, "level", lambda d: (1.0, 1.0) if float(d) > 0 else (0.0, 0.0), lambda: sum(counts(bank({"dust": [[0.0, 1.0, 3]]}))["dust"]) > 2.2 * sum(c0["dust"]))
print("FAILED: %s" % fails if fails else "PASS")
