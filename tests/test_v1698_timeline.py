# -*- coding: utf-8 -*-
"""v1698: the defect timeline, stage T0 -- to look at.

  T  the timeline is read from the plans the run draws from: counts = World.at(), leaks and slips = their episodes
  R  the pane's request: the same film as the frames, the strip's counts and the timeline's agree
  E  edges: a loop, a clean film, a film without episodes
  C  console, route, the pane's plain logic (in node)
  M  mutations
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
RC = importlib.import_module("ph_film_recipe")
MO = importlib.import_module("ph_film_monitor")
JSM = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
SRC = open(os.path.join(NODES, "ph_film_monitor.py"), encoding="utf-8").read()
fails = []
SEED, W, H, TOTAL = 2094697661, 160, 120, 120


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


TEXT = RC.fresh_text(level="heavily worn", seed=SEED, leak=30, slip=30)
bank = RC.bank_of(text=TEXT)


def want(b, total, loop=0, damage=1.0):
    """per track and frame, counted the slow way: World.at() and the episodes' own rule"""
    n = loop if loop > 0 else RC.HORIZON
    wd = RC.world(b, n, SEED, W, H, damage)
    out = {k: [0] * total for k in RC.TRACKS}
    for f in range(total):
        for _j, e, _i in wd.at(f):
            out[e["kind"]][f] += 1
        for name, eps in (("leak", RC.leaks(b, damage, SEED, loop)[0]), ("slip", RC.slips(b, damage, SEED, loop)[0])):
            out[name][f] += sum(1 for e in eps if (f - e["t"]) % n < min(e["n"], n))
    return out


# ---- T
tl = RC.timeline(bank, SEED, TOTAL, 0, 1.0, W, H)
w0 = want(bank, TOTAL)
ok("T1 the tracks: the six kinds, then light leaks and slips", RC.TRACKS == tuple(RC.KINDS) + ("leak", "slip") and list(tl["tracks"]) == list(RC.TRACKS))
ok("T2 a kind's count on every frame = the marks World.at() puts there", all(tl["tracks"][k]["count"] == w0[k] for k in RC.KINDS) and sum(sum(w0[k]) for k in RC.KINDS) > 50,
   {k: sum(w0[k]) for k in RC.KINDS})
ok("T3 light leaks and slips = their episodes, frame by frame", tl["tracks"]["leak"]["count"] == w0["leak"] and tl["tracks"]["slip"]["count"] == w0["slip"]
   and sum(w0["leak"]) > 0 and sum(w0["slip"]) > 0, (sum(w0["leak"]), sum(w0["slip"])))
ok("T4 the blocks are the episodes that touch the stretch", len(tl["blocks"]["leak"]) >= 1 and len(tl["blocks"]["slip"]) >= 1
   and all(len(b) == 3 and b[1] >= 1 for b in tl["blocks"]["leak"]) and all(len(b) == 4 and b[3] in (0, 1) for b in tl["blocks"]["slip"])
   and sum(min(b[1], TOTAL) for b in tl["blocks"]["leak"]) >= sum(1 for v in w0["leak"] if v), tl["blocks"])
ok("T5 the reel's wear comes with a film in episodes, frame by frame; strength stands where marks stand", tl["time"] == "episodes" and len(tl["reel"]) == TOTAL and min(tl["reel"]) > 0
   and all((c > 0) == (s > 0) for k in RC.TRACKS for c, s in zip(tl["tracks"][k]["count"], tl["tracks"][k]["strong"])) and tl["n"] == RC.HORIZON and tl["total"] == TOTAL)

# ---- R
q = {"picks": TEXT, "w": W, "h": H, "seed": SEED, "damage": 1.0, "gate": 1.0, "back": "grey", "total": 48}
t48 = MO.timeline_of(q)
ev = []
for st in (0, 12, 24, 36):
    ev += MO.render_block(dict(q, start=st, count=12))[1]["events"]
ok("R1 the pane's timeline = the library's, of the same film", t48["tracks"] == RC.timeline(bank, SEED, 48, 0, 1.0, W, H)["tracks"] and t48["total"] == 48 and "ms" in t48)
ok("R2 the strip above the picture and the timeline count the same marks", ev == [sum(t48["tracks"][k]["count"][f] for k in RC.KINDS) for f in range(48)] and sum(ev) > 0, sum(ev))
tv = MO.timeline_of(dict(q, vary=[SEED + 3, 1.0], vary_base=0))
bv = RC.varied(bank, SEED + 3, 0, 1.0)
ok("R3 a film varied by seed: the varied film's timeline", tv["tracks"] == RC.timeline(bv, SEED, 48, 0, 1.0, W, H)["tracks"] and tv["tracks"] != t48["tracks"])

# ---- E
tloop = RC.timeline(bank, SEED, 480, 72, 1.0, W, H)
wl = want(bank, 72, loop=72)
ok("E1 a loop: no more frames than the loop has, planned over the loop", tloop["total"] == 72 and tloop["n"] == 72 and all(tloop["tracks"][k]["count"] == wl[k] for k in RC.TRACKS))
t0 = RC.timeline(bank, SEED, 48, 0, 0.0, W, H)
ok("E2 damage 0: nothing on any track", all(sum(t0["tracks"][k]["count"]) == 0 for k in RC.TRACKS) and t0["reel"] is None and t0["blocks"] == {"leak": [], "slip": []})
even = RC.bank_of(text=RC.fresh_text(level="worn print", seed=SEED, time="even"))
te = RC.timeline(even, SEED, 48, 0, 1.0, W, H)
ok("E3 a film without episodes has no reel wear; its marks are there", te["reel"] is None and te["time"] == "even" and sum(sum(te["tracks"][k]["count"]) for k in RC.KINDS) > 0)

# ---- C
txt = RC.timeline_text(tl, 60)
ok("C1 the console's lines: a head and one line a track, as wide as asked", len(txt) == 1 + len(RC.TRACKS) and all(len(l.split("|")[1]) == 60 for l in txt[1:])
   and txt[1].startswith("line") and txt[-1].startswith("slip") and "#" in "".join(txt) and "120 of 1440" in txt[0], txt[0])
r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "timeline", "--level", "light wear", "--seed", str(SEED), "--frames", "48", "--cols", "48"],
                   capture_output=True, text=True, timeout=600)
ok("C2 the console command runs", r.returncode == 0 and r.stdout.count("|") == 2 * len(RC.TRACKS) and "48 of 1440" in r.stdout, (r.stderr or "")[-200:])
ok("C3 the route, bare and under /api, off the event loop, registered with the monitor's", 'for p in ("/pls/film/timeline", "/api/pls/film/timeline"):' in SRC
   and "run_in_executor(None, timeline_of, q)" in SRC and '"/pls/film/timeline"' in JSM and "bank = _bank(q, seed)" in SRC)
m = re.search(r"// v1698: the timeline\. = TRACKS.*?\n(.*?)// -+ the graph", JSM, re.S)
if shutil.which("node") and m:
    code = m.group(1).replace("export ", "") + """
const tl = %s;
console.log(JSON.stringify({T: TRACKS, h: tlHeight(), body: tlBody({picks: "x", w: 1, h: 2, seed: 3, view: {marks: []}, back: "grey", sample: "auto", total: 48, node: "5", gate: 1, flicker: 0.2}),
  lv: [tlLevel(0), tlLevel(1), tlLevel(4), tlLevel(40)], ticks: tlTicks(48), long: tlTicks(480).filter((t) => t[1]).map((t) => t[1]),
  at: [tlFrameAt(0, 600, 120), tlFrameAt(299, 600, 120), tlFrameAt(600, 600, 120), tlFrameAt(-5, 600, 120)],
  say: [tlSay(tl, 0), tlSay(null, 0)], busy: tlSay(tl, %d)}));""" % (json.dumps(t48), max(range(48), key=lambda f: sum(t48["tracks"][k]["count"][f] for k in RC.TRACKS)))
    rr = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    try:
        o = json.loads(rr.stdout or "{}")
    except Exception:
        o = {}
    ok("C4 the pane's logic runs in node", bool(o), (rr.stderr or "")[-300:])
    if o:
        ok("C5 tracks: pane = Python; the request carries the film and nothing of the view", o["T"] == list(RC.TRACKS) and o["h"] == 14 + 12 * 9
           and o["body"] == {"picks": "x", "w": 1, "h": 2, "seed": 3, "total": 48})
        ok("C6 brightness by count; a ruler mark every half second, a label every second (every 5 s on 20 s)", o["lv"][0] == 0 and 0 < o["lv"][1] < o["lv"][2] == o["lv"][3] == 1
           and o["ticks"] == [[0, "0 s"], [12, ""], [24, "1 s"], [36, ""]] and o["long"] == ["0 s", "5 s", "10 s", "15 s"], (o["lv"], o["long"]))
        ok("C7 a click finds its frame; a frame is said in words", o["at"] == [0, 59, 119, 0] and o["say"][0].startswith("frame 1 (0.00 s): ") and o["say"][1] == "" and "reel wear" in o["busy"]
           and re.search(r"(line|scratch|hair|dust|dirt|abrasion|light leaks|slips) \d", o["busy"]) is not None, o["busy"])
else:
    ok("C4 node there and the pane's timeline logic found", False)
ok("C8 the pane: asked once a film after its first block, painted with the frame, a switch in the bar, on by default", "c.tl !== undefined || !c.have.size || !this.p.timeline" in JSM
   and "this.timelinePaint(film, f);" in JSM and "this.set({ timeline: !this.p.timeline })" in JSM and "last: {}, timeline: true }" in JSM
   and "root.append(bar, this.strip, this.tl, body, this.status);" in JSM)
ok("C9 ASCII", not re.search(r"[^\x00-\x7F]", JSM + SRC + open(os.path.join(NODES, "ph_film_recipe.py"), encoding="utf-8").read()))


# ---- M
def mut(name, mod, attr, val, check):
    old = getattr(mod, attr)
    setattr(mod, attr, val)
    try:
        bad = not check()
    except Exception:
        bad = True
    finally:
        setattr(mod, attr, old)
    ok("M  %s is caught" % name, bad)


same = lambda: all(RC.timeline(bank, SEED, TOTAL, 0, 1.0, W, H)["tracks"][k]["count"] == w0[k] for k in RC.TRACKS)
mut("a timeline that reads another film's leaks", RC, "leaks", lambda b, d, s, lp=0: ([], RC.HORIZON, "auto"), same)
mut("a timeline that reads no slips", RC, "slips", lambda b, d, s, lp=0: ([], RC.HORIZON), same)
_world = RC.world
mut("a timeline planned from another seed", RC, "world", lambda b, n, s, *a, **k: _world(b, n, s + 1, *a, **k), same)
mut("a pane timeline of the unvaried film", RC, "varied", lambda b, *a, **k: b,
    lambda: MO.timeline_of(dict(q, vary=[SEED + 3, 1.0], vary_base=0))["tracks"] == RC.timeline(bv, SEED, 48, 0, 1.0, W, H)["tracks"])

print("FAILED: %s" % fails if fails else "PASS")
