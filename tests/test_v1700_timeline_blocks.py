# -*- coding: utf-8 -*-
"""v1700: the defect timeline, stage T1 -- the recipe key "timeline" and the planner.

  B  the key: held to what there is; a recipe without it is the film as before
  P  the planner: a track with blocks plays inside them only, at least one mark a block; the other tracks are untouched
  S  strength, the clip's length, the seed, a film varied by seed
  E  light leaks and slips in blocks
  C  the composer's text (Python = pane), console, describe
  W  the clip's length from the wiring (the pane's plain logic, in node)
  R  the run and the pane carry the clip's length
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
JSC = open(os.path.join(ROOT, "web", "js", "ph_film_compose.js"), encoding="utf-8").read()
FXN = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
fails = []
SEED, W, H, CLIP = 2094697664, 160, 120, 120
TL = {"scratch": [[0.2, 0.4, 2]], "dust": [], "dirt": [[0.0, 0.5], [0.75, 1.0, 1]], "leak": [[0.5, 0.7]], "slip": [[0.1, 0.15], [0.8, 0.85]]}


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


def bank(tl=None, clip=CLIP, level="heavily worn", seed=SEED, **sw):
    return RC.with_clip(RC.bank_of(text=RC.fresh_text(level=level, seed=seed, timeline=tl, **sw)), clip)


def counts(b, total=CLIP, seed=SEED, damage=1.0):
    t = RC.timeline(b, seed, total, 0, damage, W, H)
    return {k: t["tracks"][k]["count"] for k in RC.TRACKS}


def inside(row, blocks, span):
    """(marks outside the blocks, [frames with marks in each block])"""
    fr = [RC.block_frames(a, b, span) for a, b, *_ in blocks]
    out = sum(v for f, v in enumerate(row) if v and not any(f0 <= f < f1 for f0, f1 in fr))
    return out, [sum(1 for f in range(f0, f1) if row[f]) for f0, f1 in fr]


# ---- B
plain = RC.bank_of(text=RC.fresh_text(level="heavily worn", seed=SEED))
ok("B1 a recipe without a timeline carries none; the clip's length changes nothing for it", "timeline" not in plain["recipe"] and RC.with_clip(plain, 77) is plain
   and "timeline" not in RC.fresh_text(level="worn print", seed=1) and RC.bank_of(text=RC.fresh_text(level="heavily worn", seed=SEED, timeline={})) ["recipe"] == plain["recipe"])
ts = RC.timeline_set({"scratch": [[0.6, 0.9, 9], [0.1, 0.2], [0.5, 0.4], ["x", 1], [-1, 0.05, -3], [0.95, 7]], "dust": [], "wrong": [[0, 1]], "leak": "no", "slip": [[0.123456, 0.2, 1.23456]]})
ok("B2 held to what there is: sorted, within the clip, strength 0 to 4 (1 when not given), empty lists kept, the rest dropped",
   ts == {"scratch": [[0.0, 0.05, 0.0], [0.1, 0.2, 1.0], [0.6, 0.9, 4.0], [0.95, 1.0, 1.0]], "dust": [], "slip": [[0.1235, 0.2, 1.235]]}
   and RC.timeline_set(None) == {} and RC.timeline_set([1]) == {} and RC.TRACKS == tuple(RC.KINDS) + ("leak", "slip"), ts)
ok("B3 a block is at least one frame and never past the clip", RC.block_frames(0.2, 0.4, 120) == (24, 48) and RC.block_frames(0.999, 1.0, 120) == (119, 120)
   and RC.block_frames(0.5, 0.5001, 10) == (5, 6) and RC.clip_of({"clip": 96}, 1440) == 96 and RC.clip_of({}, 1440) == RC.CLIP_DEFAULT and RC.clip_of({"clip": 9000}, 72) == 72)

# ---- P
b = bank(TL)
c0, c1 = counts(plain), counts(b)
o_s, in_s = inside(c1["scratch"], TL["scratch"], CLIP)
o_d, in_d = inside(c1["dirt"], TL["dirt"], CLIP)
ok("P1 a track with blocks plays inside them only", o_s == 0 and o_d == 0 and sum(c0["scratch"][:24]) + sum(c0["scratch"][48:]) > 0, (o_s, o_d))
ok("P2 every block holds at least one mark", min(in_s) >= 1 and min(in_d) >= 1, (in_s, in_d))
ok("P3 an empty list silences its track", sum(c1["dust"]) == 0 and sum(c0["dust"]) > 0)
ok("P4 the tracks that are not listed are untouched", all(c1[k] == c0[k] for k in ("line", "hair", "abrasion")) and sum(sum(c0[k]) for k in ("line", "hair", "abrasion")) > 0)
wd = RC.world(b, RC.HORIZON, SEED, W, H)
sc = [e for e in wd.events if e["kind"] == "scratch"]
ok("P5 a mark of a block is seen inside its block only (its window); marks of tracks without blocks carry none",   # AMENDED v1703: a block is a window on the plan -- a mark keeps its time and length and is shown inside
   any("win" in e for e in sc) and all(e["win"] == (24, 48) for e in sc if "win" in e) and all(e["t"] >= CLIP for e in sc if "win" not in e) and all(24 <= f < 48 for f in range(CLIP) for _j, e, _i in wd.at(f) if e["kind"] == "scratch")
   and all("win" not in e for e in wd.events if e["kind"] == "line"))

# ---- S
long_ = {"dust": [[0.0, 1.0, 1]]}
n1 = sum(counts(bank(long_))["dust"])
n4 = sum(counts(bank({"dust": [[0.0, 1.0, 4]]}))["dust"])
n0 = sum(counts(bank({"dust": [[0.0, 1.0, 0]]}))["dust"])
a1 = max(e["amp"] for e in RC.world(bank(long_), RC.HORIZON, SEED, W, H).events if e["kind"] == "dust")
a4 = max(e["amp"] for e in RC.world(bank({"dust": [[0.0, 1.0, 4]]}), RC.HORIZON, SEED, W, H).events if e["kind"] == "dust")
ok("S1 strength: 4 = more marks and stronger, 0 = none, 1 = about the kind's own rate", n4 > 2.5 * n1 and n0 == 0 and a4 > 1.3 * a1 and 0.5 * sum(c0["dust"]) <= n1 <= 2.0 * sum(c0["dust"]), (n0, n1, n4, sum(c0["dust"])))
c240 = counts(bank(TL, clip=240), total=240)
o2, in2 = inside(c240["scratch"], TL["scratch"], 240)
ok("S2 shares of the clip: on a clip twice as long the block stands at the same share", o2 == 0 and min(in2) >= 1 and sum(c240["scratch"][:48]) == 0 and sum(c240["scratch"][48:96]) > 0)
ok("S3 the seed sets the marks in a block: the same seed the same film, another seed another", counts(bank(TL)) == c1 and counts(bank(TL, seed=SEED + 1), seed=SEED + 1)["dirt"] != c1["dirt"])
bv = RC.varied(b, SEED + 3, 0, 1.0)
cv = counts(bv)
ok("S4 a film varied by seed keeps to the blocks", inside(cv["scratch"], TL["scratch"], CLIP)[0] == 0 and inside(cv["dirt"], TL["dirt"], CLIP)[0] == 0 and sum(cv["dust"]) == 0
   and min(inside(cv["dirt"], TL["dirt"], CLIP)[1]) >= 1 and bv["recipe"]["timeline"] == b["recipe"]["timeline"])

# ---- E
o_l, in_l = inside(c1["leak"], TL["leak"], CLIP)
o_p, in_p = inside(c1["slip"], TL["slip"], CLIP)
ok("E1 light leaks and slips come in their blocks only, at least one a block -- though the recipe itself has none", o_l == 0 and o_p == 0 and min(in_l) >= 1 and min(in_p) >= 1
   and sum(counts(bank(None, leak="none", slip="none"))["leak"]) == 0 and sum(counts(bank(dict(TL), leak="none", slip="none"))["leak"]) > 0, (o_l, o_p, in_l, in_p))
bl = bank({"leak": [], "slip": []}, leak=30, slip=30)
cb = counts(bank(None, leak=30, slip=30))
ok("E2 an empty list silences leaks and slips a recipe has", sum(counts(bl)["leak"]) == 0 and sum(counts(bl)["slip"]) == 0 and sum(cb["leak"]) > 0 and sum(cb["slip"]) > 0)
ok("E3 damage 0: nothing, blocks or not", all(sum(v) == 0 for v in counts(b, damage=0.0).values()))
ok("E4 an episode is cut where its block ends", all(e["t"] >= 60 and e["t"] + e["n"] <= 84 for e in RC.leaks(b, 1.0, SEED)[0]) and all(e.get("block") for e in RC.slips(b, 1.0, SEED)[0]))

# ---- C
film = json.dumps({"v": 1, "film": "colour", "timeline": TL})
gen = RC.gen_spec("normal", SEED)
ct = RC.compose("", gen, film, "worn print", 1.0)
ok("C1 the composer hands the blocks on; a look does not take them away", json.loads(ct)["timeline"] == RC.timeline_set(TL) and RC.bank_of(text=ct)["recipe"]["timeline"] == RC.timeline_set(TL)
   and json.loads(RC.compose("", gen, json.dumps({"look": "home movie on the wall", "timeline": TL}), "worn print", 1.0))["timeline"] == RC.timeline_set(TL)
   and "timeline" not in json.loads(RC.compose("", gen, json.dumps({"v": 1, "timeline": {"nothing": []}}), "worn print", 1.0)))
ok("C2 describe names the tracks with blocks", any("timeline: scratch in 1 block(s), dust silent" in l for l in RC.describe(b)) and not any("timeline" in l for l in RC.describe(plain)))
r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "timeline", "--seed", str(SEED), "--frames", "120", "--cols", "60", "--blocks", json.dumps(TL)], capture_output=True, text=True, timeout=600)
rows = {l.split("|")[0].strip(): l.split("|")[1] for l in r.stdout.splitlines()[1:] if "|" in l}
ok("C3 the console: --blocks", r.returncode == 0 and "blocks set on: scratch 1, dust 0, dirt 2, leak 1, slip 2 (shares of a clip of 120 frames)" in r.stdout
   and rows.get("dust", "x").strip() == "" and rows["scratch"][:12].strip() == "" and rows["scratch"][24:].strip() == "" and rows["scratch"].strip() != "", (r.stderr or "")[-200:])
k = re.search(r"export const KINDS = .*?\nexport function composeText.*?\n}", JSC, re.S)
if shutil.which("node") and k:
    code = ("const FRESH = %s, LOOKS = %s, WEAR = %s; const app = {}, varyOf = () => null, wiredNumber = () => undefined, isWired = () => false;\n" % (
        json.dumps({q: 1 for q in RC.FRESH}), json.dumps({q: {"level": v["level"]} for q, v in RC.LOOKS.items()}), json.dumps(list(RC.WEAR)))
        + k.group(0).replace("export ", "") + "\nconsole.log(JSON.stringify({T: TRACKS, S: TL_STRONG, set: timelineSet(%s), none: [timelineSet(null), timelineSet([1])], text: composeText('', %s, %s, 'worn print', 1), look: composeText('', %s, %s, 'worn print', 1)}));" % (
            json.dumps({"scratch": [[0.6, 0.9, 9], [0.1, 0.2], [0.5, 0.4], ["x", 1], [-1, 0.05, -3], [0.95, 7]], "dust": [], "wrong": [[0, 1]], "leak": "no", "slip": [[0.123456, 0.2, 1.23456]]}),
            json.dumps(gen), json.dumps(film), json.dumps(gen), json.dumps(json.dumps({"look": "home movie on the wall", "timeline": TL}))))
    rr = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    try:
        o = json.loads(rr.stdout or "{}")
    except Exception:
        o = {}
    ok("C4 the pane's composer logic runs in node", bool(o), (rr.stderr or "")[-300:])
    if o:
        ok("C5 pane = Python: tracks, strength bounds, the key held the same way, the composed text", o["T"] == list(RC.TRACKS) and o["S"] == list(RC.TL_STRONG) and o["set"] == ts and o["none"] == [{}, {}]
           and json.loads(o["text"]) == json.loads(ct) and json.loads(o["look"])["timeline"] == RC.timeline_set(TL))
else:
    ok("C4 node there and the composer's logic found", False)

# ---- W
m = re.search(r"// v1698: the timeline\. = TRACKS.*?\n(.*?)// -+ the graph", JSM, re.S)
if shutil.which("node") and m:
    cine = json.dumps({"v": 1, "seconds": 5.875, "shots": [{"at": 0}, {"at": 1.75}, {"at": 4}]})
    code = m.group(1).replace("export ", "") + """
const S = (w, wired) => clipStep(w, wired || []);
const cine = S({timeline: %s});
console.log(JSON.stringify({clipS: S({frames: 120, width: 800}), latent: S({length: 141, batch_size: 1}), over: S({length: 141}, ["duration_seconds"]), cine,
  inter: S({multiplier: 2, rate_mode: "multiplier"}), fpsmode: S({multiplier: 2, rate_mode: "target fps"}), none: S({seed: 5, flicker: 0.2}), loader0: S({frame_load_cap: 0}), wiredFrames: S({frames: 120}, ["frames"]),
  n: [clipCount([{frames: 65}, {times: 2}]), clipCount([cine, {times: 2}]), clipCount([{times: 2}]), clipCount([])], cuts: [clipCuts([cine]), clipCuts([cine, {times: 2}])],
  body: tlBody({picks: "x", total: 48, clip: 141, view: null, back: "grey"})}));""" % json.dumps(cine)
    rr = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    try:
        o = json.loads(rr.stdout or "{}")
    except Exception:
        o = {}
    ok("W1 the pane's wiring logic runs in node", bool(o), (rr.stderr or "")[-300:])
    if o:
        ok("W2 a node says the clip's length by its widgets: frames, a length that is not wired over, a timeline's seconds", o["clipS"] == {"frames": 120} and o["latent"] == {"frames": 141} and o["over"] is None
           and o["cine"] == {"frames": 141, "cuts": [42, 96]} and o["none"] is None and o["loader0"] is None and o["wiredFrames"] is None, o)
        ok("W3 an interpolation by a multiplier: m * (n - 1) + 1 frames, the cuts move with it; by a target rate it is not guessed", o["inter"] == {"times": 2} and o["fpsmode"] is None
           and o["n"] == [129, 281, 0, 0] and o["cuts"] == [[42, 96], [84, 192]] and o["body"] == {"picks": "x", "total": 48, "clip": 141})
else:
    ok("W1 node there and the pane's logic found", False)
ok("W4 the pane: wiring first, then the last run, then the loop; cuts on the ruler; the set blocks drawn", "const clip = src.clip ? src.clip.frames : (run && run.clip > 1 ? run.clip : p.total);" in JSM
   and "clip: film ? clipOf(film) : null," in JSM and "for (const c of this.cuts || [])" in JSM and "for (const [j, [a, b, st]] of (tl.set[name] || []).entries())" in JSM)   # AMENDED v1701: the chosen block is drawn brighter, so the loop counts

# ---- R
q = {"picks": RC.fresh_text(level="heavily worn", seed=SEED, timeline=TL), "w": W, "h": H, "seed": SEED, "damage": 1.0, "gate": 1.0, "back": "grey", "total": 120, "clip": 240}
t240 = MO.timeline_of(q)
ok("R1 the pane's request carries the clip's length to the planner", t240["clip"] == 240 and t240["set"] == RC.timeline_set(TL) and sum(t240["tracks"]["scratch"]["count"][:48]) == 0
   and sum(t240["tracks"]["scratch"]["count"][48:96]) > 0 and MO.timeline_of(dict(q, clip=120))["tracks"]["scratch"]["count"] == c1["scratch"])
ok("R2 the run hands FX Film's clip length to the planner, after the film is varied; the composer reports its picture's frames",
   FXN.index("recipe = _RC.varied(recipe, vs, rs, va)") < FXN.index("recipe = _RC.with_clip(recipe, int(image.shape[0])") and "clip=int(image.shape[0])" in open(os.path.join(NODES, "ph_film_monitor.py"), encoding="utf-8").read())
ok("R3 ASCII", not re.search(r"[^\x00-\x7F]", JSM + JSC + open(os.path.join(NODES, "ph_film_recipe.py"), encoding="utf-8").read()))


# ---- M
def mut(name, obj, attr, val, check):
    old = getattr(obj, attr)
    setattr(obj, attr, val)
    RC._worlds.clear(); RC._leaks.clear(); RC._slips.clear()
    try:
        bad = not check()
    except Exception:
        bad = True
    finally:
        setattr(obj, attr, old)
        RC._worlds.clear(); RC._leaks.clear(); RC._slips.clear()
    ok("M  %s is caught" % name, bad)


mut("a planner that leaves the marks where they were", RC.World, "_blocks", lambda self, tl, clip, seed: None, lambda: inside(counts(bank(TL))["scratch"], TL["scratch"], CLIP)[0] == 0 and sum(counts(bank(TL))["dust"]) == 0)
mut("blocks counted in frames of a fixed clip", RC, "clip_of", lambda r, n: 120, lambda: sum(counts(bank(TL, clip=240), total=240)["scratch"][:48]) == 0)
_ep = RC._episodes
mut("leaks that ignore their blocks", RC, "_episodes", lambda name, r, n, s, pm, plan: plan(n, s, max(pm, 30.0)), lambda: inside(counts(bank(TL))["leak"], TL["leak"], CLIP)[0] == 0 and inside(counts(bank(TL))["slip"], TL["slip"], CLIP)[0] == 0)
mut("a block that may stay empty", RC, "level", lambda d: (0.0001 * max(0.0, float(d)), 1.0), lambda: min(inside(counts(bank(TL))["scratch"], TL["scratch"], CLIP)[1]) >= 1 and sum(sum(v) for v in counts(bank(TL)).values()) > 20)

print("FAILED: %s" % fails if fails else "PASS")
