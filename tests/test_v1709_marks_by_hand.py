# -*- coding: utf-8 -*-
"""v1709 (timeline, stage M2): marks moved, removed, added by hand.

  F  freeze: a track written down is the film as it was -- pictures equal bit for bit (plain, blocks, varied, a loop, another size, both sources)
  E  the steps: move (together, one frame stays in the clip), drop, gain, length, add, and what they leave alone
  S  a track set by hand no longer follows the seed; damage and the kind's strength scale it; off is off
  T  the texts: compose() here = composeText() in the browser, a round trip through the widget's text, presets carry the marks
  P  the pane: its logic, its handles, one library function behind pane and console
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
RC = importlib.import_module("ph_film_recipe")
JSM = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
JSC = open(os.path.join(ROOT, "web", "js", "ph_film_compose.js"), encoding="utf-8").read()
MON = open(os.path.join(ROOT, "nodes", "ph_film_monitor.py"), encoding="utf-8").read()
fails = []
SEED = 2094697661


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say)[:300] if say != "" else ""))
    if not cond:
        fails.append(name)


def film(time="episodes", blocks=None, clip=60, seed=SEED, **k):
    b = RC.bank_of(text=RC.fresh_text(level="heavily worn", seed=SEED, time=time, timeline=blocks, **k))
    return dict(b, recipe=dict(b["recipe"], clip=clip))


def by_hand(b, marks):
    r = dict(b["recipe"], marks=RC.marks_set(json.loads(json.dumps(marks))))
    r["timeline"] = {k: v for k, v in (r.get("timeline") or {}).items() if k not in marks}
    return dict(b, recipe=r)


def pictures(b, w=320, h=240, loop=0, seed=SEED, damage=1.0, frames=range(60)):
    wd = RC.world(b, loop or RC.HORIZON, seed, w, h, damage)
    return [np.stack(next(wd.layers(f, 1))) for f in frames]


def eq(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def key(eps, n):
    """the episodes that show in the clip (after its end a track with blocks was silent, set by hand it is the plan's again)"""
    return sorted(json.dumps({k: v for k, v in e.items() if k not in ("mk", "block")}, sort_keys=True) for e in eps if RC._seen_in(e, n, 60))


# F
for nm, b, loop, size in (
        ("plain", film(), 0, (320, 240)),
        ("blocks", film("bursts", {"dust": [[.2, .6, 2]], "scratch": [[.1, .5, .5]], "line": [[.3, .8, 1]], "leak": [[.2, .5, 2]], "slip": [[.6, .9, 1]]}), 0, (320, 240)),
        ("varied", RC.varied(film("steady"), 777, SEED, 1.0), 0, (320, 240)),
        ("a loop", film("slow drift"), 60, (320, 240)),
        ("another size than it was written at", film(), 0, (480, 200))):
    mk = {k: RC.freeze(b, SEED, k, loop, w=320, h=240)[0] for k in RC.TRACKS}
    f = by_hand(b, mk)
    ok("F1 written down, the film is the film: " + nm, eq(pictures(b, *size, loop=loop), pictures(f, *size, loop=loop)) and sum(map(len, mk.values())) > 20
       and all(key(q(b, 1.0, SEED, loop)[0], loop or RC.HORIZON) == key(q(f, 1.0, SEED, loop)[0], loop or RC.HORIZON) for q in (RC.leaks, RC.slips)), {k: len(v) for k, v in mk.items()})
b = film()
one = by_hand(b, {"dust": RC.freeze(b, SEED, "dust", w=320, h=240)[0]})
ok("F2 one track alone, the others run on as planned", eq(pictures(b), pictures(one)))
t0, t1 = RC.timeline(b, SEED, 60, w=320, h=240), RC.timeline(one, SEED, 60, w=320, h=240)
ok("F3 the timeline: numbers of the other tracks stay, the track's own begin at MARK_ID, `hand` names it", all(t0["marks"][k] == t1["marks"][k] for k in RC.TRACKS if k != "dust")
   and [m[1:] for m in t0["marks"]["dust"]] == [m[1:] for m in t1["marks"]["dust"]] and all(m[0] >= RC.MARK_ID for m in t1["marks"]["dust"]) and t1["hand"] == ["dust"] and t0["hand"] == [])

# E
A = dict(w=320, h=240)
d = t0["marks"]["dust"]
ids = [d[1][0], d[2][0]]
r = RC.edit(b, SEED, "dust", "move", ids, by=4, **A)
ok("E1 moved together, the rest where it was", sorted(m[1] for m in r["view"]) == sorted([m[1] + 4 if m[0] in ids else m[1] for m in d]) and len(r["ids"]) == 2, [m[1] for m in r["view"]])
m2 = by_hand(b, {"dust": r["marks"]})
P0, P2 = pictures(b), pictures(m2)
touched = {m[1] + i for m in d if m[0] in ids for i in range(m[2])} | {m[1] + i + 4 for m in d if m[0] in ids for i in range(m[2])}
ok("E2 only the frames they left and came to differ", {f for f in range(60) if not np.array_equal(P0[f], P2[f])} == touched, sorted(touched))
far = RC.edit(b, SEED, "dust", "move", ids, by=999, **A)
near = RC.edit(b, SEED, "dust", "move", ids, by=-999, **A)
ok("E3 never out of the clip: together, one frame of each stays", max(m[1] for m in far["view"]) == 59 and len(far["view"]) == len(d) and len(near["view"]) == len(d) and min(m[1] for m in near["view"]) == 0)
r = RC.edit(b, SEED, "dust", "drop", ids, **A)
ok("E4 removed", [m[1] for m in r["view"]] == [m[1] for m in d if m[0] not in ids] and r["ids"] == [])
r = RC.edit(b, SEED, "dust", "gain", ids[:1], value=2, **A)
ok("E5 strength by hand", abs([m for m in r["view"] if m[0] == r["ids"][0]][0][3] - 2 * d[1][3]) < 2e-3)
ln = [m for m in t0["marks"]["line"] if m[1] + m[2] < 50][0]
r = RC.edit(b, SEED, "line", "length", [ln[0]], value=ln[2] + 5, **A)
ok("E6 length by hand", [m for m in r["view"] if m[0] == r["ids"][0]][0][1:3] == [ln[1], ln[2] + 5])
adds = {}
for k in RC.TRACKS:
    r = RC.edit(b, SEED, k, "add", at=30, **A)
    mine = [m for m in r["view"] if m[0] == r["ids"][0]][0]
    adds[k] = (len(r["marks"]) == len(t0["marks"][k]) + 1 or k in ("leak", "slip")) and mine[1] == 30
ok("E7 a new mark on every track, on the frame asked for", all(adds.values()), adds)
r1 = RC.edit(b, SEED, "dust", "add", at=30, **A)
r2 = RC.edit(by_hand(b, {"dust": r1["marks"]}), SEED, "dust", "add", at=30, **A)
ok("E8 a second one is another mark", r1["marks"][-1]["q"] != r2["marks"][-1]["q"] and r2["marks"][:-1] == r1["marks"])
ok("E9 the bank itself is not touched", "marks" not in b["recipe"])
for bad in (("dust", "move", [10 ** 5]), ("nothing", "add", []), ("dust", "fly", []), ("dust", "add", [], 60)):
    try:
        RC.edit(b, SEED, bad[0], bad[1], bad[2], at=(bad + (0,))[3], **A)
        ok("E10 refused: %s" % (bad,), False)
    except ValueError as e:
        ok("E10 refused: %s" % (bad,), True, e)
cut = film("bursts", {"line": [[.35, .5, 1]]})
c0, ci = RC.freeze(cut, SEED, "line", **A)
was, now = RC.timeline(cut, SEED, 60, **A)["marks"]["line"], RC.edit(cut, SEED, "line", "move", ci, by=3, **A)["view"]
ok("E11 a mark cut by a block keeps its cut and moves with it", any("c" in m for m in c0) and sorted((m[1] + 3, m[2]) for m in was) == sorted((m[1], m[2]) for m in now), (was, now))

# S
ALL = {k: RC.freeze(b, SEED, k, **A)[0] for k in RC.TRACKS}
fz = by_hand(b, ALL)
other = RC.timeline(fz, SEED + 1, 60, **A)["marks"]
ok("S1 another seed: what is set by hand stays", all([m[1:3] for m in other[k]] == [m[1:3] for m in t0["marks"][k]] for k in RC.TRACKS))
ok("S2 ... and a track that is not follows it", RC.timeline(one, SEED + 1, 60, **A)["marks"]["scratch"] != t0["marks"]["scratch"])
two = RC.timeline(fz, SEED, 60, damage=2.0, **A)["marks"]["dust"]
ok("S3 damage scales how strong, not how many", len(two) == len(d) and abs(two[0][3] / d[0][3] - RC.level(2.0)[1]) < 1e-2)
gen2 = RC.bank_of(text=json.dumps(dict(json.loads(RC.fresh_text(level="heavily worn", seed=SEED + 5)), marks=ALL)))
gen2 = dict(gen2, recipe=dict(gen2["recipe"], clip=60))
ok("S4 another generator seed: the marks keep their pieces", all(np.array_equal(x, y) for x, y in zip(
    pictures(dict(gen2, recipe=dict(gen2["recipe"], floor="none"))), pictures(dict(fz, recipe=dict(fz["recipe"], floor="none"))))))
off = dict(fz, recipe=dict(fz["recipe"], off=["dust"]))
ok("S5 a kind switched off is off, also by hand", not RC.timeline(off, SEED, 60, **A)["marks"]["dust"] and RC.timeline(off, SEED, 60, **A)["marks"]["line"])
ok("S6 an empty list: silent", not RC.timeline(by_hand(b, {"dust": []}), SEED, 60, **A)["marks"]["dust"])
v = RC.varied(fz, 777, SEED, 1.0)
ok("S7 marks set by hand do not vary", eq(pictures(dict(fz, recipe=dict(fz["recipe"], floor="none"))), pictures(dict(v, recipe=dict(v["recipe"], floor="none")))))

# T
dirty = {"dust": ALL["dust"][:2] + [{"t": "x"}, 3, None, {"t": 0, "n": 0, "p": {}}], "leak": ALL["leak"] + [{"t": .1, "n": 4}], "nothing": [1], "hair": "no"}
clean = RC.marks_set(dirty)
ok("T1 what cannot be a mark is dropped", clean == {"dust": ALL["dust"][:2], "leak": ALL["leak"]}, {k: len(v) for k, v in clean.items()})
gs = RC.gen_spec("normal", SEED)
txt = RC.compose("", gs, json.dumps({"v": 1, "marks": dirty}), "heavily worn", 1.0)
ok("T2 compose -> parse -> the recipe", RC.bank_of(text=txt)["recipe"]["marks"] == clean and RC.parse(RC.fresh_text(r=RC.parse(txt)))["marks"] == clean)
ok("T3 a look does not take them away", RC.bank_of(text=RC.compose("", gs, json.dumps({"look": list(RC.LOOKS)[0], "marks": dirty}), "worn print", 1.0))["recipe"]["marks"] == clean)
ok("T4 a film without them has no such key", "marks" not in json.loads(RC.compose("", gs, "{}", "worn print", 1.0)) and "marks" not in RC.bank_of(text=RC.compose("", gs, "{}", "worn print", 1.0))["recipe"])
with tempfile.TemporaryDirectory() as td:
    RC.preset_save("mine", "bursts", {}, td, marks=clean)
    ok("T5 a preset carries them", RC.preset_load("mine", td)["marks"] == clean and "marks" not in RC.preset_load("bursts", td))
if shutil.which("node"):
    m = re.search(r"(export const KINDS = .*?\n)", JSC).group(1)
    body = JSC[JSC.index("// v1700: blocks on the timeline."):JSC.index("export const parseFilm")]
    code = (m + body).replace("export ", "") + "\nconsole.log(JSON.stringify([marksSet(%s), marksSet(null), marksSet([1])]));" % json.dumps(dirty)
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60).stdout or "[]")
    ok("T6 the browser holds them the same", out == [clean, {}, {}])
    m = re.search(r"// v1698: the timeline\. = TRACKS.*?\n(.*?)// -+ the graph", JSM, re.S)
    code = m.group(1).replace("export ", "") + """
const M = [[1, 5, 1, 1, 1], [2, 20, 4, 1, 1], [3, 50, 10, 1, 0]];
console.log(JSON.stringify({id: MARK_ID, gain: MARK_GAIN, shift: tlShift(M, [1], 30), long: tlShift(M, [2], 0, 9)[1], by: [tlBy(M, [1, 2], 100, 60), tlBy(M, [1, 2], -100, 60), tlBy(M, [3], 3.4, 60), tlBy(M, [9], 5, 60)],
 between: [tlBetween(M, 0, 21), tlBetween(M, 59.5, 24), tlBetween(M, 6, 19)], pre: [presetOf({}), presetOf({marks: {dust: []}}), presetOf({marks: {}})],
 into: [presetInto({marks: {dust: []}}, {time: "bursts"}), presetInto({}, {time: "bursts", marks: {dust: [1]}})]}));"""
    o = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60).stdout or "{}")
    ok("P1 numbers as in the library", o["id"] == RC.MARK_ID and tuple(o["gain"]) == RC.MARK_GAIN)
    ok("P2 a drag shown: moved, longer; held in the clip together", [x[0] for x in o["shift"]] == [2, 1, 3] and o["long"][2] == 9 and o["by"] == [39, -5, 3, 0], (o["shift"], o["by"]))
    ok("P3 a range chooses what shows in it", o["between"] == [[1, 2], [3], []], o["between"])
    ok("P4 a timing recipe as preset takes marks set by hand away; with them no recipe is named", o["pre"] == ["episodes", "", "episodes"] and o["into"] == [{"time": "bursts"}, {"time": "bursts", "marks": {"dust": [1]}}], o["into"])
ok("P5 pane and console call the one function", "return RC.edit(bank, seed, " in MON and '"/pls/film/timeline/edit"' in MON and 'api.fetchApi("/pls/film/timeline/edit"' in JSM)
ok("P6 the row's buttons", all(x in JSM for x in ('button("add here"', '"remove"', 'button("follow the recipe"', '"move", { ids, by:', '"length", { ids, value:', '"gain", { ids, value: v }')))
with tempfile.TemporaryDirectory() as td:
    f = os.path.join(td, "m.json")
    run = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "nodes", "ph_film_recipe.py"), "timeline", "--frames", "60"] + list(a), capture_output=True, text=True, timeout=300)
    a = run("--edit", "dust add 31", "--out", f)
    c = run("--by-hand", f, "--marks")
    ok("P7 the console: a step, kept in a file, read back", a.returncode == 0 and os.path.isfile(f) and "set by hand: dust" in c.stdout and re.search(r"#100000\d\s+frame\s+31\.\.", c.stdout) is not None, a.stderr[-200:] + c.stderr[-200:])
print("FAILED: %s" % fails if fails else "PASS")
sys.exit(1 if fails else 0)
