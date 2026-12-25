# -*- coding: utf-8 -*-
"""v1705: the timeline says whose marks are on a frame -- the Defect Generator's or a Defect Bank's picked ones.

  S  in a film of both sources every kind on a frame says made / picked / n made + m picked; in a film of one source nothing is added
"""
import json
import os
import re
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSM = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
fails = []


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


m = re.search(r"// v1698: the timeline\. = TRACKS.*?\n(.*?)// -+ the graph", JSM, re.S)
o = {}
if shutil.which("node") and m:
    code = m.group(1).replace("export ", "") + """
const T = (count, made) => ({count, strong: count, made});
const z = [0, 0, 0, 0];
const mk = (o) => { const tr = {}; for (const k of TRACKS) tr[k] = o[k] || T(z, z); return {tracks: tr, reel: null}; };
const both = mk({scratch: T([3, 1, 1, 0], [2, 1, 0, 0]), dust: T([0, 2, 0, 0], [0, 2, 0, 0]), leak: T([1, 0, 0, 0], [0, 0, 0, 0])});
const madeOnly = mk({scratch: T([3, 1, 1, 0], [3, 1, 1, 0]), leak: T([1, 0, 0, 0], [0, 0, 0, 0])});
const pickedOnly = mk({scratch: T([3, 1, 1, 0], z)});
const old = {tracks: {}, reel: null}; for (const k of TRACKS) old.tracks[k] = {count: [1, 0], strong: [1, 0]};
console.log(JSON.stringify({b: [tlBoth(both), tlBoth(madeOnly), tlBoth(pickedOnly), tlBoth(old), tlBoth(null)], say: [0, 1, 2, 3].map((f) => tlSay(both, f)), one: tlSay(madeOnly, 0), pk: tlSay(pickedOnly, 0), old: tlSay(old, 0),
  keys: Object.keys(both)}));"""
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    try:
        o = json.loads(r.stdout or "{}")
    except Exception:
        o = {}
ok("S0 the pane's logic runs in node", bool(o))
if o:
    ok("S1 a film holds both sources when marks of both are on it", o["b"] == [True, False, False, False, False] and o["keys"] == ["tracks", "reel"])
    ok("S2 both sources: every kind says whose marks they are; leaks and slips are no one's", o["say"][0] == "frame 1 (0.00 s): scratch 3 (2 made + 1 picked), light leaks 1"
       and o["say"][1] == "frame 2 (0.04 s): scratch 1 (made), dust 2 (made)" and o["say"][2] == "frame 3 (0.08 s): scratch 1 (picked)" and o["say"][3] == "frame 4 (0.13 s): clean", o["say"])
    ok("S3 one source alone (or a timeline of before v1703): nothing is added", o["one"] == "frame 1 (0.00 s): scratch 3, light leaks 1" and o["pk"] == "frame 1 (0.00 s): scratch 3" and o["old"].startswith("frame 1 (0.00 s): line 1, scratch 1"))
print("FAILED: %s" % fails if fails else "PASS")
