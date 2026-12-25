# -*- coding: utf-8 -*-
"""v1707, v1708 (timeline, stage M1): the single marks on the timeline -- to look at; the film is not changed.

  S  the library hands out every mark by itself, and the marks summed are the counts of before (blocks, both sources, wraps)
  C  the console lists them (--marks)
  G  the pane groups marks that lie near at the zoom looked at: far out one bar, closer in single marks -- never splinters
  Z  the zoom: about a frame, inside the film, back to the whole
  P  the pane: a name chooses its track, the wheel zooms, a click chooses a mark or group, the row says what it is
  E  nothing of the film: timeline() only reads; a recipe without edits renders as before (the world's events untouched)
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nodes"))
RC = importlib.import_module("ph_film_recipe")
JSM = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
fails = []
SEED = 2094697661


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


def summed(tl, k):
    c = [0] * tl["total"]
    for m in tl["marks"][k]:
        for f in range(m[1], m[1] + m[2]):
            c[f] += 1
    return c


bad, n_marks, both = [], 0, 0
for tm in RC.PRESETS_BUILT:
    for blocks in (None, {"dust": [[0.2, 0.6, 2]], "scratch": [[0.1, 0.3, 1]], "hair": [], "leak": [[0.5, 0.7, 1]]}):
        b = RC.with_clip(RC.bank_of(text=RC.fresh_text(level="worn print", seed=SEED, time=tm, timeline=blocks)), 141)
        for loop in (0, 96):
            tl = RC.timeline(b, SEED, 141, loop)
            for k in RC.TRACKS:
                n_marks += len(tl["marks"][k])
                if summed(tl, k) != tl["tracks"][k]["count"]:
                    bad.append((tm, bool(blocks), loop, k))
                if any(m[2] < 1 or m[1] < 0 or m[1] + m[2] > tl["total"] for m in tl["marks"][k]):
                    bad.append((tm, "range", k))
                if tl["marks"][k] != sorted(tl["marks"][k], key=lambda m: (m[1], m[0])):
                    bad.append((tm, "order", k))
ok("S1 every mark by itself, and summed they are the counts (6 timings, with and without blocks, with and without a loop)", not bad and n_marks > 200, (n_marks, bad[:3]))
b = RC.with_clip(RC.bank_of(text=RC.fresh_text(level="worn print", seed=SEED)), 120)
tl = RC.timeline(b, SEED, 120)
made = [sum(m[4] for m in tl["marks"][k] for _ in range(m[2])) for k in RC.TRACKS]
ok("S2 a mark says whether the Defect Generator made it -- summed that is `made` of before", made == [sum(tl["tracks"][k]["made"]) for k in RC.TRACKS], made)
ok("S3 leaks and slips are marks too, strength as on their blocks", all(len(m) == 5 and m[4] == 0 for k in ("leak", "slip") for m in tl["marks"][k]))
ok("S4 stretches: _runs", RC._runs([5, 3, 4, 9, 0]) == [[0, 1], [3, 6], [9, 10]] and RC._runs([]) == [])
txt = RC.marks_text(tl)
ok("C1 the console's list: a line a track and a line a mark", len(txt) == len(RC.TRACKS) + sum(len(v) for v in tl["marks"].values()) and txt[0].startswith("line: ") and "strength" in txt[1])
r = subprocess.run([sys.executable, os.path.join(ROOT, "nodes", "ph_film_recipe.py"), "timeline", "--frames", "48", "--marks"], capture_output=True, text=True, timeout=300)
ok("C2 `timeline --marks` prints them under the tracks", r.returncode == 0 and "dust: " in r.stdout and re.search(r"#\d+\s+frame\s+\d+\.\.\d+", r.stdout) is not None, r.stderr[-200:])


def js():
    m = re.search(r"// v1698: the timeline\. = TRACKS.*?\n(.*?)// -+ the graph", JSM, re.S)
    if not (m and shutil.which("node")):
        return None
    code = m.group(1).replace("export ", "") + """
const M = [[0, 2, 1, 0.5, 1], [1, 4, 1, 0.9, 0], [2, 5, 3, 0.4, 1], [3, 40, 1, 1, 1], [4, 41, 1, 1, 1], [5, 100, 6, 0.3, 0], [6, 101, 2, 0.3, 0]];
const dense = []; for (let i = 0; i < 400; i++) dense.push([i, i * 3, 1, 0.5, 1]);
const shape = (gs) => gs.map((g) => [g.a, g.b, g.n]);
console.log(JSON.stringify({
  far: shape(tlGroups(M, 1)), near: shape(tlGroups(M, 9)), close: shape(tlGroups(M, 40)), none: tlGroups(null, 5), ids: tlGroups(M, 1)[0].ids, strong: tlGroups(M, 1)[0].strong, made: tlGroups(M, 1)[0].made,
  dense: [tlGroups(dense, 0.5).length, tlGroups(dense, 1).length, tlGroups(dense, 2).length, tlGroups(dense, 3.9).length, tlGroups(dense, 4).length, tlGroups(dense, 12).length], apart: Math.min(...tlGroups(dense, 4).slice(1).map((g, i) => (g.a - tlGroups(dense, 4)[i].a) * 4)),
  twice: tlGroups([[7, 0, 3, 1, 1], [7, 3, 2, 1, 1]], 10).map((g) => [g.a, g.b, g.n]),
  at: [tlGroupAt(tlGroups(M, 9), 2.5), tlGroupAt(tlGroups(M, 9), 3.5), tlGroupAt(tlGroups(M, 9), 40.2), tlGroupAt(tlGroups(M, 9), 60), tlGroupAt(tlGroups(M, 9), 99.5, 1), tlGroupAt(null, 1), tlGroupAt(tlGroups(M, 20), 101.5), tlGroupAt(tlGroups(M, 20), 104)],
  view: [tlView(null, 120), tlView([10, 40], 120), tlView([-5, 25], 120), tlView([110, 140], 120), tlView([10, 11], 120), tlView([0, 500], 120), tlView([5, 5], 120), tlView([0, 2], 4)],
  zoom: [tlZoom(null, 120, 60, 2), tlZoom(null, 120, 0, 2), tlZoom(null, 120, 120, 4), tlZoom([30, 90], 120, 60, 0.5), tlZoom([30, 90], 120, 60, 0.4), tlZoom([56, 64], 120, 60, 2), tlZoom(null, 120, 30, 2)],
  pan: [tlPan([30, 90], 120, 10), tlPan([30, 90], 120, 500), tlPan([30, 90], 120, -500), tlPan(null, 120, 10)],
  frame: [tlFrameAt(0, 100, 120), tlFrameAt(50, 100, 120), tlFrameAt(999, 100, 120), tlFrameAt(50, 100, 120, [30, 90]), tlFrameAt(0, 100, 120, [30, 90]), tlFrameAt(99.9, 100, 120, [30, 90])],
  say: [tlGroupSay("dust", {a: 39, b: 40, n: 1, strong: 1.038, made: 1}, true), tlGroupSay("leak", {a: 0, b: 24, n: 2, strong: 0.5, made: 0}, true), tlGroupSay("scratch", {a: 3, b: 9, n: 3, strong: 0.9, made: 1}, true), tlGroupSay("scratch", {a: 3, b: 9, n: 3, strong: 0.9, made: 0}, false)],
  c: [TL_MIN, TL_GAP]}));"""
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    try:
        return json.loads(r.stdout or "{}")
    except Exception:
        return {}


o = js()
ok("G0 the pane's logic runs in node", bool(o))
if o:
    ok("G1 far out (1 px a frame) near marks are one group, far ones stay apart", o["far"] == [[2, 8, 3], [40, 42, 2], [100, 106, 2]] and o["ids"] == [0, 1, 2] and o["strong"] == 0.9 and o["made"] == 2, o["far"])
    ok("G2 closer in the group parts into its marks -- also marks that touch (40, 41) or lie over each other (100, 101)",
       o["near"] == [[2, 3, 1], [4, 8, 2], [40, 42, 2], [100, 106, 2]] and o["close"] == [[2, 3, 1], [4, 5, 1], [5, 8, 1], [40, 41, 1], [41, 42, 1], [100, 106, 1], [101, 103, 1]], (o["near"], o["close"]))
    ok("G3 a dense track (400 marks, every third frame) is ONE bar far out and 400 single marks close in -- what can be chosen never lies nearer than %d px" % o["c"][1],
       o["dense"] == [1, 1, 1, 1, 400, 400] and o["apart"] >= o["c"][1], (o["dense"], o["apart"]))
    ok("G4 a mark that comes as two stretches counts once", o["twice"] == [[0, 5, 1]], o["twice"])
    ok("G5 the group under the mouse, with reach; of two over each other the one on top", o["at"] == [0, -1, 2, -1, 3, -1, 6, 5] and o["none"] == [], o["at"])
    ok("Z1 the view stays inside the film and never closer than %d frames" % o["c"][0], o["view"] == [[0, 120], [10, 40], [0, 30], [90, 120], [10, 18], [0, 120], [0, 120], [0, 4]], o["view"])
    ok("Z2 zoom keeps the frame under the mouse, ends at the film's edges, goes back to the whole (null)", o["zoom"] == [[30, 90], [0, 60], [90, 120], None, None, [56, 64], [15, 75]], o["zoom"])
    ok("Z3 the stretch moved, held at the ends; the whole film does not move", o["pan"] == [[40, 100], [60, 120], [0, 60], None], o["pan"])
    ok("Z4 the frame under a point follows the view", o["frame"] == [0, 60, 119, 60, 30, 89], o["frame"])
    ok("G6 a group in words: one mark / many, whose marks only where both sources play and it is a kind", o["say"][0] == "dust: one mark, frame 40 (1.63 s, 1 frame) \u00b7 strength 1.04 \u00b7 made"
       and o["say"][1] == "light leaks: 2 marks, frame 1 to 24 (0.00 s, 24 frames) \u00b7 strength up to 0.50" and o["say"][2].endswith("1 made + 2 picked") and "picked" not in o["say"][3], o["say"])
ok("P1 a name chooses its track (again: lets go), the others step back", 'this.sel = this.sel && this.sel.track === k ? null : { track: k, i: -1 };' in JSM and 'const back = this.sel && this.sel.track !== name ? 0.4 : 1;' in JSM
   and 'd.classList.toggle("on", !!this.sel && this.sel.track === TRACKS[i])' in JSM)
ok("P2 the wheel zooms the timeline and not the graph; buttons do the same", 'this.tlCv.addEventListener("wheel"' in JSM and "e.preventDefault(); e.stopPropagation();\n            this.view = tlZoom(" in JSM and "{ passive: false }" in JSM
   and 'button("fit", "the whole film again", () => zoom(0))' in JSM and 'button("+",' in JSM and 'button("\\u2212", "zoom out"' in JSM)
ok("P2b v1708: Nodes 2.0 leaves the wheel to the timeline -- marked, and focused while the mouse is on it, never away from a field being typed in",
   'this.tlCv.tabIndex = -1; this.tlCv.dataset.captureWheel = "true";' in JSM and "/^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName)" in JSM and 'if (document.activeElement === this.tlCv) this.tlCv.blur();' in JSM)
ok("P3 a click chooses the mark or group under it, the row says what it is", "this.pick = d.pt.track && d.group && (!d.hit || d.mark) ? { track: d.pt.track, ids: d.group.ids.join(\",\") } : null;" in JSM and 'el("b", "", "chosen")' in JSM)
ok("P4 the tracks are drawn from the marks, grouped at the zoom looked at", "for (const m of tlGroups(mv ? tlShift(base, mv.ids, mv.by, mv.frames) : base, PPF / dpr)) {" in JSM and "const X = (k) => Math.floor((k - V0) * PPF);" in JSM)
ok("P5 the row no longer reads as if the bars were moved", "drag a block: move it \\u00b7 drag its end" not in JSM and "click a bar: what mark it is" in JSM)
# E: timeline() only reads
b = RC.with_clip(RC.bank_of(text=RC.fresh_text(level="worn print", seed=SEED)), 48)
w = RC.world(b, RC.HORIZON, SEED, 640, 480, 1.0, 1.0, 1.0, RC.AS_FOUND)
key = lambda: [(e["kind"], int(e["t"]), int(e["n"]), round(float(e["amp"]), 6)) for e in w.events]
k0 = key(); RC.timeline(b, SEED, 48); RC.timeline(b, SEED, 48)
ok("E1 reading the timeline leaves the film's plan as it is", key() == k0 and len(k0) > 20, len(k0))
print("FAILED: %s" % fails if fails else "PASS")
sys.exit(1 if fails else 0)
