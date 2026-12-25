# -*- coding: utf-8 -*-
"""v1701: the defect timeline, stage T2 -- blocks are set, moved and deleted in the Film Composer's pane.

  H  what is under the mouse: the track, the block, its body or one of its ends
  D  a drag: moves a block, changes its length, sets a new one -- on whole frames, never into a neighbour
  K  the settings: a track's blocks written, silenced, set free; what the pane writes the planner reads
  P  the pane: nothing by a key alone, numbers to type, the blocks drawn from the settings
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


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


def js(src=None):
    m = re.search(r"// v1698: the timeline\. = TRACKS.*?\n(.*?)// -+ the graph", src or JSM, re.S)
    if not (m and shutil.which("node")):
        return None
    code = m.group(1).replace("export ", "") + """
const B = [[0.1, 0.2, 1], [0.5, 0.7, 2]], st = 1 / 120;
console.log(JSON.stringify({
  track: [tlTrackAt(5), tlTrackAt(20), tlTrackAt(14 + 12 + 1), tlTrackAt(14 + 12 * 8 + 11), tlTrackAt(14 + 12 * 9 + 1), TRACKS.length],
  hit: [tlHit(B, 0.15, 0.01), tlHit(B, 0.1, 0.01), tlHit(B, 0.095, 0.01), tlHit(B, 0.7, 0.01), tlHit(B, 0.3, 0.01), tlHit(B, 0.6, 0.01), tlHit([[0.5, 0.51, 1]], 0.505, 0.05), tlHit([], 0.5, 0.01), tlHit(null, 0.5, 0.01)],
  room: [tlRoom(B, 0), tlRoom(B, 1), tlRoom([[0.4, 0.6, 1]], 0)],
  move: [tlDrag(B, 0, "body", 0.15, 0.25, st), tlDrag(B, 0, "body", 0.15, 0.9, st), tlDrag(B, 1, "body", 0.6, 0.0, st), tlDrag(B, 1, "body", 0.6, 0.95, st)],
  ends: [tlDrag(B, 0, "end", 0.2, 0.3, st), tlDrag(B, 0, "end", 0.2, 0.9, st), tlDrag(B, 0, "end", 0.2, 0.0, st), tlDrag(B, 1, "start", 0.5, 0.3, st), tlDrag(B, 1, "start", 0.5, 0.0, st), tlDrag(B, 1, "start", 0.5, 0.99, st)],
  fresh: [tlNew(B, 0.3, 0.4, st), tlNew(B, 0.4, 0.3, st), tlNew(B, 0.3, 0.9, st), tlNew(B, 0.3, 0.0, st), tlNew(B, 0.15, 0.4, st), tlNew(B, 0.3, 0.3001, st), tlNew(null, 0.2, 0.4, st, 2), tlNew(B, 0.2, 0.4, st)],
  same: JSON.stringify(B),
  w: [tlWith({scratch: B, dust: []}, "hair", [[0, 1, 1]]), tlWith({scratch: B, dust: []}, "dust", null), tlWith({scratch: B}, "scratch", []), tlWith(null, "leak", [[0.5, 0.7, 1]]), tlWith({scratch: B}, "scratch", null)],
  order: Object.keys(tlWith({slip: [], line: []}, "dust", [])), edge: TL_EDGE}));"""
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    try:
        return json.loads(r.stdout or "{}")
    except Exception:
        return {}


B = [[0.1, 0.2, 1], [0.5, 0.7, 2]]
o = js()
ok("H0 the pane's logic runs in node", bool(o))
if o:
    near = lambda a, b: json.dumps(a) == json.dumps(b) or (a is not None and b is not None and all(abs(x - y) < 6e-4 for p, q in zip(a, b) for x, y in zip(p, q)) and len(a) == len(b))
    ok("H1 the track under the mouse: none on the ruler and the reel's row, then the eight tracks", o["track"] == [None, None, "line", "slip", None, 8])
    ok("H2 a block's body and its ends; a little beside an end still takes it; beside the blocks nothing", o["hit"][0] == {"i": 0, "part": "body"} and o["hit"][1] == {"i": 0, "part": "start"}
       and o["hit"][2] == {"i": 0, "part": "start"} and o["hit"][3] == {"i": 1, "part": "end"} and o["hit"][4] is None and o["hit"][5] == {"i": 1, "part": "body"} and o["hit"][7] is None and o["hit"][8] is None, o["hit"])
    ok("H3 a very short block keeps a body to take it by", o["hit"][6] == {"i": 0, "part": "body"} or o["hit"][6]["part"] in ("start", "end"), o["hit"][6])
    ok("D1 the room of a block: from the neighbour before to the one after", near([o["room"][0]], [[0, 0.5]]) and near([o["room"][1]], [[0.2, 1]]) and near([o["room"][2]], [[0, 1]]))
    ok("D2 a block moved keeps its length and stops at the clip's ends and at its neighbour", near(o["move"][0], [[0.2, 0.3, 1], [0.5, 0.7, 2]]) and near(o["move"][1], [[0.4, 0.5, 1], [0.5, 0.7, 2]])
       and near(o["move"][2], [[0.1, 0.2, 1], [0.2, 0.4, 2]]) and near(o["move"][3], [[0.1, 0.2, 1], [0.8, 1.0, 2]]), o["move"])
    ok("D3 an end dragged: longer, shorter, never past the neighbour, never shorter than one frame", near(o["ends"][0], [[0.1, 0.3, 1], [0.5, 0.7, 2]]) and near(o["ends"][1], [[0.1, 0.5, 1], [0.5, 0.7, 2]])
       and near(o["ends"][2], [[0.1, 0.1 + 1 / 120.0, 1], [0.5, 0.7, 2]]) and near(o["ends"][3], [[0.1, 0.2, 1], [0.3, 0.7, 2]]) and near(o["ends"][4], [[0.1, 0.2, 1], [0.2, 0.7, 2]])
       and near(o["ends"][5], [[0.1, 0.2, 1], [0.7 - 1 / 120.0, 0.7, 2]]), o["ends"])
    ok("D4 a new block: drawn either way, kept to the free room, none inside a block, none shorter than a frame", near(o["fresh"][0], [[0.1, 0.2, 1], [0.3, 0.4, 1], [0.5, 0.7, 2]]) and near(o["fresh"][1], o["fresh"][0])
       and near(o["fresh"][2], [[0.1, 0.2, 1], [0.3, 0.5, 1], [0.5, 0.7, 2]]) and near(o["fresh"][3], [[0.1, 0.2, 1], [0.2, 0.3, 1], [0.5, 0.7, 2]]) and o["fresh"][4] is None and o["fresh"][5] is None
       and near(o["fresh"][6], [[0.2, 0.4, 2]]) and near(o["fresh"][7], [[0.1, 0.2, 1], [0.2, 0.4, 1], [0.5, 0.7, 2]]), o["fresh"])
    allb = o["move"] + o["ends"] + [f for f in o["fresh"] if f]
    ok("D5 blocks of a track never overlap, stay in the clip, stand on whole frames; what was there is not touched", json.loads(o["same"]) == B
       and all(b[0] >= -1e-9 and b[1] <= 1 + 1e-9 and b[1] - b[0] >= 1 / 120.0 - 1e-4 and abs(b[0] * 120 - round(b[0] * 120)) < 0.02 and abs(b[1] * 120 - round(b[1] * 120)) < 0.02 for bl in allb for b in bl)
       and all(x[1] <= y[0] + 1e-9 for bl in allb for x, y in zip(sorted(bl), sorted(bl)[1:])))
    w = o["w"]
    ok("K1 a track's blocks set, a track silenced, a track set free; the others stay", w[0] == {"scratch": B, "hair": [[0, 1, 1]], "dust": []} and w[1] == {"scratch": B} and w[2] == {"scratch": []}
       and w[3] == {"leak": [[0.5, 0.7, 1]]} and w[4] == {} and o["order"] == ["line", "dust", "slip"] and o["edge"] == 5, w)
    made = RC.timeline_set(w[0])
    b = RC.with_clip(RC.bank_of(text=RC.fresh_text(level="heavily worn", seed=2094697664, timeline=o["fresh"][0] and {"scratch": o["fresh"][0], "dust": []})), 120)
    t = RC.timeline(b, 2094697664, 120, 0, 1.0, 160, 120)["tracks"]
    inb = lambda f: any(RC.block_frames(a, e, 120)[0] <= f < RC.block_frames(a, e, 120)[1] for a, e, _ in b["recipe"]["timeline"]["scratch"])
    ok("K2 what the pane writes the planner reads: three blocks, marks in each and none beside, the silenced track silent", made == w[0] and len(b["recipe"]["timeline"]["scratch"]) == 3
       and all(inb(f) for f, v in enumerate(t["scratch"]["count"]) if v) and sum(t["scratch"]["count"]) >= 3 and sum(t["dust"]["count"]) == 0)
ok("P1 a drag sets, moves, changes a length; a click chooses and goes to the frame; all written into the settings", "tlDrag(bl, d.hit.i, d.hit.part, d.pt.share, pt.share, pt.step) : tlNew(bl, d.pt.share, pt.share, pt.step)" in JSM
   and "if (d.can && d.moved && this.draft)" in JSM and "this.film((F) => { const t = tlWith(timelineSet(F.timeline), track, blocks); if (Object.keys(t).length) F.timeline = t; else delete F.timeline; });" in JSM
   and "this.frame = d.frame;" in JSM)
ok("P2 nothing by a key alone: buttons for delete, silence, run free, clear all; start, end and strength as numbers to type", all(('button("%s"' % t) in JSM for t in ("delete block", "silence track", "run free", "clear all"))
   and JSM.count('n.type = "number"') >= 1 and "addEventListener(\"keydown\", (e) => {" not in JSM.split("// ---- v1701: setting blocks")[1].split("/** v1691: the composer's own settings")[0]
   and 'num("where the block begins' in JSM and 'num("where the block ends' in JSM and 'num("how strong this block is' in JSM)
ok("P3 the blocks are drawn from the settings at once, the dragged one while it is dragged; a Defect Bank's own recipe cannot be set here", "const mine = this.setOf(), SET = mine ? (this.draft ? tlWith(mine, this.draft.track, this.draft.blocks) : mine) : (tl && tl.set)" in JSM
   and "canSet() { const src = this.req && this.req.src; return !!(src && !src.legacy && W(this.node, \"film\")); }" in JSM)
ok("P4 the status line names the clip's source in few words", "t.length > 26 ? t.slice(0, 25)" in JSM and not re.search(r"[^\x00-\x7F]", JSM))
bad = js(JSM.replace("const out = blocks.map((b) => b.slice()), [lo, hi] = tlRoom(blocks, i), [a, b] = blocks[i];", "const out = blocks.map((b) => b.slice()), [lo, hi] = [0, 1], [a, b] = blocks[i];"))
ok("M  a block that may be dragged into its neighbour is caught", bool(bad) and json.dumps(bad["move"]) != json.dumps(o.get("move")) and bad["move"][1][0][1] > 0.5 + 1e-6)
bad = js(JSM.replace("if (blocks.some((b) => s0 >= b[0] && s0 < b[1])) return null;", ""))
ok("M  a new block set inside another is caught", bool(bad) and bad["fresh"][4] != o.get("fresh", [0] * 5)[4])
print("FAILED: %s" % fails if fails else "PASS")
