# -*- coding: utf-8 -*-
"""v1704: the defect timeline, stage T3 -- presets.

  R  the six timing recipes are presets, and a preset of that name IS the recipe (no blocks, the same film)
  S  presets of one's own: saved, listed, loaded, deleted; what is loaded is the film that was saved
  O  the pane's route
  J  the pane's logic (in node) and its controls
  C  console
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
RC = importlib.import_module("ph_film_recipe")
MO = importlib.import_module("ph_film_monitor")
JSM = open(os.path.join(ROOT, "web", "js", "ph_film_monitor.js"), encoding="utf-8").read()
SRC = open(os.path.join(NODES, "ph_film_monitor.py"), encoding="utf-8").read()
fails = []
SEED, W, H, CLIP = 2094697664, 160, 120, 120
TL = {"scratch": [[0.2, 0.4, 3]], "hair": [], "leak": [[0.5, 0.7]]}


def ok(name, cond, say=""):
    print(("ok   " if cond else "FAIL ") + name + (" -- " + str(say) if say != "" else ""))
    if not cond:
        fails.append(name)


def counts(time, tl):
    b = RC.with_clip(RC.bank_of(text=RC.fresh_text(level="heavily worn", seed=SEED, time=time, timeline=tl)), CLIP)
    t = RC.timeline(b, SEED, CLIP, 0, 1.0, W, H)["tracks"]
    return {k: t[k]["count"] for k in RC.TRACKS}


# ---- R
ok("R1 the six timing recipes are the presets that are always there", RC.PRESETS_BUILT == tuple(RC.TIMINGS) and len(RC.PRESETS_BUILT) == 6 and RC.PRESETS_BUILT[0] == RC.FRESH["time"][0])
ps = {n: RC.preset_load(n) for n in RC.PRESETS_BUILT}
ok("R2 a preset of a timing recipe's name is that recipe and no block", all(p == {"name": n, "time": n, "timeline": {}, "built": True} for n, p in ps.items()))
ok("R3 ... so its film is the recipe's: the same recipe text, the same marks on every track",
   all(RC.fresh_text(level="heavily worn", seed=SEED, time=p["time"], timeline=p["timeline"]) == RC.fresh_text(level="heavily worn", seed=SEED, time=n) for n, p in ps.items())
   and counts(ps["bursts"]["time"], ps["bursts"]["timeline"]) == counts("bursts", None) and counts("bursts", None) != counts("steady", None))

# ---- S
d = tempfile.mkdtemp(prefix="pls_tlp_")
try:
    n1 = RC.preset_save("  my reel: act/one ", "bursts", TL, d)
    p1 = RC.preset_load(n1, d)
    ok("S1 a preset of one's own keeps the timing recipe and the blocks, under a safe name", n1 == "my reel_ act_one" and p1 == {"name": n1, "time": "bursts", "timeline": RC.timeline_set(TL), "built": False}
       and RC.preset_names(d) == [n1] and os.listdir(d) == [n1 + ".json"], (n1, p1))
    ok("S2 what is loaded is the film that was saved", counts(p1["time"], p1["timeline"]) == counts("bursts", TL) and counts("bursts", TL) != counts("bursts", None))
    refused = []
    for bad in ("bursts", "", "///"):
        try:
            RC.preset_save(bad, "episodes", TL, d)
            refused.append(False)
        except ValueError:
            refused.append(True)
    open(os.path.join(d, "broken.json"), "w").write("{not json")
    open(os.path.join(d, "other.json"), "w").write('{"kind": "something else"}')
    ok("S3 a timing recipe's name and an empty name are refused; a file that is no preset loads as none", refused == [True, True, True] and RC.preset_load("broken", d) is None and RC.preset_load("other", d) is None
       and RC.preset_load("never there", d) is None and RC.preset_load("bursts", d)["built"] is True)
    RC.preset_save("second", "nonsense timing", {"dust": [[0.9, 0.1]], "x": 1}, d)
    ok("S4 what is saved is held to what there is (an unknown timing: the default; blocks as timeline_set holds them)", RC.preset_load("second", d) == {"name": "second", "time": "episodes", "timeline": {"dust": []}, "built": False})
    ok("S3b ... and is not listed", RC.preset_names(d) == [n1, "second"] and sorted(os.listdir(d)) == ["broken.json", n1 + ".json", "other.json", "second.json"])
    ok("S5 deleted: gone from the list; a timing recipe cannot be deleted", RC.preset_delete(n1, d) is True and RC.preset_delete(n1, d) is False and RC.preset_delete("bursts", d) is False and n1 not in RC.preset_names(d))

    # ---- O
    old = RC.preset_folder
    RC.preset_folder = lambda: d
    try:
        sv = MO.preset_op({"op": "save", "name": "from the pane", "time": "leader", "timeline": TL})
        ls = MO.preset_op({"op": "list"})
        ld = MO.preset_op({"op": "load", "name": "from the pane"})
        bl = MO.preset_op({"op": "load", "name": "slow drift"})
        gone = MO.preset_op({"op": "delete", "name": "from the pane"})
        try:
            MO.preset_op({"op": "load", "name": "from the pane"})
            miss = False
        except ValueError:
            miss = True
        ok("O1 the pane's route: list, save, load (a saved one, a timing recipe), delete", sv == {"name": "from the pane"} and ls["built"] == list(RC.PRESETS_BUILT) and "from the pane" in ls["saved"]
           and ld["time"] == "leader" and ld["timeline"] == RC.timeline_set(TL) and bl == {"name": "slow drift", "time": "slow drift", "timeline": {}, "built": True} and gone == {"gone": True} and miss)
    finally:
        RC.preset_folder = old
    ok("O2 registered bare and under /api", 'for p in ("/pls/film/timeline/preset", "/api/pls/film/timeline/preset"):' in SRC and '"/pls/film/timeline/preset"' in JSM)

    # ---- C
    r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "presets", "--folder", d], capture_output=True, text=True, timeout=120)
    ok("C1 the console lists the timing recipes and the saved presets", r.returncode == 0 and all(n in r.stdout for n in RC.PRESETS_BUILT) and "second" in r.stdout and "timing recipe" in r.stdout, r.stderr[-200:])
finally:
    shutil.rmtree(d, ignore_errors=True)
a = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "timeline", "--preset", "bursts", "--seed", str(SEED), "--cols", "60"], capture_output=True, text=True, timeout=300)
b = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "timeline", "--time", "bursts", "--seed", str(SEED), "--cols", "60"], capture_output=True, text=True, timeout=300)
ok("C2 the console: --preset bursts prints the film of --time bursts", a.returncode == 0 and a.stdout == b.stdout and "timing 'bursts'" in a.stdout, a.stderr[-200:])

# ---- J
m = re.search(r"// v1698: the timeline\. = TRACKS.*?\n(.*?)// -+ the graph", JSM, re.S)
if shutil.which("node") and m:
    code = m.group(1).replace("export ", "") + """
const tl = {scratch: [[0.2, 0.4, 3]]}, A = {time: "steady", timeline: {dust: []}, kinds: {dust: {often: 9}}};
const into = presetInto(JSON.parse(JSON.stringify(A)), {time: "bursts", timeline: tl});
tl.scratch[0][0] = 0.9;
console.log(JSON.stringify({B: PRESETS_BUILT, of: [presetOf({}), presetOf({time: "bursts"}), presetOf({time: "even"}), presetOf({time: "bursts", timeline: {dust: []}}), presetOf({time: "bursts", timeline: {}}), presetOf(null)],
  into, built: presetInto(JSON.parse(JSON.stringify(A)), {time: "episodes", timeline: {}}), none: presetInto({time: "leader", timeline: tl}, null)}));"""
    rr = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    try:
        o = json.loads(rr.stdout or "{}")
    except Exception:
        o = {}
    ok("J1 the pane's logic runs in node", bool(o), (rr.stderr or "")[-300:])
    if o:
        ok("J2 pane = Python: the timing recipes; which preset the settings are (blocks or 'even': none of them)", o["B"] == list(RC.PRESETS_BUILT) and o["of"] == ["episodes", "bursts", "", "", "bursts", "episodes"], o["of"])
        ok("J3 a preset laid into the settings: its timing and its blocks take the place of what was there, the rest stays; the default timing is not written",
           o["into"] == {"time": "bursts", "timeline": {"scratch": [[0.2, 0.4, 3]]}, "kinds": {"dust": {"often": 9}}} and o["built"] == {"kinds": {"dust": {"often": 9}}} and o["none"] == {}, o)
else:
    ok("J1 node there and the pane's logic found", False)
ok("J4 the pane: a choice loads and lays the preset in, a name to type, buttons to save and delete; a look holds the choice", "this.film((G) => { presetInto(G, p); });" in JSM and 'name.type = "text"' in JSM
   and 'button("save", "keep the timing recipe chosen and the blocks' in JSM and 'button("delete", "take the saved preset' in JSM and "pick.disabled = !!look;" in JSM and "out.push(this.presetBox());" in JSM)
ok("J5 ASCII", not re.search(r"[^\x00-\x7F]", JSM + SRC + open(os.path.join(NODES, "ph_film_recipe.py"), encoding="utf-8").read()))
print("FAILED: %s" % fails if fails else "PASS")
