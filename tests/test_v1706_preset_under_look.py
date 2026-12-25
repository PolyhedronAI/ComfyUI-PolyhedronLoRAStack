# -*- coding: utf-8 -*-
"""v1706: under a look the Film Composer's preset list does not name a timing recipe.

  L  a look sets the timing itself (parse: a look overrides the switches) -- the list says so and names none; without a look it names the recipe that runs
"""
import importlib
import os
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


lk = "home movie on the wall"
b = RC.bank_of(text=RC.compose("", RC.gen_spec("normal", 1), '{"v":1,"look":"%s"}' % lk, "worn print", 1.0))
ok("L1 the look brings a timing of its own, not the settings' default", RC.LOOKS[lk].get("time") not in (None, RC.PRESETS_BUILT[0]) and b["recipe"]["time"] == RC.LOOKS[lk]["time"], b["recipe"]["time"])
ok("L2 the pane: under a look no timing recipe is named and the list says who sets it", 'now = look ? "" : presetOf({ time: F.time, timeline: this.setOf(), marks: this.handSet() });' in JSM
   and 'look ? "preset: the look sets the timing" : (now ? "preset" : "preset: your own")' in JSM and "pick.disabled = !!look;" in JSM)
print("FAILED: %s" % fails if fails else "PASS")
