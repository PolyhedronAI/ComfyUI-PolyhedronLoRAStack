# -*- coding: utf-8 -*-
"""Polyhedron Film Defect Recipes -- picked defects played over a film.

A recipe is a selection from the defect library (ph_film_library) with two numbers per kind and per defect:

  often    per kind: how many marks of this kind come in 240 frames (10 s at 24 a second). The number does not grow
           with the selection: more picked hairs mean more different hairs, not more hairs. Per defect: its share
           against the others of its kind (1 = the same as they).
  strong   per kind and per defect: opacity against the source (1 = as it was found). Lines have a third one, stay:
           how long a line stands against the clip it came from (1 = as long as there, at most 2.5 s at 24 a second).

The World plans every mark of a stretch of film once, from a seed -- spread evenly with a jitter, never two of a
kind in a bunch by accident -- and draws any frame of it on its own:

  line      stands in one place over the whole height for as long as it did in its clip; its brightness along the
            film is new in every frame (another piece of film), it trembles a little
  others    sit on the film for a frame or two, each time at another place, turned and mirrored; scratches and rub
            marks keep their direction along the film

Light marks lift the picture (screen), dark ones press it (multiply).

damage is the main switch: 1 = as the recipe says, below less often and weaker, above more often and stronger.

Saved by name: ComfyUI/user/polyhedron/defect_recipes/<name>.json, with the defects' shapes in it -- a recipe plays on
when a set is harvested again or taken away.
"""
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

RECIPE_KIND = "polyhedron.defect_recipe"
RECIPE_VERSION = 1
PREFIX = "recipe: "
PER = 240                                             # `often` counts in so many frames
KINDS = {"line": {"often": 2.0, "strong": 0.45, "stay": 1.0}, "scratch": {"often": 3.0, "strong": 1.0},
         "hair": {"often": 2.0, "strong": 1.0}, "dust": {"often": 14.0, "strong": 1.0},
         "dirt": {"often": 8.0, "strong": 1.0}, "abrasion": {"often": 1.0, "strong": 1.0}}
LIMITS = {"often": (0.0, 400.0), "strong": (0.0, 3.0), "stay": (0.05, 10.0)}
EACH = {"often": (0.0, 20.0), "strong": (0.0, 3.0)}
HOLD = {"scratch": (1, 3), "hair": (1, 2), "dust": (1, 1), "dirt": (1, 2), "abrasion": (1, 3)}   # frames a mark sits there
LONGEST = 60                                          # frames a line stands at most at stay 1: some stood all through
HORIZON = 1440                                        # frames planned at once; then the film repeats
TILT = 8.0                                            # degrees a scratch or a rub mark may lean further
_worlds = {}
# v1639: how the marks of a recipe lie on the picture -- the names of FX Film's wear_blend
AS_FOUND = "as found (each defect as harvested)"
LIGHT_KINDS = ("line", "scratch", "hair", "abrasion")   # "auto": scratched through to the base, light on the print
# v1646: the scene of a film made fresh -- how marks lie together, measured on overlay clips and a scan pack
SCENE_MAIN = 0.6     # share of the scratches that follow the film's one main scratch direction (handling runs one way)
SCENE_BUNDLE = 0.35  # chance that a scratch brings companions: two to four more beside it, the same way
SCENE_FIELD = 0.6    # how unevenly debris lies over the frame (log std of a coarse field; fields differ about 1 : 3)
SCENE_TAIL = 1.75    # sizes of specks fall off by this power: many small, few large
# v1648: the time of a film made fresh -- measured on two overlay clips: wear swells and ebbs along the reel (ink from
# frame to frame correlated 0.91 to 0.97, 0.75 after six frames, the peak 2.6 to 2.9 times the median), and a running
# line sits at a fixed place and comes and goes there (on for about 3 frames, off for 21 to 25)
TIME_TAU = 20.0      # frames over which the swell of wear along the reel forgets itself
TIME_SWELL = 0.5     # how strongly wear swells and ebbs (log std): 1 : 3.6 between a calm and a bad stretch (10th, 90th)
TIME_ON = 3.0        # frames a running line shows at its place before it goes (median)
TIME_OFF = 22.0      # frames until it comes again (median)
LINE_SWELL = 2.5     # v1660: a running line comes back sooner in a bad stretch of the reel, later in a calm one (gap / swell^this;
                     # a line keeps its frames, so as many lines show). Measured with a line tracker on alb_vdbk0307 (no doubled frames, 15.6 lines a
                     # frame): the lines' ink follows itself 0.86 from frame to frame and 0.32 six frames on; v1659 made
                     # 0.70 and 0.01 at "badly scratched". A single line goes hard on and off there too (its first and
                     # last frame as strong as its median) and its strength is new in every frame (0.12) -- as here.
# v1667: timing recipes -- how the wear of a reel runs in time, by name. "episodes" is the black-and-white measure
# above; the others are filled in below it (TIMINGS.update), each fitted to a kind of colour overlay clip.
TIMINGS = {"episodes": {"tau": TIME_TAU, "swell": TIME_SWELL, "on": TIME_ON, "off": TIME_OFF, "line_swell": LINE_SWELL}}
# The colour timings, measured on the seven colour overlay clips (ink of the marks picture by picture: how long it
# follows itself, how far calm and bad pictures lie apart, how long a running line stays away):
#   steady      five clips: the ink forgets itself after 2 to 3 pictures (0.6 to 0.7 from one picture to the next, 0.15
#               six on), calm to bad 1 : 2.1 to 1 : 3.1 (log std 0.29 to 0.42); a line shows 1 to 2 pictures, away 7 to 12
#   slow drift  the Super 8 clip with the standing glow: follows itself for 23 pictures (0.96, 0.73 six on), calm to bad
#               1 : 1.9 (0.26); a line shows 2 pictures and is back after 3
#   leader      the neutral leader: 8 pictures (0.77, 0.45), 1 : 4.6 (0.55); a line away for 5
#   bursts      the rolling leader: 2 pictures (0.61, 0.01), calm to bad 1 : 14 (1.06); a line away for 13
# tau and swell are the clips' own numbers; "off" is scaled from the measured gaps by what the same measure reads on
# a film of ours (9 where OFF is 22).
TIMINGS.update({"steady": {"tau": 2.5, "swell": 0.35, "on": 2.0, "off": 22.0, "line_swell": LINE_SWELL},
                "slow drift": {"tau": 23.0, "swell": 0.26, "on": 3.0, "off": 8.0, "line_swell": LINE_SWELL},
                "leader": {"tau": 8.0, "swell": 0.55, "on": 2.0, "off": 12.0, "line_swell": LINE_SWELL},
                "bursts": {"tau": 2.0, "swell": 1.06, "on": 2.0, "off": 30.0, "line_swell": LINE_SWELL}})
# v1687: a print that ran through many projectors. A line stands for seconds (on, frames), is gone for a moment and comes
# again at its place; the lines differ in strength (uneven, log std): one or two clear ones, the others faint. Set by
# eye against how prints look, not measured: the overlay clips above hold their lines three frames.
TIMINGS["running lines"] = {"tau": TIME_TAU, "swell": TIME_SWELL, "on": 80.0, "off": 18.0, "line_swell": 0.0, "uneven": 0.45}
TIMES = tuple(TIMINGS) + ("even",)

# v1668: the floor of fine dust -- what is on EVERY picture of a colour overlay clip and what a film of ours lacked
# (counted on pictures 512 wide, light / dark marks a picture, median): the burn clips 85 / 96 and 44 / 47, the
# rolling leader 97 / 90 (from 2 to 570), the violet Super 8 clip 369 / 360, the neutral leader 386 / 245, the Super 8
# clip with the standing glow 3 / 12 -- a film of ours 0 / 0 at "worn print" and 10 / 20 at "badly scratched".
# Three in four of them are specks of a few pixels (area 2 to 4 at the median, a quarter above 7 to 12), faint
# (0.06 to 0.10 over their ground at the median, a tenth above 0.17 to 0.25); 1 to 9 in a hundred are short thin
# strokes (22 pixels of 512 at the median, a tenth above 50 to 90). New in every picture.
# A timing recipe brings its clip's floor; the switch "floor" (fine dust) can say otherwise.
for _k, _v in (("steady", (85, 96)), ("slow drift", (3, 12)), ("leader", (386, 245)), ("bursts", (97, 90))):
    TIMINGS[_k]["floor"] = _v
FLOORS = {"none": None, "some": (44, 47), "much": (369, 360)}
FLOOR_SIZE, FLOOR_TAIL, FLOOR_MAX = 0.003, 2.0, 0.014    # a speck's width (share of the frame's width): smallest, how fast larger ones thin out, largest
FLOOR_AMP, FLOOR_SPREAD = 0.13, 0.78                     # how strong (median) and how far apart (log)
FLOOR_LONG, FLOOR_LEN, FLOOR_LEN_SPREAD, FLOOR_TILT = 0.03, 0.045, 0.9, 12.0   # the share of strokes, their length (share of the width), their slant (degrees)
FLOOR_KINDS = (0.1, 0.3)                                 # v1670: of the shaped specks so many are fibres, so many flakes; the rest crumbs
FLOOR_SHAPED = 2.2                                       # v1669: a speck wider than this many pixels has a shape (a crumb, a flake, a splinter), a smaller one is a dot
FLOOR_DENSE = 100.0                                      # v1669: above this many marks a picture the largest specks shrink (by the root): a thick dust is a fine dust
FLOOR_SEEN = 1.7                                         # marks made for one the count finds (the faint ones are under its threshold; counted on a film of ours)
FLOOR_LEVEL = 45.0                                       # the floor is the clip's where the wear level's dust is this often ("heavily worn"); it goes with the root of it
FLOOR_RANGE = (0.25, 2.0)                                # ... within these bounds (light wear 0.30, worn print 0.42, badly scratched 1.56)


def floor_of(recipe):
    """the recipe's floor of fine dust -> (light, dark) marks a picture, or None."""
    r = recipe or {}
    if "dust" in (r.get("off") or ()):                     # v1677: dust switched off -- its floor goes with it
        return None
    f = r.get("floor", "auto")
    if f in FLOORS:
        return FLOORS[f]
    return (TIMINGS.get(r.get("time") or "episodes") or {}).get("floor")
THIN_FLOOR = 0.6     # v1639: a stroke thinner than a pixel keeps at least this share of its strength (physics: its share of the pixel)


def tone(kind, light, blend=AS_FOUND):
    """v1639: light (True) or dark for a mark of this kind, found light or dark, under a wear_blend."""
    b = str(blend or "")
    if b.startswith("auto"):
        return True if kind in LIGHT_KINDS else (False if kind == "dirt" else bool(light))
    if b.startswith("light"):
        return True
    if b.startswith("dark"):
        return False
    return bool(light)                                   # as found; soft light has no meaning for single marks


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return __import__(name)


def _num(v, lim, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return float(min(lim[1], max(lim[0], v))) if math.isfinite(v) else default


# v1641: wear levels -- a recipe drawn at random from the library by fixed rules, from "barely visible" to "badly
# scratched". "worn print" is the defaults above and the starter mix (an empty Defect Bank plays it). picks: how many
# different defects of each kind against the starter mix. Calibrated on Frank's grained noir frames (r34): the share
# of frames in which a mark can be seen -- see CHANGELOG_v1641.
WEAR = {
    "faint (barely visible)": {"picks": 0.6, "kinds": {
        "line": {"often": 0.6, "strong": 0.3, "stay": 0.6}, "scratch": {"often": 1.0, "strong": 0.7},
        "hair": {"often": 0.7, "strong": 0.7}, "dust": {"often": 4.0, "strong": 0.7},
        "dirt": {"often": 2.5, "strong": 0.7}, "abrasion": {"often": 0.0, "strong": 0.7}}},
    "light wear": {"picks": 0.8, "kinds": {
        "line": {"often": 1.2, "strong": 0.38, "stay": 0.8}, "scratch": {"often": 2.0, "strong": 0.9},
        "hair": {"often": 1.2, "strong": 0.9}, "dust": {"often": 8.0, "strong": 0.9},
        "dirt": {"often": 5.0, "strong": 0.9}, "abrasion": {"often": 0.5, "strong": 0.9}}},
    "worn print": {"picks": 1.0, "kinds": None},          # = KINDS, the starter mix
    "heavily worn": {"picks": 1.5, "kinds": {
        "line": {"often": 5.0, "strong": 0.55, "stay": 1.5}, "scratch": {"often": 40.0, "strong": 2.0},
        "hair": {"often": 10.0, "strong": 1.6}, "dust": {"often": 45.0, "strong": 1.2},
        "dirt": {"often": 20.0, "strong": 1.2}, "abrasion": {"often": 4.0, "strong": 1.4}}},
    "badly scratched": {"picks": 2.0, "kinds": {
        "line": {"often": 12.0, "strong": 0.7, "stay": 2.0}, "scratch": {"often": 140.0, "strong": 2.6},
        "hair": {"often": 24.0, "strong": 2.0}, "dust": {"often": 110.0, "strong": 1.4},
        "dirt": {"often": 40.0, "strong": 1.3}, "abrasion": {"often": 10.0, "strong": 1.6}}},
}
WEAR_DEFAULT = "worn print"


def wear_kinds(name):
    """v1641: the numbers per kind of a wear level (unknown name: the defaults)."""
    return kinds_of((WEAR.get(str(name or "")) or {}).get("kinds"))


def kinds_of(given):
    """the numbers per kind, filled up with the defaults and held in their limits."""
    given = given if isinstance(given, dict) else {}
    return {k: {f: _num((given.get(k) or {}).get(f) if isinstance(given.get(k), dict) else None, LIMITS[f], d) for f, d in v.items()}
            for k, v in KINDS.items()}


def _on_level(base, given):
    """v1661: numbers of one's own on top of a wear level -- what is not given keeps the level's number."""
    given = given if isinstance(given, dict) else {}
    return {k: {f: _num((given.get(k) or {}).get(f) if isinstance(given.get(k), dict) else None, LIMITS[f], d) for f, d in v.items()}
            for k, v in base.items()}


# v1700 (defect timeline, stage T1 -- recipe and planner). The recipe key "timeline" holds BLOCKS per track:
#   {"scratch": [[start, end, strength], ...], "leak": [[0.5, 0.7]], "dust": []}
# start and end are shares of the clip (0 = its first frame, 1 = its end), so a timeline fits a clip at any frame
# rate; strength works as damage does (1 = the kind's own numbers, 2 = twice as often and stronger). A track that is
# listed plays INSIDE its blocks only, and an empty list silences it. A track that is not listed runs as before; a
# recipe without "timeline" is byte for byte the film of v1699 (guard test_v1700).
# v1703: a block is a WINDOW on the film's own plan, not a plan of its own. Inside a block the marks are the ones the
# recipe puts there -- its seed, its timing recipe (episodes, bursts ...), its made and picked marks alike -- so a block
# over the whole clip at strength 1 IS the recipe, frame for frame (v1700 to v1702 spread a block's marks evenly and so
# flattened every timing recipe to the same film; measured 25.12.). Strength below 1 thins them (and weakens them),
# above 1 adds marks of the kind's stock between them (and strengthens them). A block the plan leaves empty gets one
# mark, so that a block set by hand is never without effect.
TRACKS = ("line", "scratch", "hair", "dust", "dirt", "abrasion", "leak", "slip")
TL_STRONG = (0.0, 4.0)
CLIP_DEFAULT = 120                                    # frames a clip is taken to have where nobody says (a console call)
TL_POOL = 30.0                                        # leaks / slips a minute planned to draw a block's episodes from


def timeline_set(v):
    """the recipe's "timeline" -> {track: [[start, end, strength], ...]} held to what there is and sorted; {} = none."""
    if not isinstance(v, dict):
        return {}
    out = {}
    for k in TRACKS:
        if not isinstance(v.get(k), (list, tuple)):
            continue
        bl = []
        for b in v[k]:
            try:
                a, e = float(b[0]), float(b[1])
                st = float(b[2]) if len(b) > 2 else 1.0
            except Exception:
                continue
            if not (a == a and e == e and st == st):
                continue
            a, e = min(max(a, 0.0), 1.0), min(max(e, 0.0), 1.0)
            if e > a:
                bl.append([round(a, 4), round(e, 4), round(min(max(st, TL_STRONG[0]), TL_STRONG[1]), 3)])
        out[k] = sorted(bl)
    return out


# v1709 (defect timeline, stage M2): marks set by hand. The recipe key "marks" holds, per track, EVERY mark the clip
# shows of it -- {"dust": [{t, n, ...}, ...], "leak": [...]}. The first edit writes a track down as the film plans it at
# that moment (freeze: the film stays what it was); from then on the track is what is written, whatever the seed is.
# A track that is not listed runs as before; marks after the clip's end stay the plan's; an empty list is silent.
#   t: its first frame as a share of the clip (below 0: it began before the clip), n: its frames, g: strength by hand (1),
#   c: [first, after the last] of its frames that show (a mark cut by a block), and
#   a kind of mark: x (share of the width), y (share of the height) + d (share of the WIDTH, a companion's way off its
#     scratch), a (strength before the kind's own and the damage), q (its seed), flip, turn, k (size), z (size by the
#     film's variation), since (a running line's drift), p (its piece: the generator's name for it, or {set, id})
#   a light leak, a slip: e (the episode as planned, without its time)
MARK_ID = 1000000                                     # ids of marks set by hand on the timeline: MARK_ID + place in the list
MARK_GAIN = (0.05, 4.0)
MARKS_MOST = 4000


def marks_set(v):
    """the recipe's "marks" -> {track: [mark, ...]}: what cannot be a mark is dropped, the order is kept; {} = none."""
    if not isinstance(v, dict):
        return {}
    num = lambda q: isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(q)
    out = {}
    for k in TRACKS:
        if not isinstance(v.get(k), list):
            continue
        need = ("x", "y", "a", "q", "turn", "k") if k in KINDS else ()
        what = "p" if k in KINDS else "e"
        out[k] = [m for m in v[k] if isinstance(m, dict) and num(m.get("t")) and num(m.get("n")) and m["n"] >= 1 and isinstance(m.get(what), dict)
                  and all(num(m.get(q)) for q in need)][:MARKS_MOST]
    return out


def _shows(e, f, i):
    """is an event seen on frame f, its own frame i? (a block's window, a cut mark)"""
    return ("win" not in e or e["win"][0] <= f < e["win"][1]) and ("cut" not in e or e["cut"][0] <= i < e["cut"][1])


def _seen_in(e, n, span):
    """the event's own frames that show in the clip's frames 0 .. span - 1"""
    return [i for i in range(min(int(e["n"]), n)) if (int(e["t"]) + i) % n < span and _shows(e, (int(e["t"]) + i) % n, i)]


def clip_of(recipe, n):
    """the frames of the clip a timeline's shares mean: the recipe's "clip" (the run and the pane set it), never more than is planned."""
    try:
        c = int((recipe or {}).get("clip") or 0)
    except Exception:
        c = 0
    return max(1, min(c if c > 0 else CLIP_DEFAULT, int(n)))


def with_clip(bank, frames):
    """the bank with the clip's length for its timeline (the bank itself is not touched); without a timeline: the bank."""
    r = (bank or {}).get("recipe") or {}
    if not (r.get("timeline") or r.get("marks")) or not frames or int(frames) < 1:
        return bank
    return dict(bank, recipe=dict(r, clip=int(frames)))


def block_frames(a, b, span):
    """a block's shares -> (first frame, the frame after its last), at least one frame long."""
    f0 = min(int(round(float(a) * span)), span - 1)
    return f0, max(f0 + 1, min(int(round(float(b) * span)), span))


def _episodes(name, recipe, n, seed, pm, plan):
    """the episodes of a track (light leaks, slips): the plan -- or, with blocks on the timeline, the plan's episodes
    that fall into the blocks (v1703: where and as the recipe has them; one that reaches over an inner edge of its
    block is cut there, the clip's own ends cut nothing). Strength below 1 thins them, above 1 adds episodes from a
    plan of the same seed; a block the plan leaves empty gets one."""
    tl = (recipe or {}).get("timeline") or {}
    if name not in tl:
        return plan(n, seed, pm) if pm > 0.0 else []
    span = clip_of(recipe, n)
    own = plan(n, seed, pm) if pm > 0.0 else []
    pool = plan(HORIZON, seed, TL_POOL)
    ti = TRACKS.index(name)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 1700, ti])
    out, at = [], 0
    for bi, (a, b, st) in enumerate(tl[name]):
        f0, f1 = block_frames(a, b, span)
        o, s = level(st)
        if o <= 0.0:
            continue
        got = 0
        for i, e in enumerate(own):
            for t in (int(e["t"]), int(e["t"]) - n):       # ... and the one that runs over the loop's end into its start
                lo, hi = max(t, f0), min(t + int(e["n"]), f1)
                if hi <= lo:
                    continue
                if o < 1.0 and np.random.default_rng([int(seed) & 0x7FFFFFFF, 1703, ti, bi, i]).random() >= o:
                    break
                t1 = t if f0 == 0 else lo                     # the clip's own start and end cut nothing
                t2 = t + int(e["n"]) if f1 >= span else hi
                c = e if (t1 == t and t2 == t + int(e["n"]) and s == 1.0) else dict(e, t=t1 % n, n=max(1, t2 - t1))
                if s != 1.0 and "peak" in c:
                    c = dict(c, peak=round(float(np.clip(c["peak"] * s, 0.05, 1.0)), 3))
                out.append(c)
                got += 1
                break
        more = int((o - 1.0) * got + rng.random()) if o > 1.0 else 0
        for q in range(max(more, 0 if got else 1) if pool else 0):
            e = dict(pool[at % len(pool)])
            at += 1
            ln = max(1, min(int(e["n"]), f1 - f0))
            e.update(t=f0 + int(rng.random() * (f1 - f0 - ln + 1)), n=ln, block=True)
            if "peak" in e:
                e["peak"] = round(float(np.clip(e["peak"] * s, 0.05, 1.0)), 3)
            out.append(e)
    return out


def parse(text):
    """the widget `picks` -> {"picks": [...], "kinds": {...}}. A plain list (v1628) is a recipe with the defaults."""
    t = str(text or "").strip()
    given = {}
    if t.startswith("{"):
        try:
            d = json.loads(t)
        except Exception:
            d = None
        if not isinstance(d, dict):
            raise ValueError("Defect Bank (library): the recipe (picks) is not readable -- pick the defects again in the browser")
        play = play_of(d.get("play")) if d.get("fresh") and d.get("level") else ""    # v1677
        lk = look_of(d.get("look")) if d.get("fresh") and (not d.get("picks") or play in ("made", "both")) else ""
        if lk:                                              # v1663: a look overrides every switch, the level and the numbers
            d = dict({k: v for k, v in d.items() if k not in FRESH and k not in ("kinds", "off")}, **LOOKS[lk])
        given, t = d.get("kinds"), json.dumps(d.get("picks") or [])
        lv = str(d.get("level") or "")
        if lv:                                              # v1641: a wear level, drawn at run time when nothing is picked
            if lv not in WEAR:
                raise ValueError("Defect Bank (library): unknown wear level %r -- one of: %s" % (lv, ", ".join(WEAR)))
            sets = d.get("sets") if isinstance(d.get("sets"), list) else None
            lw = str(d.get("wear") or "")                    # v1691: composed -- the numbers' wear level is the composer's,
            lw = lw if lw in WEAR else lv                     # "level" says how many different marks the generator makes
            seed = int(_num(d.get("seed"), (0, 2 ** 31 - 1), 0))
            return {"picks": _mod("ph_film_library").parse_picks(t), "kinds": _on_level(wear_kinds(lw), given) if given else wear_kinds(lw),
                    "wear": lw, "composed": "wear" in d, "made": _mod("ph_film_synth").refs_of(d.get("made")), "cap": bool(d.get("cap")), "damage": _num(d.get("damage"), (0.0, 3.0), 1.0),
                    "main": main_of(d.get("main")), "timeline": timeline_set(d.get("timeline")), "marks": marks_set(d.get("marks")),
                    "level": lv, "seed": seed, "sets": [str(x) for x in sets] if sets else None, "fresh": bool(d.get("fresh")),
                    "time": fresh_choice("time", d.get("time")),
                    "gate": gate_name(d.get("gate")), "leak": leak_of(d.get("leak"), lw), "leak_tone": leak_tone(d.get("leak_tone")),
                    "film": film_of(d.get("film")), "leak_as": fresh_choice("leak_as", d.get("leak_as")), "floor": fresh_choice("floor", d.get("floor")), "cadence": fresh_choice("cadence", d.get("cadence")), "screen": fresh_choice("screen", d.get("screen")), "lamp": fresh_choice("lamp", d.get("lamp")), "hole": fresh_choice("hole", d.get("hole")), "look": lk, "slip": slip_of(d.get("slip"), lw), "hops": hops_of(d.get("slip")), "given": {k: d.get(k) for k in FRESH if d.get(k) is not None},
                    "own_kinds": bool(given), "play": play, "off": off_of(d.get("off")) if d.get("fresh") else [],
                    "shape": shape_of(d.get("shape")) if d.get("fresh") and not lk else {}}
    return {"picks": _mod("ph_film_library").parse_picks(t), "kinds": kinds_of(given)}


GATE_AUTO, GATE_NONE = "auto", "none"
# v1677: a film made fresh and picked defects of the library TOGETHER. "play" says which group runs: "made" (the
# generator alone; picks stay in the recipe, unplayed), "picked" (the picked defects alone), "both". Without "play" a
# recipe reads as before v1677: picks win, a film made fresh plays when nothing is picked. "off" lists the kinds the
# generator leaves out (its numbers stay); one picked defect is left out with "on": false in its entry.
PLAYS = ("both", "made", "picked")


def play_of(v):
    v = str(v or "").strip().lower()
    return v if v in PLAYS else ""


def off_of(v):
    """v1677: the kinds the generator leaves out, in the order of KINDS."""
    v = [str(x).strip().lower() for x in v] if isinstance(v, (list, tuple)) else []
    return [k for k in KINDS if k in v]


# v1679: the SHAPE of a kind, on top of what was measured. "shape": {"scratch": {"size": 1.5, "no": ["wavy or S-shaped"]}}
# size: every mark of the kind so much larger or smaller (a running line: so much wider) -- made and picked ones alike;
# no: varieties the generator does not make (the others keep their measured proportions to each other).
SIZE = (0.25, 4.0)


def varieties_of(kind):
    """the varieties the generator makes of a kind, with their measured shares."""
    return [(str(n), float(s)) for n, s in _mod("ph_film_strokes" if kind in ("line", "scratch", "hair") else "ph_film_specks").varieties(kind)]


def shape_of(v):
    """the recipe's "shape" held to what there is; a kind at its defaults is not kept."""
    out = {}
    for k in KINDS:
        g = v.get(k) if isinstance(v, dict) and isinstance(v.get(k), dict) else {}
        o = {}
        sz = _num(g.get("size"), SIZE, 1.0)
        if abs(sz - 1.0) > 1e-6:
            o["size"] = round(sz, 3)
        names = [n for n, _s in varieties_of(k)]
        no = [n for n in names if isinstance(g.get("no"), (list, tuple)) and n in g["no"]]
        if no:
            o["no"] = no
        if o:
            out[k] = o
    return out


def picks_on(rec):
    """v1677: the picked defects that play -- an entry with "on": false stays in the recipe and is left out."""
    return [p for p in rec["picks"] if p.get("on", True) is not False]

# v1654: the switches of a film made fresh, as the Defect Bank's browser offers them (= FRESH of
# web/js/ph_defect_browser.js, guard test_v1654). The first choice is the default; numbers are a minute.
FRESH = {"gate": ["auto", "none", "clean gate", "worn gate", "rounded gate", "curved sides", "perforated strip", "super 8", "16 mm one side", "35 mm strip", "projected"], "leak": ["auto", "none", 0.5, 1, 2, 3, 6, 12, 30],
         "leak_tone": ["auto", "warm", "white", "red", "burn", "amber", "violet", "cyan"], "slip": ["auto", "none", 0.5, 1, 2, 4, 12, 30, "hopping"],
         "time": ["episodes", "even", "steady", "slow drift", "leader", "bursts", "running lines"], "film": ["auto", "black and white", "colour"],      # v1662: colour film (line F)
         "cadence": ["as the clip", 18, 16, 12],           # v1663 (see the end of this comment)
         "leak_as": ["auto", "flashes", "glow", "standing glow"],
         "screen": ["auto", "none", "projected"],          # v1673: the film shown on a wall and filmed off it (ph_film_screen); auto = with the window "projected"
         "hole": ["light", "dark"],                        # v1683: what a perforation shows -- light from behind, or black
         "lamp": ["auto", "none", "hot spot"],             # v1682: the projector's light on the wall, brightest near the middle; auto = with a film shown on a wall
         "floor": ["auto", "none", "some", "much"]}        # v1668: the fine dust that is on every picture (auto: the timing recipe's)   # v1666: how the light comes (ph_film_leak.HOWS); before it, v1663: pictures in 24 frames (narrow film runs slower; each picture is held)
# v1663 (line F, stage F5): named looks -- a wear level and EVERY switch at once, each put together from what was
# measured on one kind of colour overlay clip (see CHANGELOG_v1663). A look overrides all switches and numbers of
# one's own; "custom" in the browser frees them again. The seed stays one's own.
LOOKS = {"home movie on the wall": {"level": "worn print", "film": "colour", "gate": "projected", "leak": "none", "leak_tone": "amber", "floor": "auto", "leak_as": "auto", "slip": "none", "time": "slow drift", "cadence": 16, "screen": "projected", "lamp": "auto", "hole": "light"},   # v1673: a 1970s home movie filmed off the wall (16 pictures a second by its beat against the camera)
         "super 8 home movie": {"level": "worn print", "film": "colour", "gate": "super 8", "leak": "none", "leak_tone": "amber", "floor": "auto", "leak_as": "standing glow", "slip": "hopping", "screen": "auto", "lamp": "auto", "hole": "light", "time": "slow drift", "cadence": 18},
         "super 8 violet": {"level": "heavily worn", "film": "colour", "gate": "super 8", "leak": 12, "leak_tone": "violet", "floor": "auto", "leak_as": "flashes", "slip": "hopping", "screen": "auto", "lamp": "auto", "hole": "light", "time": "steady", "cadence": "as the clip"},
         "burnt leader": {"level": "heavily worn", "film": "colour", "gate": "rounded gate", "leak": 20, "leak_tone": "burn", "floor": "auto", "leak_as": "flashes", "slip": "auto", "screen": "auto", "lamp": "auto", "hole": "light", "time": "bursts", "cadence": "as the clip"},
         "orange dust": {"level": "badly scratched", "film": "colour", "gate": "none", "leak": 12, "leak_tone": "amber", "floor": "much", "leak_as": "flashes", "slip": "none", "screen": "auto", "lamp": "auto", "hole": "light", "time": "steady", "cadence": 12},
         "cyan burn": {"level": "worn print", "film": "colour", "gate": "none", "leak": 20, "leak_tone": "cyan", "floor": "auto", "leak_as": "auto", "slip": "none", "screen": "auto", "lamp": "auto", "hole": "light", "time": "steady", "cadence": "as the clip"},
         "worn black-and-white leader": {"level": "badly scratched", "film": "black and white", "gate": "16 mm one side", "leak": 12, "leak_tone": "white", "floor": "auto", "leak_as": "flashes", "slip": "auto", "screen": "auto", "lamp": "auto", "hole": "light", "time": "leader", "cadence": 12},
         # v1687: a black-and-white studio picture in a cinema print that ran often -- straight lines that stand, dust and
         # short scratches of "heavily worn"; no light leak, no slip (a projectionist would have cut that out)
         "hollywood studio print": {"level": "heavily worn", "film": "black and white", "gate": "rounded gate", "leak": "none", "leak_tone": "auto", "floor": "auto", "leak_as": "auto", "slip": "none", "screen": "auto", "lamp": "auto", "hole": "light", "time": "running lines", "cadence": "as the clip",
                                    "kinds": {"line": {"often": 12.0, "strong": 0.8, "stay": 4.0}}},
         # v1688 (Frank 23.12. on his run of the look above, 4.4 lines in every picture: "far fewer imperfections"): the
         # same print early in its run -- a line now and then, never many at once, a speck here and there
         "hollywood studio print, light": {"level": "light wear", "film": "black and white", "gate": "rounded gate", "leak": "none", "leak_tone": "auto", "floor": "auto", "leak_as": "auto", "slip": "none", "screen": "auto", "lamp": "auto", "hole": "light", "time": "running lines", "cadence": "as the clip",
                                           "kinds": {"line": {"often": 2.5, "strong": 0.55, "stay": 2.0}}}}


def look_of(v):
    v = str(v or "").strip().lower()
    return v if v in LOOKS else ""


def hold(frame, cadence):
    """v1663: the picture a frame shows when the film runs at `cadence` pictures in 24 frames (sample and hold)."""
    if not isinstance(cadence, (int, float)) or isinstance(cadence, bool) or not 0 < cadence < 24:
        return int(frame)
    return int(int(int(frame) * cadence / 24.0 + 1e-9) * 24.0 / cadence + 1e-9)


def gate_name(v):
    """v1649: the recipe's "gate" -- one of the gate varieties, "none", or "auto" (one by the seed)."""
    v = str(v or "").strip().lower()
    if v in ("none", "off", "no"):
        return GATE_NONE
    return v if v in _mod("ph_film_gate").VARIETIES else GATE_AUTO


def gates_of(rec):
    """v1649: the frame window of a film made fresh -> what the bank holds in "gates" (empty: none)."""
    if not rec.get("fresh") or rec.get("gate", GATE_AUTO) == GATE_NONE:
        return []
    G = _mod("ph_film_gate")
    rng = np.random.default_rng([int(rec.get("seed", 0)) & 0x7FFFFFFF, 1649])
    return [G.entry(G.make(rng, rec.get("gate"), rec.get("hole", "light")))]


def leak_of(v, level):
    """v1651: the recipe's "leak" -> light leaks a minute: a number, "none" (0), or by the wear level ("auto")."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(min(max(float(v), 0.0), 60.0))
    if str(v or "").strip().lower() in ("none", "off", "no"):
        return 0.0
    return _mod("ph_film_leak").per_minute(level)


def leak_tone(v):
    """v1654: "auto" (the default) -- white on a black and white picture, warm on a colour one; or a tone by name."""
    v = str(v or "").strip().lower()
    LK = _mod("ph_film_leak")
    return v if v in LK.TONES or v in LK.RAMPS else "auto"


def film_of(v):
    """v1662: the recipe's "film" -- "auto" (by the picture), "black and white" or "colour"."""
    v = str(v or "").strip().lower()
    return v if v in _mod("ph_film_leak").FILMS else "auto"


# v1691: a film varied by the run's seed (FX Film: vary_by_seed). The recipe is the middle; the seed says how this print
# of it came out. Two things happen, both moving a little from one seed to the next (ph_fx_core.vary_walk):
#   the numbers   how often, how strong, how large, how long, kind by kind, by VARY (log spread at amount 1). Over
#                 the kinds they even out (their product stays 1): the wear level and damage are not touched
#   the marks     every mark has a slot. One slot in VARY_SPAN gets another mark at each seed (two whole films are
#                 planned, for the posts before and after the seed, and each slot changes over at its own seed), and the
#                 marks that stay shift by VARY_SHIFT
# The seed of FX Film (pattern_seed) stays the film's own: another one is another set of variations.
VARY = {"often": 0.25, "strong": 0.15, "size": 0.15, "stay": 0.15}
VARY_SHIFT = {"x": 0.03, "y": 0.03, "t": 8.0, "turn": 6.0}   # share of the width, of the height, frames, degrees


def varied(bank, vary_seed, base, amount=1.0):
    """the bank as the run's seed varies it (the bank itself is not touched). amount 0: the bank."""
    amount = float(np.clip(float(amount), 0.0, 2.0))
    if amount <= 0.0 or not bank or not bank.get("pieces") or (bank.get("recipe") or {}).get("vary"):
        return bank                                        # ... or varied already (a Film Composer before FX Film): once is enough
    FX = _mod("ph_fx_core")
    vs, base = max(0, int(vary_seed)), int(base) & 0x7FFFFFFF
    r = dict(bank.get("recipe") or {})
    kinds, shp = kinds_of(r.get("kinds")), {k: dict(v) for k, v in shape_of(r.get("shape")).items()}
    walk = {k: {n: FX.vary_walk(vs, base, 40 + 8 * j + i) for i, n in enumerate(VARY)} for j, k in enumerate(KINDS)}
    mean = {n: sum(walk[k][n] for k in KINDS) / len(KINDS) for n in VARY}     # the kinds move AGAINST each other: what one
    for k in KINDS:                                                          # has more, the others have less -- how damaged the film is stays
        f = {n: math.exp(amount * s * (walk[k][n] - mean[n])) for n, s in VARY.items()}
        for n in kinds[k]:
            kinds[k][n] = _num(kinds[k][n] * f[n], LIMITS[n], kinds[k][n])
        sh = shp.setdefault(k, {})
        sh["size"] = _num(float(sh.get("size", 1.0)) * f["size"], SIZE, 1.0)
    r["own"] = {"kinds": kinds_of(r.get("kinds")), "shape": shape_of(r.get("shape"))}     # v1709: marks set by hand do not vary
    r["kinds"], r["shape"], r["vary"] = kinds, shp, {"seed": vs, "amount": round(amount, 4)}
    return dict(bank, recipe=r)


def _posts(bank, seed):
    """a varied bank -> (the film's seed at the post before, at the post after, share of the way, post); None: not varied."""
    v = (bank.get("recipe") or {}).get("vary")
    if not v:
        return None
    k, u = _mod("ph_fx_core").vary_at(v["seed"], 0, 0, own=False)
    s = lambda q: int(np.random.default_rng([int(seed) & 0x7FFFFFFF, q & 0x7FFFFFFF, q >> 31, 1691]).integers(1, 2 ** 31 - 1))
    return s(k), s(k + 1), u, k


def _turns(k, slot, u):
    """has this slot gone over to the film of the next post? Each slot has its own point between the posts, none at the first."""
    return np.random.default_rng([k & 0x7FFFFFFF, k >> 31, 1692] + [int(q) for q in slot]).random() < u


def _merged(bank, seed, make):
    """the episodes (leaks, slips) of a varied film: slot by slot from the plans of the two posts."""
    p = _posts(bank, seed)
    if p is None:
        return make(seed)
    a, b = make(p[0]), make(p[1])
    return [e for i, e in enumerate(a) if not _turns(p[3], (9, i), p[2])] + [e for i, e in enumerate(b) if _turns(p[3], (9, i), p[2])]


_leaks = {}


def _by_hand(eps, marks, n, span, name):
    """v1709: the episodes of a track set by hand: the plan's after the clip's end, and in the clip what is written."""
    out = [e for e in eps if not _seen_in(e, n, span)]
    for i, m in enumerate(marks):
        g = float(np.clip(_num(m.get("g"), MARK_GAIN, 1.0), *MARK_GAIN))
        e = dict(m["e"], t=int(round(float(m["t"]) * span)) % n, n=int(m["n"]), mk=i)
        if g != 1.0 and name == "leak":
            e["peak"] = round(float(np.clip(float(e.get("peak", 1.0)) * g, 0.05, 1.0)), 3)
        elif g != 1.0 and not e.get("roll"):               # a roll runs through a whole picture: nothing to scale
            e["by"] = float(e.get("by", 0.0)) * g
        out.append(e)
    return out


def leaks(bank, damage, seed, loop_frames=0):
    """v1651: the light leaks of a film made fresh over its reel -> (episodes, frames planned, tone)."""
    r = bank.get("recipe") or {}
    n = int(loop_frames) if int(loop_frames) > 0 else HORIZON
    pm = float(r.get("leak") or 0.0) * max(0.0, float(damage))
    mk = (r.get("marks") or {}).get("leak")                 # v1709: set by hand -- they take the place of the plan in the clip
    if mk is not None:
        if float(damage) <= 0.0:
            return [], n, r.get("leak_tone", "auto")
        b = dict(bank, recipe={k: v for k, v in r.items() if k != "marks"})
        return _by_hand(leaks(b, damage, seed, loop_frames)[0], mk, n, clip_of(r, n), "leak"), n, r.get("leak_tone", "auto")
    tl = (r.get("timeline") or {}).get("leak")              # v1700: blocks on the timeline
    if (pm <= 0.0 and tl is None) or (tl is not None and float(damage) <= 0.0):
        return [], n, r.get("leak_tone", "auto")
    key = (int(seed), n, round(pm, 4), str(r.get("vary") or "")) + ((json.dumps(tl), clip_of(r, n)) if tl is not None else ())
    if key not in _leaks:
        if len(_leaks) > 32:
            _leaks.clear()
        _leaks[key] = _merged(bank, seed, lambda s: _episodes("leak", r, n, s, pm, _mod("ph_film_leak").plan))
    return _leaks[key], n, r.get("leak_tone", "auto")


def light(x, bank, damage, seed, frame, loop_frames=0):
    """v1651: the frame with the film's light leaks on it (damage scales how often they come; 0 = none)."""
    eps, n, tone = leaks(bank, damage, seed, loop_frames)
    how = (bank.get("recipe") or {}).get("leak_as", "auto")   # v1666
    if (not eps and how != "standing glow") or float(damage) <= 0.0:
        return x
    return np.clip(_mod("ph_film_leak").lay(x, eps, int(frame) % n, n, 1.0, tone, (bank.get("recipe") or {}).get("film", "auto"), how, seed,
                                            picture_start(bank) if how == "standing glow" else 0.0), 0.0, 1.0)


def picture_start(bank):
    """v1667: where the picture begins behind the bank's made window, seen from the perforation side (the left) --
    a share of the width; 0 without a window. A standing glow comes from there."""
    gs = [g for g in (bank.get("gates") or []) if g.get("made")]
    if not gs:
        return 0.0
    w = _mod("ph_film_gate").draw(gs[0]["made"], 200, 150, 0.0, 0.0)
    row = np.asarray(w)[75] > 0.5
    return float(np.argmax(row)) / 200.0 if row.any() else 0.0


def slip_of(v, level):
    """v1652: the recipe's "slip" -> how often a minute the picture slips in the window: a number, "none", or by the wear level."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(min(max(float(v), 0.0), 60.0))
    if str(v or "").strip().lower() in ("none", "off", "no", "hopping"):     # v1670: "hopping" is hops instead of slips (hops_of)
        return 0.0
    return _mod("ph_film_slip").per_minute(level)


def hops_of(v):
    """v1670: the recipe's "slip" says "hopping" -> the perforation hops (ph_film_slip.plan_hops); v1672: the picture stands."""
    return str(v or "").strip().lower() == "hopping"


_slips = {}


def slips(bank, damage, seed, loop_frames=0):
    """v1652: where the picture of a film made fresh slips in the window -> (episodes, frames planned)."""
    n = int(loop_frames) if int(loop_frames) > 0 else HORIZON
    mk = ((bank.get("recipe") or {}).get("marks") or {}).get("slip")     # v1709
    if mk is not None:
        if float(damage) <= 0.0:
            return [], n
        b = dict(bank, recipe={k: v for k, v in bank["recipe"].items() if k != "marks"})
        return _by_hand(slips(b, damage, seed, loop_frames)[0], mk, n, clip_of(bank["recipe"], n), "slip"), n
    pm = float((bank.get("recipe") or {}).get("slip") or 0.0) * max(0.0, float(damage))
    hops = bool((bank.get("recipe") or {}).get("hops")) and float(damage) > 0.0     # v1670
    tl = ((bank.get("recipe") or {}).get("timeline") or {}).get("slip")            # v1700: blocks on the timeline
    blocks = tl is not None and float(damage) > 0.0
    if pm <= 0.0 and not hops and not blocks:
        return [], n
    if tl is not None and not blocks:
        pm = 0.0
    key = (int(seed), n, round(pm, 4), round(float(damage), 4) if hops else None, str((bank.get("recipe") or {}).get("vary") or "")) + ((json.dumps(tl), clip_of(bank.get("recipe"), n)) if blocks else ())
    if key not in _slips:
        if len(_slips) > 32:
            _slips.clear()
        SL = _mod("ph_film_slip")
        _slips[key] = (SL.plan_hops(n, seed, min(float(damage), 2.0)) if hops else []) + (_merged(bank, seed, lambda s: _episodes("slip", bank.get("recipe"), n, s, pm, SL.plan)) if (pm > 0.0 or blocks) else [])
    return _slips[key], n


def slip(x, bank, damage, seed, frame, loop_frames=0):
    """v1652: the frame as it stands in the window (the frame line in view while the film has slipped)."""
    eps, n = slips(bank, damage, seed, loop_frames)
    eps = [e for e in eps if not e.get("hop")]             # v1672: a hop is the perforation's -- the picture stands (window())
    return _mod("ph_film_slip").lay(x, eps, int(frame) % n, n) if eps else x


def screen_much(bank, damage=1.0):
    """v1673: how much of "shown on a wall" this bank asks for (0 = not shown): its "screen" switch -- "projected", or
    "auto" with the window "projected" -- by FX Film's damage (at 1 and above: as measured)."""
    s = (bank.get("recipe") or {}).get("screen", "auto")
    gs = [g for g in (bank.get("gates") or []) if g.get("made")]
    on = s == "projected" or (s == "auto" and bool(gs) and gs[0]["made"].get("variety") == "projected")
    return float(np.clip(float(damage), 0.0, 1.0)) if on else 0.0


def screen(x, bank, damage, seed, frame, loop_frames=0):
    """v1673: the frame as it stands on the wall -- the room's stray light on it (veil), the shutter's beat."""
    much = screen_much(bank, damage)
    return _mod("ph_film_screen").shown(x, seed, frame, loop_frames, much, lamp_on(bank)) if much > 0.0 else x


def lamp_on(bank):
    """v1682: a film shown on a wall stands under the lamp's uneven light unless "lamp" is none."""
    return (bank.get("recipe") or {}).get("lamp", "auto") != "none"


def taken(bank, damage, shot):
    """v1682: the pictures of the film on frame `shot` -> [(picture, share), ...]: one, held by the cadence, or -- a slower
    film shown on a wall -- two where it changes while the camera's shutter is open (ph_film_screen.taken)."""
    c = (bank.get("recipe") or {}).get("cadence")
    much = screen_much(bank, damage)
    if much <= 0.0 or not isinstance(c, (int, float)) or isinstance(c, bool) or not 0 < c < 24:
        return [(hold(shot, c), 1.0)]
    return _mod("ph_film_screen").taken(shot, c, much)


def both(parts):
    """v1682: [(frame, share), ...] -> the light of all of them on one frame."""
    if len(parts) == 1:
        return parts[0][0]
    return sum(np.asarray(y, np.float32) * np.float32(s) for y, s in parts).astype(np.float32)


def window_box(bank, gate, W, H, seed, frame, loop_frames=0):
    """v1696: the boxes of a projected window, or None (any other window) -- for what hangs in the projector (FX Film's
    hair in the gate), which is thrown on the wall with the picture. v1713: (the lit window, out to where its soft edge
    has gone dark), each (x0, y0, x1, y1)."""
    gs = [g for g in ((bank or {}).get("gates") or []) if g.get("made")]
    GT = _mod("ph_film_gate")
    if not gs or float(gate) < 1.0 or not GT.fits(gs[0]["made"]):
        return None
    dx, dy = GT.stand(gs[0]["made"], frame, seed, loop_frames)
    return GT.box(gs[0]["made"], W, H, dx, dy, rim=False), GT.box(gs[0]["made"], W, H, dx, dy)


def window(x, bank, gate, seed, frame, loop_frames=0, damage=1.0, hair=None):
    """v1650: the frame x (H, W, 3) seen through the bank's made window, by FX Film's gate (0..1).
    v1669: a perforation goes with the film -- where the picture has slipped (slip()), its holes stand off as far.
    v1672: in a hop ("slip": "hopping") the perforation alone stands off; the picture and the window stand.
    v1713, hair (density, what the wall shows without the projector's light): a hair in the projector of a film thrown on
    a wall -- it takes the projected light away and nothing of the room's, so it is never darker than the wall."""
    gs = [g for g in (bank.get("gates") or []) if g.get("made")]
    if not gs or float(gate) <= 0.0:
        return x
    film = 0.0
    if gs[0]["made"].get("perf"):
        SL = _mod("ph_film_slip")
        eps, n = slips(bank, damage, seed, loop_frames)
        for ep in eps or ():
            s = SL.shift(ep, int(frame) % n, n)
            if s is not None:
                film = -float(s) * (1.0 + SL.LINE)             # the picture looks s pitches further down the strip: the hole stands up by that
                break
    GT = _mod("ph_film_gate")
    y = GT.lay(x, gs[0]["made"], float(gate), seed, frame, loop_frames, film)
    if hair is not None:
        y = y - np.asarray(hair[0], y.dtype)[..., None] * (y - GT.lay(hair[1], gs[0]["made"], float(gate), seed, frame, loop_frames, film))
    much = screen_much(bank, damage)
    if much > 0.0:                                         # v1673: the wall around the picture takes the picture's light
        g = gs[0]["made"]
        dx, dy = GT.stand(g, frame, seed, loop_frames)
        tone = GT.tone_of(g)
        alpha = np.clip((GT.seen_at(g, x.shape[1], x.shape[0], dx, dy) - tone) / max(1.0 - tone, 1e-4), 0.0, 1.0)
        y = y + float(gate) * _mod("ph_film_screen").stray(alpha, float(np.mean(x)), much)
    return np.clip(y, 0.0, 1.0)


def picks_of(rec):
    """v1641: the defects a parsed recipe plays -- its picks; nothing picked: its wear level drawn from the library (all
    sets or the named ones), else the starter mix."""
    LB = _mod("ph_film_library")
    if rec["picks"]:
        return picks_on(rec), "picked"                   # v1677: an entry with "on": false is left out
    if rec.get("level"):
        return LB.mix(rec["level"], rec.get("seed", 0), rec.get("sets")), "level"
    return LB.starter_mix(), "starter"


def pieces_of(rec, say=None):
    """v1645: the defects a parsed recipe plays, as pieces -> (found [(folder or None, piece)], missing ids, how).
    how: "picked", "level" (drawn from the library), "fresh" (a wear level made at run time from its seed -- no file
    of the library is read), "starter"."""
    LB = _mod("ph_film_library")
    play = rec.get("play") or ""
    if rec.get("level") and rec.get("fresh") and (play in ("made", "both") or (not play and not rec["picks"])):
        if rec.get("made"):                                 # v1692: marks picked by hand in the Defect Generator -- they are the stock
            found = [(None, p) for p in _mod("ph_film_synth").picked(rec["made"], say)[0] if p["type"] not in (rec.get("off") or ())]
        else:
            found = [(None, p) for p in _mod("ph_film_synth").fresh(rec["level"], rec.get("seed", 0), say, skip=rec.get("off"), cap=bool(rec.get("cap")),
                                                                        drop={k: v["no"] for k, v in (rec.get("shape") or {}).items() if v.get("no")})]
        missing = []
        if play == "both" and picks_on(rec):                # v1677: the picked defects join the made ones, kind by kind
            more, missing = LB.resolve(picks_on(rec))
            found += more
        return found, missing, "fresh"
    if play == "picked":                                   # v1677: the picked defects alone (none switched on: nothing plays)
        want = picks_on(rec)
        found, missing = LB.resolve(want) if want else ([], [])
        return found, missing, "picked"
    want, how = picks_of(rec)
    found, missing = LB.resolve(want) if want else ([], [])
    return found, missing, how


# ------------------------------------------------------------------------------------------------ the plan
def level(damage):
    """the main switch -> (x how often, x how strong)."""
    d = max(0.0, float(damage))
    return d, float(np.clip(d ** 0.35, 0.0, 1.6)) if d > 0 else 0.0


class World:
    """every mark of n frames, planned once from a seed; layers() draws the frames asked for."""

    def __init__(self, pieces, kinds, n, seed, width, height, damage=1.0, size=1.0, line_width=1.0, blend=AS_FOUND, scene=False,
                 time="episodes", floor=None, shape=None, sized=None, main=None, timeline=None, clip=0):
        self._sized = sized                                   # v1691: "made" -- a kind's size is the generator's own marks' only
        self.n, self.W, self.H, self.size = int(n), int(width), int(height), float(size)
        self._sz = {k: float(v.get("size", 1.0)) for k, v in shape_of(shape).items()}     # v1679: a kind's own size, at draw time
        self.scene = bool(scene)                              # v1646: marks lie together as on film (made-fresh recipes)
        self.time = time if (self.scene and (time in TIMINGS or time == "even")) else "even"     # v1648: wear in episodes, lines at their places
        self.tm = TIMINGS.get(self.time)                      # v1667: the timing recipe's numbers
        if self.scene:
            rs = np.random.default_rng([int(seed) & 0x7FFFFFFF, 1646])
            self._main = 90.0 + _mod("ph_film_strokes")._angle(rs, "scratch")      # the main scratch direction, degrees from across
            if main is not None:                              # v1694: set by the film (a measured clip's), not by the seed
                self._main = 90.0 + float(main)
            f = np.exp(SCENE_FIELD * rs.normal(0, 1, (6, 8)))
            self._field = (f / f.sum()).ravel()
        self.blend = str(blend or AS_FOUND)
        self.floor = tuple(float(v) for v in floor) if (floor and self.scene) else None     # v1668
        self._fseed = int(seed) & 0x7FFFFFFF
        self._olevel = level(damage)
        kd = kinds_of(kinds)["dust"]                           # the dust row steers the floor too: how often (by its root) and how strong
        self._fdust = (float(np.clip(math.sqrt(max(kd["often"], 0.0) / FLOOR_LEVEL), *FLOOR_RANGE)) if kd["often"] > 0 else 0.0, float(kd["strong"]))
        self.line_width = float(size) * float(line_width)
        self.events = []
        kinds = kinds_of(kinds)
        o, s = level(damage)
        for j, k in enumerate(KINDS):                      # each kind has its own numbers: one more hair moves no line
            ps = [p for p in pieces if p["type"] == k and _num((p.get("pick") or {}).get("often"), EACH["often"], 1.0) > 0]
            rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, j, 1629])
            want = kinds[k]["often"] * o * self.n / float(PER)
            m = int(want + rng.random())
            if not ps or m < 1 or kinds[k]["strong"] * s <= 0:
                continue
            bag = []
            for i in range(m):
                t = (i + 0.08 + 0.84 * rng.random()) / m * self.n       # evenly, each within its own stretch
                if not bag:                                # every picked defect once before one comes again; a share
                    w = np.array([_num((p.get("pick") or {}).get("often"), EACH["often"], 1.0) for p in ps])   # above 1 more
                    deck = [q for q, c in enumerate(w) for _ in range(int(c) + (rng.random() < c - int(c)))] or [int(rng.choice(len(ps), p=w / w.sum()))]
                    bag = [deck[q] for q in rng.permutation(len(deck))]
                p = ps[bag.pop()]
                at = len(self.events)
                self.events.append(self._event(p, k, int(t), kinds[k], s, rng))
                if self.scene:
                    self._arrange(self.events[-1], ps, kinds[k], s, rng)
                for e in self.events[at:]:                     # v1691: a mark and its companions are one slot
                    e["slot"] = (j, i)
        if self.tm:
            self._reel(seed)
        if timeline and any(k in timeline for k in KINDS):     # v1700: kinds with blocks on the timeline
            self._blocks(timeline, clip, seed)
        self.events.sort(key=lambda e: e["t"])
        self._made = {}

    def _blocks(self, tl, clip, seed):
        """v1703: a kind with blocks on the timeline shows inside them only -- a block is a window ("win") on the
        film's own plan: a mark keeps its time, its place and its picture, and is seen on the frames of its block.
        Strength below 1 thins the marks (a mark and its companions go together), above 1 adds marks from the kind's
        stock at places the seed sets; both scale how strong they are. A block the plan leaves empty gets one mark.
        The order of the marks is kept, so a block over the whole clip at strength 1 draws the film as it was. Marks
        that lie after the clip's end are not touched."""
        span = max(1, min(int(clip) if clip and int(clip) > 0 else CLIP_DEFAULT, self.n))
        sd = int(seed) & 0x7FFFFFFF
        blocks, pools = {}, {}
        for j, k in enumerate(KINDS):
            if k in tl:
                blocks[k] = [(bi,) + block_frames(a, b, span) + level(st) for bi, (a, b, st) in enumerate(tl[k])]
                g = {}
                for e in self.events:
                    if e["kind"] == k:
                        g.setdefault(e["slot"], []).append(e)
                pools[k] = sorted(g.values(), key=lambda q: (min(e["t"] for e in q), q[0]["slot"]))
        out, kept = [], {}
        for e in self.events:
            k = e["kind"]
            if k not in blocks:
                out.append(e)
                continue
            fr = [f for f in ((int(e["t"]) + i) % self.n for i in range(min(int(e["n"]), self.n))) if f < span]
            if not fr:                                        # after the clip's end
                out.append(e)
                continue
            j = list(KINDS).index(k)
            for bi, f0, f1, o, s in blocks[k]:
                if o <= 0.0 or not any(f0 <= f < f1 for f in fr):
                    continue
                if o < 1.0 and np.random.default_rng([sd, j, 1703, bi] + [int(q) for q in e["slot"]]).random() >= o:
                    continue
                kept.setdefault((k, bi), set()).add(e["slot"])
                out.append(dict(e, win=(f0, f1), amp=e["amp"] * s, block=bi))
        for j, k in enumerate(KINDS):
            if k not in blocks or not pools[k]:
                continue
            rng = np.random.default_rng([sd, j, 1700])
            at = 0
            for bi, f0, f1, o, s in blocks[k]:
                if o <= 0.0:
                    continue
                have = len(kept.get((k, bi), ()))
                more = int((o - 1.0) * have + rng.random()) if o > 1.0 else 0
                m = max(more, 0 if have else 1)
                for q in range(m):
                    g = pools[k][at % len(pools[k])]
                    at += 1
                    t0 = min(e["t"] for e in g)
                    t = f0 + int((q + rng.random()) / m * (f1 - f0))
                    for e in g:
                        tt = t + (int(e["t"]) - t0)
                        if tt < f1:
                            out.append(dict(e, t=tt, win=(f0, f1), amp=e["amp"] * s, slot=(j, 100000 + 1000 * bi + q), block=bi))
        self.events = out

    def _reel(self, seed):
        """v1648: when the marks of a made-fresh film come. Wear swells and ebbs along the reel: the evenly planned
        times are drawn together into bad stretches and thinned in calm ones (no mark is added or lost, the film
        still closes on itself). A running line that stands longer than two frames becomes a place: it shows for a
        few frames, goes, and comes again at the same place until its frames are used up."""
        n = self.n
        TAU, SWELL, ON, OFF, LSW = (float(self.tm[k]) for k in ("tau", "swell", "on", "off", "line_swell"))
        rs = np.random.default_rng([int(seed) & 0x7FFFFFFF, 1648])
        f = np.fft.rfftfreq(n)
        g = np.fft.irfft(np.fft.rfft(rs.normal(0, 1, n)) / np.sqrt(1.0 + (2 * math.pi * f * TAU) ** 2), n)
        g = (g - g.mean()) / (float(g.std()) or 1.0)
        lam = np.exp(SWELL * g)
        self.swell = lam / lam.mean()                         # the reel's wear, frame by frame (1 = the mean)
        cdf = np.cumsum(lam)
        cdf /= cdf[-1]
        # v1660: how long a running line stays away, by the swell where it went (shorter in a bad stretch, longer in a
        # calm one). Each line keeps its own number of frames, so as many lines show as before -- gathered where the
        # reel is bad
        back = self.swell ** -LSW
        out = []
        for e in self.events:
            if "lead" in e:                                   # a companion stays with its scratch
                e["t"] = int(e["lead"]["t"] + e["dt"]) % n
            else:
                e["t"] = int(min(n - 1, np.searchsorted(cdf, (e["t"] + 0.5) / n)))
            if e["kind"] != "line" or e["n"] <= 2 or n < 4 * OFF:
                out.append(e)
                continue
            left, t = int(e["n"]), e["t"]
            if self.tm.get("uneven"):                         # v1687: lines of one print are not equally deep
                e["amp"] *= float(np.clip(math.exp(rs.normal(-0.3, self.tm["uneven"])), 0.25, 1.2))
            while left > 0:                                   # the same line, the same place, a few frames at a time
                r = min(left, max(1, int(round(ON * math.exp(rs.normal(0, 0.7))))))
                out.append(dict(e, t=int(t) % n, n=r, place=e["seed"], since=int(t - e["t"])))     # v1687: since -- it comes back where it has drifted to
                left -= r
                t += r + max(2, int(round(OFF * math.exp(rs.normal(0, 0.8)) * back[int(t + r) % n])))
        self.events = out

    def _event(self, p, k, t, num, s, rng):
        e = {"p": p, "kind": k, "t": t, "light": tone(k, p["light"], self.blend), "flip": bool(rng.random() < 0.5), "seed": int(rng.integers(1 << 30)),
             "amp": num["strong"] * s * _num((p.get("pick") or {}).get("strong"), EACH["strong"], 1.0) * rng.uniform(0.85, 1.1),
             "x": rng.uniform(0.03, 0.97) * self.W, "y": rng.uniform(0.02, 0.98) * self.H}
        if k == "line":
            stay = float((p.get("time") or {}).get("frames", 12))
            e["n"] = max(1, int(round(min(stay, LONGEST) * num["stay"])))
        else:
            e["n"] = int(rng.integers(HOLD[k][0], HOLD[k][1] + 1))
            e["turn"] = float(rng.uniform(-TILT, TILT)) if k in ("scratch", "abrasion") else float(rng.uniform(0, 360))
            e["k"] = self.size * rng.uniform(0.85, 1.2)
        return e

    @staticmethod
    def _heading(p, flip):
        """the direction a stroke runs as it is laid down, degrees (0 = across the film), None for a mark with no path."""
        s = p["shape"]
        if s["form"] != "stroke":
            return None
        P = s["path"]
        a = math.degrees(math.atan2(P[-1][1] - P[0][1], P[-1][0] - P[0][0]))
        return (180.0 - a) if flip else a

    def _arrange(self, e, ps, num, s, rng):
        """v1646: where and how a mark of a made-fresh film lies (sizes of specks: 0.65 to 3 times, the median near 1). Debris gathers (a coarse field over the frame), specks
        come in sizes that fall off by a power, most scratches run the film's one main direction, and a scratch may
        bring a few companions beside it. Companions are extra marks: the eye reads a bundle as one event."""
        k = e["kind"]
        if k in ("dust", "dirt", "abrasion", "hair"):
            c = int(rng.choice(len(self._field), p=self._field))
            e["x"] = (c % 8 + rng.random()) / 8.0 * self.W
            e["y"] = (c // 8 + rng.random()) / 6.0 * self.H
        if k in ("dust", "dirt"):
            e["k"] = self.size * float(np.clip(0.65 * (1.0 - rng.random()) ** (-1.0 / SCENE_TAIL), 0.65, 3.0))
        if k != "scratch":
            return
        own = self._heading(e["p"], e["flip"])
        if own is not None and rng.random() < SCENE_MAIN:
            e["turn"] = self._main - own + float(rng.normal(0, 5.0))
        if own is None or rng.random() >= SCENE_BUNDLE:
            return
        d = math.radians(own + e["turn"])
        strokes = [q for q in ps if q["shape"]["form"] == "stroke"]
        for _ in range(int(rng.integers(2, 5))):
            q = strokes[int(rng.integers(len(strokes)))]
            c = self._event(q, k, int(e["t"] + rng.integers(0, 2)) % self.n, num, s, rng)
            a, b = rng.normal(0, 0.06 * self.W), rng.normal(0, 0.03 * self.W)
            c["x"] = e["x"] + a * math.cos(d) - b * math.sin(d)
            c["y"] = e["y"] + a * math.sin(d) + b * math.cos(d)
            c["turn"] = math.degrees(d) - self._heading(q, c["flip"]) + float(rng.normal(0, 3.0))
            c["bundle"], c["lead"], c["dt"] = True, e, int(c["t"] - e["t"])
            c["dy"] = (c["y"] - e["y"]) / float(self.W)         # v1709: its way off the scratch goes by the width
            self.events.append(c)

    def _line(self, out, e, i):
        PC = _mod("ph_film_pieces")
        if "shape" not in e:
            s = e["p"]["shape"]
            P = np.asarray(s["path"], np.float64)
            L, need = float(P[-1, 1] - P[0, 1]), self.H / float(self.W)
            rg = np.random.default_rng(e["seed"])
            if L < need * 1.02:                            # drawn out to the frame's height ...
                P = P * [1.0, need * 1.04 / max(L, 1e-6)]
                e["y0"] = 0.0
            else:                                          # ... or a stretch of the longer one
                e["y0"] = float(rg.uniform(-0.5, 0.5) * (L - need * 1.02))
            e["shape"], e["P"] = s, P
            ST = _mod("ph_film_strokes")                   # v1687: a straight line drifts slowly as the film runs past the
            if float(np.ptp(P[:, 0])) <= ST.STRAIGHT_MAX:  # point that cuts it -- one curve along the film, a frame shows a piece
                e["drift"] = [(float(rg.uniform(0.0008, 0.0024)), 2 * math.pi / float(rg.uniform(60, 220)), float(rg.uniform(0, 6.283))),
                              (float(rg.uniform(0.0002, 0.0006)), 2 * math.pi / float(rg.uniform(14, 40)), float(rg.uniform(0, 6.283)))]
        rf = np.random.default_rng([e["seed"], i])
        a = np.asarray(e["shape"]["a"], np.float64)
        a = np.roll(a, int(rf.integers(len(a)))) if e["n"] > 1 else a    # each frame is another piece of the film
        fade = min(1.0, (i + 1) / 2.0, (e["n"] - i) / 2.0) if e["n"] > 5 else 1.0
        P, move = e["P"], 0.0
        if "drift" in e:
            at = lambda u: sum(q * math.sin(w * u + h) for q, w, h in e["drift"])
            t = i + e.get("since", 0)
            move, lean = at(t + 0.5) - at(0.5), at(t + 1.0) - at(t)
            P = P + np.stack([lean * P[:, 1] * self.W / float(self.H), np.zeros(len(P))], 1)
        c = float(np.interp(-e["y0"], P[:, 1], P[:, 0]))
        piece = {"shape": {"form": "stroke", "path": P, "w": e["shape"]["w"], "a": np.clip(a * e["amp"] * fade * rf.uniform(0.85, 1.12), 0, 1)}}
        sg = -1.0 if e["flip"] else 1.0
        D = PC.draw(piece, self.W, e["x"] + move * self.W - sg * c * self.W + rf.normal(0, 0.0004 * self.W), self.H / 2.0 + e["y0"] * self.W, (self.H, self.W),
                    flip=e["flip"], line_width=self.line_width * self._size(e), floor=THIN_FLOOR)
        np.maximum(out, D, out=out)

    def _size(self, e):
        if "sz" in e:                                         # v1709: a mark set by hand brings its size
            return e["sz"]
        if self._sized == "made" and e["p"].get("set") != _mod("ph_film_synth").FRESH_SET:
            return 1.0
        return self._sz.get(e["kind"], 1.0)

    def _mark(self, out, e, i, key):
        PC = _mod("ph_film_pieces")
        if key not in self._made:
            if len(self._made) > 64:
                self._made.pop(next(iter(self._made)))
            self._made[key] = PC.draw(e["p"], self.W, size=e["k"] * self._size(e), angle=e["turn"], flip=e["flip"], floor=THIN_FLOOR, smooth=True)
        D = self._made[key]
        h, w = D.shape
        rf = np.random.default_rng([e["seed"], i])
        y0 = int(round(e["y"] - h / 2.0 + (rf.normal(0, 0.8) if i else 0)))
        x0 = int(round(e["x"] - w / 2.0 + (rf.normal(0, 0.8) if i else 0)))
        a, b, c, d = max(0, y0), min(self.H, y0 + h), max(0, x0), min(self.W, x0 + w)
        if a < b and c < d:
            np.maximum(out[a:b, c:d], np.clip(D[a - y0:b - y0, c - x0:d - x0] * e["amp"], 0, 1), out=out[a:b, c:d])

    def at(self, f):
        """the marks on frame f: [(index, event, its frame)]. A mark that runs over the end goes on at the start."""
        f %= self.n
        out = []
        for j, e in enumerate(self.events):
            i = (f - e["t"]) % self.n
            if i < min(e["n"], self.n) and _shows(e, f, i):     # v1703: a mark in a block shows inside it; v1709: a cut mark in its part
                out.append((j, e, i))
        return out

    def _floor(self, lt, dk, f):
        """v1668: the fine dust of this picture (see FLOORS) -- new in every picture, more of it where the reel is bad."""
        H, W = self.H, self.W
        o, s = self._olevel
        sw = float(self.swell[f % self.n]) if getattr(self, "swell", None) is not None else 1.0
        rs = np.random.default_rng([self._fseed, 1668, int(f) % self.n])
        for out, per in ((lt, self.floor[0]), (dk, self.floor[1])):
            n = int(rs.poisson(max(0.0, per * FLOOR_SEEN * o * sw * self._fdust[0])))
            if n < 1 or s * self._fdust[1] <= 0:
                continue
            c = rs.choice(len(self._field), n, p=self._field)
            xs, ys = (c % 8 + rs.random(n)) / 8.0 * W, (c // 8 + rs.random(n)) / 6.0 * H
            d = np.minimum(FLOOR_SIZE * (1.0 - rs.random(n)) ** (-1.0 / FLOOR_TAIL), FLOOR_MAX * min(1.0, math.sqrt(FLOOR_DENSE / max(per, 1.0)))) * W * self.size
            a = np.clip(FLOOR_AMP * s * min(self._fdust[1], 1.5) * np.exp(FLOOR_SPREAD * rs.normal(0, 1, n)), 0.0, 1.0)
            a = a * np.sqrt(FLOOR_SIZE * W * self.size / d)     # the larger a speck, the fainter (a flake lies less flat than a grain)
            lg = rs.random(n) < FLOOR_LONG
            ln = FLOOR_LEN * np.exp(FLOOR_LEN_SPREAD * rs.normal(0, 1, n)) * W
            th = np.radians(90.0 + rs.normal(0, FLOOR_TILT, n))
            ec = rs.uniform(0.6, 1.0, n)                    # a speck is seldom round
            for i in range(n):
                if lg[i]:                                   # a short thin stroke along the film
                    m = max(2, int(ln[i] / 0.7))
                    t = np.linspace(-0.5, 0.5, m)
                    px = np.rint(xs[i] + t * ln[i] * math.cos(th[i])).astype(np.int64)
                    py = np.rint(ys[i] + t * ln[i] * math.sin(th[i])).astype(np.int64)
                    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                    np.maximum.at(out, (py[ok], px[ok]), np.float32(a[i]) * (1.0 - (2.0 * np.abs(t[ok])) ** 4).astype(np.float32))
                    continue
                R = max(0.75, d[i] / 2.0)                   # a speck has an edge: flat inside, gone just outside its radius
                r = int(math.ceil((1.35 if d[i] <= FLOOR_SHAPED else 2.6) * R))
                x0, y0 = int(round(xs[i])), int(round(ys[i]))
                ax, ay, bx, by = max(0, x0 - r), max(0, y0 - r), min(W, x0 + r + 1), min(H, y0 + r + 1)
                if ax >= bx or ay >= by:
                    continue
                gx = np.arange(ax, bx, dtype=np.float32) - np.float32(xs[i])
                gy = (np.arange(ay, by, dtype=np.float32) - np.float32(ys[i])) * np.float32(ec[i])
                if d[i] > FLOOR_SHAPED:                     # v1669: a shape of its own; v1670: three kinds -- crumb, flake, fibre
                    rq = np.random.default_rng([self._fseed, 1669, int(f) % self.n, i])
                    kind = rq.random()
                    th0 = rq.uniform(0, math.pi)
                    c0, s0 = math.cos(th0), math.sin(th0)
                    if kind < FLOOR_KINDS[0]:               # a fibre: thin, long, bent once
                        fl = R * rq.uniform(2.5, 6.0)
                        r = int(math.ceil(fl + 2))
                        ax, ay, bx, by = max(0, x0 - r), max(0, y0 - r), min(W, x0 + r + 1), min(H, y0 + r + 1)
                        gx = np.arange(ax, bx, dtype=np.float32) - np.float32(xs[i])
                        gy = np.arange(ay, by, dtype=np.float32) - np.float32(ys[i])
                        bend = rq.normal(0, 0.6)
                        ex, ey = fl * math.cos(th0 + bend), fl * math.sin(th0 + bend)
                        GX, GY = gx[None, :], gy[:, None]
                        seg = lambda x1, y1, x2, y2: np.hypot(GX - (x1 + np.clip(((GX - x1) * (x2 - x1) + (GY - y1) * (y2 - y1)) / max((x2 - x1) ** 2 + (y2 - y1) ** 2, 1e-6), 0, 1) * (x2 - x1)),
                                                              GY - (y1 + np.clip(((GX - x1) * (x2 - x1) + (GY - y1) * (y2 - y1)) / max((x2 - x1) ** 2 + (y2 - y1) ** 2, 1e-6), 0, 1) * (y2 - y1)))
                        dd = np.minimum(seg(-fl * c0, -fl * s0, 0.0, 0.0), seg(0.0, 0.0, ex, ey))
                        blob = np.float32(0.8 * a[i]) * np.clip(1.1 - dd, 0.0, 1.0).astype(np.float32)
                    else:
                        flake = kind < FLOOR_KINDS[0] + FLOOR_KINDS[1]
                        lng = rq.uniform(1.3, 2.6) if flake else rq.uniform(1.0, 1.35)
                        u = (gx[None, :] * c0 + gy[:, None] * s0) / np.float32(lng)
                        v = (-gx[None, :] * s0 + gy[:, None] * c0) * np.float32(lng ** 0.5)
                        an = np.arctan2(v, u)
                        k = rq.uniform(0.14, 0.3, 4) if flake else rq.uniform(0.04, 0.14, 4)      # a flake is angular, a crumb nearly round
                        ph = rq.uniform(0, 6.283, 4)
                        Ra = R * (1.0 + k[0] * np.cos(2 * an + ph[0]) + k[1] * np.cos(3 * an + ph[1]) + k[2] * np.cos(4 * an + ph[2]) + 0.6 * k[3] * np.cos(6 * an + ph[3]))
                        q = (u * u + v * v) / np.maximum(Ra * Ra, 0.2).astype(np.float32)
                        blob = np.float32(a[i]) * np.exp(-q ** 3)
                else:
                    q = (gy[:, None] ** 2 + (gx[None, :] * np.float32(1.6 - ec[i])) ** 2) / np.float32(R * R)
                    blob = np.float32(a[i]) * np.exp(-q * q)
                np.maximum(out[ay:by, ax:bx], blob, out=out[ay:by, ax:bx])

    def layers(self, start=0, count=None, with_veil=False, show=None):
        """v1678, show: None = every mark, or a set of "group:kind" ("made:dust", "picked:hair" -- made: the generator's
        marks, picked: the library's) -- only those are DRAWN. The plan is the whole film's: what is shown is exactly
        its share of the full picture (the film monitor's eye)."""
        made = _mod("ph_film_synth").FRESH_SET
        for f in range(start, start + (self.n - start if count is None else count)):
            lt, dk = np.zeros((self.H, self.W), np.float32), np.zeros((self.H, self.W), np.float32)
            if self.floor and (show is None or "made:dust" in show):
                self._floor(lt, dk, f)
            for j, e, i in self.at(f):
                if show is not None and ("made:" if e["p"].get("set") == made else "picked:") + e["kind"] not in show:
                    continue
                o = lt if e["light"] else dk
                if e["kind"] == "line":
                    self._line(o, e, i)
                else:
                    self._mark(o, e, i, j)
            yield lt, dk


def _vary_world(bank, seed, make):
    """v1691: the World of a varied bank: the plans of the two posts around the run's seed, slot by slot, and every mark
    shifted a little (a running line keeps to its place: all its pieces shift alike)."""
    p = _posts(bank, seed)
    if p is None:
        return make(seed)
    v, FX = bank["recipe"]["vary"], _mod("ph_fx_core")
    a, b = make(p[0]), make(p[1])
    base, moves, over = int(seed) & 0x7FFFFFFF, {}, {}
    out = []
    for wd, new in ((a, False), (b, True)):
        for e in wd.events:
            sl = e["slot"]
            if sl not in over:
                over[sl] = _turns(p[3], sl, p[2])
                q = 20000 + 4 * (sl[0] * 100003 + sl[1])
                moves[sl] = [v["amount"] * s * FX.vary_walk(v["seed"], base, q + i) for i, s in enumerate(VARY_SHIFT.values())]
            if over[sl] is not new:
                continue
            m = moves[sl]
            e["x"] += m[0] * wd.W
            if e["kind"] != "line":
                e["y"] += m[1] * wd.H
                e["turn"] += m[3]
            if "win" not in e:                             # v1700: a mark in a block on the timeline keeps its time
                e["t"] = int(e["t"] + round(m[2])) % wd.n
            out.append(e)
    wd = b if p[2] >= 0.5 else a
    wd.events = sorted(out, key=lambda e: e["t"])
    return wd


def main_of(v):
    """v1694: the film's main scratch direction, degrees off the film's run (0 along it, 90 across); None: by the seed."""
    try:
        return None if v is None or isinstance(v, bool) else float(v) % 180.0
    except Exception:
        return None


def _pieces_by_hand(bank, marks):
    """v1709: the pieces a list of marks set by hand names -> {name as text: piece}. The bank's own stock first (no work),
    then made again by the generator from their names, or looked up in the library."""
    r = bank.get("recipe") or {}
    SY, LB = _mod("ph_film_synth"), _mod("ph_film_library")
    want = {}
    for ms in marks.values():
        for m in ms:
            if "p" in m:
                want[json.dumps(m["p"], sort_keys=True)] = m["p"]
    have = {}
    for p in bank.get("pieces") or ():
        nm = json.dumps(piece_name(p, r), sort_keys=True)
        if nm in want:
            have[nm] = p
    for nm, q in want.items():
        if nm in have:
            continue
        try:
            got = SY.picked([q])[0] if "s" in q else [p for _, p in LB.resolve([{"set": str(q.get("set", "")), "id": str(q.get("id", ""))}])[0]]
        except Exception as e:
            got = []
            print("[Polyhedron] a mark set by hand: its piece cannot be made (%s)" % e)
        if got:
            have[nm] = got[0]
    return have


def piece_name(p, recipe):
    """v1709: what a mark set by hand keeps of its piece: the generator's name for a made one, set and id for a picked one."""
    SY = _mod("ph_film_synth")
    if p.get("set") != SY.FRESH_SET:
        return {"set": p.get("set", ""), "id": p["id"]}
    r = recipe or {}
    sd = [int(v) for v in p["source"]["seed"]]
    for q in r.get("made") or ():                           # picked by hand in the Defect Generator: under the name they were picked by
        if q["k"] == p["type"] and q["s"] == sd[0] and q["t"] == sd[2]:
            return dict(q)
    sh = (r.get("own") or {}).get("shape") or r.get("shape") or {}
    return SY.ref_of(p, r.get("cap"), (sh.get(p["type"]) or {}).get("no"))


def _lay_by_hand(wd, bank, marks, damage, span):
    """v1709: the tracks set by hand, laid into the finished plan: what the plan shows of them in the clip goes, the
    marks as written come. The sliders stay in hand: a kind's strength, its size and the damage scale them (the damage
    no longer how many there are); a kind or a source switched off is off."""
    r = bank.get("recipe") or {}
    marks = {k: v for k, v in marks.items() if k in KINDS}
    if not marks:
        return wd
    for i, e in enumerate(wd.events):                       # the plan's marks keep their numbers: a mark chosen on another track stays the one chosen
        e["no"] = i
    wd.events = [e for e in wd.events if e["kind"] not in marks or not _seen_in(e, wd.n, span)]
    own = r.get("own") or r
    kinds, sz, s = kinds_of(own.get("kinds")), {k: float(v.get("size", 1.0)) for k, v in shape_of(own.get("shape")).items()}, level(damage)[1]
    pcs = _pieces_by_hand(bank, marks)
    fresh, play = _mod("ph_film_synth").FRESH_SET, r.get("play") or ""
    for k, ms in marks.items():
        st = kinds[k]["strong"] * s
        if k in (r.get("off") or ()) or st <= 0 or kinds[k]["often"] <= 0:
            continue
        for i, m in enumerate(ms):
            p = pcs.get(json.dumps(m["p"], sort_keys=True))
            if p is None or (play == "made" and p.get("set") != fresh) or (play == "picked" and p.get("set") == fresh):
                continue
            e = {"p": p, "kind": k, "t": int(round(float(m["t"]) * span)) % wd.n, "n": int(m["n"]), "light": tone(k, p["light"], wd.blend), "flip": bool(m.get("flip")),
                 "seed": int(m["q"]), "amp": float(m["a"]) * st * float(np.clip(_num(m.get("g"), MARK_GAIN, 1.0), *MARK_GAIN)),
                 "x": float(m["x"]) * wd.W, "y": float(m["y"]) * wd.H + float(m.get("d", 0.0)) * wd.W, "turn": float(m["turn"]), "k": float(m["k"]) * wd.size,
                 "sz": float(m.get("z", 1.0)) * (1.0 if (wd._sized == "made" and p.get("set") != fresh) else sz.get(k, 1.0)), "mk": i, "slot": (99, i)}
            if m.get("since"):
                e["since"] = int(m["since"])
            if isinstance(m.get("c"), list) and len(m["c"]) == 2:
                e["cut"] = (int(m["c"][0]), int(m["c"][1]))
            wd.events.append(e)
    wd._made = {}
    return wd


def freeze(bank, seed, track, loop_frames=0, damage=1.0, w=640, h=480, size=1.0, line_width=1.0, blend=AS_FOUND):
    """v1709: a track written down as the film plans it now -> (marks, ids): the marks for the recipe's "marks", and for
    each the number timeline() gives it (a track set by hand already: as it is). The film with them is the film without."""
    r = bank.get("recipe") or {}
    n = int(loop_frames) if int(loop_frames) > 0 else HORIZON
    span = clip_of(r, n)
    if track not in TRACKS:
        raise ValueError("no such track: %s" % track)
    if track in (r.get("marks") or {}):
        ms = [json.loads(json.dumps(m)) for m in r["marks"][track]]
        return ms, [MARK_ID + i for i in range(len(ms))]
    R9 = float                                              # in full: rounded to 9 places the film was off by 2e-7
    when = lambda e: round((int(e["t"]) if int(e["t"]) < span else int(e["t"]) - n) / float(span), 7)
    ms, ids = [], []
    if track not in KINDS:
        eps = (leaks if track == "leak" else slips)(bank, damage, seed, loop_frames)[0]
        for i, e in enumerate(eps):
            if _seen_in(e, n, span):
                ms.append({"t": when(e), "n": int(e["n"]), "e": {k: v for k, v in e.items() if k not in ("t", "n", "mk", "block")}})
                ids.append(i)
        return ms, ids
    if not bank.get("pieces") or float(damage) <= 0:
        return ms, ids
    wd = world(bank, n, seed, w, h, damage, size, line_width, blend)
    own = r.get("own") or r
    st = kinds_of(own.get("kinds"))[track]["strong"] * level(damage)[1]
    base = {k: float(v.get("size", 1.0)) for k, v in shape_of(own.get("shape")).items()}.get(track, 1.0)
    fresh = _mod("ph_film_synth").FRESH_SET
    for i, e in enumerate(wd.events):
        if e["kind"] != track:
            continue
        fr = _seen_in(e, n, span)
        if not fr or st <= 0:
            continue
        d = float(e.get("dy", 0.0))
        m = {"t": when(e), "n": int(e["n"]), "x": R9(e["x"] / wd.W), "y": R9((e["y"] - d * wd.W) / wd.H), "a": R9(e["amp"] / st), "q": int(e["seed"]),
             "turn": R9(e.get("turn", 0.0)), "k": R9(e.get("k", wd.size) / wd.size), "p": piece_name(e["p"], r)}
        if d:
            m["d"] = R9(d)
        if e["flip"]:
            m["flip"] = 1
        if e.get("since"):
            m["since"] = int(e["since"])
        z = wd._size(e) / (1.0 if (wd._sized == "made" and e["p"].get("set") != fresh) else base)
        if abs(z - 1.0) > 1e-9:
            m["z"] = R9(z)
        whole = [i_ for i_ in range(min(int(e["n"]), n)) if (int(e["t"]) + i_) % n < span]
        for a, b in [(None, None)] if fr == whole else _runs(fr):
            ms.append(m if a is None else dict(m, c=[int(a), int(b)]))
            ids.append(e.get("no", i))
    return ms, ids


def edit(bank, seed, track, op, ids=(), by=0, value=1.0, at=0, loop_frames=0, damage=1.0, w=640, h=480, size=1.0, line_width=1.0, blend=AS_FOUND):
    """v1709: one step of setting marks by hand -> {"marks": the track's new list, "ids": the numbers of the marks it was
    done to (as timeline() will give them), "view": the track as timeline()'s marks}. The first step on a track freezes it.
    op: "freeze" (nothing else) | "move" (ids, by: frames) | "drop" (ids) | "gain" (ids, value: strength, 1 = as it was)
      | "length" (ids, value: frames) | "add" (at: the frame it begins on; its look is drawn from the track's stock)."""
    r = bank.get("recipe") or {}
    n = int(loop_frames) if int(loop_frames) > 0 else HORIZON
    span = clip_of(r, n)
    args = dict(loop_frames=loop_frames, damage=damage, w=w, h=h, size=size, line_width=line_width, blend=blend)
    ms, was = freeze(bank, seed, track, **args)
    ids = {int(i) for i in ids}
    on = [i for i, q in enumerate(was) if q in ids]
    first = lambda m: int(round(float(m["t"]) * span)) + (m["c"][0] if m.get("c") else 0)
    last = lambda m: int(round(float(m["t"]) * span)) + (m["c"][1] if m.get("c") else int(m["n"]))
    if op in ("move", "drop", "gain", "length") and not on:
        raise ValueError("these marks lie after the clip's end (it has %d frames): they are not in the film that is saved" % span)
    if op == "move":                                        # together, and never out of the clip: one frame of each stays in it
        by = int(by)
        by = min(by, min(span - 1 - first(ms[i]) for i in on)) if by > 0 else max(by, max(1 - last(ms[i]) for i in on))
        for i in on:
            ms[i]["t"] = round((int(round(float(ms[i]["t"]) * span)) + by) / float(span), 7)
    elif op == "drop":
        ms, on = [m for i, m in enumerate(ms) if i not in on], []
    elif op == "gain":
        for i in on:
            ms[i]["g"] = round(float(np.clip(float(value), *MARK_GAIN)), 3)
            if ms[i]["g"] == 1.0:
                del ms[i]["g"]
    elif op == "length":
        for i in on:
            a = first(ms[i])
            ms[i]["n"] = int(np.clip(int(value), 1, n))
            if ms[i].pop("c", None):                        # a cut mark given a length of its own is whole again, from where it showed
                ms[i]["t"] = round(a / float(span), 7)
    elif op == "add":
        if not 0 <= int(at) < span:                         # v1710: said, not quietly put on the last frame
            raise ValueError("the picture shown lies after the clip's end (it has %d frames)" % span)
        ms.append(_from_stock(bank, seed, track, int(np.clip(int(at), 0, span - 1)), span, len(ms), args))
        on = [len(ms) - 1]
    elif op != "freeze":
        raise ValueError("no such step: %s" % op)
    b = dict(bank, recipe=dict(r, marks=dict(r.get("marks") or {}, **{track: ms}), clip=span))
    return {"marks": ms, "ids": [MARK_ID + i for i in on], "view": timeline(b, seed, n if int(loop_frames) > 0 else min(n, max(span, 1)), **args)["marks"][track], "clip": span}


def _from_stock(bank, seed, track, at, span, no, args):
    """v1709: a new mark for a track: one of the marks the recipe itself would lay (so made and picked ones come as they
    are mixed in the film), the running number and the frame say which."""
    r = {k: v for k, v in (bank.get("recipe") or {}).items() if k not in ("marks", "timeline", "vary")}
    r.update((bank.get("recipe") or {}).get("own") or {})
    r.pop("own", None)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 1709, TRACKS.index(track), int(no), int(at)])
    t = round(at / float(span), 7)
    if track not in KINDS:
        pool = (_mod("ph_film_leak") if track == "leak" else _mod("ph_film_slip")).plan(HORIZON, seed, TL_POOL)
        e = pool[int(rng.integers(len(pool)))]
        return {"t": t, "n": max(1, min(int(e["n"]), span)), "e": {k: v for k, v in e.items() if k not in ("t", "n")}}
    kinds = kinds_of(r.get("kinds"))
    if track in (r.get("off") or ()) or not any(p["type"] == track for p in bank.get("pieces") or ()):
        raise ValueError("the film has no marks of this kind (switched off, or none in its sources)")
    if kinds[track]["often"] * level(args["damage"])[0] * HORIZON / float(PER) < 24:      # a rare kind: enough of them to choose from
        kinds[track]["often"] = 24.0 * PER / HORIZON / max(level(args["damage"])[0], 1e-6)
    if kinds[track]["strong"] <= 0:
        raise ValueError("this kind's strength is 0")
    b = dict(bank, recipe=dict(r, kinds=kinds, clip=HORIZON))
    ms, _ = freeze(b, seed, track, **dict(args, loop_frames=0))
    ms = [m for m in ms if "d" not in m] or ms
    if not ms:
        raise ValueError("the film has no marks of this kind")
    m = dict(ms[int(rng.integers(len(ms)))], t=t)
    for k in ("since", "c"):
        m.pop(k, None)
    return m


def world(bank, n, seed, w, h, damage=1.0, size=1.0, line_width=1.0, blend=AS_FOUND):
    """the World of a bank of picked defects, kept while nothing changes."""
    scene = bool((bank.get("recipe") or {}).get("scene"))    # v1646: set for recipes made fresh
    time = (bank.get("recipe") or {}).get("time") or "episodes"   # v1648: a made-fresh film's time ("even": as v1647)
    floor = floor_of(bank.get("recipe")) if scene else None    # v1668: the fine dust on every picture
    r_ = bank.get("recipe") or {}
    key = hashlib.sha1(json.dumps([[(p["id"], p.get("pick")) for p in bank["pieces"]], (bank.get("recipe") or {}).get("kinds"), int(n), int(seed),
                                   int(w), int(h), round(float(damage), 4), round(float(size), 4), round(float(line_width), 4), str(blend),
                                   (bank.get("recipe") or {}).get("shape") or {}] + ([["main", (bank.get("recipe") or {})["main"]]] if (bank.get("recipe") or {}).get("main") is not None else []) + ([(bank.get("recipe") or {})["vary"]] if (bank.get("recipe") or {}).get("vary") else []) + ([(bank.get("recipe") or {})["sized"]] if (bank.get("recipe") or {}).get("sized") else []) + ([["timeline", {k: v for k, v in (bank.get("recipe") or {})["timeline"].items() if k in KINDS}, clip_of(bank.get("recipe"), n)]] if any(k in ((bank.get("recipe") or {}).get("timeline") or {}) for k in KINDS) else []) + ([["marks", r_["marks"], clip_of(r_, n), r_.get("own"), r_.get("off"), r_.get("play")]] if any(k in (r_.get("marks") or {}) for k in KINDS) else [])
                                  + ([True, time] + ([TIMINGS[time]] if time in TIMINGS and time != "episodes" else []) + ([list(floor)] if floor else []) if scene else []), sort_keys=True).encode("utf-8")).hexdigest()
    if key not in _worlds:
        while len(_worlds) > 2:
            _worlds.pop(next(iter(_worlds)))
        _worlds[key] = _vary_world(bank, seed, lambda s: World(bank["pieces"], (bank.get("recipe") or {}).get("kinds"), n, s, w, h, damage, size,
                                                               line_width, blend, scene, time, floor, (bank.get("recipe") or {}).get("shape"), (bank.get("recipe") or {}).get("sized"), (bank.get("recipe") or {}).get("main"),
                                                               (bank.get("recipe") or {}).get("timeline"), clip_of(bank.get("recipe"), n)))
        if r_.get("marks"):                                   # v1709: after the variation -- marks set by hand do not vary
            _lay_by_hand(_worlds[key], bank, r_["marks"], damage, clip_of(r_, n))
    return _worlds[key]


def lay(x, bank, seed, frame, loop_frames=0, damage=1.0, size=1.0, line_width=1.0, blend=AS_FOUND, show=None):
    """one frame (H, W, 3) 0..1 with the recipe's damage on it (show: see World.layers)."""
    if float(damage) <= 0 or not bank.get("pieces"):
        return x
    H, W = x.shape[:2]
    n = int(loop_frames) if int(loop_frames) > 0 else HORIZON
    lt, dk = next(world(bank, n, seed, W, H, damage, size, line_width, blend).layers(int(frame) % n, 1, show=show))
    lt = lt[..., None]
    if x.ndim == 3 and x.shape[-1] >= 3 and _mod("ph_film_leak").is_colour(x, (bank.get("recipe") or {}).get("film", "auto")):
        lt = lt * light_tint(x)                             # v1663: on colour film a light mark takes some of the picture's colour
    return np.clip((1.0 - (1.0 - x) * (1.0 - lt)) * (1.0 - dk[..., None]), 0.0, 1.0).astype(np.float32)


# v1678: the whole of a recipe on one frame, in the run's order -- what FX Film lays (marks, light on the film, the film
# slipping, the film shown on a wall, the window), as ONE call for the film monitor. guard test_v1678 holds it equal to
# FX Film's own chain. view = what is LOOKED AT; the recipe and its plan are untouched.
PARTS = ("leak", "slip", "screen", "window")
GROUPS = ("made", "picked")
MARKS = tuple("%s:%s" % (g, k) for g in GROUPS for k in KINDS)


def view_of(v):
    """the monitor's view -> None (everything), or {"marks": set of "group:kind", "parts": set} held to what there is."""
    if not isinstance(v, dict):
        return None
    pick = lambda key, all_: set(all_) if not isinstance(v.get(key), (list, tuple)) else {str(x) for x in v[key]} & set(all_)
    o = {"marks": pick("marks", MARKS), "parts": pick("parts", PARTS)}
    return None if (o["marks"] == set(MARKS) and o["parts"] == set(PARTS)) else o


def frame(x, bank, seed, frame, loop_frames=0, damage=1.0, size=1.0, line_width=1.0, blend=AS_FOUND, gate=1.0, shot=None, view=None, other=None):
    """one frame (H, W, 3) 0..1 as the run shows a recipe on it. frame = the picture the film holds (hold() of the
    cadence), shot = the frame the camera took (the beat of a film shown on a wall; default: frame).
    other (v1682): picture number -> its (H, W, 3), for the frames that hold two pictures (taken()); without it one."""
    v = view_of(view)
    on = lambda part: v is None or part in v["parts"]

    def film(x, f):                                        # the film itself: marks, light on it, the film slipping
        y = lay(np.asarray(x, np.float32), bank, seed, f, loop_frames, damage, size, line_width, blend,
                show=None if v is None or v["marks"] == set(MARKS) else v["marks"])
        if on("leak"):
            y = light(y, bank, damage, seed, f, loop_frames)
        if on("slip"):
            y = slip(y, bank, damage, seed, f, loop_frames)
        return y
    two = taken(bank, damage, shot)[1:] if shot is not None and other is not None and on("screen") else []
    y = film(x, frame)
    if two:
        y = both([(y, 1.0 - two[0][1]), (film(other(two[0][0]), two[0][0]), two[0][1])])
    if on("screen"):
        y = screen(y, bank, damage, seed, frame if shot is None else shot, loop_frames)
    if on("window"):
        y = window(y, bank, gate, seed, frame, loop_frames, damage)
    return y


# v1698 (defect timeline, stage T0 -- look at it): WHEN each kind of mark, the light leaks and the slips come over the
# frames of a clip. Read from the plans the run draws from (World.events, leaks(), slips()) -- nothing is planned here,
# so the timeline shows the film as it runs. guard test_v1698 holds the counts equal to World.at().
def timeline(bank, seed, total, loop_frames=0, damage=1.0, w=640, h=480, size=1.0, line_width=1.0, blend=AS_FOUND):
    """the first `total` frames of the film -> {"n": frames planned (then the film repeats), "total", "time": the timing
    recipe, "tracks": {track: {"count": [per frame: marks on it], "strong": [per frame: their strength summed], "made":
    [per frame: how many of them the Defect Generator made -- the others are picked defects of a Defect Bank]}},
    "blocks": {"leak": [[start, frames, peak]], "slip": [[start, frames, by, hop 0/1]]} (the episodes that touch the
    stretch, start may lie before it or run over the loop's end), "reel": [per frame: the reel's wear, 1 = its mean] or
    None (a film without episodes), "floor": fine dust lies on every picture, "set": the blocks set on the timeline ({} = none,
    v1700), "clip": the frames their shares mean, "marks": {track: [[id, first frame, frames, strength, made 0/1]]} (v1707:
    every mark by itself (v1709: id MARK_ID + its place in the list where it is set by hand; "hand": the tracks that are), as far as it shows in the stretch, sorted by its first frame; id: its number in the film's plan --
    a mark that runs over the loop's end comes as two stretches of one id; the counts above are these marks summed)}."""
    r = bank.get("recipe") or {}
    n = int(loop_frames) if int(loop_frames) > 0 else HORIZON
    total = int(min(max(int(total), 1), n))
    tracks = {k: {"count": [0] * total, "strong": [0.0] * total, "made": [0] * total} for k in TRACKS}     # v1703: made -- of the count, the Defect Generator's marks (the rest are picked ones)
    fresh = _mod("ph_film_synth").FRESH_SET
    blocks = {"leak": [], "slip": []}
    marks = {k: [] for k in TRACKS}                         # v1707: every mark by itself
    reel, floor = None, False
    if bank.get("pieces") and float(damage) > 0:
        wd = world(bank, n, seed, w, h, damage, size, line_width, blend)
        for ei, e in enumerate(wd.events):
            tr = tracks[e["kind"]]
            made = 1 if e["p"].get("set") == fresh else 0
            seen = []
            for i in range(min(int(e["n"]), wd.n)):
                f = (int(e["t"]) + i) % wd.n
                if f < total and _shows(e, f, i):
                    tr["count"][f] += 1
                    tr["strong"][f] += float(e["amp"])
                    tr["made"][f] += made
                    seen.append(f)
            ei = MARK_ID + e["mk"] if "mk" in e else e.get("no", ei)           # v1709: set by hand
            marks[e["kind"]].extend([ei, a, b - a, round(float(e["amp"]), 3), made] for a, b in _runs(seen))
        sw = getattr(wd, "swell", None)
        reel = [round(float(v), 3) for v in sw[:total]] if sw is not None else None
        floor = bool(wd.floor)
    for name, eps in (("leak", leaks(bank, damage, seed, loop_frames)[0]), ("slip", slips(bank, damage, seed, loop_frames)[0])):
        tr = tracks[name]
        for ei, e in enumerate(eps):
            much = float(e.get("peak", 1.0)) if name == "leak" else abs(float(e.get("by", 0.0)))
            hit, seen = False, []
            for i in range(min(int(e["n"]), n)):
                f = (int(e["t"]) + i) % n
                if f < total:
                    tr["count"][f] += 1
                    tr["strong"][f] += much
                    hit = True
                    seen.append(f)
            marks[name].extend([MARK_ID + e["mk"] if "mk" in e else ei, a, b - a, round(much, 3), 0] for a, b in _runs(seen))
            if hit:
                blocks[name].append([int(e["t"]), int(e["n"]), round(much, 3)] + ([int(bool(e.get("hop")))] if name == "slip" else []))
    for tr in tracks.values():
        tr["strong"] = [round(v, 3) for v in tr["strong"]]
    for k in marks:
        marks[k].sort(key=lambda m: (m[1], m[0]))
    return {"n": n, "total": total, "time": r.get("time") or ("episodes" if r.get("scene") else "even"), "tracks": tracks, "blocks": blocks, "marks": marks,
            "reel": reel, "floor": floor, "set": r.get("timeline") or {}, "clip": clip_of(r, n), "hand": [k for k in TRACKS if k in (r.get("marks") or {})]}


def _runs(frames):
    """sorted stretches [first, after the last) of a list of frames"""
    out = []
    for f in sorted(frames):
        if out and out[-1][1] == f:
            out[-1][1] = f + 1
        else:
            out.append([f, f + 1])
    return out


def marks_text(tl, fps=24):
    """v1707: the single marks of a timeline as lines of text, a track after the other"""
    out = []
    for k in TRACKS:
        ms = tl["marks"][k]
        out.append("%s: %d mark(s)" % (k, len(ms)))
        out.extend("  #%-4d frame %4d..%-4d (%6.2f s, %d frame(s))  strength %.3f%s" % (m[0], m[1] + 1, m[1] + m[2], m[1] / float(fps), m[2], m[3],
                                                                                    "" if k in ("leak", "slip") else ("  made" if m[4] else "  picked")) for m in ms)
    return out


def timeline_text(tl, cols=96):
    """a timeline as lines of text, one a track: ' ' nothing, '.' one mark, ':' two or three, '#' more (the most of each column)."""
    t = tl["total"]
    cols = int(min(max(int(cols), 8), t))
    out = ["%d of %d frames planned, timing '%s'%s" % (t, tl["n"], tl["time"], ", fine dust on every picture" if tl["floor"] else "")]
    if tl.get("set"):                                       # v1700
        out[0] += "; blocks set on: %s (shares of a clip of %d frames)" % (", ".join("%s %d" % (k, len(v)) for k, v in tl["set"].items()), tl["clip"])
    if tl.get("hand"):                                      # v1709
        out[0] += "; set by hand: %s" % ", ".join(tl["hand"])
    for k in TRACKS:
        c = tl["tracks"][k]["count"]
        row = "".join(" .::#"[min(4, max(c[j * t // cols:max(j * t // cols + 1, (j + 1) * t // cols)]))] for j in range(cols))
        out.append("%-9s|%s| %d frame(s)" % (k, row, sum(1 for v in c if v)))
    return out


# v1663 (line F, stage F3), measured on colour overlay clips: a light mark on colour film is not white -- it has the
# colour of the ground, mixed toward white (its saturation 0.65 to 0.88 of the ground's on three clips, 0.74 in the
# mean). White marks of ours read 0.62 on the same measure, LIGHT_TINT 0.4 reads 0.74. Dark marks need nothing: they
# darken the picture in its own hue, as measured.
LIGHT_TINT = 0.4


def light_tint(x):
    """what a light mark's light is multiplied by, per pixel and channel: white, pulled toward the picture's own
    colour at full value by LIGHT_TINT (a grey or black pixel: white)."""
    m = x[..., :3].max(-1, keepdims=True)
    hue = np.where(m > 1e-4, x[..., :3] / np.maximum(m, 1e-4), 1.0)
    return (1.0 - LIGHT_TINT * (1.0 - hue)).astype(np.float32)


_PREVIEW = {}


def _switches(bank):
    """v1677: everything of a bank that the sheets after the marks are drawn from (leaks, window, slips, the wall) --
    part of the preview's key, so a switch changed in the browser draws a new sheet."""
    r = {k: v for k, v in (bank.get("recipe") or {}).items() if k not in ("name", "fresh_text")}
    return hashlib.sha1(json.dumps([r, [g.get("made") for g in (bank.get("gates") or [])]], sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _screen_info(bank, damage, seed, loop_frames, frames, gs, w=4, h=3):
    """v1673: what the pane needs to show a film on a wall as the run does (None: not shown)."""
    much = screen_much(bank, damage)
    if much <= 0.0:
        return None
    SC = _mod("ph_film_screen")
    return {"much": round(much, 4), "black": list(SC.BLACK), "white": list(SC.WHITE),
            "beat": [round(SC.factor(seed, k, loop_frames, much), 5) for k in range(int(frames))],
            "stray": round(SC.STRAY * much, 5), "floor": round(SC.STRAY_FLOOR * much, 5), "tint": list(SC.STRAY_TINT), "tone": _mod("ph_film_gate").tone_of(gs[0]["made"]) if gs else 0.0,
            "spot": SC.spot(seed, w / float(h)) if lamp_on(bank) else None}


def preview_png(bank, seed, w, h, damage=1.0, size=1.0, line_width=1.0, loop_frames=0, frames=121, cols=11, blend=AS_FOUND, extra=False):
    """the first frames of the damage as one PNG for FX Film's pane: red = light marks, green = dark ones.
    v1662: a third sheet below, red = the light leaks as they come on colour film (flashes, glow).
    v1655, extra=True: a second sheet below the first, as high -- red = the light leaks (white light, 0..1), green =
    the frame window at gate 1 (what the picture is multiplied by; 255 = no window there). Returned then as
    (png, cols, frames, info): info = {"leak": bool, "tone": the recipe's colour, "window": bool, "slip": [shift per
    frame in frame pitches, or None], "line", "line_tone"} -- the pane lays marks, light, slip, window in the run's order."""
    import io
    from PIL import Image
    n = int(loop_frames) if int(loop_frames) > 0 else HORIZON
    frames = min(frames, n)
    wd = world(bank, n, seed, w, h, damage, size, line_width, blend)
    key = (id(wd), frames, bool(extra), round(float(damage), 4), int(seed), _switches(bank))
    if key not in _PREVIEW:
        rows = (frames + cols - 1) // cols
        sheet = np.zeros(((3 if extra else 1) * rows * h, cols * w, 3), np.uint8)   # v1662: a third sheet -- the leaks as on colour film
        for k, (lt, dk) in enumerate(wd.layers(0, frames)):
            y, x = (k // cols) * h, (k % cols) * w
            sheet[y:y + h, x:x + w, 0] = (np.clip(lt, 0, 1) * 255 + 0.5).astype(np.uint8)
            sheet[y:y + h, x:x + w, 1] = (np.clip(dk, 0, 1) * 255 + 0.5).astype(np.uint8)
        info = None
        if extra:
            SL = _mod("ph_film_slip")
            eps, nl = leaks(bank, damage, seed, loop_frames)[:2]
            sps, ns = slips(bank, damage, seed, loop_frames)
            gs = [g for g in (bank.get("gates") or []) if g.get("made")]
            black = np.zeros((h, w, 3), np.float32)
            LK = _mod("ph_film_leak")
            shifts = []
            how = (bank.get("recipe") or {}).get("leak_as", "auto")   # v1666: as the run lays it
            st0 = picture_start(bank) if how == "standing glow" else 0.0
            lit = bool(eps) or how == "standing glow"
            for k in range(frames):
                y, x = rows * h + (k // cols) * h, (k % cols) * w
                if lit:
                    sheet[y:y + h, x:x + w, 0] = (np.clip(LK.lay(black, eps, k % nl, nl, 1.0, "white", "auto", how, seed, st0)[..., 0], 0, 1) * 255 + 0.5).astype(np.uint8)
                    sheet[y + rows * h:y + rows * h + h, x:x + w, 0] = (np.clip(LK.lay(black, eps, k % nl, nl, 1.0, "white", "colour", how, seed, st0)[..., 0], 0, 1) * 255 + 0.5).astype(np.uint8)
                s = sp = None                                  # v1672: s = how far the perforation stands off, sp = the picture (not in a hop)
                for ep in sps:
                    s = SL.shift(ep, k % ns, ns)
                    if s is not None:
                        sp = None if ep.get("hop") else s
                        break
                if gs:                                         # v1657: green = the window on white, blue = light through the perforation
                    GT = _mod("ph_film_gate")
                    dx, dy = GT.stand(gs[0]["made"], k, seed, loop_frames)
                    m0 = GT.seen_at(gs[0]["made"], w, h, dx, dy)
                    if gs[0]["made"].get("perf"):              # v1669: green = what the picture keeps, blue = the light laid on (hole, halo, rim), as the run lays them
                        pl = GT.perf_look(gs[0]["made"], w, h, dx, dy, seed, k, loop_frames, 0.0 if s is None else -float(s) * (1.0 + SL.LINE))
                        gl = pl["level"] * pl["glow"]
                        sheet[y:y + h, x:x + w, 2] = (np.clip((gl * (1.0 - pl["hole"]) + pl["hole"] * pl["level"]) * (1.0 - pl["dark"]), 0, 1) * 255 + 0.5).astype(np.uint8)
                        m0 = m0 * (1.0 - gl) * (1.0 - pl["hole"]) * (1.0 - pl["dark"])
                    sheet[y:y + h, x:x + w, 1] = (np.clip(m0, 0, 1) * 255 + 0.5).astype(np.uint8)
                else:
                    sheet[y:y + h, x:x + w, 1] = 255
                shifts.append(None if sp is None else round(float(sp), 5))
            info = {"leak": lit, "tone": (bank.get("recipe") or {}).get("leak_tone", "auto"), "window": bool(gs),
                    "slip": shifts if any(v is not None for v in shifts) else [], "line": SL.LINE, "line_tone": SL.LINE_TONE,
                    "perf": float(gs[0]["made"]["perf"]["light"]) if gs and gs[0]["made"].get("perf") else 0.0, "perf_add": True,   # v1669: blue is light to add
                    "screen": _screen_info(bank, damage, seed, loop_frames, frames, gs, w, h),   # v1673
                    "cadence": (bank.get("recipe") or {}).get("cadence"),   # v1677: the pane holds the pictures as the run does
                    "grey": LK.GREY, "tones": LK.TONES, "film": (bank.get("recipe") or {}).get("film", "auto"), "on_colour": LK.ON_COLOUR,
                    "light_tint": LIGHT_TINT, "one_colour": how == "standing glow",   # v1667: a standing glow has the tone's colour at its peak
                    "stand": {t: [round(float(v), 3) for v in LK.stand_colour(t)] for t in LK.RAMPS},
                    "ramps": {t: [[round(float(v), 3) for v in c] for c in LK.ramp_lut(t, 33)] for t in LK.RAMPS
                              if t == ((bank.get("recipe") or {}).get("leak_tone", "auto") if (bank.get("recipe") or {}).get("leak_tone", "auto") in LK.RAMPS else LK.ON_COLOUR)}}   # v1662: the one run of colours this film can take
            if gs and _mod("ph_film_gate").fits(gs[0]["made"]):   # v1696: a projected window -- the box the whole picture is laid into, a frame (shares)
                GF = _mod("ph_film_gate")
                info["fit"] = [[round(float(v) / d, 6) for v, d in zip(GF.box(gs[0]["made"], w, h, *GF.stand(gs[0]["made"], k, seed, loop_frames)), (w, h, w, h))] for k in range(frames)]
        b = io.BytesIO()
        Image.fromarray(sheet).save(b, "PNG")
        _PREVIEW.clear()
        _PREVIEW[key] = (b.getvalue(), wd, info)           # the World is held with it: its id stays its own
    if extra:
        return _PREVIEW[key][0], cols, frames, _PREVIEW[key][2]
    return _PREVIEW[key][0], cols, frames


def describe(bank, damage=1.0):
    """the recipe in words, one line per kind."""
    kinds = kinds_of((bank.get("recipe") or {}).get("kinds"))
    o, s = level(damage)
    out = []
    for k in KINDS:
        n = sum(p["type"] == k for p in bank["pieces"])
        if n:
            q = kinds[k]
            out.append("  %-9s %3d picked, %.4g times in %d frames, strength x%.2f%s" % (
                k, n, q["often"] * o, PER, q["strong"] * s, ", stays x%.2f" % q["stay"] if q.get("stay", 1.0) != 1.0 else ""))
    if (bank.get("recipe") or {}).get("marks"):             # v1709
        out.append("  marks set by hand: " + ", ".join("%s %d" % (k, len(v)) for k, v in bank["recipe"]["marks"].items()))
    tl = (bank.get("recipe") or {}).get("timeline")         # v1700
    if tl:
        out.append("  timeline: " + ", ".join("%s %s" % (k, "silent" if not v else "in %d block(s)" % len(v)) for k, v in tl.items())
                   + " -- these tracks play inside their blocks only")
    return out


# ------------------------------------------------------------------------------------------------ saved by name
def folder():
    return os.path.join(_mod("ph_userdata").user_root(), "defect_recipes")


def names(base=None):
    d = base or folder()
    return sorted((n[:-5] for n in (os.listdir(d) if os.path.isdir(d) else []) if n.endswith(".json")), key=str.lower)


def _stem(name):
    return re.sub(r"[^\w\- ]+", "_", str(name or "").strip())[:60].strip(" _")


def save(name, text, base=None):
    """the recipe in `text` (as the widget keeps it) saved under a name, with the shapes -> (name, defects, missing)."""
    LB = _mod("ph_film_library")
    stem = _stem(name)
    if not stem:
        raise ValueError("give the recipe a name")
    r = parse(text)
    d = base or folder()
    if r.get("fresh") and r.get("level") and (not r["picks"] or r.get("play")):   # v1654: a film made fresh keeps its level, seed and switches
        out = {"kind": RECIPE_KIND, "version": RECIPE_VERSION, "name": stem, "fresh": fresh_text(r)}
        missing = []
        if r.get("play") and r["picks"]:                   # v1677: its picked defects with their shapes, as a picked recipe keeps them
            found, missing = LB.resolve(r["picks"])
            out["pieces"] = [q for _, q in found]
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, stem + ".json")
        with open(p + ".part", "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")
        os.replace(p + ".part", p)
        return stem, len(pieces_of(r)[0]), missing
    found, missing = LB.resolve(r["picks"])
    if not found:
        raise ValueError("nothing is picked")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, stem + ".json")
    with open(p + ".part", "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": RECIPE_KIND, "version": RECIPE_VERSION, "name": stem, "kinds": r["kinds"],
                             "pieces": [q for _, q in found]}, separators=(",", ":")) + "\n")
    os.replace(p + ".part", p)
    return stem, len(found), missing


def load(name, base=None):
    """a saved recipe as a bank, None if there is none of that name."""
    if name not in names(base):                           # only what is listed: never a path from outside
        return None
    d = json.loads(open(os.path.join(base or folder(), name + ".json"), encoding="utf-8").read())
    if d.get("kind") == RECIPE_KIND and isinstance(d.get("fresh"), str):     # v1654: a film made fresh, by name
        kept = [p for p in (d.get("pieces") or []) if isinstance(p, dict) and p.get("type") in KINDS and (p.get("shape") or {}).get("form") in ("stroke", "outline")]
        b = bank_of(text=d["fresh"], kept=kept)             # v1677: picked defects play from the file, the library is not asked
        b["recipe"]["name"] = name
        b["recipe"]["fresh_text"] = d["fresh"]
        return b
    if d.get("kind") != RECIPE_KIND or not isinstance(d.get("pieces"), list):
        raise ValueError("not a Polyhedron defect recipe: %s" % name)
    FD = _mod("ph_film_defects")
    ps = [p for p in d["pieces"] if isinstance(p, dict) and p.get("type") in KINDS and (p.get("shape") or {}).get("form") in ("stroke", "outline")]
    return {"kind": FD.BANK_KIND, "version": FD.BANK_VERSION, "scan_width": FD.WORK_WIDTH, "sprites": [], "gates": [], "pieces": ps,
            "recipe": {"name": name, "kinds": kinds_of(d.get("kinds"))}}


# v1704 (defect timeline, stage T3): presets. A preset is a timing and the blocks on the timeline, by name.
#   - the six timing recipes ARE presets: "bursts" is the recipe "bursts" and no block -- the film is the recipe's,
#     frame for frame (nothing is copied into blocks, so there is nothing that could drift apart)
#   - a preset of one's own keeps the timing recipe chosen and the blocks set, in the user folder (timeline_presets)
PRESET_KIND = "polyhedron.timeline_preset"
PRESET_VERSION = 1
PRESETS_BUILT = tuple(TIMINGS)


def preset_folder():
    return os.path.join(_mod("ph_userdata").user_root(), "timeline_presets")


def preset_names(base=None):
    """the presets saved by name (the six timing recipes are not among them: PRESETS_BUILT)."""
    d = base or preset_folder()
    return sorted((n[:-5] for n in (os.listdir(d) if os.path.isdir(d) else []) if n.endswith(".json") and n[:-5] not in PRESETS_BUILT
                   and preset_load(n[:-5], d) is not None), key=str.lower)     # a file that is no preset is not listed


def preset_save(name, time, timeline, base=None, marks=None):
    """marks: v1709, the tracks set by hand. -> the name it is kept under. A timing recipe's name cannot be taken."""
    stem = _stem(name)
    if not stem:
        raise ValueError("give the preset a name")
    if stem.lower() in PRESETS_BUILT:
        raise ValueError("'%s' is a timing recipe -- give the preset a name of its own" % stem)
    d = base or preset_folder()
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, stem + ".json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": PRESET_KIND, "version": PRESET_VERSION, "name": stem, "time": fresh_choice("time", time), "timeline": timeline_set(timeline),
                             **({"marks": marks_set(marks)} if marks_set(marks) else {})},
                            separators=(",", ":")) + "\n")
    return stem


def preset_load(name, base=None):
    """a preset by name -> {"name", "time", "timeline", "built"} (None: no such preset). A timing recipe's name gives
    the recipe itself and no block."""
    if str(name) in PRESETS_BUILT:
        return {"name": str(name), "time": str(name), "timeline": {}, "built": True}
    stem = _stem(name)
    p = os.path.join(base or preset_folder(), stem + ".json")
    if not stem or not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        return None
    if not isinstance(d, dict) or d.get("kind") != PRESET_KIND:
        return None
    return {"name": stem, "time": fresh_choice("time", d.get("time")), "timeline": timeline_set(d.get("timeline")), "built": False,
            **({"marks": marks_set(d.get("marks"))} if marks_set(d.get("marks")) else {})}


def preset_delete(name, base=None):
    """-> True when a saved preset of that name was there and is gone."""
    stem = _stem(name)
    p = os.path.join(base or preset_folder(), stem + ".json")
    if not stem or stem in PRESETS_BUILT or not os.path.isfile(p):
        return False
    os.remove(p)
    return True


def as_text(bank):
    """a saved recipe back as the widget keeps it (for the browser)."""
    if bank["recipe"].get("fresh_text"):                  # v1654
        return bank["recipe"]["fresh_text"]
    return json.dumps({"v": 2, "picks": [dict({"set": p.get("set", ""), "id": p["id"]}, **(p.get("pick") or {})) for p in bank["pieces"]],
                       "kinds": bank["recipe"]["kinds"]}, separators=(",", ":"))


def fresh_text(r=None, level=None, seed=0, **switch):
    """v1654: a film made fresh as the widget keeps it -- from a parsed recipe or from a level, a seed and switches
    (keys of FRESH; a value that is the default is not written, as the browser does)."""
    if r is not None:
        level, seed = r["level"], r.get("seed", 0)
        given = r.get("given") or {}
    else:
        given = switch
    if level not in WEAR:
        raise ValueError("unknown wear level %r -- one of: %s" % (level, ", ".join(WEAR)))
    o = {"v": 2, "picks": [], "level": level, "seed": int(seed), "fresh": True}
    play = play_of(r.get("play") if r is not None else switch.get("play"))     # v1677: with picked defects of the library
    if play:
        o["play"] = play
        o["picks"] = list((r.get("picks") if r is not None else switch.get("picks")) or [])
    tl = timeline_set(r.get("timeline") if r is not None else switch.get("timeline"))     # v1700
    if tl:
        o["timeline"] = tl
    mk = marks_set(r.get("marks") if r is not None else switch.get("marks"))              # v1709
    if mk:
        o["marks"] = mk
    lk = look_of(r.get("look") if r is not None else switch.get("look"))
    if lk:                                                  # v1663: a look carries everything
        o["level"], o["look"] = LOOKS[lk]["level"], lk
        return json.dumps(o, separators=(",", ":"))
    off = off_of(r.get("off") if r is not None else switch.get("off"))
    if off:
        o["off"] = off
    shp = shape_of(r.get("shape") if r is not None else switch.get("shape"))                # v1679
    if shp:
        o["shape"] = shp
    for k, ch in FRESH.items():
        v = fresh_choice(k, given.get(k))
        if v != ch[0]:
            o[k] = v
    own = r.get("kinds") if r is not None and r.get("own_kinds") else switch.get("kinds")
    if isinstance(own, dict) and _on_level(wear_kinds(level), own) != wear_kinds(level):   # v1661: numbers of one's own
        o["kinds"] = _on_level(wear_kinds(level), own)
    return json.dumps(o, separators=(",", ":"))


# v1691: two sources and a composer. The Defect Bank says which picked defects there are, the Defect Generator which
# marks are made (their seed, how many different ones, sizes, varieties, the cap) -- the FORM. The Film Composer says
# how damaged the film is (wear level, damage), the numbers per kind, which kinds and groups play, and every switch --
# how OFTEN and in which CONSTELLATION. compose() writes all of it as ONE recipe text, the one parse() reads; the
# browser's composeText (web/js/ph_film_compose.js) writes the same (guard test_v1691_split).
GEN_VARIETY = {"few": "faint (barely visible)", "some": "light wear", "normal": "worn print", "many": "heavily worn", "very many": "badly scratched"}


def gen_spec(variety="normal", seed=0, shape=None, cap=True, made=None):
    """what a Defect Generator hands on. made (v1692): marks picked by hand -- they play instead of the seed's stock."""
    lv = GEN_VARIETY.get(str(variety), str(variety))
    o = {"level": lv if lv in WEAR else WEAR_DEFAULT, "seed": int(seed) & 0x7FFFFFFF, "shape": shape_of(shape), "cap": bool(cap)}
    refs = _mod("ph_film_synth").refs_of(made)
    if refs:
        o["made"] = refs
    return o


def _json(t):
    try:
        v = json.loads(str(t or "").strip() or "null")
    except Exception:
        v = None
    return v


def compose(bank_text, gen, film_text, wear=WEAR_DEFAULT, damage=1.0):
    """-> the recipe text of a film put together, None when there is nothing to put together (no generator and nothing
    picked: the bank plays as it is). bank_text: a Defect Bank's `picks`; gen: gen_spec() or None; film_text: the
    composer's own settings {kinds, off, play, look, the switches of FRESH}."""
    v = _json(bank_text)
    picks = v.get("picks") if isinstance(v, dict) else v
    picks = [p for p in picks if isinstance(p, dict) and isinstance(p.get("id"), str)] if isinstance(picks, list) else []
    if gen is None and not picks:
        return None
    f = _json(film_text)
    f = f if isinstance(f, dict) else {}
    wear = wear if wear in WEAR else WEAR_DEFAULT
    o = {"v": 2, "picks": picks, "level": gen["level"] if gen else wear, "wear": wear, "seed": int(gen["seed"]) if gen else 0, "fresh": True,
         "damage": _num(damage, (0.0, 3.0), 1.0)}
    if gen and picks:
        o["play"] = f.get("play") if f.get("play") in ("made", "picked") else "both"
    elif picks:
        o["play"] = "picked"
    if gen and gen.get("cap"):
        o["cap"] = True
    if gen and gen.get("shape"):
        o["shape"] = gen["shape"]
    if gen and gen.get("made"):
        o["made"] = gen["made"]
    if timeline_set(f.get("timeline")):                     # v1700: blocks on the timeline; a look does not take them away
        o["timeline"] = timeline_set(f.get("timeline"))
    if marks_set(f.get("marks")):                           # v1709: marks set by hand -- a look does not take them away either
        o["marks"] = marks_set(f.get("marks"))
    if look_of(f.get("look")):
        o["look"] = look_of(f.get("look"))
        o["wear"] = LOOKS[o["look"]]["level"]
        if not gen:
            o["level"] = o["wear"]
        return json.dumps(o, separators=(",", ":"))
    off = off_of(f.get("off"))
    if off:
        o["off"] = off
    for k in FRESH:
        if f.get(k) is not None:
            o[k] = f[k]
    if isinstance(f.get("kinds"), dict):
        o["kinds"] = f["kinds"]
    if main_of(f.get("main")) is not None:                  # v1694: the main scratch direction of a measured film
        o["main"] = main_of(f.get("main"))
    return json.dumps(o, separators=(",", ":"))


def composed(bank, gen_bank, film_text, wear=WEAR_DEFAULT, damage=1.0):
    """the Film Composer's run: the banks on its two inputs (either may be None, and either socket takes either kind)
    -> (bank, how). how: "composed", or "as it is" (nothing set here and no generator: the bank passes, with damage)."""
    ins = [b for b in (bank, gen_bank) if b]
    gen = next(((b.get("recipe") or {}).get("gen") for b in ins if (b.get("recipe") or {}).get("gen")), None)
    text = next(((b.get("recipe") or {}).get("text") for b in ins if (b.get("recipe") or {}).get("text") is not None and not (b.get("recipe") or {}).get("gen")), None)
    t = compose(text, gen, film_text, wear, damage) if (gen is not None or str(film_text or "").strip()) else None
    if t is None:
        if not ins:
            raise ValueError("Film Composer: wire a Defect Bank to bank, a Defect Generator to generator, or both")
        b = dict(ins[0], recipe=dict(ins[0].get("recipe") or {}))
        b["recipe"]["damage"] = float((ins[0].get("recipe") or {}).get("damage", 1.0)) * _num(damage, (0.0, 3.0), 1.0)
        return b, "as it is"
    b = bank_of(text=t)
    b["recipe"]["text"] = t
    return b, "composed"


def fresh_choice(k, v):
    """v1654: a switch value as FRESH offers it (numbers stay numbers; anything else -> the default)."""
    for c in FRESH[k]:
        if v is not None and str(c) == str(v).strip().lower():
            return c
        if isinstance(c, (int, float)) and isinstance(v, (int, float)) and not isinstance(v, bool) and float(c) == float(v):
            return c
    if k in ("leak", "slip") and isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(min(max(float(v), 0.0), 60.0))      # a number of one's own (the console may give any)
    return FRESH[k][0]


def bank_of(text=None, name=None, kept=None):
    """a recipe from the widget's text or a saved one -> a bank (None: no such recipe).
    v1677, kept: the picked defects of a saved recipe as pieces -- they play instead of a look into the library."""
    if name:
        return load(name)
    FD = _mod("ph_film_defects")
    r = parse(text)
    if kept is not None and r.get("play"):
        on = {p["id"] for p in picks_on(r)}
        mine = [(None, p) for p in kept if p.get("id") in on]
        if r["play"] == "picked":
            found, how = mine, "picked"
        else:
            found, _, how = pieces_of(dict(r, play="made"))
            found = found + (mine if r["play"] == "both" else [])
    else:
        found, _, how = pieces_of(r)                       # v1637/v1641/v1645: what the run takes (picks, wear level, made fresh, starter mix)
    rcp = {"name": "", "kinds": r["kinds"]}
    if r.get("composed"):                                  # v1691: put together by a Film Composer
        rcp["damage"], rcp["sized"], rcp["wear"] = r.get("damage", 1.0), "made", r.get("wear")
        if r.get("main") is not None:                      # v1694
            rcp["main"] = r["main"]
    if how == "fresh" or r.get("composed"):                # ... which sets the constellation for picked defects too
        rcp["scene"] = True                                # v1646: as the Defect Bank's run
        rcp["time"] = r.get("time", "episodes")            # v1648
        rcp["leak"], rcp["leak_tone"] = r.get("leak", 0.0), r.get("leak_tone", "auto")     # v1651; v1654 auto
        rcp["slip"] = r.get("slip", 0.0)                   # v1652
        rcp["hops"] = bool(r.get("hops"))                  # v1670: the film hops
        rcp["film"] = r.get("film", "auto")                # v1662
        rcp["leak_as"] = r.get("leak_as", "auto")          # v1666
        rcp["floor"] = r.get("floor", "auto")              # v1668
        rcp["screen"] = r.get("screen", "auto")            # v1673
        rcp["lamp"] = r.get("lamp", "auto")                # v1682
        rcp["cadence"], rcp["look"] = r.get("cadence", FRESH["cadence"][0]), r.get("look", "")   # v1663
        rcp["play"], rcp["off"] = r.get("play", ""), list(r.get("off") or [])              # v1677
        rcp["shape"] = dict(r.get("shape") or {})                                          # v1679
        if r.get("timeline"):                                                              # v1700
            rcp["timeline"] = r["timeline"]
        if r.get("marks"):                                                                 # v1709
            rcp["marks"] = r["marks"]
        rcp["cap"], rcp["made"] = bool(r.get("cap")), r.get("made") or []                  # v1709: what a made mark is named by
    return {"kind": FD.BANK_KIND, "version": FD.BANK_VERSION, "scan_width": FD.WORK_WIDTH, "sprites": [], "gates": gates_of(r),
            "pieces": [p for _, p in found], "recipe": rcp}


# ------------------------------------------------------------------------------------------------ the console (v1654)
def _main(argv):
    """the same switches as the Defect Bank's browser, from a console:

        python ph_film_recipe.py fresh --level "worn print" --seed 7 --gate "worn gate" --leak 2 --leak-tone white
                                       --slip none --time even --film colour [--save NAME] [--folder DIR]
        python ph_film_recipe.py vary --seed 2094697661 --seeds 6 [--level "light wear"] [--base 0] [--amount 1]
        python ph_film_recipe.py list [--folder DIR]
        python ph_film_recipe.py show NAME [--folder DIR]
        python ph_film_recipe.py timeline [NAME] [--level "worn print"] [--seed N] [--frames 120] [--loop 0] [--damage 1]
                                          [--time bursts] [--blocks JSON] [--preset NAME] [--save-preset NAME] [--marks]
                                          [--by-hand JSON|FILE] [--edit "dust move 3 +12"] [--out FILE]
        python ph_film_recipe.py presets [--delete NAME]

    fresh prints the recipe as the Defect Bank's widget `picks` keeps it (paste it there), or saves it by name so
    FX Film lists it in defect_bank as "recipe: NAME"."""
    import argparse
    ap = argparse.ArgumentParser(prog="ph_film_recipe.py", description="defect recipes: a film made fresh, saved recipes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fresh", help="a film made fresh at run time: wear level, seed and the switches")
    f.add_argument("--level", default="worn print", choices=WEAR)
    f.add_argument("--seed", type=int, default=2094697661)
    f.add_argument("--gate", default="auto", choices=[str(c) for c in FRESH["gate"]])
    f.add_argument("--leak", default="auto", help="auto, none, or light leaks a minute (a number)")
    f.add_argument("--leak-tone", dest="leak_tone", default="auto", choices=[str(c) for c in FRESH["leak_tone"]])
    f.add_argument("--slip", default="auto", help="auto, none, or slips a minute (a number)")
    f.add_argument("--time", default="episodes", choices=[str(c) for c in FRESH["time"]])
    f.add_argument("--film", default="auto", choices=[str(c) for c in FRESH["film"]], help="auto = by the picture")
    f.add_argument("--floor", default="auto", choices=[str(c) for c in FRESH["floor"]], help="the fine dust on every picture (auto: the timing recipe's)")
    f.add_argument("--screen", default="auto", choices=[str(c) for c in FRESH["screen"]], help="projected = shown on a wall and filmed off it (auto: with the window 'projected')")
    f.add_argument("--lamp", default="auto", choices=[str(c) for c in FRESH["lamp"]], help="the projector's light on the wall: auto / hot spot = brightest near the middle, none = even")
    f.add_argument("--hole", default="light", choices=[str(c) for c in FRESH["hole"]], help="what a perforation shows: light from behind, or dark (the strip on black)")
    f.add_argument("--leak-as", dest="leak_as", default="auto", choices=[str(c) for c in FRESH["leak_as"]], help="how the light comes")
    f.add_argument("--cadence", default="as the clip", choices=[str(c) for c in FRESH["cadence"]], help="pictures in 24 frames")
    f.add_argument("--look", default="", choices=[""] + list(LOOKS), help="a named look: overrides the level and every switch")
    f.add_argument("--off", default="", help="kinds the generator leaves out, by commas (of: %s)" % ", ".join(KINDS))
    f.add_argument("--shape", default="", help='the shape of kinds as JSON, e.g. {"scratch": {"size": 1.5, "no": ["wavy or S-shaped"]}} (size %g to %g; no: varieties left out)' % SIZE)
    f.add_argument("--play", default="", choices=[""] + list(PLAYS), help="with --picks: both (made and picked together), made, picked")
    f.add_argument("--picks", default="", help="picked defects of the library to play with the made ones: the name of a saved recipe, or a JSON list of {set, id}")
    f.add_argument("--timeline", default="", help='v1700: blocks on the timeline as JSON, e.g. {"scratch": [[0.2, 0.4, 2]], "leak": [[0.5, 0.7]]}')
    f.add_argument("--save", default="", help="keep it under this name in the user folder (defect_recipes)")
    y = sub.add_parser("vary", help="v1691: what FX Film's vary_by_seed makes of a wear level, seed by seed")
    y.add_argument("--level", default="worn print", choices=WEAR)
    y.add_argument("--seed", type=int, default=2094697661, help="the run's seed (the first one)")
    y.add_argument("--seeds", type=int, default=6, help="so many seeds in a row")
    y.add_argument("--base", type=int, default=0, help="FX Film's pattern_seed")
    y.add_argument("--amount", type=float, default=1.0)
    tl = sub.add_parser("timeline", help="v1698: when the marks, leaks and slips of a film come, track by track")
    tl.add_argument("name", nargs="?", default="", help="a saved recipe; without it a film made fresh from --level and --seed")
    tl.add_argument("--level", default="worn print", choices=WEAR)
    tl.add_argument("--seed", type=int, default=2094697661)
    tl.add_argument("--frames", type=int, default=120, help="so many frames from the film's start")
    tl.add_argument("--loop", type=int, default=0, help="FX Film's loop_frames (0: the film is planned over %d frames)" % HORIZON)
    tl.add_argument("--damage", type=float, default=1.0)
    tl.add_argument("--cols", type=int, default=96, help="characters a row")
    tl.add_argument("--blocks", default="", help='v1700: blocks on the timeline as JSON, e.g. {"scratch": [[0.2, 0.4, 2]], "leak": [[0.5, 0.7]], "dust": []} (start, end as shares of the clip, strength)')
    tl.add_argument("--clip", type=int, default=0, help="the clip's frames the blocks' shares mean (default: --frames)")
    tl.add_argument("--by-hand", dest="by_hand", default="", help="v1709: tracks set by hand: the recipe's \"marks\" as JSON or a file of it")
    tl.add_argument("--edit", default="", help="v1709: one step on a track, by the numbers --marks lists: \"dust move 3,4 +12\", \"dust drop 3\", \"line gain 0 1.5\", \"hair length 2 8\", \"dust add 40\", \"dust freeze\" -- the new marks are printed as JSON (or written: --out)")
    tl.add_argument("--out", default="", help="v1709: the file the edited marks go to")
    tl.add_argument("--marks", action="store_true", help="v1707: list every mark by itself under the tracks (frame, length, strength, made or picked)")
    tl.add_argument("--time", default="", choices=[""] + [str(c) for c in FRESH["time"]], help="the timing recipe")
    tl.add_argument("--preset", default="", help="v1704: a preset by name -- one of the timing recipes (%s) or a saved one: its timing and its blocks" % ", ".join(PRESETS_BUILT))
    tl.add_argument("--save-preset", dest="save_preset", default="", help="v1704: keep --time and --blocks under this name (user folder timeline_presets)")
    pr = sub.add_parser("presets", help="v1704: the timeline presets: the timing recipes and the saved ones")
    pr.add_argument("--delete", default="", help="take a saved preset away")
    pr.add_argument("--folder", default="", help="the preset folder (default: ComfyUI/user/polyhedron/timeline_presets)")
    for p in (f, tl, sub.add_parser("list", help="the saved recipes"), sub.add_parser("show", help="one saved recipe in words")):
        p.add_argument("--folder", default="", help="the recipe folder (default: ComfyUI/user/polyhedron/defect_recipes)")
    sub.choices["show"].add_argument("name")
    a = ap.parse_args(argv)
    base = a.folder or None
    if a.cmd == "vary":
        print("%-12s" % "seed" + "".join("%22s" % k for k in KINDS) + "   (times in %d frames x strength)" % PER)
        one = {"pieces": [None], "recipe": {"kinds": wear_kinds(a.level)}}
        for q in range(a.seed, a.seed + max(1, a.seeds)):
            kd = varied(one, q, a.base, a.amount)["recipe"]["kinds"]
            print("%-12d" % q + "".join("%22s" % ("%.1f x %.2f" % (kd[k]["often"], kd[k]["strong"])) for k in KINDS))
        return 0
    if a.cmd == "presets":
        if a.delete:
            print("deleted: %s" % a.delete if preset_delete(a.delete, base) else "no saved preset of that name: %s" % a.delete)
            return 0
        for n in PRESETS_BUILT:
            print("%-16s timing recipe (the recipe itself, no blocks)" % n)
        for n in preset_names(base):
            p = preset_load(n, base)
            print("%-16s saved: timing '%s', blocks on %s" % (n, p["time"], ", ".join("%s %d" % (k, len(v)) for k, v in p["timeline"].items()) or "no track"))
        return 0
    if a.cmd == "timeline":
        tm_, bl_ = a.time or "episodes", json.loads(a.blocks) if a.blocks.strip() else None
        if a.preset:
            p = preset_load(a.preset)
            if p is None:
                print("no preset of that name: %s" % a.preset)
                return 1
            tm_, bl_ = p["time"], p["timeline"]
        if a.save_preset:
            print("preset saved: %s" % preset_save(a.save_preset, tm_, bl_))
        b = load(a.name, base) if a.name else bank_of(text=fresh_text(level=a.level, seed=a.seed, time=tm_, timeline=bl_))
        if b is None:
            print("no recipe of that name: %s" % a.name)
            return 1
        if a.name and bl_:
            b = dict(b, recipe=dict(b.get("recipe") or {}, timeline=timeline_set(bl_)))
        mk_ = {}
        if a.by_hand:                                       # v1709
            mk_ = marks_set(json.loads(open(a.by_hand, encoding="utf-8").read() if os.path.isfile(a.by_hand) else a.by_hand))
        elif a.preset:
            mk_ = p.get("marks") or {}
        if mk_:
            b = dict(b, recipe=dict(b.get("recipe") or {}, marks=mk_))
        if not (b["recipe"].get("timeline") or mk_):
            b = dict(b, recipe=dict(b["recipe"], clip=a.clip or a.frames))
        b = with_clip(b, a.clip or a.frames)
        if a.edit:
            w_ = a.edit.split()
            if len(w_) < 2:
                print("--edit: a track and a step, e.g. \"dust move 3 +12\"")
                return 1
            tr_, op_ = w_[0], w_[1]
            kw = {} if op_ == "freeze" else {"at": int(w_[2]) - 1} if op_ == "add" else {"ids": [int(q) for q in w_[2].split(",")]}
            if op_ == "move":
                kw["by"] = int(w_[3])
            elif op_ in ("gain", "length"):
                kw["value"] = float(w_[3])
            try:
                res = edit(b, a.seed, tr_, op_, loop_frames=a.loop, damage=a.damage, **kw)
            except ValueError as e:
                print("not done: %s" % e)
                return 1
            mk_ = dict(mk_, **{tr_: res["marks"]})
            tl0 = {k: v for k, v in (b["recipe"].get("timeline") or {}).items() if k != tr_}
            b = dict(b, recipe=dict(b["recipe"], marks=mk_, timeline=tl0))
            if a.out:
                with open(a.out, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(mk_, separators=(",", ":")) + "\n")
                print("written: %s" % a.out)
            else:
                print(json.dumps(mk_, separators=(",", ":")))
        tl_ = timeline(b, a.seed, a.frames, a.loop, a.damage)
        print("\n".join(timeline_text(tl_, a.cols) + (marks_text(tl_) if a.marks else [])))
        return 0
    if a.cmd == "list":
        for n in names(base):
            print(n)
        return 0
    if a.cmd == "show":
        b = load(a.name, base)
        if b is None:
            print("no recipe of that name: %s" % a.name)
            return 1
        print(as_text(b))
        print("\n".join(describe(b)))
        return 0
    num = lambda v: float(v) if re.fullmatch(r"\d+(\.\d+)?", str(v).strip()) else v
    picks = []
    if a.picks:                                            # v1677
        if a.picks.strip().startswith("["):
            picks = _mod("ph_film_library").parse_picks(a.picks)
        else:
            b = load(a.picks, base)
            if b is None:
                print("no recipe of that name: %s" % a.picks)
                return 1
            picks = parse(as_text(b))["picks"]
    t = fresh_text(level=a.level, seed=a.seed, gate=a.gate, leak=num(a.leak), leak_tone=a.leak_tone, slip=num(a.slip), time=a.time, film=a.film, cadence=num(a.cadence), leak_as=a.leak_as, floor=a.floor, screen=a.screen, lamp=a.lamp, hole=a.hole, look=a.look,
                   off=[x.strip() for x in a.off.split(",")], shape=json.loads(a.shape) if a.shape.strip() else None, play=a.play or ("both" if picks else ""), picks=picks, timeline=json.loads(a.timeline) if a.timeline.strip() else None)
    if a.save:
        stem, n, _ = save(a.save, t, base)
        print("saved: %s (%d marks made fresh at run time); FX Film: defect_bank 'recipe: %s' after a reload of the node list" % (stem, n, stem))
    print(t)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
