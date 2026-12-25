# -*- coding: utf-8 -*-
"""Polyhedron Film Defect Synth -- film defects made from numbers, not taken from any picture.

The library (ph_film_pieces) keeps marks harvested from real material; those stay on the machine they were harvested
on. This module makes new marks of the same six kinds from distributions only: how long, how wide, how bent, how
strong, how round a kind of mark is. The numbers below were measured on 18.12.2026 over harvested scans and one overlay
clip (sizes, ratios and shares -- no shape of any mark goes in). Every mark is drawn fresh from a seed, written in the
same vector form as a harvested one, and can be read by the Defect Bank, FX Film and the browser like any other set.

  line      a running line over the frame's height, its brightness switching along the film
  scratch   a thin, nearly straight stroke, thinner at its ends
  hair      a curved stroke with a little wiggle
  dust      a small light speck, round to lumpy, sometimes with a few small ones beside it
  dirt      the same, dark
  abrasion  a long patch of many small fragments

The pack ships one set made this way, "polyhedron_starter" (folder defects/ of the pack). It is copied into the
user's library the first time the library is read, and again when the pack brings a newer one.

Console:  python ph_film_synth.py make --out DIR [--seed N] [--per-kind N] [--against LIBRARY] [--name SET]
          (--against: every new mark is compared with every mark of a library; one that comes too close is dropped)
"""
import json
import math
import os
import shutil
import sys

import numpy as np

STARTER = "polyhedron_starter"
STARTER_SEED = 1636
STARTER_PER_KIND = 24
STARTER_VERSION = 1636           # the pack's starter set; a newer one replaces the copy in the library
SOURCE = "polyhedron synth"      # what a made mark names as its source
WORK = 3000                      # width the outlines are rastered at (as scans are read)
RIM = 0.55                       # how far a rim wanders at roundness 0 (tuned by eye and against the measured roundness)
BROKEN = 0.3                     # share of scratches drawn in dashes
LOBES = 3                        # lobes of a clump at roundness 0
FRAG = 0.025                     # a fragment's radius against the patch
RUB_SPAN = 1.2                   # fragments spread past the patch's axis: its measured size is this much larger
NEAR = 0.6                       # a made mark this close to a harvested one (signature distance) is dropped
# v1643: a second set of the pack, made by the stroke core (ph_film_strokes): running lines, scratches and hairs in
# every variety found on film; v1644: dust, dirt and rub marks from the speck core (ph_film_specks) join them. The
# starter set stays as it is -- recipes and the starter mix name its marks.
WEAR = "polyhedron_wear"
WEAR_SEED = 1643
WEAR_PER_KIND = 96
WEAR_VERSION = 1687                   # v1687: running lines made again (straight; wavy ones 2 %); v1661: scratches and hairs (wavy ones 1 % and 2 %)
WEAR_KINDS = ("line", "scratch", "hair", "dust", "dirt", "abrasion")
SHIPPED = (STARTER, WEAR)        # the sets the pack brings, copied into the user's library

# measured 18.12.2026 (median, 10th-90th percentile) -- shares of the width; light = share of light marks
STATS = {
    "line":     {"width": (0.0035, 0.0028, 0.0059), "wvar": 0.14, "bend": (0.031, 0.008, 0.050), "length": 1.78,
                 "peak": (0.88, 0.56, 0.98), "on": (0.74, 0.41, 0.92), "light": 1.0},
    "scratch":  {"length": (0.055, 0.015, 0.161), "width": (0.00041, 0.0003, 0.00073), "taper": 0.80, "wvar": 0.26,
                 "bend": (0.0215, 0.0087, 0.040), "peak": (0.31, 0.12, 0.68), "light": 0.19},
    "hair":     {"length": (0.0365, 0.0128, 0.084), "width": (0.00051, 0.00044, 0.00085), "taper": 0.92, "wvar": 0.28,
                 "bend": (0.136, 0.083, 0.375), "wiggle": (0.043, 0.020, 0.196), "peak": (0.46, 0.24, 0.75), "light": 0.19},
    "dust":     {"extent": (0.0088, 0.0043, 0.016), "round": (0.55, 0.21, 0.79), "peak": (0.59, 0.49, 0.76),
                 "soft_share": 0.4, "soft": {"extent": (0.0139, 0.0111, 0.0194), "round": 0.79, "peak": (0.25, 0.16, 0.33)},
                 "satellites": (1, 0, 4), "light": 1.0},
    "dirt":     {"extent": (0.0102, 0.0057, 0.0179), "round": (0.60, 0.25, 0.86), "peak": (0.65, 0.50, 0.83),
                 "satellites": (1, 0, 4), "light": 0.0},
    "abrasion": {"extent": (0.055, 0.025, 0.121), "round": (0.15, 0.054, 0.44), "fragments": (26, 7, 125),
                 "peak": (0.55, 0.37, 0.75), "light": 0.12},
}
# how long a running line stands, in frames: the measured clip held its lines one or two frames; half the set keeps
# that, the other half stands longer, as tramlines do on worn prints (a choice of the set, not a measurement)
LINE_FRAMES_SHORT = (1, 2)
LINE_FRAMES_LONG = (8, 48)


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return __import__(name)


def _draw(rng, q):
    """a value from (median, p10, p90): log-normal through the median, the spread from the two percentiles, held
    inside them stretched by a quarter."""
    med, lo, hi = q
    if med <= 0:
        return float(rng.uniform(lo, hi))
    s = max(1e-6, (math.log(max(hi, 1e-9) / med) + math.log(med / max(lo, 1e-9))) / (2 * 1.2816))
    v = med * math.exp(rng.normal(0.0, s))
    return float(np.clip(v, lo * 0.8, hi * 1.25))


def _smooth(rng, n, parts=4, amp=1.0):
    """a smooth random curve of n samples, mean 0, about amp in size."""
    t = np.linspace(0.0, 1.0, n)
    v = np.zeros(n)
    for k in range(1, parts + 1):
        v += rng.normal(0, 1.0 / k) * np.sin(math.pi * k * t + rng.uniform(0, 2 * math.pi))
    sd = float(v.std()) or 1.0
    return amp * (v - v.mean()) / sd


def _r(v, d=6):
    return [round(float(x), d) for x in v]


# ------------------------------------------------------------------------------------------------ strokes
def _stroke(rng, kind):
    S = STATS[kind]
    L = _draw(rng, S["length"])
    n = 48
    t = np.linspace(-0.5, 0.5, n)
    bend = _draw(rng, S["bend"])
    k = rng.choice([1.0, 1.0, 2.0]) if kind == "hair" else 1.0      # a hair may turn twice
    x = bend * L * np.sin(math.pi * (t + 0.5) * k) * (1.0 if rng.random() < 0.5 else -1.0)
    x -= np.linspace(x[0], x[-1], n)                              # ends on the chord: the bend is the deviation
    if kind == "hair":
        wig = _draw(rng, S["wiggle"])
        x += _smooth(rng, n, 9, 0.12 * wig * L) * np.sin(math.pi * (t + 0.5))
    else:
        x += _smooth(rng, n, 3, 0.002 * L)
    y = t * L
    w = _draw(rng, S["width"]) * (1.0 + _smooth(rng, n, 5, S["wvar"] * 0.8))
    edge = np.minimum(1.0, (0.5 - np.abs(t)) / 0.12)              # thinner toward both ends
    w = np.maximum(w * (S["taper"] + (1.0 - S["taper"]) * edge), 2e-5)
    peak = _draw(rng, S["peak"])
    a = np.clip(peak * (0.85 + _smooth(rng, n, 4, 0.08)) * np.minimum(1.0, 0.35 + edge), 0.0, 1.0)
    if kind == "scratch" and rng.random() < BROKEN:                    # a scratch that the emulsion only took in parts
        a = a * (_smooth(rng, n, 12, 1.0) > rng.uniform(-0.6, 0.2))
    ang = rng.uniform(-12, 12) if kind == "scratch" else rng.uniform(0, 180)     # scratches run with the film
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    X, Y = x * c - y * s, x * s + y * c
    shape = {"form": "stroke", "path": [[round(float(p), 6), round(float(q), 6)] for p, q in zip(X, Y)],
             "w": _r(w, 7), "a": _r(a, 4)}
    chord = math.hypot(X[-1] - X[0], Y[-1] - Y[0])
    dev = np.abs((X - X[0]) * (Y[-1] - Y[0]) - (Y - Y[0]) * (X[-1] - X[0])) / max(chord, 1e-9)
    p = {"type": kind, "light": bool(rng.random() < S["light"]), "peak": round(float(a.max()), 4),
         "ink": round(float((w * a).sum() * L / n), 9), "extent": round(float(max(np.ptp(X), np.ptp(Y))), 6),
         "length": round(float(np.hypot(np.diff(X), np.diff(Y)).sum()), 6), "bend": round(float(dev.max() / max(chord, 1e-9)), 4),
         "shape": shape}
    return p


def _line(rng):
    S = STATS["line"]
    n, L = 256, S["length"]
    y = np.linspace(-0.5, 0.5, n) * L
    bend = _draw(rng, S["bend"])
    t = np.linspace(-0.5, 0.5, n)
    x = bend * L * (rng.uniform(-1, 1) * t + rng.uniform(-0.6, 0.6) * (4 * t * t - 1 / 3.0)) + _smooth(rng, n, 24, 0.00003)
    x -= x.mean()
    w = _draw(rng, S["width"]) * np.clip(1.0 + _smooth(rng, n, 8, S["wvar"]), 0.5, 1.6)
    level = _draw(rng, S["on"])
    a = np.clip(level * (1.0 + _smooth(rng, n, 10, 0.12)), 0.0, 1.0)
    gaps = int(rng.choice([0, 0, 0, 1, 2]))                       # mostly one run over the height, sometimes broken
    for _ in range(gaps):
        c, h = int(rng.integers(20, n - 20)), int(rng.integers(4, 30))
        a[max(0, c - h):c + h] = 0.0
    a = np.clip(a * min(1.0, _draw(rng, S["peak"])) / max(float(a.max()), 1e-6), 0.0, 1.0)
    fr = LINE_FRAMES_SHORT if rng.random() < 0.5 else LINE_FRAMES_LONG
    frames = int(round(math.exp(rng.uniform(math.log(fr[0]), math.log(fr[1])))))
    shape = {"form": "stroke", "path": [[round(float(p), 6), round(float(q), 6)] for p, q in zip(x, y)], "w": _r(w, 7), "a": _r(a, 4)}
    return {"type": "line", "light": True, "peak": round(float(a.max()), 4), "ink": round(float((w * a).sum() * L / n), 9),
            "extent": round(L, 6), "length": round(L, 6), "bend": round(float(np.ptp(x) / L), 4),
            "place": round(float(rng.uniform(0.05, 0.95)), 4), "time": {"frames": frames, "fps": 24.0, "at_least": False},
            "shape": shape}


# ------------------------------------------------------------------------------------------------ outlines
def _blob(grid, cx, cy, r, rnd, aspect, angle, peak, rng):
    """one lumpy spot into grid (max): a wobbling radius, a soft rim, a little texture inside."""
    H, W = grid.shape
    R = int(math.ceil(r * max(1.0, 1.0 / aspect) * 1.6)) + 3
    x0, x1, y0, y1 = max(0, int(cx) - R), min(W, int(cx) + R + 1), max(0, int(cy) - R), min(H, int(cy) + R + 1)
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    dx, dy = xs + 0.5 - cx, ys + 0.5 - cy
    c, s = math.cos(angle), math.sin(angle)
    u, v = dx * c + dy * s, (-dx * s + dy * c) / aspect
    th = np.arctan2(v, u)
    lump = 1.0 - rnd                                               # how far the rim wanders
    rad = np.ones_like(th)
    for k in range(2, 6):
        rad += lump * RIM / k * rng.normal() * np.cos(k * th + rng.uniform(0, 2 * math.pi))
    rad = r * np.maximum(rad, 0.35)
    d = np.hypot(u, v) / rad
    o = np.clip(1.0 - d ** 2, 0.0, 1.0) ** 0.6
    o *= 1.0 + 0.10 * np.sin(u * 0.9 + rng.uniform(0, 6.3)) * np.sin(v * 0.7 + rng.uniform(0, 6.3))   # a slow texture, no pixel noise
    np.maximum(grid[y0:y1, x0:x1], np.clip(peak * o, 0.0, 1.0), out=grid[y0:y1, x0:x1])


def _patch(size):
    n = int(math.ceil(size)) + 16
    return np.zeros((n, n), np.float32), n / 2.0


def _speck(rng, kind):
    S = STATS[kind]
    soft = kind == "dust" and rng.random() < S["soft_share"]      # the soft, faint kind the clip showed
    if soft:
        ext, rnd, peak = _draw(rng, S["soft"]["extent"]), S["soft"]["round"], _draw(rng, S["soft"]["peak"])
    else:
        ext, rnd, peak = _draw(rng, S["extent"]), _draw(rng, S["round"]), _draw(rng, S["peak"])
    r = 0.5 * ext * WORK
    aspect = float(np.clip(0.45 + 0.55 * rnd + rng.normal(0, 0.08), 0.3, 1.0))
    O, c = _patch(3.2 * r / aspect)
    ang = rng.uniform(0, math.pi)
    lobes = 1 + int(round((1.0 - rnd) * LOBES * rng.uniform(0.5, 1.2)))    # the less round, the more it is a clump
    for i in range(lobes):
        off = 0.0 if i == 0 else r * rng.uniform(0.35, 0.95) * (1 if i % 2 else -1)
        q = 1.0 if i == 0 else rng.uniform(0.4, 0.8)
        _blob(O, c + off * math.cos(ang) + rng.normal(0, 0.15 * r), c + off * math.sin(ang) + rng.normal(0, 0.15 * r),
              r * q, rnd, aspect, ang + rng.normal(0, 0.4), peak * (1.0 if i == 0 else rng.uniform(0.7, 1.0)), rng)
    if not soft:
        for _ in range(int(round(_draw(rng, (S["satellites"][0] + 0.5, 0.5, S["satellites"][2] + 0.5)) - 0.5))):
            a, dd = rng.uniform(0, 2 * math.pi), r * rng.uniform(0.9, 1.6)
            _blob(O, c + dd * math.cos(a), c + dd * math.sin(a), r * rng.uniform(0.08, 0.25), 0.7, 1.0, 0.0,
                  peak * rng.uniform(0.6, 1.0), rng)
    return O, rnd, bool(rng.random() < S["light"]), soft


def _rub(rng):
    S = STATS["abrasion"]
    ext, rnd, peak = _draw(rng, S["extent"]), _draw(rng, S["round"]), _draw(rng, S["peak"])
    n = max(4, int(round(_draw(rng, S["fragments"]))))
    L = ext * WORK * RUB_SPAN
    O, c = _patch(L * 1.1)
    ang = rng.uniform(-0.35, 0.35) + (math.pi / 2 if rng.random() < 0.5 else 0.0)
    wide = L * float(np.clip(rnd * 1.4, 0.05, 0.6))
    ca, sa = math.cos(ang), math.sin(ang)
    curve = _smooth(rng, 64, 3, 0.15 * L)
    for _ in range(n):
        t = rng.uniform(-0.5, 0.5)
        off = rng.normal(0, 0.2) * wide + curve[int((t + 0.5) * 63)]
        x, y = c + t * L * ca - off * sa, c + t * L * sa + off * ca
        r = max(1.2, L * FRAG * math.exp(rng.normal(0, 0.6)))
        _blob(O, x, y, r, 0.6, float(rng.uniform(0.35, 1.0)), ang + rng.normal(0, 0.3),
              peak * float(np.clip(rng.normal(0.8, 0.2), 0.3, 1.0)), rng)
    return O, bool(rng.random() < S["light"])


def _outline_piece(O, kind, light):
    PC = _mod("ph_film_pieces")
    O = np.pad(O, 4)
    ys, xs = np.nonzero(O > 0.004)
    if len(ys) < 4:
        return None
    cx, cy = 0.5 * (xs.min() + xs.max() + 1), 0.5 * (ys.min() + ys.max() + 1)
    sh = PC.to_outline(O, WORK, cx, cy)
    if not sh:
        return None
    p = {"shape": sh}
    D = PC.draw(p, WORK, cx, cy, O.shape)
    ext = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
    p.update(type=kind, light=bool(light), fit=round(PC.fit_of(O, D), 3), peak=round(float(np.percentile(O[O > 0], 98)), 4),
             ink=round(float(O.sum()) / (WORK * WORK), 9), extent=round(ext / float(WORK), 6), length=0.0, bend=0.0)
    return p if p["fit"] >= PC.MIN_FIT[kind] else None


# ------------------------------------------------------------------------------------------------ making a set
def make_one(kind, rng):
    """one new mark of a kind -> piece dict (no source yet), or None when its drawing does not hold."""
    if kind == "line":
        p = _line(rng)
    elif kind in ("scratch", "hair"):
        p = _stroke(rng, kind)
    elif kind in ("dust", "dirt"):
        O, _, light, _ = _speck(rng, kind)
        p = _outline_piece(O, kind, light)
    else:
        O, light = _rub(rng)
        p = _outline_piece(O, "abrasion", light)
    if p is not None and p["shape"]["form"] == "stroke":
        p["fit"] = 1.0                                              # drawn from its own numbers: nothing to miss
    return p


def signature_of(p):
    """the library's signature of a mark (size, form, strength, a small picture), from its vector data alone."""
    PC = _mod("ph_film_pieces")
    q = dict(p)
    if p["type"] == "line":                                        # the same number of points on both sides
        P = np.asarray(p["shape"]["path"], np.float64)
        q["shape"] = dict(p["shape"], path=np.c_[PC._resample(P[:, 0], 48), PC._resample(P[:, 1], 48)].tolist())
    q["_src"] = PC.draw(p, 400.0 if p["type"] == "line" else min(48.0 / max(p["extent"], 1e-4), 20000.0))
    return PC.signature(q)


def harvest_signatures(library):
    """every mark of a library folder (all its sets) by kind -> {kind: [(set/id, signature)]}."""
    PC = _mod("ph_film_pieces")
    out = {}
    for n in sorted(os.listdir(library)) if os.path.isdir(library) else []:
        d = os.path.join(library, n)
        if not os.path.isdir(d) or n == STARTER:
            continue
        for q in PC.load_set(d):
            out.setdefault(q["type"], []).append(("%s/%s" % (n, q["id"]), signature_of(q)))
    return out


def make_wear(kind, rng):
    """v1643: one mark from the stroke core, v1644: or the speck core (dust, dirt, abrasion); its variety goes into the
    mark's source."""
    return _mod("ph_film_strokes" if kind in ("line", "scratch", "hair") else "ph_film_specks").make(kind, rng)


def make_set(seed=STARTER_SEED, per_kind=STARTER_PER_KIND, name=STARTER, against=None, near=NEAR, say=None, skip=None,
             make=None, kinds=None):
    """-> (pieces, facts). against: {kind: [(name, signature)]} -- a mark closer than near to any of them is dropped.
    skip: {kind: [try, ...]} -- tries dropped before (a set is made again without the harvest it was checked against).
    make, kinds (v1643): another maker than make_one and the kinds it makes (the seed streams stay per kind)."""
    PC = _mod("ph_film_pieces")
    pieces, facts = [], {}
    make_one_ = make or make_one
    for j, kind in enumerate(PC.TYPES):
        if kinds is not None and kind not in kinds:
            continue
        rng = np.random.default_rng([int(seed), j])
        got, tries, dropped, held, closest, gone = [], 0, 0, 0, [], []
        no = set(int(i) for i in (skip or {}).get(kind, []))
        mine = []
        while len(got) < per_kind and tries < per_kind * 12:
            tries += 1
            p = make_one_(kind, rng)
            if p is None:
                held += 1
                continue
            if tries in no:
                gone.append(tries)
                continue
            sg = signature_of(p)
            if against and against.get(kind):
                dmin = min(float(np.sqrt(((sg - s) ** 2).sum())) for _, s in against[kind] if len(s) == len(sg)) \
                    if any(len(s) == len(sg) for _, s in against[kind]) else 1e3
                if dmin < near:
                    dropped += 1
                    gone.append(tries)
                    continue
                closest.append(dmin)
            if any(len(s) == len(sg) and float(np.sqrt(((sg - s) ** 2).sum())) < 0.35 for s in mine):
                continue                                           # two alike in one set: one is enough
            mine.append(sg)
            p["source"] = {"file": SOURCE, "seed": [int(seed), j, tries], "width": WORK}
            if "variety" in p:
                p["source"]["variety"] = p.pop("variety")
            got.append(p)
        pieces += got
        facts[kind] = {"made": len(got), "tries": tries, "too_close": dropped, "badly_drawn": held, "skipped": gone,
                       "closest": round(min(closest), 3) if closest else None}
        if say:
            say("%-8s %d made (%d tries, %d too close to the harvest, %d drawn back badly)" % (kind, len(got), tries, dropped, held))
    return pieces, facts


def write_set(pieces, folder, name=STARTER, facts=None):
    PC = _mod("ph_film_pieces")
    saved = PC.save_set(pieces, folder, name)
    wear = name == WEAR
    with open(os.path.join(folder, "starter.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "polyhedron.defect_starter", "version": WEAR_VERSION if wear else STARTER_VERSION,
                             "seed": WEAR_SEED if wear else STARTER_SEED, "per_kind": WEAR_PER_KIND if wear else STARTER_PER_KIND,
                             "count": len(saved), "facts": facts or {}}, indent=1, sort_keys=True) + "\n")
    return saved


# ------------------------------------------------------------------------------------------------ made at run time
# v1645: a wear level whose marks are made when the workflow runs -- from the two cores, by seed, never the same
# marks twice for two seeds, and no file of the library is needed. FRESH: so many times the different marks a draw
# from the library takes (they cost nothing to keep).
FRESH = 3.0
FRESH_SET = "made at run time"
# v1646: a draw from the library takes the strongest marks of a set (the best drawn ones, lines that stand a while) and
# the wear levels are calibrated on that. Marks made fresh are therefore made as strong ones: a mark's strength is
# lifted into the upper part of what its kind shows, and four running lines in five stand (8 to 48 frames).
FRESH_PEAK = {"line": (0.85, 0.98), "scratch": (0.6, 0.95), "hair": (0.6, 0.9), "dust": (0.65, 0.9), "dirt": (0.65, 0.9), "abrasion": (0.6, 0.85)}
FRESH_STAND = 0.8
_fresh = {}


def strengthen(p, rng):
    """v1646: lifts a mark's strength into FRESH_PEAK of its kind (never lowers it); a running line mostly stands."""
    lo, hi = FRESH_PEAK[p["type"]]
    want = float(rng.uniform(lo, hi))
    have = max(float(p["peak"]), 1e-6)
    if want > have:
        k, s = want / have, p["shape"]
        if s["form"] == "stroke":
            s["a"] = [round(min(1.0, v * k), 4) for v in s["a"]]
            p["peak"] = round(float(max(s["a"])), 4)
        else:
            for lv in s["levels"]:
                lv["a"] = round(min(1.0, lv["a"] * k), 4)
            p["peak"] = round(min(1.0, have * k), 4)
        p["ink"] = round(float(p.get("ink", 0.0)) * k, 9)
    if p["type"] == "line" and p["time"]["frames"] < LINE_FRAMES_LONG[0] and rng.random() < (FRESH_STAND - 0.5) / 0.5:
        p["time"]["frames"] = int(round(math.exp(rng.uniform(math.log(LINE_FRAMES_LONG[0]), math.log(LINE_FRAMES_LONG[1])))))
    return p


def fresh_counts(level):
    RC, LB = _mod("ph_film_recipe"), _mod("ph_film_library")
    f = float((RC.WEAR.get(str(level)) or {}).get("picks", 1.0)) * FRESH
    return {k: max(1, int(round(n * f))) for k, n in LB.STARTER_MIX.items()}


# v1691: the cap of the generator -- its seed decides what the marks look like, and one mark in twenty of what the
# measured distributions allow is an extreme: a hair wound into a knot or a ring (bend up to 46 where the median is 0),
# a scratch or a rub mark across a quarter of the frame. Capped, a mark beyond these bounds is not kept and the next
# one is drawn. The bounds are the 95th percentile of 700 marks a kind (extent and bend as a piece carries them,
# shares of the frame's width); a running line: no wavy one (they are 2 in 100).
CAP = {"line": {"bend": 0.005}, "scratch": {"extent": 0.13, "bend": 0.064}, "hair": {"extent": 0.053, "bend": 0.29},
       "dust": {"extent": 0.027}, "dirt": {"extent": 0.0204}, "abrasion": {"extent": 0.13}}


def within_cap(p):
    c = CAP.get(p.get("type")) or {}
    ext = p.get("extent", 0.0)
    ext = float(max(ext)) if np.ndim(ext) else float(ext)
    return ext <= c.get("extent", 1e9) and float(p.get("bend", 0.0)) <= c.get("bend", 1e9)


def fresh(level, seed, say=None, skip=None, drop=None, cap=False):
    """the marks of a wear level, made from a seed -> pieces as the library would hand them. The same level and seed
    give the same marks on every machine.
    v1677: made and kept kind by kind (each kind has its own numbers: [seed, kind, 1645]) -- a kind in `skip` is not
    made at all, another wear level of the same seed makes only what it has more of, and a kind is never made twice
    for one seed. The marks of a level and seed are the same ones as before v1677.
    v1679, drop: {kind: varieties not to make} -- the kind's marks are then drawn from the other varieties, in their
    measured proportions (all of a kind's varieties dropped: the kind is not made).
    v1691, cap: no extreme forms (CAP). The uncapped marks of a seed are the ones they were."""
    import copy
    import time
    PC = _mod("ph_film_pieces")
    key = (str(level), int(seed) & 0x7FFFFFFF)
    skip = set(skip or ())
    want = fresh_counts(level)
    RC = _mod("ph_film_recipe")
    left, ck = {}, {}
    for k in PC.TYPES:                                     # what is left of a kind's varieties, and the kind's place in the memory
        no = set((drop or {}).get(k) or ())
        left[k] = [(n, s) for n, s in RC.varieties_of(k) if n not in no] if no else None
        ck[k] = (key[1], k) + (tuple(sorted(no)),) * bool(no) + ("cap",) * bool(cap)
        if no and not left[k]:
            skip.add(k)
    todo = [k for k in PC.TYPES if k not in skip and len(_fresh.get(ck[k], ())) < want[k]]
    total, done, t0, last = sum(want[k] for k in todo), 0, time.time(), time.time()
    for j, kind in enumerate(PC.TYPES):
        if kind not in todo:
            continue
        rng = np.random.default_rng([key[1], j, 1645])     # from the kind's start: the first marks are the smaller level's
        got, tries, out = 0, 0, []
        while got < want[kind] and tries < want[kind] * 8:
            tries += 1
            if left[kind] is None:
                p = make_wear(kind, rng)
            else:                                          # v1679: one of the varieties left, by their shares
                sh = np.array([s for _n, s in left[kind]], np.float64)
                p = _mod("ph_film_strokes" if kind in ("line", "scratch", "hair") else "ph_film_specks").make(kind, rng, left[kind][int(rng.choice(len(sh), p=sh / sh.sum()))][0])
            if p is None or (cap and not within_cap(p)):       # v1691: an extreme form is not kept
                continue
            p["source"] = {"file": SOURCE, "seed": [key[1], j, tries], "width": WORK, "variety": p.pop("variety", "")}
            out.append(PC.clean(strengthen(p, rng), FRESH_SET))
            got += 1
            if say and time.time() - last > 5:
                say("making film defects: %d of %d (%s)" % (done + got, total, kind))
                last = time.time()
        done += got
        _fresh[ck[kind]] = out
    if say and todo:
        say("film defects made: %d for '%s', seed %d (%s; %.1f s)" % (done, key[0], key[1], ", ".join(todo), time.time() - t0))
    seeds = []
    for c in _fresh:                                       # the last few seeds are kept
        if c[0] not in seeds:
            seeds.append(c[0])
    for c in [c for c in _fresh if c[0] in seeds[:-3]]:
        _fresh.pop(c, None)
    while len(_fresh) > 48:                                # ... and not every choice of varieties ever tried
        _fresh.pop(next(iter(_fresh)))
    return [copy.deepcopy(p) for k in PC.TYPES if k not in skip for p in _fresh[ck[k]][:want[k]]]


# v1692: marks picked by hand in the Defect Generator. A mark is named by where it comes from -- {"k": kind, "s": seed,
# "t": the try it was made in, "c": capped or not, "no": varieties left out of its kind} -- and made again from that:
# the largest stock of its seed holds it (a smaller stock is the first marks of a larger one).
_picked = {}
PICKED_KEEP = 2000


def ref_of(p, cap=False, no=None):
    """the name of a made mark, as the generator's pane keeps it."""
    s = p["source"]["seed"]
    r = {"k": p["type"], "s": int(s[0]), "t": int(s[2]), "c": 1 if cap else 0}
    if no:
        r["no"] = sorted(str(n) for n in no)
    return r


def refs_of(v):
    """a list of names held to what a name may be (anything else is dropped)."""
    PC = _mod("ph_film_pieces")
    out, seen = [], set()
    for r in v if isinstance(v, (list, tuple)) else ():
        try:
            o = {"k": str(r["k"]), "s": int(r["s"]) & 0x7FFFFFFF, "t": int(r["t"]), "c": 1 if r.get("c") else 0}
        except Exception:
            continue
        if o["k"] not in PC.TYPES or not 0 < o["t"] < 100000:
            continue
        if isinstance(r.get("no"), (list, tuple)) and r["no"]:
            o["no"] = sorted(str(n) for n in r["no"])
        key = json.dumps(o, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(o)
    return out


def picked(refs, say=None):
    """the marks named by refs, made again -> (pieces in the order of the names, how many could not be made)."""
    import copy
    out, lost = [], 0
    for r in refs_of(refs):
        key = json.dumps(r, sort_keys=True)
        if key not in _picked:                              # a stock of its seed that is there already may hold it
            for p in _fresh.get((r["s"], r["k"]) + (tuple(r.get("no") or ()),) * bool(r.get("no")) + ("cap",) * bool(r["c"]), ()):
                _picked[json.dumps(ref_of(p, r["c"], r.get("no")), sort_keys=True)] = p
        if key not in _picked:
            PC = _mod("ph_film_pieces")                     # only its kind is made, the largest stock of it
            pool = fresh("badly scratched", r["s"], say, skip=[k for k in PC.TYPES if k != r["k"]], cap=bool(r["c"]), drop={r["k"]: r["no"]} if r.get("no") else None)
            for p in pool:                                  # the whole stock of the seed is remembered at once
                if p["type"] == r["k"]:
                    _picked[json.dumps(ref_of(p, r["c"], r.get("no")), sort_keys=True)] = p
            while len(_picked) > PICKED_KEEP:
                _picked.pop(next(iter(_picked)))
        p = _picked.get(key)
        if p is None:
            lost += 1
        else:
            out.append(copy.deepcopy(p))
    return out, lost


def shipped_dir(name=STARTER):
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "defects", name)


def _version(folder):
    try:
        d = json.loads(open(os.path.join(folder, "starter.json"), encoding="utf-8").read())
        return int(d.get("version", 0)) if d.get("kind") == "polyhedron.defect_starter" else 0
    except Exception:
        return 0


def install(library, src=None, name=STARTER):
    """copies one of the pack's own sets (v1643: name) into a library folder if it is not there or older. A folder of
    that name the user made himself (no starter.json) is left alone. -> True when it was copied."""
    src = src or shipped_dir(name)
    have = _version(src)
    if not have or not library:
        return False
    dst = os.path.join(library, name)
    if os.path.isdir(dst):
        if not os.path.isfile(os.path.join(dst, "starter.json")) or _version(dst) >= have:
            return False
    try:
        os.makedirs(library, exist_ok=True)
        tmp = dst + ".part"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for f in os.listdir(src):
            if f.endswith(".json"):
                shutil.copyfile(os.path.join(src, f), os.path.join(tmp, f))
        old = os.path.isdir(dst)
        if old:
            shutil.rmtree(dst)                                     # only the starter's own folder, never another set
        os.replace(tmp, dst)
        return True
    except OSError:
        return False


# ------------------------------------------------------------------------------------------------ console
def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="ph_film_synth.py")
    sub = ap.add_subparsers(dest="cmd")
    m = sub.add_parser("make", help="make a set of film defects from numbers")
    m.add_argument("--out", required=True)
    m.add_argument("--name", default=STARTER)
    m.add_argument("--seed", type=int, default=STARTER_SEED)
    m.add_argument("--per-kind", type=int, default=STARTER_PER_KIND)
    m.add_argument("--against", default="", help="a defect library folder; marks too close to any of its marks are dropped")
    m.add_argument("--again", default="", help="a set's starter.json: make that set again, dropping what it dropped")
    m.add_argument("--core", default="", choices=("", "first", "strokes"),
                   help="strokes: every kind from the stroke and speck cores, in all varieties (the default for the set %s)" % WEAR)
    a = ap.parse_args(argv)
    if a.cmd != "make":
        ap.print_help()
        return 1
    ag = harvest_signatures(a.against) if a.against else None
    sk = {k: v.get("skipped", []) for k, v in json.loads(open(a.again, encoding="utf-8").read())["facts"].items()} if a.again else None
    strokes = a.core == "strokes" or (a.core == "" and a.name == WEAR)
    if strokes and a.seed == STARTER_SEED and a.per_kind == STARTER_PER_KIND and a.name == WEAR:
        a.seed, a.per_kind = WEAR_SEED, WEAR_PER_KIND
    ps, facts = make_set(a.seed, a.per_kind, a.name, ag, say=print, skip=sk, make=make_wear if strokes else None,
                         kinds=WEAR_KINDS if strokes else None)
    out = os.path.join(a.out, a.name) if os.path.basename(os.path.normpath(a.out)) != a.name else a.out
    write_set(ps, out, a.name, facts)
    print("%d defects -> %s" % (len(ps), out))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
