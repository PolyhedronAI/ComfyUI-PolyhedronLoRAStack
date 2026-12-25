# -*- coding: utf-8 -*-
"""Polyhedron Film Speck Core -- dust, dirt and rub marks in all their varieties, made from numbers.

The companion of the stroke core (ph_film_strokes). The first generator (ph_film_synth, v1636) made every speck a
lobed clump with a hard edge and every rub mark a scatter of crumbs; on the measuring bench (ph_film_measure) nine in
ten harvested specks have a softer edge than its softest one, and flakes, soft spots, rings and solid rub marks were
missing. This core builds a mark from two things, and every variety is a named set of numbers for them:

  the grain    one fragment: a field that falls off from its middle -- how fast decides the edge (a flat top with
               a hard rim, a bell, a wide halo), a rim that wanders decides how lobed it is, two axes how long,
               a hollow makes a ring. Its size is solved so the bench reads the size asked for.
  the scatter  where the fragments lie: one alone, a main one with satellites, a few lobes grown together, along a
               way at random or at even steps (a roller's mark), a cloud; sizes fall off by a power law -- few
               large, many small

VARIETIES carries, per kind and variety, its share and the measured medians and 10th / 90th percentiles (20.12.2026,
458 harvested marks of four sources; sizes are shares of the frame's width). Only these numbers are in here -- no
shape of any harvested mark.

  make(kind, rng, variety=None)   one mark of kind "dust", "dirt" or "abrasion" -> piece dict, or None when its
                                  drawing does not hold; variety: a name of VARIETIES[kind] (None = drawn by share)
"""
import math
import os
import sys

import numpy as np

WORK = 3000                       # width the marks are rastered at
BELL = 4.752                      # edge softness (area above 12 % / above 64 % of the peak) of a plain bell
SKIRT = 0.05                      # a fragment is cut off below this share of its strength
TAIL = 1.75                       # sizes of fragments fall off by this power (measured on the light dust of a scan pack)

_SPECK = {
    "dust": {
        "compact, hard edge": {"share": 0.42, "form": "one", "maj": (0.00214, 0.0009, 0.00412), "elong": (1.92, 1.32, 2.55),
                               "soft": (3.06, 2.34, 3.67), "lobed": 0.13, "peak": (0.295, 0.189, 0.871)},
        "cluster with satellites": {"share": 0.19, "form": "cluster", "maj": (0.00276, 0.00162, 0.00357), "elong": (2.33, 1.39, 4.17),
                                    "soft": (3.76, 2.98, 7.63), "lobed": 0.16, "peak": (0.572, 0.401, 0.814), "more": (3, 1, 4),
                                    "big": (0.725, 0.575, 0.863)},
        "elongated flake": {"share": 0.14, "form": "one", "maj": (0.00289, 0.00194, 0.00476), "elong": (3.35, 2.88, 4.37),
                            "soft": (3.67, 2.19, 4.98), "lobed": 0.12, "peak": (0.732, 0.516, 0.812)},
        "lumpy, lobed": {"share": 0.12, "form": "lumpy", "maj": (0.003, 0.00154, 0.00378), "elong": (1.94, 1.49, 2.53),
                         "soft": (3.12, 2.34, 4.72), "lobed": 0.14, "peak": (0.734, 0.591, 0.835)},
        "soft halo spot": {"share": 0.08, "form": "one", "maj": (0.00197, 0.00105, 0.00279), "elong": (1.71, 1.37, 2.09),
                           "soft": (5.2, 4.3, 6.83), "lobed": 0.06, "peak": (0.635, 0.173, 0.764)},
        "ring or hollow": {"share": 0.05, "form": "ring", "maj": (0.00212, 0.00109, 0.00434), "elong": (1.75, 1.21, 3.07),
                           "soft": (3.75, 3.1, 6.0), "lobed": 0.15, "peak": (0.575, 0.509, 0.684)},
    },
    "dirt": {
        "compact, hard edge": {"share": 0.36, "form": "one", "maj": (0.00111, 0.00083, 0.00236), "elong": (1.48, 1.22, 2.02),
                               "soft": (2.92, 1.77, 3.45), "lobed": 0.13, "peak": (0.698, 0.374, 0.834)},
        "cluster with satellites": {"share": 0.27, "form": "cluster", "maj": (0.00215, 0.00118, 0.00463), "elong": (2.07, 1.48, 4.13),
                                    "soft": (3.75, 2.4, 6.81), "lobed": 0.16, "peak": (0.657, 0.494, 0.803), "more": (2, 1, 6),
                                    "big": (0.753, 0.539, 0.954)},
        "elongated flake": {"share": 0.14, "form": "one", "maj": (0.00233, 0.00141, 0.00361), "elong": (3.5, 2.96, 4.11),
                            "soft": (2.88, 2.06, 4.46), "lobed": 0.12, "peak": (0.528, 0.422, 0.671)},
        "lumpy, lobed": {"share": 0.12, "form": "lumpy", "maj": (0.00169, 0.00072, 0.00293), "elong": (2.0, 1.31, 2.29),
                         "soft": (3.4, 2.81, 4.11), "lobed": 0.14, "peak": (0.565, 0.445, 0.77)},
        "soft halo spot": {"share": 0.08, "form": "one", "maj": (0.00141, 0.00112, 0.00197), "elong": (1.86, 1.72, 2.41),
                           "soft": (5.6, 4.8, 10.9), "lobed": 0.06, "peak": (0.65, 0.459, 0.881)},
        "ring or hollow": {"share": 0.03, "form": "ring", "maj": (0.00402, 0.0025, 0.00451), "elong": (2.0, 1.4, 2.3),
                           "soft": (4.0, 3.36, 6.0), "lobed": 0.15, "peak": (0.618, 0.576, 0.66)},
    },
}
_RUB = {
    "abrasion": {
        "irregular trail along a line": {"share": 0.23, "light": 0.23, "form": "trail", "length": (0.0777, 0.0381, 0.228), "across": (0.0033, 0.00074, 0.00784),
                                         "count": (23, 5.4, 81), "grain": (0.0011, 0.0006, 0.002), "peak": (0.58, 0.299, 0.758),
                                         "angle_off": (86.2, 26.4, 88.2), "soft": 6.5},
        "one solid mark": {"share": 0.28, "light": 0.56, "form": "solid", "length": (0.0237, 0.0211, 0.0394), "across": (0.00182, 0.00143, 0.00364),
                           "count": (1, 1, 3), "grain": (0.0018, 0.0014, 0.0036), "peak": (0.66, 0.493, 0.815),
                           "angle_off": (76.2, 6.1, 85.9), "soft": 3.8},
        "scatter field": {"share": 0.18, "light": 0.0, "form": "cloud", "length": (0.059, 0.0341, 0.144), "across": (0.00549, 0.00363, 0.0107),
                          "count": (23, 13, 71), "grain": (0.0011, 0.0006, 0.002), "peak": (0.478, 0.34, 0.71),
                          "angle_off": (66.3, 26.7, 78.0), "soft": 6.9},
        "regular chain along a line": {"share": 0.18, "light": 0.40, "form": "chain", "length": (0.0385, 0.0239, 0.0767), "across": (0.00104, 0.00077, 0.00226),
                                       "count": (5.5, 4, 10), "grain": (0.0009, 0.0006, 0.0016), "peak": (0.531, 0.379, 0.735),
                                       "angle_off": (8.8, 1.0, 84.8), "jitter": (0.59, 0.39, 0.68), "soft": 4.3},
        "patch with a few fragments": {"share": 0.14, "light": 0.75, "form": "patch", "length": (0.0323, 0.0255, 0.0887), "across": (0.00355, 0.00165, 0.0141),
                                       "count": (4.5, 4, 8.3), "grain": (0.0016, 0.001, 0.003), "peak": (0.658, 0.322, 0.762),
                                       "angle_off": (60.5, 13.0, 82.9), "soft": 4.7},
    },
}
VARIETIES = dict(_SPECK, **_RUB)


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return __import__(name)


def _q(rng, q):
    return _mod("ph_film_strokes")._q(rng, q)


def _rim(rng, n, lobed):
    """how far the rim wanders around a fragment: n samples around the circle, mean 1."""
    th = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    v = np.zeros(n)
    for k in range(2, 6):                                           # round lobes, no rays
        v += rng.normal(0, 1.0 / k ** 1.5) * np.cos(k * th + rng.uniform(0, 2 * math.pi))
    v = v / (float(v.std()) or 1.0)
    return np.exp(lobed * np.clip(v, -2.0, 2.0))


def grain(rng, maj, elong, soft, lobed, angle=None, hollow=0.0):
    """one fragment as a small opacity map (peak 1) at WORK px. maj: its spread along its long axis (a standard
    deviation, share of the width, as the bench reads it); elong: long against short; soft: edge softness as the
    bench reads it (2.3 a hard rim, 4.75 a bell, above a halo); lobed: how far the rim wanders; hollow: 0 or the
    share of the radius that is empty in the middle."""
    p = float(np.clip(2.0 * math.log(BELL) / math.log(max(soft, 1.6)), 0.9, 8.0))      # exp(-r^p): soft = BELL^(2/p)
    ang = rng.uniform(0, math.pi) if angle is None else angle
    rim = _rim(rng, 64, lobed)
    maj = max(maj, 0.5 / WORK)                                      # half a pixel at the working width is the least
    a0 = a = maj * WORK * 1.6                                       # first guess, solved below
    for _ in range(3):
        b = a / max(elong, 1.0)
        R = int(math.ceil(a * (3.0 if p < 2 else 2.2) * (1 + 2 * lobed))) + 3
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float64)
        u = xx * math.cos(ang) + yy * math.sin(ang)
        v = -xx * math.sin(ang) + yy * math.cos(ang)
        r = np.hypot(u / a, v / b)
        th = np.arctan2(v / b, u / a)
        r = r / rim[((th % (2 * math.pi)) / (2 * math.pi) * 64).astype(int) % 64]
        O = np.maximum(np.exp(-np.power(r, p)) - SKIRT, 0.0) / (1.0 - SKIRT)     # a mark ends; no endless faint skirt
        if hollow > 0:
            O = O * (1.0 - np.exp(-np.power(r / hollow, 6.0)))
            O = O / max(float(O.max()), 1e-9)
        M = O > 0.12
        w = O * M
        got = math.sqrt(max(float((w * u * u).sum() / max(w.sum(), 1e-9)), 1e-9)) / WORK
        if abs(got / maj - 1.0) < 0.03:
            break
        a = float(np.clip(a * maj / got, 0.4 * a0, 4.0 * a0))
    return O.astype(np.float32)


def _stamp(O, g, cx, cy, a=1.0):
    """lays a fragment's map into the big one, its middle at cx, cy (the stronger of the two wins)."""
    h, w = g.shape
    x0, y0 = int(round(cx)) - w // 2, int(round(cy)) - h // 2
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, O.shape[1]), min(y0 + h, O.shape[0])
    if xa >= xb or ya >= yb:
        return
    np.maximum(O[ya:yb, xa:xb], a * g[ya - y0:yb - y0, xa - x0:xb - x0], out=O[ya:yb, xa:xb])


def _sizes(rng, n, least=0.18):
    """n sizes against the largest (1.0), falling off by the power TAIL, none below `least`."""
    s = np.power(1.0 - rng.random(n) * (1.0 - least ** TAIL), -1.0 / TAIL) * least
    return np.clip(np.sort(s)[::-1] / s.max(), least, 1.0)


def _speck(rng, V, soft_k=1.0):
    form = V["form"]
    maj, elong, want, lobed = _q(rng, V["maj"]), _q(rng, V["elong"]), _q(rng, V["soft"]), V["lobed"]
    soft = want * soft_k
    half = int(maj * WORK * 9) + 24
    O = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
    ang = rng.uniform(0, math.pi)
    if form == "one":
        _stamp(O, grain(rng, maj, elong, soft, lobed, ang), half, half)
    elif form == "ring":
        _stamp(O, grain(rng, maj * 0.85, elong, min(soft, 3.2), lobed, ang, hollow=rng.uniform(0.38, 0.6)), half, half)
    elif form == "lumpy":                                           # two or three lobes grown together, in a row or a bend
        k = int(rng.integers(2, 4))
        cx = cy = float(half)
        g = ang
        for i in range(k):
            m = maj * rng.uniform(0.42, 0.6)
            _stamp(O, grain(rng, m, rng.uniform(1.0, 1.5), soft, lobed), cx, cy, rng.uniform(0.75, 1.0))
            g += rng.normal(0, 0.8)
            cx, cy = cx + m * WORK * 2.5 * math.cos(g), cy + m * WORK * 2.5 * math.sin(g)
    else:                                                           # a main fragment, smaller ones beside it along one direction
        more = int(round(_q(rng, V["more"])))
        big = min(_q(rng, V["big"]), 0.93)
        m0 = maj * 0.62
        _stamp(O, grain(rng, m0, rng.uniform(1.0, 1.8), min(soft, 4.5), lobed), half, half)
        sz = np.sqrt((1.0 - big) / max(big, 0.3) / max(more, 1)) * np.sqrt(_sizes(rng, more, 0.3) / 0.6)
        for i in range(more):
            d = maj * WORK * rng.uniform(1.5, 2.6) * (1.0 if elong > 1.6 else 0.8)
            g = ang + rng.normal(0, 0.25 + 0.6 / elong) + (math.pi if rng.random() < 0.5 else 0.0)
            _stamp(O, grain(rng, m0 * float(np.clip(sz[i], 0.22, 0.8)), rng.uniform(1.0, 1.8), min(soft, 4.5), lobed), half + d * math.cos(g),
                   half + d * math.sin(g), rng.uniform(0.6, 1.0))
    return O, _q(rng, V["peak"]), want


def _rub(rng, V):
    ST = _mod("ph_film_strokes")
    form = V["form"]
    L, across, peak = _q(rng, V["length"]), _q(rng, V["across"]), _q(rng, V["peak"])
    if form in ("trail", "chain"):
        across = min(across, L / 3.46 / 5.0)                        # a trail is a trail: at least five times longer than wide
    count = max(1, int(round(_q(rng, V["count"]))))
    g0 = _q(rng, V["grain"])
    off = float(np.clip(_q(rng, V["angle_off"]), 0.0, 90.0)) * (1.0 if rng.random() < 0.5 else -1.0)
    half = int((0.5 * L + 4 * across + 4 * g0) * WORK) + 16
    O = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
    n = 96
    x, y = ST.way(rng, n, L, rng.uniform(0.0, 0.5), 0.25 if form != "chain" else 0.08)
    x, y = ST._turn(x, y, off)
    hd = np.arctan2(np.gradient(y), np.gradient(x))
    soft = V["soft"]

    def frag(i, lat, size, a, e=None):
        nx, ny = -math.sin(hd[i]), math.cos(hd[i])
        _stamp(O, grain(rng, max(size, 0.6 / WORK), rng.uniform(1.0, 2.2) if e is None else e, min(soft, 4.6), 0.15, hd[i] + rng.normal(0, 0.4)),
               half + (x[i] + lat * nx) * WORK, half + (y[i] + lat * ny) * WORK, a)

    if form == "solid":                                             # one ragged body: lobes overlapping along a short way
        k = int(rng.integers(4, 9))
        for j in range(k):
            i = int((j + 0.5) / k * (n - 1))
            frag(i, rng.normal(0, 0.35 * across), across * rng.uniform(0.75, 1.25), rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.6))
        for _ in range(count - 1):
            frag(int(rng.integers(0, n)), across * rng.uniform(3.5, 6.0) * (1 if rng.random() < 0.5 else -1), across * rng.uniform(0.3, 0.6), rng.uniform(0.5, 0.9))
    elif form == "chain":                                           # a roller's mark: even steps, each a little early or late
        jit = _q(rng, V["jitter"])
        gaps = np.maximum(1.0 + (jit * 0.9) * rng.normal(0, 1, count), 0.25)
        pos = np.cumsum(gaps)
        pos = (pos - pos[0]) / max(pos[-1] - pos[0], 1e-9) * (n - 1) * 0.96 + 0.02 * (n - 1)
        sz = g0 * np.exp(rng.normal(0, 0.3, count))
        sz[int(rng.integers(0, count))] *= 1.6
        for j in range(count):
            frag(int(pos[j]), rng.normal(0, 0.5 * across), min(float(sz[j]), 0.28 * L / count), rng.uniform(0.55, 1.0))
    else:
        sz = _sizes(rng, count, 0.16)
        if form == "patch":                                         # a main lump, a few fragments around it
            frag(n // 2, 0.0, min(across * 0.9, 0.3 * L), 1.0, rng.uniform(1.0, 1.6))
            for j in range(count - 1):
                frag(int(rng.integers(0, n)), across * rng.uniform(2.2, 4.0) * (1 if rng.random() < 0.5 else -1), g0 * float(sz[j]) * 0.9,
                     float(np.clip(0.7 * math.exp(rng.normal(0, 0.5)), 0.2, 1.0)))
        else:                                                       # trail: at random along the way; cloud: all over the patch
            for j in range(count):
                i = int(rng.integers(0, n)) if form == "trail" else int(np.clip(rng.normal(0.5, 0.2), 0, 1) * (n - 1))
                frag(i, rng.normal(0, across * (1.0 if form == "trail" else 1.3)), g0 * 1.9 * float(sz[j]),
                     float(np.clip(0.7 * math.exp(rng.normal(0, 0.6)), 0.15, 1.0)))
    return O, peak, None


def varieties(kind):
    """[(name, share)] of a kind, shares summing to one."""
    V = VARIETIES[kind]
    tot = sum(v["share"] for v in V.values())
    return [(k, v["share"] / tot) for k, v in V.items()]


TRIES = 6                         # a mark that does not read as its variety on the bench is made again, this often


def make(kind, rng, variety=None):
    """one mark of kind "dust", "dirt" or "abrasion" -> piece dict (no source yet; "variety" names what it is), or
    None when its drawing does not hold. Every mark is read back on the measuring bench: its edge softness is
    solved against the measure, and one that does not read as its variety is made again."""
    if kind not in VARIETIES:
        raise ValueError("the speck core makes %s, not %r" % (", ".join(VARIETIES), kind))
    ME, SY = _mod("ph_film_measure"), _mod("ph_film_synth")
    if variety is None:
        names = varieties(kind)
        variety = names[int(rng.choice(len(names), p=[s for _, s in names]))][0]
    V = VARIETIES[kind][variety]
    light = (rng.random() < V["light"]) if kind == "abrasion" else kind == "dust"
    last = None
    for _ in range(TRIES):
        seed = int(rng.integers(0, 2 ** 31 - 1))
        k, good, p, r, best = 1.0, 1.0, None, None, None
        for _ in range(6):
            O, peak, want = (_rub(np.random.default_rng(seed), V) if kind == "abrasion" else _speck(np.random.default_rng(seed), V, k))
            top = float(np.percentile(O[O > 0], 98)) if (O > 0).any() else 0.0      # the peak as a mark's file states it:
            q = SY._outline_piece(np.clip(O * peak / max(top, 1e-9), 0.0, 1.0).astype(np.float32), kind, light)   # a dense core saturates
            m = ME.measures(q) if q is not None else None
            if m is None:                                           # too soft to be drawn back: halfway to the last that held
                if best is None and k == 1.0:
                    break
                k = 0.5 * (k + good)
                continue
            miss = abs(math.log(m["soft"] / want)) if want else 0.0
            if best is None or miss < best:
                best, p, r, good = miss, q, m, k
            if miss < 0.1:
                break
            k = float(np.clip(k * float(np.clip(want / m["soft"], 0.6, 1.6)), 0.3, 6.0))
        if r is None:
            continue
        last = p
        if ME.family(r)[1] == variety:
            break
    if last is not None:
        last["variety"] = variety
    return last
