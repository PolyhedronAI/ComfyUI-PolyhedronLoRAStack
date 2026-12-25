# -*- coding: utf-8 -*-
"""Polyhedron Film Stroke Core -- running lines, scratches and hairs in all their varieties, made from numbers.

The first generator (ph_film_synth, v1636) drew one form per kind: a stroke was a sine bow, a running line one even
run. Measured against a harvest (ph_film_measure) that reaches a third of what is found on film. This core builds a
stroke from three processes instead, and every variety is a named set of numbers for them:

  the way      a heading that turns: a steady bow, waves, a restless hand (the sharpest kink of the measured ones),
               corners, a loop
  the contact  where the mark took: one run, a few dashes, a string of beads -- run and gap lengths drawn, the
               share of the way that is marked kept
  the profile  width and strength along the way, each wandering by a measured amount; thick or thin ends

A stroke that holds as one path is kept as a path (the library's "stroke" form). Three varieties are no single path
on film -- a trail of fragments, a thick gouge or fibre clump, a thick soft-edged stroke: those are rastered and kept
as outlines, as a harvested one would be.

VARIETIES carries, per kind and variety, its share and the measured medians and 10th / 90th percentiles (20.12.2026,
458 harvested marks of four sources; sizes are shares of the frame's width, angles radians over a stroke of 48
steps). Only these numbers are in here -- no shape of any harvested mark.

  make(kind, rng, variety=None)   one mark of kind "line", "scratch" or "hair" -> piece dict, or None when its
                                  drawing does not hold; variety: a name of VARIETIES[kind] (None = drawn by share)
"""
import math
import os
import sys

import numpy as np

STEPS = 48                        # steps of a stroke's way (the measure reads a stroke at the same number)
LINE_STEPS = 256
LINE_LENGTH = 1.78                # a running line is longer than the tallest frame (16:9 upright)
RUN_LEVELS = 0.55                 # the pieces of a dashed stroke differ in strength by this (log std)
# v1656: scratches against the measure (86 harvested): too short at the 90th percentile (one spread for both halves
# of a skewed measure) and their fragments too evenly spaced. For them the numbers are drawn split and the fragments
# of a trail gather. Lines and hairs met the measure (3 %, 6 % without a neighbour) and keep the draws of v1644.
SPLIT = ("scratch",)
WAVY_SCRATCH = 0.01                # v1661 (Frank 21.12.: "these wavy lines must come very, very rarely -- they look unreal"):
WAVY_HAIR = 0.02                   #   harvested 0.10 of the scratches and 0.07 of the hairs; the rest of each kind keeps its proportions
# v1687 (Frank 23.12.: "solid running lines instead of these waves -- they may come, but very, very rarely on official
# Hollywood films"): a running line is cut by a roller or a guide while the film runs past, so it follows the film's edge.
# The wandering of VARIETIES["line"]["xrange"] (3 % of the width) was read off overlay clips; one line in fifty keeps it.
WAVY_LINE = 0.02
STRAIGHT = (0.0007, 0.0003, 0.0016)   # how far a straight one leaves its straight (share of the width; set, not measured)
STRAIGHT_MAX = 0.003              # a line within this counts as straight where it is laid down (ph_film_recipe.World._line)
TRAIL_GAPS = 0.8                  # v1656: gamma shape of the gaps between the fragments of a trail (spread 1/sqrt(0.8) = 1.1)
GAP_FLOOR = 0.34                  # inside a run the strength stays above this share of its peak (a gap is the contact's)
WORK = 3000                       # width the outline varieties are rastered at
# angle off the film's run, six bins of 15 degrees (0 = with the film), per kind
ANGLE_OFF = {"scratch": (0.186, 0.047, 0.058, 0.105, 0.070, 0.535), "hair": (0.096, 0.157, 0.072, 0.108, 0.217, 0.349)}

# (median, 10th, 90th percentile); "pieces": runs along the way; "on": share of the way that is marked
VARIETIES = {
    "line": {
        "clean and even": {"share": 0.33, "width": (0.00336, 0.00235, 0.00658), "peak": (0.896, 0.494, 0.98),
                           "wcv": (0.109, 0.053, 0.174), "acv": (0.138, 0.073, 0.234), "on": (1.0, 0.96, 1.0),
                           "xrange": (0.0314, 0.0085, 0.0851), "pieces": (1, 1, 2)},
        "broken in 3-7 runs": {"share": 0.26, "width": (0.00322, 0.00199, 0.00652), "peak": (0.865, 0.684, 0.936),
                               "wcv": (0.175, 0.126, 0.239), "acv": (0.238, 0.19, 0.345), "on": (0.924, 0.778, 0.97),
                               "xrange": (0.0462, 0.0174, 0.0866), "pieces": (5, 3, 6)},
        "beaded (8+ pieces)": {"share": 0.36, "width": (0.00256, 0.00178, 0.00337), "peak": (0.804, 0.598, 0.932),
                               "wcv": (0.212, 0.125, 0.319), "acv": (0.30, 0.237, 0.357), "on": (0.828, 0.483, 0.902),
                               "xrange": (0.0236, 0.0071, 0.0534), "pieces": (14, 8, 20)},
        "one run, swelling width": {"share": 0.05, "width": (0.00399, 0.00296, 0.00733), "peak": (0.942, 0.731, 0.965),
                                    "wcv": (0.29, 0.27, 0.34), "acv": (0.171, 0.091, 0.20), "on": (1.0, 0.96, 1.0),
                                    "xrange": (0.0131, 0.0126, 0.0146), "pieces": (1, 1, 2)},
    },
    "scratch": {
        "straight hairline": {"share": 0.37, "light": 0.72, "length": (0.0151, 0.0099, 0.0549), "width": (0.000721, 0.000334, 0.0012),
                              "peak": (0.541, 0.162, 0.835), "wcv": (0.239, 0.17, 0.29), "acv": (0.26, 0.171, 0.386),
                              "kink": (0.098, 0.078, 0.169), "net": (0.141, 0.03, 0.227), "pieces": (1.3, 1, 2.2), "on": (0.97, 0.82, 1.0),
                              "endfat": (0.818, 0.642, 0.989)},
        "straight, uneven width or blob end": {"share": 0.05, "light": 0.75, "length": (0.0197, 0.012, 0.0271), "width": (0.000584, 0.000381, 0.000916),
                                               "peak": (0.517, 0.238, 0.739), "wcv": (0.447, 0.389, 0.487), "acv": (0.315, 0.235, 0.358),
                                               "kink": (0.162, 0.066, 0.225), "net": (0.187, 0.082, 0.203), "pieces": (1, 1, 2), "on": (0.9, 0.7, 1.0),
                                               "endfat": (1.5, 1.38, 1.9)},
        "dashed (3+ pieces)": {"share": 0.17, "light": 0.31, "length": (0.0377, 0.0185, 0.155), "width": (0.000412, 0.000282, 0.000732),
                               "peak": (0.271, 0.107, 0.574), "wcv": (0.258, 0.196, 0.349), "acv": (0.347, 0.279, 0.467),
                               "kink": (0.214, 0.105, 0.277), "net": (0.14, 0.017, 0.352), "pieces": (5, 4, 9), "on": (0.744, 0.577, 0.921),
                               "endfat": (0.829, 0.66, 1.02), "spread": 1.6},
        "trail of fragments": {"share": 0.16, "light": 0.20, "form": "trail", "length": (0.0585, 0.0236, 0.194), "thick": (0.00106, 0.00081, 0.00199),
                               "peak": (0.525, 0.211, 0.723), "crumbs": (7, 4, 27), "kink": (0.2, 0.1, 0.3), "net": (0.15, 0.03, 0.35)},
        "thick gouge or fibre clump": {"share": 0.03, "light": 1.0, "form": "gouge", "length": (0.0198, 0.0156, 0.024), "thick": (0.00148, 0.00124, 0.00173),
                                       "peak": (0.219, 0.217, 0.5), "crumbs": (2, 1, 3), "kink": (0.3, 0.2, 0.5), "net": (0.3, 0.1, 0.6)},
        "thick or soft-edged": {"share": 0.09, "light": 0.75, "form": "soft", "length": (0.0169, 0.0119, 0.0465), "thick": (0.000763, 0.000561, 0.00146),
                                "peak": (0.246, 0.177, 0.712), "crumbs": (2, 1, 3), "kink": (0.2, 0.1, 0.3), "net": (0.2, 0.05, 0.4)},
        "wavy or S-shaped": {"share": WAVY_SCRATCH, "light": 0.89, "length": (0.0646, 0.0528, 0.0764), "width": (0.0008, 0.00054, 0.00299),
                             "peak": (0.62, 0.141, 0.731), "wcv": (0.399, 0.275, 0.67), "acv": (0.244, 0.165, 0.32),
                             "kink": (0.399, 0.263, 0.752), "net": (0.141, 0.021, 0.396), "waves": (2, 1.5, 3.2), "turn": (1.78, 0.95, 4.05), "pieces": (1, 1, 2),
                             "on": (1.0, 0.884, 1.0), "endfat": (0.67, 0.491, 1.14)},
        "single arc": {"share": 0.01, "light": 0.5, "length": (0.04, 0.02, 0.07), "width": (0.0007, 0.0005, 0.0011),
                       "peak": (0.5, 0.25, 0.8), "wcv": (0.244, 0.167, 0.345), "acv": (0.3, 0.2, 0.37),
                       "kink": (0.25, 0.15, 0.4), "net": (0.698, 0.603, 1.2), "pieces": (1, 1, 2), "on": (0.96, 0.9, 1.0), "endfat": (1.0, 0.8, 1.2)},
    },
    "hair": {
        "straight hairline": {"share": 0.10, "light": 0.5, "length": (0.0146, 0.0089, 0.022), "width": (0.000464, 0.00044, 0.0006),
                              "peak": (0.649, 0.255, 0.801), "wcv": (0.206, 0.139, 0.274), "acv": (0.293, 0.257, 0.329),
                              "kink": (0.15, 0.12, 0.2), "net": (0.4, 0.3, 0.41), "pieces": (1, 1, 2), "on": (0.861, 0.82, 0.95),
                              "endfat": (0.772, 0.734, 0.9)},
        "straight, uneven width or blob end": {"share": 0.03, "light": 0.8, "length": (0.026, 0.02, 0.03), "width": (0.000835, 0.000597, 0.00107),
                                               "peak": (0.635, 0.572, 0.697), "wcv": (0.546, 0.45, 0.6), "acv": (0.26, 0.222, 0.298),
                                               "kink": (0.222, 0.2, 0.3), "net": (0.235, 0.199, 0.4), "pieces": (1, 1, 1), "on": (1.0, 0.95, 1.0),
                                               "endfat": (1.5, 1.38, 1.9)},
        "dashed (3+ pieces)": {"share": 0.08, "light": 0.14, "length": (0.0413, 0.0287, 0.0735), "width": (0.000562, 0.00043, 0.000837),
                               "peak": (0.355, 0.217, 0.696), "wcv": (0.298, 0.214, 0.329), "acv": (0.336, 0.311, 0.432),
                               "kink": (0.384, 0.217, 0.606), "net": (0.677, 0.39, 0.891), "waves": (1.5, 0.5, 3.5), "turn": (2.71, 1.12, 3.92), "pieces": (6, 4, 8),
                               "on": (0.716, 0.637, 0.86), "endfat": (0.669, 0.563, 0.858)},
        "trail of fragments": {"share": 0.19, "light": 0.5, "form": "trail", "length": (0.0206, 0.0085, 0.0537), "thick": (0.00121, 0.00075, 0.00443),
                               "peak": (0.44, 0.191, 0.665), "crumbs": (4, 4, 9), "kink": (0.5, 0.3, 0.9), "net": (0.9, 0.3, 1.8)},
        "thick gouge or fibre clump": {"share": 0.31, "light": 0.73, "form": "gouge", "length": (0.0132, 0.0086, 0.0219), "thick": (0.00131, 0.00078, 0.00208),
                                       "peak": (0.642, 0.205, 0.804), "crumbs": (2, 1, 3), "kink": (0.5, 0.3, 0.9), "net": (0.9, 0.3, 1.8)},
        "thick or soft-edged": {"share": 0.10, "light": 0.88, "form": "soft", "length": (0.0156, 0.0104, 0.0357), "thick": (0.000825, 0.000521, 0.00166),
                                "peak": (0.522, 0.217, 0.621), "crumbs": (2, 1, 3), "kink": (0.4, 0.25, 0.7), "net": (0.6, 0.2, 1.2)},
        "kinked (sharp corner)": {"share": 0.05, "light": 0.25, "length": (0.0594, 0.0404, 0.0732), "width": (0.000471, 0.00044, 0.000806),
                                  "peak": (0.516, 0.351, 0.801), "wcv": (0.46, 0.296, 0.587), "acv": (0.298, 0.243, 0.422),
                                  "kink": (0.5, 0.3, 0.8), "corner": (1.28, 1.21, 2.28), "net": (0.5, 0.167, 1.2), "pieces": (2, 1, 4),
                                  "on": (0.842, 0.6, 0.992), "endfat": (0.905, 0.7, 1.07)},
        "wavy or S-shaped": {"share": WAVY_HAIR, "light": 0.67, "length": (0.0279, 0.0187, 0.0406), "width": (0.0008, 0.000503, 0.00205),
                             "peak": (0.698, 0.499, 0.839), "wcv": (0.267, 0.203, 0.367), "acv": (0.266, 0.209, 0.305),
                             "kink": (0.62, 0.327, 0.827), "net": (0.3, 0.1, 0.48), "waves": (1.4, 1.0, 3.3), "turn": (2.22, 1.14, 2.96), "pieces": (1, 1, 2),
                             "on": (0.974, 0.947, 1.0), "endfat": (0.715, 0.457, 0.933)},
        "single arc": {"share": 0.05, "light": 0.75, "length": (0.0499, 0.0283, 0.0773), "width": (0.000738, 0.00051, 0.00115),
                       "peak": (0.712, 0.396, 0.876), "wcv": (0.244, 0.167, 0.345), "acv": (0.322, 0.279, 0.373),
                       "kink": (0.377, 0.191, 0.54), "net": (0.698, 0.603, 1.48), "pieces": (1, 1, 2), "on": (0.962, 0.939, 0.994),
                       "endfat": (1.02, 0.885, 1.23)},
        "loop, curl or knot": {"share": 0.02, "light": 1.0, "length": (0.0782, 0.0428, 0.114), "width": (0.0012, 0.0008, 0.003),
                               "peak": (0.42, 0.339, 0.5), "wcv": (0.407, 0.348, 0.466), "acv": (0.216, 0.189, 0.243),
                               "kink": (0.9, 0.6, 1.3), "net": (6.6, 5.9, 8.0), "pieces": (1, 1, 2), "on": (0.95, 0.86, 1.0),
                               "endfat": (0.661, 0.452, 0.87)},
    },
}
LINE_FRAMES_SHORT = (1, 2)        # as ph_film_synth: half the running lines flash, half stand
LINE_FRAMES_LONG = (8, 48)


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return __import__(name)


class _Split:
    """v1656: the random stream of a kind in SPLIT -- the same numbers, drawn split by _q (see SPLIT)."""
    def __init__(self, rng):
        self.rng = rng

    def __getattr__(self, k):
        return getattr(self.rng, k)


def _q(rng, q):
    """a value from (median, 10th, 90th): log-normal through the median, held inside the two stretched by a fifth.
    For a kind in SPLIT (v1656): one spread above the median and one below."""
    med, lo, hi = q
    if med <= 0 or hi <= lo:
        return float(med)
    if not isinstance(rng, _Split):
        s = max(1e-6, (math.log(max(hi, 1e-12) / med) + math.log(med / max(lo, 1e-12))) / (2 * 1.2816))
        return float(np.clip(med * math.exp(rng.normal(0.0, s)), lo * 0.85, hi * 1.2))
    # v1656: one log-normal spread above the median and one below, so the 10th AND the 90th percentile come out as
    # measured (one spread for both halves drew a skewed measure -- long scratches -- a third short at the 90th)
    z = rng.normal(0.0, 1.0)
    s = max(1e-6, math.log(max(hi, 1e-12) / med) if z > 0 else math.log(med / max(lo, 1e-12))) / 1.2816
    return float(np.clip(med * math.exp(z * s), lo * 0.85, hi * 1.2))


def _wander(rng, n, reach):
    """a wandering curve of n samples (each remembers its neighbours over `reach` samples), mean 0, std 1."""
    k = max(1, int(round(reach)))
    v = rng.normal(0.0, 1.0, n + 2 * k)
    if k > 1:
        v = np.convolve(v, np.hanning(2 * k + 1), "same")
    v = v[k:k + n]
    v = v - v.mean()
    return v / (float(v.std()) or 1.0)


def _kink_of(dth):
    sm = np.convolve(dth, np.ones(5) / 5, "valid")
    return float(np.abs(sm).max() * 5)


def way(rng, n, length, net=0.0, kink=0.1, waves=0.0, corner=0.0, turn=0.0):
    """the path of a stroke: n points, `length` long, starting upward. net: the heading's change from end to end;
    kink: the sharpest turn over five steps a restless hand leaves; waves: full swings of the heading, all its
    turning summing to `turn`; corner: one sharp turn of that angle somewhere in the middle. -> (x, y) around their middle."""
    m = n - 2                                                       # changes of heading
    sign = 1.0 if rng.random() < 0.5 else -1.0
    base = np.full(m, sign * net / m)
    if waves > 0:
        u = np.arange(m) / float(m)
        amp = max(turn - net, 0.3) * math.pi / (2.0 * m)          # mean |cos| = 2 / pi
        base = base + amp * np.cos(2 * math.pi * waves * u + rng.uniform(0, 2 * math.pi))
    if corner > 0:
        c = int(rng.integers(m // 4, 3 * m // 4))
        base[c:c + 2] += (1.0 if rng.random() < 0.5 else -1.0) * corner / 2.0
    noise = _wander(rng, m, 5)
    s = 0.0
    if kink > 0:                                                    # the restless share, scaled until the measure reads `kink`
        want = max(kink, _kink_of(base) * 1.02) if corner <= 0 else 0.35 * kink
        lo, hi = 0.0, 1.0
        while _kink_of(base + hi * noise) < want and hi < 64:
            hi *= 2
        for _ in range(24):
            s = 0.5 * (lo + hi)
            if _kink_of(base + s * noise) < want:
                lo = s
            else:
                hi = s
    th = np.r_[0.0, np.cumsum(base + s * noise)] + math.pi / 2
    step = length / (n - 1)
    x = np.r_[0.0, np.cumsum(np.cos(th))] * step
    y = np.r_[0.0, np.cumsum(np.sin(th))] * step
    return x - 0.5 * (x.min() + x.max()), y - 0.5 * (y.min() + y.max())


def contact(rng, n, pieces, on, spread=1.0):
    """where the mark took: `pieces` runs over n samples, the share `on` of them marked -> 0..1 per sample (runs
    with soft ends). Run lengths vary by a factor of two, gaps by more."""
    pieces = int(max(1, min(pieces, n // 3)))
    if pieces == 1 and on >= 0.985:
        return np.ones(n)
    on = float(np.clip(on, pieces * 2.0 / n, 1.0 - max(0, pieces - 1) * 1.0 / n))
    runs = np.exp(rng.normal(0, 0.7 * spread, pieces))
    gaps = np.exp(rng.normal(0, 1.0 * spread, pieces + 1))
    gaps[0] *= rng.random() * 0.6
    gaps[-1] *= rng.random() * 0.6
    if pieces == 1:
        gaps[rng.integers(0, 2)] *= 0.1
    runs = np.maximum(runs / runs.sum() * on * n, 2.0)
    free = max(n - runs.sum(), 0.0)
    gaps = gaps / gaps.sum() * free
    if pieces > 1:
        gaps[1:-1] = np.maximum(gaps[1:-1], 1.2)                    # a gap is a gap
    out = np.zeros(n)
    pos = gaps[0]
    t = np.arange(n) + 0.5
    for i in range(pieces):
        out = np.maximum(out, np.clip(np.minimum(t - pos, pos + runs[i] - t) + 0.5, 0.0, 1.0))
        pos += runs[i] + gaps[i + 1]
    return out


def _vary(rng, n, cv, reach, where=None):
    """a positive profile of mean 1 whose std / mean reads `cv` (over the samples `where`)."""
    g = _wander(rng, n, reach)
    w = np.ones(n, bool) if where is None else where
    if cv <= 0 or w.sum() < 3:
        return np.ones(n)
    lo, hi = 0.0, 3.0
    for _ in range(30):
        s = 0.5 * (lo + hi)
        v = np.exp(s * g)[w]
        if v.std() / v.mean() < cv:
            lo = s
        else:
            hi = s
    v = np.exp(s * g)
    return v / v[w].mean()


def _turn(x, y, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return x * c - y * s, x * s + y * c


def _angle(rng, kind):
    """degrees off the film's run, by the kind's measured shares, to either side."""
    h = np.asarray(ANGLE_OFF[kind], np.float64)
    b = int(rng.choice(6, p=h / h.sum()))
    return float((b + rng.random()) * 15.0 * (1.0 if rng.random() < 0.5 else -1.0))


def _stroke_piece(kind, x, y, w, a, light):
    P = np.c_[x, y]
    chord = math.hypot(x[-1] - x[0], y[-1] - y[0])
    dev = np.abs((x - x[0]) * (y[-1] - y[0]) - (y - y[0]) * (x[-1] - x[0])) / max(chord, 1e-9)
    seg = np.hypot(np.diff(x), np.diff(y))
    return {"type": kind, "light": bool(light), "peak": round(float(a.max()), 4),
            "ink": round(float((w * a)[:-1] @ seg), 9), "extent": round(float(max(np.ptp(x), np.ptp(y))), 6),
            "length": round(float(seg.sum()), 6), "bend": round(float(dev.max() / max(chord, 1e-9)), 4), "fit": 1.0,
            "shape": {"form": "stroke", "path": [[round(float(p), 6), round(float(q), 6)] for p, q in P],
                      "w": [round(float(v), 7) for v in w], "a": [round(float(v), 4) for v in a]}}


def _runs_of(c):
    """the runs of a contact -> a label per sample (0 = gap), the number of runs."""
    on = c > 0.5
    lab = np.cumsum(np.diff(np.r_[0, on.astype(np.int8)]) == 1) * on
    return lab, int(lab.max())


def _profile(rng, V, n):
    """contact, strength and width along a stroke of variety numbers V -> (w, a)."""
    c = contact(rng, n, int(round(_q(rng, V["pieces"]))), min(1.0, _q(rng, V["on"])), V.get("spread", 1.0))   # v1656
    on = c > 0.5
    t = np.linspace(0.0, 1.0, n)
    a = _vary(rng, n, _q(rng, V["acv"]), 3, on)
    a = np.maximum(a, GAP_FLOOR * float(a[on].max())) * c           # inside a run the mark never thins to a gap
    lab, k = _runs_of(c)
    if k >= 3:                                                      # every piece took with its own strength
        lv = np.exp(rng.normal(0.0, RUN_LEVELS, k + 1))
        a = a * (lv / lv[1:].max())[lab]
    a = np.clip(a * _q(rng, V["peak"]) / max(float(a.max()), 1e-9), 0.0, 1.0)
    w0, cv, fat = _q(rng, V["width"]), _q(rng, V["wcv"]), _q(rng, V["endfat"])
    g = _wander(rng, n, 3)
    m = max(2, n // 8)
    read = lambda v: max(v[:m].mean(), v[-m:].mean()) / np.median(v)
    side = t if rng.random() < 0.5 else 1.0 - t
    s = 0.3
    for _ in range(4):                                              # wander and ends solved together against the measure
        w = np.exp(s * g)
        up = fat > read(w)
        e = np.exp(-0.5 * (side / 0.07) ** 2) if up else -np.maximum(0.0, 1.0 - np.minimum(t, 1.0 - t) / 0.22)
        lo, hi = 0.0, (6.0 if up else 0.97)
        for _ in range(22):
            d = 0.5 * (lo + hi)
            if (read(w * (1.0 + d * e)) < fat) == up:
                lo = d
            else:
                hi = d
        w = w * (1.0 + d * e)
        got = float(w.std() / w.mean())
        if abs(got - cv) < 0.01 or (got > cv and s < 1e-3):
            break
        s = float(np.clip(s * (cv / max(got, 1e-6)) ** 1.5, 0.0, 3.0))
    return np.maximum(w * w0 / float(np.median(w)), 2e-5), a


def _blur(O, sigma):
    """a Gaussian blur (three box passes), numpy only."""
    if sigma < 0.3:
        return O
    r = max(1, int(round(sigma * 0.866)))                           # three boxes of 2r+1: sigma ~ r * sqrt(4/3) ... r+0.5
    for ax in (0, 1):
        for _ in range(3):
            pad = [(0, 0), (0, 0)]
            pad[ax] = (r + 1, r)
            c = np.cumsum(np.pad(O, pad, mode="edge"), axis=ax, dtype=np.float64)
            n = O.shape[ax]
            O = ((np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(c, np.arange(0, n), axis=ax)) / (2 * r + 1)).astype(np.float32)
    return O


def _body(rng, kind, V):
    """the three varieties that are no single path -> opacity map at WORK px. `thick` is the body's spread across
    (a standard deviation, as the measure reads it)."""
    PC = _mod("ph_film_pieces")
    form = V["form"]
    L, thick, peak = _q(rng, V["length"]), _q(rng, V["thick"]), _q(rng, V["peak"])
    n = 4 * STEPS
    x, y = way(rng, STEPS, L, _q(rng, V["net"]), _q(rng, V["kink"]))
    x, y = _turn(x, y, _angle(rng, kind))
    u = np.linspace(0, STEPS - 1, n)
    x, y = np.interp(u, np.arange(STEPS), x), np.interp(u, np.arange(STEPS), y)
    crumbs = int(round(_q(rng, V["crumbs"])))
    half = int((0.5 * L + 6 * thick) * WORK) + 12
    S = (2 * half + 1, 2 * half + 1)
    O = np.zeros(S, np.float32)

    def put(px, py, w, a):
        sh = {"form": "stroke", "path": np.c_[px, py].tolist(), "w": np.broadcast_to(w, px.shape).tolist(),
              "a": np.broadcast_to(a, px.shape).tolist()}
        return np.maximum(O, PC.draw({"shape": sh}, WORK, half + 0.5, half + 0.5, S))

    def crumb(cx, cy, r, a, along):
        """an irregular fragment: two to four overlapping lobes, longer with the way than across."""
        out = O
        for _ in range(int(rng.integers(2, 5))):
            g = along + rng.normal(0, 0.5)
            ln = r * rng.uniform(0.6, 2.2)
            ox, oy = rng.normal(0, 0.45 * r, 2)
            t = np.linspace(-0.5, 0.5, 5)
            sh = {"form": "stroke", "path": np.c_[cx + ox + t * ln * math.cos(g), cy + oy + t * ln * math.sin(g)].tolist(),
                  "w": (r * rng.uniform(0.7, 1.3) * np.array([0.6, 0.9, 1.0, 0.9, 0.6])).tolist(),
                  "a": [float(a * rng.uniform(0.6, 1.0))] * 5}
            out = np.maximum(out, PC.draw({"shape": sh}, WORK, half + 0.5, half + 0.5, S))
        return out

    heading = np.arctan2(np.gradient(y), np.gradient(x))
    if form == "trail":                                             # fragments along the way, each a little off it
        fw = 0.8 * thick                                            # a fragment is thinner than the trail is wide
        crumbs = max(4, min(crumbs, int(L / (2.6 * fw)) or 4))
        # v1656: fragments gather along the trail (measured: their gaps vary by 0.66 of their mean, median of 86
        # scratches; evenly slotted they varied by 0.36) -- gaps drawn from a gamma of that spread
        at, slot = None, n / float(crumbs)
        if isinstance(rng, _Split):
            g = rng.gamma(TRAIL_GAPS, 1.0, crumbs + 1)
            at = np.cumsum(g)[:-1] / g.sum() * (n - 1)
        for c in range(crumbs):                                     # hairs: evenly slotted, as in v1644
            i = int(min(n - 1, max(0, at[c]))) if at is not None else int(min(n - 1, c * slot + rng.uniform(0.15, 0.85) * slot))
            O = crumb(x[i] + rng.normal(0, 0.8 * thick), y[i] + rng.normal(0, 0.8 * thick), fw * math.exp(rng.normal(0, 0.4)),
                      min(1.0, 0.6 * math.exp(rng.normal(0, 0.55))), heading[i])
        blur = 0.1 * thick
    elif form == "gouge" and kind == "hair":                        # a clump of fibres: a few thin hairs tangled together
        for _ in range(int(rng.integers(3, 7))):
            fx, fy = way(rng, STEPS, L * rng.uniform(0.7, 1.5), rng.uniform(0.8, 4.5), 0.5, 0.0)
            fx, fy = _turn(fx, fy, rng.uniform(0, 360))
            fx, fy = fx * 0.75 + rng.normal(0, 0.5 * thick), fy * 0.75 + rng.normal(0, 0.5 * thick)
            keep = (np.abs(fx) < 0.5 * L + 2 * thick) & (np.abs(fy) < 0.5 * L + 2 * thick)
            O = put(fx, fy, 0.55 * thick * _vary(rng, STEPS, 0.3, 4), np.clip(rng.uniform(0.5, 1.0) * _vary(rng, STEPS, 0.25, 4), 0, 1) * keep)
        blur = 0.18 * thick
    else:                                                           # one thick stroke, its width and strength wandering
        gouge = form == "gouge"
        ends = np.sin(np.linspace(0.12, math.pi - 0.12, n)) ** 0.5
        w = (2.2 if gouge else 1.9) * thick * _vary(rng, n, 0.4 if gouge else 0.22, 14) * (0.35 + 0.65 * ends)
        a = _vary(rng, n, 0.25, 14) * np.minimum(1.0, 0.3 + ends)
        O = put(x, y, w, np.clip(a / a.max(), 0, 1))
        for _ in range(max(0, crumbs - 1)):                         # a small piece or two close by
            i = int(rng.integers(0, n))
            r, g = rng.uniform(2.5, 4.5) * thick, rng.uniform(0, 2 * math.pi)
            O = crumb(x[i] + r * math.cos(g), y[i] + r * math.sin(g), thick * rng.uniform(0.5, 1.0), rng.uniform(0.5, 0.9), heading[i])
        blur = (0.3 if gouge else 0.6) * thick
    O = _blur(O, blur * WORK)
    return np.clip(O * peak / max(float(O.max()), 1e-9), 0.0, 1.0).astype(np.float32)


def _line(rng, V):
    n, L = LINE_STEPS, LINE_LENGTH
    y = np.linspace(-0.5, 0.5, n) * L
    t = np.linspace(-0.5, 0.5, n)
    x = rng.uniform(-1, 1) * t + rng.uniform(-0.6, 0.6) * (4 * t * t - 1 / 3.0) + 0.25 * _wander(rng, n, 40) + 0.03 * _wander(rng, n, 4)
    x = (x - x.mean()) * _q(rng, V["xrange"]) / max(float(np.ptp(x)), 1e-9)
    pieces = int(round(_q(rng, V["pieces"])))
    c = contact(rng, n, pieces, min(1.0, _q(rng, V["on"])))
    on = c > 0.5
    a = _vary(rng, n, _q(rng, V["acv"]), 4 if pieces > 2 else 10, on)
    a = np.maximum(a, GAP_FLOOR * float(a[on].max())) * c
    a = np.clip(a * _q(rng, V["peak"]) / max(float(a.max()), 1e-9), 0.0, 1.0)
    w = np.maximum(_vary(rng, n, _q(rng, V["wcv"]), 5 if pieces > 2 else 12) * _q(rng, V["width"]), 2e-5)
    fr = LINE_FRAMES_SHORT if rng.random() < 0.5 else LINE_FRAMES_LONG
    frames = int(round(math.exp(rng.uniform(math.log(fr[0]), math.log(fr[1])))))
    own = np.random.default_rng([1687] + [int(v * 1e7) for v in w[:4]])        # v1687: its own numbers -- width, breaks,
    if own.random() >= WAVY_LINE:                          # strength and time of every line stay as they were
        x = x * min(1.0, _q(own, STRAIGHT) / max(float(np.ptp(x)), 1e-9))
    return {"type": "line", "light": True, "peak": round(float(a.max()), 4), "ink": round(float((w * a).sum() * L / n), 9),
            "extent": round(L, 6), "length": round(L, 6), "bend": round(float(np.ptp(x) / L), 4), "fit": 1.0,
            "place": round(float(rng.uniform(0.05, 0.95)), 4), "time": {"frames": frames, "fps": 24.0, "at_least": False},
            "shape": {"form": "stroke", "path": [[round(float(p), 6), round(float(q), 6)] for p, q in zip(x, y)],
                      "w": [round(float(v), 7) for v in w], "a": [round(float(v), 4) for v in a]}}


def varieties(kind):
    """[(name, share)] of a kind, shares summing to one."""
    V = VARIETIES[kind]
    tot = sum(v["share"] for v in V.values())
    return [(k, v["share"] / tot) for k, v in V.items()]


def make(kind, rng, variety=None):
    """one mark of kind "line", "scratch" or "hair" -> piece dict (no source yet; "variety" names what it is), or
    None when its drawing does not hold."""
    if kind not in VARIETIES:
        raise ValueError("the stroke core makes %s, not %r" % (", ".join(VARIETIES), kind))
    if variety is None:
        names = varieties(kind)
        variety = names[int(rng.choice(len(names), p=[s for _, s in names]))][0]
    V = VARIETIES[kind][variety]
    if kind in SPLIT:                                     # v1656
        rng = _Split(rng)
    if kind == "line":
        p = _line(rng, V)
    elif "form" in V:
        O = _body(rng, kind, V)
        p = _mod("ph_film_synth")._outline_piece(O, kind, rng.random() < V["light"])
        if p is None:
            return None
    else:
        L = _q(rng, V["length"])
        x, y = way(rng, STEPS, L, _q(rng, V["net"]), _q(rng, V["kink"]), _q(rng, V["waves"]) if "waves" in V else 0.0,
                   _q(rng, V["corner"]) if "corner" in V else 0.0, _q(rng, V["turn"]) if "turn" in V else 0.0)
        x, y = _turn(x, y, _angle(rng, kind))
        w, a = _profile(rng, V, STEPS)
        p = _stroke_piece(kind, x, y, w, a, rng.random() < V["light"])
    p["variety"] = variety
    return p
