"""Polyhedron film slip (v1652, defect generator D6) -- the picture slips in the window, made from numbers.

When the film loses its loop or jumps a perforation, the picture stands too high or too low in the window: the frame
line -- the bar between two pictures -- comes into view, and beyond it the next picture's edge. For a few frames; then
the film catches again. Or it runs through: the picture rolls past once.

Measured on a film strip scanned on its perforation (1384 frames): the frame line is 1.74 % of the frame pitch thick
and as dark as the border; while it stands, the picture trembles by 0.18 % of its height from frame to frame.

NOT measured -- none of the clips shows a projector losing its frame: how often it happens (OFTEN, by wear level),
how far the picture jumps (JUMP), how long until it catches (HOLD, ROLL). These are set here, and named as set.

    plan(n, seed, per_minute) -> episodes (numbers)
    shift(ep, frame, n) -> how far the picture stands off in this frame, in frame pitches (None: not slipping)
    lay(x, eps, frame, n) -> the frame as it stands in the window
"""
import math

import numpy as np

LINE = 0.0174                 # the frame line, share of the frame pitch (measured)
LINE_TONE = 0.02              # as dark as the border (measured on the gates: 0 to 0.12)
TREMBLE = 0.0018              # from frame to frame while it stands off (measured)
# set, not measured
OFTEN = {"faint (barely visible)": 0.0, "light wear": 0.0, "worn print": 0.5, "heavily worn": 1.0, "badly scratched": 2.0}   # a minute
MINUTE = 1440
JUMP = (0.12, 0.04, 0.45)     # how far the picture jumps, share of the pitch (median, low, high)
HOLD = (4.0, 2.0, 12.0)       # frames until the film catches again
ROLLS = 0.25                  # one slip in four runs through: the picture rolls past once ...
ROLL = (8.0, 5.0, 14.0)       # ... in so many frames


def _q(rng, t):
    m, lo, hi = t
    u = rng.random()
    return float(m + (hi - m) * (2 * u - 1) ** 2 if u >= 0.5 else m - (m - lo) * (1 - 2 * u) ** 2)


def per_minute(level):
    return float(OFTEN.get(str(level), 0.5))


def plan(n, seed, per_min):
    n = int(n)
    rs = np.random.default_rng([int(seed) & 0x7FFFFFFF, 1652])
    want = float(per_min) * n / float(MINUTE)
    k = int(math.floor(want)) + (1 if rs.random() < want - math.floor(want) else 0)
    eps = []
    for _ in range(k):
        roll = bool(rs.random() < ROLLS)
        eps.append({"t": int(rs.integers(0, n)), "n": int(round(min(_q(rs, ROLL if roll else HOLD), max(2, n // 4)))), "roll": roll,
                    "by": round((1.0 if roll else _q(rs, JUMP)) * (1 if rs.random() < 0.5 else -1), 4), "seed": int(rs.integers(1, 2 ** 31 - 1))})
    return eps


# v1670: a film that HOPS -- followed on a Super 8 leader clip (830 pictures, the hole's place picture by picture):
# the film rests at its place (within 0.03 of a hole's height in 7 pictures of 10) and hops away for one or two
# pictures, up or down, by 0.1 to 1.5 of a hole's height (the median near 0.5: 13 % of the frame's height, between
# 3 % and 38 %), then is back. The hops come in busy stretches (one every 4 pictures at the median) with calm ones
# between (a tenth of the rests longer than 18 pictures); over the whole clip about 100 hops a minute.
HOP = (0.13, 0.03, 0.38)      # how far, share of the pitch (median, low, high)
HOP_FRAMES = (1, 2)           # how long it stays away
HOP_TWO = 0.3                 # share of hops that last two pictures
HOP_EVERY = 4.0               # pictures from one hop to the next in a busy stretch (mean)
HOP_BUSY = (24, 150)          # a busy stretch lasts so many frames ...
HOP_CALM = (48, 240)          # ... a calm one so many


def plan_hops(n, seed, much=1.0):
    """v1670: the hops of n frames -> episodes as plan() makes them (short ones). much scales how often.
    v1672: a hop moves the film beside the picture -- hole, margin -- not the picture (ph_film_recipe.slip() leaves
    them out): on the clip the picture area stands and no frame line ever shows; a film laid over a picture hops."""
    n = int(n)
    rs = np.random.default_rng([int(seed) & 0x7FFFFFFF, 1670])
    eps, t = [], int(rs.integers(0, HOP_CALM[0]))          # the first busy stretch comes within two seconds
    while t < n and float(much) > 0:
        end = t + int(rs.integers(HOP_BUSY[0], HOP_BUSY[1]))
        while t < min(end, n):
            k = 2 if rs.random() < HOP_TWO else 1
            by = float(np.clip(HOP[0] * math.exp(0.7 * rs.normal()), HOP[1], HOP[2])) * (1 if rs.random() < 0.5 else -1)
            eps.append({"t": int(t), "n": k, "roll": False, "by": round(by, 4), "seed": int(rs.integers(1, 2 ** 31 - 1)), "hop": True})
            t += k + 1 + int(rs.geometric(min(1.0, float(much) / HOP_EVERY)))
        t = end + int(rs.integers(HOP_CALM[0], HOP_CALM[1]))
    return [e for e in eps if e["t"] + e["n"] <= n]


def shift(ep, frame, n):
    """how far the picture stands off in this frame, in frame pitches -- None when the film runs true."""
    k = (int(frame) - ep["t"]) % int(n)
    if k >= ep["n"]:
        return None
    tr = TREMBLE * float(np.random.default_rng([ep["seed"], k]).normal())
    if ep["roll"]:
        return ep["by"] * (k + 0.5) / ep["n"] + tr          # runs through: a whole pitch over the episode
    return ep["by"] + tr


def stand(x, s):
    """the frame x (H, W, 3) standing off by s frame pitches: the frame line in view, the neighbouring picture beyond it
    (the clip's own frame stands in for it -- neighbouring frames of a film are nearly the same picture)."""
    H = x.shape[0]
    P = H * (1.0 + LINE)
    src = (np.arange(H, dtype=np.float64) + 0.5 + s * P) % P             # where on the strip each row of the window looks
    a = np.clip(np.minimum(H - src, src - 0.0) + 0.5, 0.0, 1.0)          # 1 on a picture, 0 on the line, a pixel of edge
    a = np.where(src >= H, np.clip(np.minimum(src - H, P - src) * -1 + 0.5, 0.0, 1.0), a).astype(np.float32)
    rows = np.clip(src.astype(np.int64), 0, H - 1)
    return x[rows] * a[:, None, None] + LINE_TONE * (1.0 - a[:, None, None])


def lay(x, eps, frame, n):
    for ep in eps or ():
        s = shift(ep, frame, n)
        if s is not None:
            return stand(x, s)
    return x


def describe(eps, n):
    if not eps:
        return "the picture does not slip in these %d frames" % n
    hops = [e for e in eps if e.get("hop")]
    if hops:                                               # v1670
        rest = [e for e in eps if not e.get("hop")]
        return "the perforation hops %d times in %d frames (for one or two pictures, by %d %% of the height at the median; the picture stands)%s" % (
            len(hops), n, round(100 * float(np.median([abs(e["by"]) for e in hops]))), ("; and " + describe(rest, n)) if rest else "")
    return "the picture slips %d time%s in %d frames: %s" % (len(eps), "" if len(eps) == 1 else "s", n, "; ".join(
        ("at frame %d it rolls through in %d frames" % (e["t"], e["n"])) if e["roll"] else
        ("at frame %d by %d %% of its height for %d frames" % (e["t"], round(100 * abs(e["by"])), e["n"])) for e in eps[:4]) + (" ..." if len(eps) > 4 else ""))
