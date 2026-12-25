"""Polyhedron film light leaks (v1651, defect generator D6) -- light that got to the film, made from numbers.

A light leak is not a mark on one frame: it is an episode. For some dozen frames a large soft area of the frame is
fogged, it flickers from frame to frame, mostly it stands, now and then it travels along the film. This file plans
such episodes over a reel and lays them on, from numbers measured on an overlay clip (270 frames, five episodes):

    length of an episode      12 to 101 frames (median 28)
    share of the frame        0.16 to 0.56
    edge                      the 20-80 % transition is about a quarter of the frame's height wide (0.23 to 0.27);
                              one episode in five is sharp (0.11)
    flicker inside an episode 6 to 8 % from frame to frame
    travel                    four of five stand; one travels along the film by 1.9 % of the height per frame

NOT measured (the clip is graded and nine seconds long): how often a leak comes, its colour and how bright it is.
These are set here, and named as set: OFTEN (episodes a minute by wear level), TONES, PEAK.

    plan(n, seed, per_minute) -> episodes (numbers)
    field(ep, W, H, frame) -> (H, W) float32 0..1, the fogged area in this frame (None: no leak in this frame)
    lay(x, eps, frame, n, strength=1.0, tone="warm") -> the frame with the light on it
"""
import math

import numpy as np

LENGTH = (28.0, 12.0, 101.0)         # frames (median, low, high)
SHARE = (0.34, 0.16, 0.56)           # of the frame
SOFT = (0.245, 0.23, 0.27)           # 20-80 width, shares of the height
SHARP = 0.2                          # one episode in five ...
SOFT_SHARP = 0.107                   # ... is this sharp
FLICKER = (0.07, 0.057, 0.077)       # std of the strength from frame to frame
TRAVELS = 0.2                        # one in five travels along the film ...
TRAVEL = 0.019                       # ... by this share of the height per frame
FADE = 3                             # frames it takes to come and to go (set: the clip cuts)
# set, not measured
OFTEN = {"faint (barely visible)": 0.0, "light wear": 0.5, "worn print": 1.0, "heavily worn": 2.0, "badly scratched": 3.0}   # a minute
MINUTE = 1440
PEAK = (0.55, 0.3, 0.9)              # how far the fogged area goes toward full light
TONES = {"warm": (1.0, 0.45, 0.1), "white": (1.0, 1.0, 1.0), "red": (1.0, 0.16, 0.05)}
FROM_SIDE = 0.7                      # set: a leak comes in from a long edge of the strip (left / right) more often

# ---- v1662: colour film (line F). Measured on seven colour overlay clips and one burn clip, numbers only.
# The light of a leak on colour film is not one tone: its colour runs with its brightness -- a deep rim, a bright
# core. RAMPS holds that run per family as (brightness, hue in degrees, saturation), as measured:
#   burn    red rim -> orange -> yellow, a core going white (two burn clips, a leader, an orange dust clip)
#   amber   a tungsten glow (a Super 8 clip; 73 % of its light sits in the third at the perforation)
#   violet  violet -> magenta -> a pale warm core (a Super 8 clip)
#   cyan    blue rim -> cyan -> green -> a pale yellow core (a burn clip)
RAMPS = {
    "burn": ((0.15, 341.0, 0.76), (0.25, 356.0, 0.70), (0.35, 13.0, 0.67), (0.45, 21.0, 0.68), (0.55, 24.0, 0.68), (0.65, 26.0, 0.69),
             (0.75, 29.0, 0.63), (0.85, 30.0, 0.52), (0.95, 31.0, 0.45)),
    "amber": ((0.15, 16.0, 0.63), (0.25, 19.0, 0.60), (0.35, 21.0, 0.61), (0.45, 22.0, 0.59), (0.55, 24.0, 0.61), (0.65, 25.0, 0.64),
              (0.75, 27.0, 0.64), (0.85, 26.0, 0.48), (0.95, 26.0, 0.40)),
    "violet": ((0.15, 312.0, 0.65), (0.25, 296.0, 0.95), (0.35, 296.0, 0.85), (0.45, 325.0, 0.59), (0.55, 324.0, 0.46), (0.65, 322.0, 0.39),
               (0.75, 327.0, 0.36), (0.85, 352.0, 0.38), (0.95, 15.0, 0.32)),
    "cyan": ((0.15, 237.0, 0.98), (0.25, 228.0, 0.95), (0.35, 207.0, 0.81), (0.45, 176.0, 0.62), (0.55, 147.0, 0.52), (0.65, 112.0, 0.46),
             (0.75, 82.0, 0.40), (0.85, 62.0, 0.26), (0.95, 59.0, 0.25)),
}
ON_COLOUR = "burn"                   # "auto" on a colour picture (four of the seven clips are of this family)
FILMS = ("auto", "black and white", "colour")
# time on colour film, measured (frames at 25 a second): the light comes in FLASHES -- on 3 frames (2 to 7), away 8
# (1 to 20) -- or as a slow GLOW from the perforation side that swells over 8 frames (3 to 29).
FLASH_ON = (3.0, 2.0, 7.0)
FLASH_OFF = (8.0, 1.0, 20.0)
GLOW_FADE = (8.0, 3.0, 29.0)
FLASH_PEAK = (0.8, 0.5, 1.0)         # a flash goes this far toward full light (bright frames of the burn clips: 0.77, to 0.81 and white)
# v1666: how the light comes can be said (the recipe's "leak_as"): "auto" = by chance as above on colour film and the
# old episodes on black and white; "flashes" / "glow" = that, on either film; "standing glow" = one glow from the
# perforation side that is always there and breathes slowly (one clip of the seven: steady amber light, 77 % of it in
# the left third, no episodes).
# v1667: the standing glow as that clip shows it -- 0.70 of full light at the edge it comes from, falling off by 1/e
# every 0.28 of the frame's width (0.44 at 0.14, 0.26 at 0.28, 0.10 at 0.56); ONE colour all the way (saturation 0.60
# to 0.71 from the edge to three quarters of the width): the tone's colour at the glow's peak, not its run of colours;
# over time mostly at full strength (median 0.72, top 0.77), now and then it sinks slowly, once nearly to nothing
# (0.08). How often and how long it sinks is set (one clip, 14 seconds): STAND_SLOW, STAND_DIP.
HOWS = ("auto", "flashes", "glow", "standing glow")
STAND_PEAK, STAND_FALL, STAND_DEEP = 0.70, 0.28, 0.9
STAND_SLOW, STAND_DIP = (211.0, 97.0), 0.55
RAMP_SOFT = 24                       # v1667: entries of 256 a run of colours is smoothed over (no kink where two measured steps meet)
GLOWS = 0.25                         # set: one colour episode in four is a glow (one clip of the seven)
_LUT = {}


def _hsv(h, s, v=1.0):
    h = (h % 360.0) / 60.0
    i = int(h) % 6
    f = h - int(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))[i]


def ramp_lut(tone, n=256):
    """the colour of the light against its strength 0..1 -> (n, 3) float32, full value (the strength scales it)."""
    if tone not in _LUT:
        st = RAMPS[tone]
        a = np.linspace(0.0, 1.0, n)
        b = np.array([x[0] for x in st])
        hr = np.unwrap(np.deg2rad([x[1] for x in st]))       # hue runs the short way round
        k = max(1, int(round(RAMP_SOFT * n / 256.0)))
        soft = lambda v: np.convolve(np.pad(v, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid") if n >= 64 else v
        hue = np.rad2deg(np.interp(a, b, hr))
        sat = np.interp(a, b, [x[2] for x in st])
        rgb = np.array([_hsv(h, s) for h, s in zip(hue, sat)], np.float64)
        _LUT[tone] = np.stack([soft(rgb[:, c]) for c in range(3)], 1).astype(np.float32)     # v1667: smoothed as colours (a hue turning a corner of the colour wheel kinks too)
    return _LUT[tone]


def is_colour(x, film="auto"):
    """the recipe's "film": by the picture ("auto"), or said."""
    if film == "colour":
        return True
    if film == "black and white":
        return False
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[-1] < 3:
        return False
    s = x[::4, ::4, :3]
    return float(np.mean(s.max(-1) - s.min(-1))) >= GREY


def as_colour(ep, how="auto"):
    """the episode as it runs on colour film: a burst of flashes, or one slow glow from the perforation side.
    Made from the episode's own seed, so the plan of a reel (and every black and white film) stays as it was."""
    key = "_colour" if how not in ("flashes", "glow") else "_colour_" + how
    c = ep.get(key)
    if c is None:
        rs = np.random.default_rng([ep["seed"], 1662])
        u = rs.random()
        if (u < GLOWS) if how not in ("flashes", "glow") else how == "glow":
            n = max(ep["n"], 16)
            c = {"kind": "glow", "n": n, "fade": int(round(min(_q(rs, GLOW_FADE), n / 2.0))),
                 "parts": [(0, n, dict(ep, side="left", travel=0.0, soft=max(ep["soft"], SOFT[0])))]}
        else:
            parts, k = [], 0
            while k < ep["n"]:
                on = max(1, int(round(_q(rs, FLASH_ON))))
                sd = int(rs.integers(1, 2 ** 31 - 1))
                side = str(rs.choice(["left", "right"])) if rs.random() < FROM_SIDE else str(rs.choice(["top", "bottom"]))
                blobs = [{"along": float(rs.uniform(0.1, 0.9)), "reach": float(rs.uniform(0.6, 1.4)), "wide": float(rs.uniform(0.5, 1.5))}
                         for _ in range(int(rs.integers(1, 4)))]
                parts.append((k, min(on, ep["n"] - k), dict(ep, seed=sd, side=side, blobs=blobs, travel=0.0, peak=round(_q(rs, FLASH_PEAK), 3))))
                k += on + max(1, int(round(_q(rs, FLASH_OFF))))
            c = {"kind": "flash", "n": ep["n"], "fade": 1, "parts": parts}
        ep[key] = c
    return c


_stand = {}


def stand_colour(tone):
    """v1667: the one colour of a standing glow -- the tone's colour at the glow's peak strength."""
    if tone in RAMPS:
        lut = ramp_lut(tone)
        return lut[min(len(lut) - 1, int(STAND_PEAK * (len(lut) - 1) + 0.5))]
    return np.asarray(TONES.get(tone, TONES["warm"]), np.float32)


def field_standing(seed, W, H, frame, start=0.0):
    """v1666: the standing glow of a reel in this frame (see HOWS) -- from the perforation side (start: where the
    picture begins there, a share of the width), a little uneven by the seed, sinking slowly now and then."""
    ep = _stand.get(int(seed))
    if ep is None:
        if len(_stand) > 32:
            _stand.clear()
        rs = np.random.default_rng([int(seed) & 0x7FFFFFFF, 1666])
        base = plan(MINUTE, int(seed), 1.0)[0]
        ep = _stand[int(seed)] = dict(base, seed=int(rs.integers(1, 2 ** 31 - 1)), side="left", travel=0.0, soft=max(base["soft"], SOFT[0]),
                                      share=0.3, peak=STAND_PEAK, t=0, n=10 ** 9, phase=[float(rs.uniform(0.0, 2.0 * math.pi)) for _ in range(2)])
    cloud = field(ep, W, H, FADE + 1 + int(frame), 10 ** 9 + 1) / max(ep["peak"], 1e-6)      # uneven, and it flickers a little
    xs = (np.arange(int(W), dtype=np.float32) + 0.5) / int(W) - float(start)
    g = np.exp(-np.maximum(xs, 0.0) / STAND_FALL)[None, :]  # strongest where the picture begins, 1/e every STAND_FALL of the width
    z = 0.6 * math.sin(2.0 * math.pi * int(frame) / STAND_SLOW[0] + ep["phase"][0]) + 0.4 * math.sin(2.0 * math.pi * int(frame) / STAND_SLOW[1] + ep["phase"][1])
    dip = min(1.0, max(0.0, (z - STAND_DIP) / (1.0 - STAND_DIP)))
    breath = 1.0 - STAND_DEEP * dip * dip * (3.0 - 2.0 * dip)                           # mostly full, sinking slowly now and then
    return (STAND_PEAK * breath * g * (0.9 + 0.1 * np.clip(cloud, 0.0, 1.5))).astype(np.float32)


def field_colour(ep, W, H, frame, n, how="auto"):
    """the fogged area of this frame on colour film (see as_colour) -- None when no light is on."""
    c = as_colour(ep, how)
    k = (int(frame) - ep["t"]) % int(n)
    if k >= c["n"]:
        return None
    for k0, ln, sub in c["parts"]:
        if k0 <= k < k0 + ln:
            a = field(dict(sub, t=0, n=10 ** 9), W, H, FADE + 1 + (k - k0), 10 ** 9 + 1)     # the shape, no fade of the old kind
            j = k - k0
            env = min(1.0, (j + 1) / float(c["fade"]), (ln - j) / float(c["fade"]))
            return None if a is None else (a * env).astype(np.float32)
    return None


def _q(rng, t):
    m, lo, hi = t
    u = rng.random()
    return float(m + (hi - m) * (2 * u - 1) ** 2 if u >= 0.5 else m - (m - lo) * (1 - 2 * u) ** 2)


def per_minute(level):
    return float(OFTEN.get(str(level), 1.0))


def plan(n, seed, per_min):
    """episodes over n frames (a loop: an episode may run over the end into the start)."""
    n = int(n)
    rs = np.random.default_rng([int(seed) & 0x7FFFFFFF, 1651])
    want = float(per_min) * n / float(MINUTE)
    k = int(math.floor(want)) + (1 if rs.random() < want - math.floor(want) else 0)
    eps = []
    for _ in range(k):
        ln = int(round(min(_q(rs, LENGTH), max(4, n * 0.5))))
        side = str(rs.choice(["left", "right"])) if rs.random() < FROM_SIDE else str(rs.choice(["top", "bottom"]))
        blobs = [{"along": float(rs.uniform(0.1, 0.9)), "reach": float(rs.uniform(0.6, 1.4)), "wide": float(rs.uniform(0.5, 1.5))}
                 for _ in range(int(rs.integers(1, 4)))]
        eps.append({"t": int(rs.integers(0, n)), "n": ln, "side": side, "share": round(_q(rs, SHARE), 3),
                    "soft": SOFT_SHARP if rs.random() < SHARP else round(_q(rs, SOFT), 3), "flicker": round(_q(rs, FLICKER), 4),
                    "travel": (TRAVEL * (1 if rs.random() < 0.5 else -1)) if rs.random() < TRAVELS else 0.0,
                    "peak": round(_q(rs, PEAK), 3), "blobs": blobs, "seed": int(rs.integers(1, 2 ** 31 - 1))})
    return eps


def _dist(ep, W, H, shift):
    """a field that is high where the light is: soft humps sitting on one edge of the frame, melted into each other,
    their rim pushed about by a slow waviness. Along the film it wraps (the next frame's leak follows)."""
    X = (np.arange(W, dtype=np.float32) + 0.5) / W
    Y = (np.arange(H, dtype=np.float32) + 0.5) / H
    asp = W / float(H)
    side = ep["side"] in ("left", "right")
    d = np.zeros((H, W), np.float32)
    for b in ep["blobs"]:
        if side:
            u = (X if ep["side"] == "left" else 1.0 - X)[None, :] * asp / b["reach"]
            v = (((Y - b["along"] - shift + 0.5) % 1.0) - 0.5)[:, None] / (0.5 * b["wide"])
        else:
            u = (((Y if ep["side"] == "top" else 1.0 - Y) - shift + 0.5) % 1.0 - 0.5 if shift else (Y if ep["side"] == "top" else 1.0 - Y))
            u = np.abs(u)[:, None] / (0.5 * b["reach"])
            v = (X - b["along"])[None, :] * asp / b["wide"]
        d += np.exp(-(u * u + v * v))
    rs = np.random.default_rng([ep["seed"], 7])
    for _ in range(3):                                       # the waviness: three slow waves across the frame
        fx, fy = rs.integers(1, 3), rs.integers(1, 3)
        d += 0.12 * np.cos(2 * math.pi * (fx * X[None, :] + rs.random()) ) * np.cos(2 * math.pi * (fy * (Y[:, None] - (shift if side else 0.0)) + rs.random()))
    return d


_solved = {}


def field(ep, W, H, frame, n):
    """the fogged area of this frame, 0..1 -- None when the episode is not on."""
    k = (int(frame) - ep["t"]) % int(n)
    if k >= ep["n"]:
        return None
    shift = ep["travel"] * k
    d = _dist(ep, int(W), int(H), shift)
    key = (ep["seed"], round(float(W) / H, 3))
    sv = _solved.get(key)
    if sv is None:                                           # the level that gives the area its share, and how steep the rim is there
        if len(_solved) > 256:
            _solved.clear()
        h = 72
        w = max(8, int(round(h * float(W) / H)))
        d0 = _dist(ep, w, h, 0.0)
        lv = float(np.quantile(d0, 1.0 - ep["share"]))
        gy, gx = np.gradient(d0)
        g = np.hypot(gy, gx) * h                             # per frame height
        near = np.abs(d0 - lv) < 0.08
        sv = _solved[key] = (lv, float(np.median(g[near])) if near.sum() > 8 else float(np.median(g)) + 1e-6)
    lv, g = sv
    a = np.clip((d - lv) / max(g * ep["soft"] / 0.426, 1e-6) + 0.5, 0.0, 1.0)    # 20-80 % over `soft` of the height
    a = a * a * (3 - 2 * a)
    env = min(1.0, (k + 1) / float(FADE), (ep["n"] - k) / float(FADE))
    fl = 1.0 + ep["flicker"] * float(np.random.default_rng([ep["seed"], k]).normal())
    return (a * max(0.0, env * fl * ep["peak"])).astype(np.float32)


GREY = 0.012                         # v1654: a picture whose colours differ by less than this (mean of max - min) is black and white


def tone_of(x, tone="auto", film="auto"):
    """the tone of the light -- "auto": white on a black and white picture, the burn's run of colours on a colour one
    (v1662; "warm" until v1661). The recipe's "film" says which the picture is, or leaves it to the picture."""
    if tone in TONES or tone in RAMPS:
        return tone
    return ON_COLOUR if is_colour(x, film) else "white"


def lay(x, eps, frame, n, strength=1.0, tone="auto", film="auto", how="auto", seed=0, start=0.0):
    """the frame x (H, W, 3) with the light of every episode that is on. On colour film (v1662) the light comes in
    flashes or as a glow (as_colour) and, with a tone of RAMPS, its colour runs with its strength."""
    if strength <= 0.0 or (not eps and how != "standing glow"):
        return x
    H, W = x.shape[:2]
    col = is_colour(x, film)
    tn = tone_of(x, tone, film)
    lut = ramp_lut(tn) if tn in RAMPS else None
    c = np.asarray(TONES.get(tn, TONES["warm"]), np.float32)
    out = x
    fields = [(field_standing(seed, W, H, frame, start), True)] if how == "standing glow" else []     # v1666
    for ep in eps:
        fields.append((field_colour(ep, W, H, frame, n, how) if col or how in ("flashes", "glow") else field(ep, W, H, frame, n), False))
    for a, one in fields:
        if a is not None:
            a = np.clip(a * float(strength), 0.0, 1.0)
            if one:                                         # v1667: a standing glow has one colour
                li = a[..., None] * stand_colour(tn)[None, None, :]
            else:
                li = a[..., None] * (lut[np.minimum((a * (len(lut) - 1) + 0.5).astype(np.int32), len(lut) - 1)] if lut is not None else c[None, None, :])
            out = 1.0 - (1.0 - out) * (1.0 - np.clip(li, 0.0, 1.0))
    return out


def describe(eps, n, tone):
    if not eps:
        return "no light leak in these %d frames" % n
    return "%d light leak%s in %d frames (%s): %s" % (len(eps), "" if len(eps) == 1 else "s", n, tone, "; ".join(
        "from frame %d for %d, %s, %d %% of the frame%s" % (e["t"], e["n"], e["side"], round(100 * e["share"]), ", travelling" if e["travel"] else "") for e in eps[:4])
        + (" ..." if len(eps) > 4 else ""))
