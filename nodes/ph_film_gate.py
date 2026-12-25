"""Polyhedron film gate (v1649, defect generator D6) -- the frame window, made from numbers.

A film made fresh had every mark but the window it is seen through. A gate here is a handful of numbers -- how wide
the border is at each of the four sides, how its edges lean, sag and fray, how round the corners are, how soft the
edge is, how dark the border and how far the light falls off toward the corners -- and `draw` makes the window from
them at any size. Nothing of a scanned gate is in here: the numbers are shares and ranges measured on seven gate
scans (border, edge, corner, field) and on a scanned film strip (how the window stands and wanders, frame by frame).

    make(rng, variety=None) -> gate (a dict of numbers, free of any size)
    draw(gate, W, H, dx=0.0, dy=0.0) -> (H, W) float32, 1 in the window, the border's tone outside (multiply it on)
    stand(gate, frame, seed, loop_frames=0) -> (dx, dy) in shares of the frame: where the window stands in this frame
    entry(gate) -> what a bank holds in "gates" (the numbers, a small picture for the sheet)

Console:  python ph_film_gate.py --seed 2094697661 [--variety "worn gate"] [--size 1920x1080] [--out gate.png]
"""
import math
import os
import sys

import numpy as np

GATE_VERSION = 1
# all lengths are shares of the frame's WIDTH; (median, low, high) as measured
VARIETIES = {
    # an even border all round, a clean edge
    "clean gate": {"share": 0.5, "border": (0.0122, 0.0106, 0.0166), "uneven": 0.08, "lifted": 0.0, "narrow": 0.0,
                   "rough": (0.00011, 0.00005, 0.00019), "frayed": 0.0, "soft": (0.0049, 0.0015, 0.0156),
                   "corner": (0.0, 0.0, 0.004), "tone": (0.016, 0.0, 0.088), "field": (0.99, 0.973, 1.0)},
    # the border stands higher at one side and its edge is frayed there; another side may be nearly gone
    "worn gate": {"share": 0.3, "border": (0.0122, 0.0093, 0.0136), "uneven": 0.12, "lifted": (0.0199, 0.0336), "narrow": 0.5,
                  "rough": (0.00012, 0.00005, 0.00024), "frayed": (0.0003, 0.00055), "soft": (0.0049, 0.0049, 0.0125),
                  "corner": (0.0, 0.0, 0.004), "tone": (0.0, 0.0, 0.08), "field": (0.96, 0.945, 0.974)},
    # round corners, a soft edge, a border that is not quite black
    "rounded gate": {"share": 0.2, "border": (0.0123, 0.0111, 0.0124), "uneven": 0.05, "lifted": 0.0, "narrow": 0.0,
                     "rough": (0.00014, 0.00009, 0.00019), "frayed": 0.0, "soft": (0.0122, 0.0098, 0.0146),
                     "corner": (0.0092, 0.0033, 0.015), "tone": (0.115, 0.08, 0.13), "field": (0.999, 0.99, 1.0)},
    # v1657 -- chosen by name only (share 0: "auto" draws among the three measured ones as before):
    # the sides bow outward, as a worn projector gate or a film lying curved in it does. The bow is SET, not measured
    # (the edge measure on the scanned strip did not hold); the rest as the clean gate.
    "curved sides": {"share": 0.0, "border": (0.0122, 0.0106, 0.0166), "uneven": 0.08, "lifted": 0.0, "narrow": 0.0,
                     "rough": (0.00011, 0.00005, 0.00019), "frayed": 0.0, "soft": (0.0049, 0.0015, 0.0156),
                     "corner": (0.004, 0.002, 0.008), "tone": (0.016, 0.0, 0.088), "field": (0.985, 0.97, 1.0),
                     "bulge": (0.0055, 0.0035, 0.009)},
    # a 16 mm strip as a scan shows it: the picture between two wide margins of film base with one perforation hole
    # on each side at the frame line (half a hole at the top, half at the bottom). Measured on the scanned strip: the
    # hole is 16.8 % of the frame's height; the rest is the 16 mm standard (hole 1.83 x 1.27 mm, corner 0.25 mm; the
    # margin from the picture to the hole) -- shares of the frame's HEIGHT, so it holds at any aspect.
    "perforated strip": {"share": 0.0, "border": (0.0, 0.0, 0.0), "uneven": 0.0, "lifted": 0.0, "narrow": 0.0,
                         "rough": (0.00006, 0.00003, 0.0001), "frayed": 0.0, "soft": (0.0015, 0.001, 0.0025),
                         "corner": (0.0, 0.0, 0.0), "tone": (0.06, 0.03, 0.1), "field": (0.99, 0.98, 1.0),
                         "perf": {"hole_h": 0.168, "hole_w": 0.242, "inner": 0.045, "outer": 0.04, "round": 0.2,
                                  "light": (0.92, 0.85, 0.97)}},
    # v1663 (line F, stage F4) -- chosen by name only. Narrow film as a scan shows it, the perforation on ONE side:
    # "super 8": one hole beside the MIDDLE of every frame. Measured on three Super 8 overlay clips: the hole is 29.9 %
    #   of the frame's height (the standard: 1.143 of 4.01 mm = 28.5 %) and sits at mid-height; the clips cut the hole
    #   at their edge, so its width and the margins are the Super 8 standard (hole 0.914 mm wide, 0.51 mm from the
    #   film's edge). The picture box has round corners (two burn clips: 94 % of the frame, corners rounded).
    # "16 mm one side": 16 mm film perforated on one edge (a print with a sound track), the hole at the frame line as
    #   on the perforated strip; a leader clip showed its hole 23.6 % of the frame's height.
    "super 8": {"share": 0.0, "border": (0.004, 0.002, 0.008), "uneven": 0.1, "lifted": 0.0, "narrow": 0.0,
                "rough": (0.0001, 0.00005, 0.00018), "frayed": 0.0, "soft": (0.004, 0.002, 0.008),
                "corner": (0.014, 0.008, 0.022), "tone": (0.03, 0.0, 0.08), "field": (0.985, 0.965, 1.0),
                "perf": {"hole_h": 0.299, "hole_w": 0.228, "inner": 0.03, "outer": 0.127, "round": 0.12,
                         "light": (0.92, 0.85, 0.97), "sides": ("left",), "at": "middle"}},
    "16 mm one side": {"share": 0.0, "border": (0.0, 0.0, 0.0), "uneven": 0.0, "lifted": 0.0, "narrow": 0.0,
                       "rough": (0.00006, 0.00003, 0.0001), "frayed": 0.0, "soft": (0.0015, 0.001, 0.0025),
                       "corner": (0.0, 0.0, 0.0), "tone": (0.06, 0.03, 0.1), "field": (0.99, 0.98, 1.0),
                       "perf": {"hole_h": 0.168, "hole_w": 0.242, "inner": 0.045, "outer": 0.04, "round": 0.2,
                                "light": (0.92, 0.85, 0.97), "sides": ("left",), "at": "line"}},
    # v1683 -- chosen by name only. A 35 mm strip as a scan shows it: four holes a picture in both margins, the frame
    # line midway between two holes, and the maker's print along the film's edge. The numbers are the 35 mm standard
    # over the 19.0 mm a picture takes: hole 2.794 x 1.981 mm (corner 0.51), 4.75 mm from hole to hole, 2.01 mm from
    # the film's edge to the hole, 25.37 mm between the two rows.
    "35 mm strip": {"share": 0.0, "border": (0.0, 0.0, 0.0), "uneven": 0.0, "lifted": 0.0, "narrow": 0.0,
                    "rough": (0.00006, 0.00003, 0.0001), "frayed": 0.0, "soft": (0.0015, 0.001, 0.0025),
                    "corner": (0.004, 0.002, 0.007), "tone": (0.05, 0.03, 0.08), "field": (0.99, 0.98, 1.0),
                    "perf": {"hole_h": 0.1043, "hole_w": 0.147, "inner": 0.013, "outer": 0.1058, "round": 0.257,
                             "light": (0.92, 0.85, 0.97), "n": 4, "print": True}},
    # v1673 -- chosen by name only. A film thrown on a wall and filmed off it (one home movie, 1559 pictures): the
    # picture's edge is out of focus -- from dark to light over 8 % of the width (50 of 625 px) --, the corners are
    # round, the edges uneven and lumpy (dirt in the projector's gate, unsharp). The wall around it is lit by
    # ph_film_screen (0.12 and a quarter of the picture's brightness); the window itself is dark there. Border, corner, unevenness set by eye from the clip.
    "projected": {"share": 0.0, "border": (0.085, 0.07, 0.105), "uneven": 0.3, "lifted": 0.0, "narrow": 0.0,
                  "rough": (0.0022, 0.0012, 0.0035), "frayed": 0.0, "soft": (0.08, 0.06, 0.1),
                  "corner": (0.05, 0.035, 0.07), "tone": (0.02, 0.0, 0.04), "field": (0.94, 0.9, 0.97),
                  "rough_len": (0.18, 0.45)},
}
HOLE_SOFT = 0.004    # v1657: the hole's edge, 10-90 over this share of the frame's height (set)
TILT = 0.0006        # an edge leans by up to this over its length (one scan: 0.0017)
BOW = 0.0005         # and sags by up to this in its middle (the lifted edge more: 0.0013)
ROUGH_LEN = (0.006, 0.028)   # the fraying's mean wavelength
SIDES = ("left", "right", "top", "bottom")
FIT = ("projected",)   # v1696: a window that is the picture's own edge -- a film thrown on a wall. The whole picture
                       # is laid INTO it (nothing is cut off), and its border is a share of the width at the sides and
                       # of the HEIGHT at top and bottom, so the window has the picture's shape on any format.


def fits(gate):
    return bool(gate) and gate.get("variety") in FIT


def tone_of(gate):
    """v1714: the light the window's border lets through. A projected window has no border the light could shine through:
    beside it there is the wall. (Its made tone of up to 0.04 showed the picture's own rectangle there as a faint edge.)"""
    return 0.0 if fits(gate) else float(gate["tone"])


def box(gate, W, H, dx=0.0, dy=0.0, rim=True):
    """v1696: the window's box (x0, y0, x1, y1) in pixels, as draw() lays its edges (lean, sag and fray left out). For a
    projected window it reaches out to where the soft edge is dark: the whole picture lies in it and fades at its rim
    (rim=False: the lit window alone, without that rim)."""
    S = gate["sides"]
    v = float(H) if fits(gate) else float(W)
    e = 0.625 * max(float(gate["soft"]) * W, 1.0) if fits(gate) and rim else 0.0     # out to where the soft edge has gone dark: the picture's own edge fades, it is not cut
    return (S["left"]["border"] * W + dx * W - e, S["top"]["border"] * v + dy * H - e, W - S["right"]["border"] * W + dx * W + e, H - S["bottom"]["border"] * v + dy * H + e)


def into(x, bx, more=0):
    """v1696: the picture x (H, W) or (H, W, C) laid whole into the box bx (bilinear); nothing outside it. v1714, more:
    its rim goes on for so many pixels (where the window's frayed edge lets a trace of light past the box)."""
    H, W = x.shape[:2]
    x0, y0, x1, y1 = bx
    ix0, iy0, ix1, iy1 = max(0, int(math.floor(x0)) - more), max(0, int(math.floor(y0)) - more), min(W, int(math.ceil(x1)) + more), min(H, int(math.ceil(y1)) + more)
    out = np.zeros_like(x)
    if ix1 - ix0 < 2 or iy1 - iy0 < 2 or x1 - x0 < 2 or y1 - y0 < 2:
        return out
    u = np.clip((np.arange(ix0, ix1, dtype=np.float64) + 0.5 - x0) * W / (x1 - x0) - 0.5, 0.0, W - 1.0)
    v = np.clip((np.arange(iy0, iy1, dtype=np.float64) + 0.5 - y0) * H / (y1 - y0) - 0.5, 0.0, H - 1.0)
    u0, v0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    u1, v1 = np.minimum(u0 + 1, W - 1), np.minimum(v0 + 1, H - 1)
    fu, fv = (u - u0).astype(x.dtype), (v - v0).astype(x.dtype)
    fu = fu[None, :, None] if x.ndim == 3 else fu[None, :]
    fv = fv[:, None, None] if x.ndim == 3 else fv[:, None]
    a = x[v0][:, u0] * (1 - fu) + x[v0][:, u1] * fu
    b = x[v1][:, u0] * (1 - fu) + x[v1][:, u1] * fu
    out[iy0:iy1, ix0:ix1] = a * (1 - fv) + b * fv
    return out
# how the window stands (a film strip scanned on its perforation, 1384 frames): it trembles from frame to frame by
# 0.18 % of the frame's height and wanders slowly over about 2 % of it; sideways half as much (a print, 2287 frames:
# 0.11 % of the height along the film against 0.05 % of the width across)
STAND_FAST = 0.0018
STAND_SLOW = 0.01
STAND_ACROSS = 0.5
STAND_PERIOD = 240


def _q(rng, t):
    """a value around the median t[0], within t[1]..t[2] (a triangle on each side of the median)."""
    m, lo, hi = t
    u = rng.random()
    return float(m + (hi - m) * (2 * u - 1) ** 2 if u >= 0.5 else m - (m - lo) * (1 - 2 * u) ** 2)


def varieties():
    return list(VARIETIES)


PERF_DARK = (0.02, 0.01, 0.035)    # v1683: a dark hole: what little light it shows (set)
BASE_DARK = (0.19, 0.14, 0.26)     # v1683: ... and how light the film's margin stands around it: a strip lit from the front shows its base (set)


def make(rng, variety=None, hole="light"):
    """a gate: numbers only. hole (v1683): "light" = lit from behind, the hole full of light; "dark" = the strip lies on
    black or is masked, the hole shows that and nothing spills from it."""
    names = list(VARIETIES)
    if variety not in VARIETIES:
        p = np.array([VARIETIES[n]["share"] for n in names], float)
        variety = names[int(rng.choice(len(names), p=p / p.sum()))]
    V = VARIETIES[variety]
    base = _q(rng, V["border"])
    g = {"kind": "polyhedron.film_gate", "version": GATE_VERSION, "variety": variety, "sides": {},
         "soft": round(_q(rng, V["soft"]), 5), "tone": round(_q(rng, V["tone"]), 4), "field": round(_q(rng, V["field"]), 4),
         "corner": [round(max(0.0, _q(rng, V["corner"])), 5) for _ in range(4)], "seed": int(rng.integers(1, 2 ** 31 - 1))}
    worn = [None, None]
    if V["lifted"]:
        worn[0] = "bottom" if rng.random() < 0.75 else str(rng.choice(SIDES))
        if rng.random() < V["narrow"]:
            worn[1] = str(rng.choice([s for s in SIDES if s != worn[0]]))
    frayed = ("top", "bottom") if (V["frayed"] and not V["lifted"]) else ((worn[0],) if V["frayed"] else ())
    for s in SIDES:
        b = base * (1.0 + V["uneven"] * float(rng.uniform(-1, 1)))
        if s == worn[0]:
            b = float(rng.uniform(*V["lifted"]))
        elif s == worn[1]:
            b = base * float(rng.uniform(0.33, 0.6))               # one scan: 0.0041 beside 0.0136
        r = float(rng.uniform(*V["frayed"])) if s in frayed else _q(rng, V["rough"])
        g["sides"][s] = {"border": round(b, 5), "tilt": round(float(rng.uniform(-1, 1)) * TILT, 5),
                         "bow": round(float(rng.uniform(-1, 1)) * BOW * (2.5 if s in frayed else 1.0), 5), "rough": round(r, 6),
                         "rough_len": round(float(rng.uniform(*V.get("rough_len", ROUGH_LEN))), 4)}
    if V.get("bulge"):                                     # v1657: the long sides bow outward (a negative bow opens the window)
        for s in ("left", "right"):
            g["sides"][s]["bow"] = -round(_q(rng, V["bulge"]), 5)
    if V.get("perf"):                                      # v1657: margins and holes in shares of the frame's height
        P = V["perf"]
        g["perf"] = {k: P[k] for k in ("hole_h", "hole_w", "inner", "outer", "round")}
        g["perf"]["light"] = round(_q(rng, P["light"]), 3)
        if P.get("sides"):                                 # v1663: one side only, and where the hole sits along the frame
            g["perf"]["sides"], g["perf"]["at"] = list(P["sides"]), P.get("at", "line")
        if P.get("n"):                                     # v1683: so many holes a picture, and the print on the film's edge
            g["perf"]["n"], g["perf"]["print"] = int(P["n"]), bool(P.get("print"))
        if hole == "dark":
            g["perf"]["dark"], g["perf"]["base"] = round(_q(rng, PERF_DARK), 3), round(_q(rng, BASE_DARK), 4)
    return g


def _fray(seed, n, length, amp, wave):
    """n samples along an edge of `length` (shares of the width): a wandering of std amp, mean wavelength wave."""
    if amp <= 0.0 or n < 2:
        return np.zeros(n, np.float32)
    rs = np.random.default_rng(seed)
    m = max(16, int(math.ceil(length / max(wave, 1e-4) * 8)))       # drawn at eight knots to a wavelength, size-free
    f = np.fft.rfftfreq(m, d=length / m)
    k = np.fft.irfft(np.fft.rfft(rs.normal(0, 1, m)) * np.exp(-0.5 * (f * wave) ** 2) * (f > 0), m)
    k = k / (float(k.std()) or 1.0) * amp
    t = np.linspace(0, m, n, endpoint=False)
    i = np.floor(t).astype(int)
    u = (t - i).astype(np.float32)
    u = u * u * (3 - 2 * u)                                         # eased between the knots: no corners
    return (k[i % m] * (1 - u) + k[(i + 1) % m] * u).astype(np.float32)


def draw(gate, W, H, dx=0.0, dy=0.0):
    """the window at W x H: 1 inside (falling off toward the corners by the gate's field), the border's tone outside.
    dx, dy move it (shares of the width / the height)."""
    W, H = int(W), int(H)
    S = gate["sides"]
    asp = H / float(W)
    tx = np.linspace(-1, 1, W, dtype=np.float32)
    ty = np.linspace(-1, 1, H, dtype=np.float32)

    pf = gate.get("perf")
    side = (pf["inner"] + pf["hole_w"] + pf["outer"]) * H / float(W) if pf else 0.0      # v1657: the strip's margins

    vb = H / float(W) if fits(gate) else 1.0                # v1696: a projected window's top and bottom: a share of the height

    def edge(name, t, n, length, k, bk=1.0):
        s = S[name]
        b = s["border"] * bk + (side if name in (pf.get("sides") or ("left", "right") if pf else ()) else 0.0)
        return (b + s["tilt"] * t + s["bow"] * (1 - t * t) + _fray([int(gate["seed"]), k], n, length, s["rough"], s["rough_len"])) * W
    le = edge("left", ty, H, asp, 1) + dx * W               # per row
    ri = edge("right", ty, H, asp, 2) - dx * W
    to = edge("top", tx, W, 1.0, 3, vb) + dy * H            # per column
    bo = edge("bottom", tx, W, 1.0, 4, vb) - dy * H
    X = np.arange(W, dtype=np.float32)[None, :] + 0.5
    Y = np.arange(H, dtype=np.float32)[:, None] + 0.5
    dl, dr = X - le[:, None], (W - ri[:, None]) - X
    dt, db = Y - to[None, :], (H - bo[None, :]) - Y
    d = np.minimum(np.minimum(dl, dr), np.minimum(dt, db))
    for r, a, b in zip(gate["corner"], (dl, dr, dl, dr), (dt, dt, db, db)):     # round corners: tl, tr, bl, br
        r = float(r) * W
        if r > 0.5:
            m = (a < r) & (b < r)
            d = np.where(m, np.minimum(d, r - np.hypot(np.clip(r - a, 0, None), np.clip(r - b, 0, None))), d)
    soft = max(float(gate["soft"]) * W, 1.0)                # the edge's 10-90 width; never harder than a pixel
    a = np.clip(d / (soft * 1.25) + 0.5, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
    fall = 1.0 - float(gate["field"])                       # the field: 1 in the middle, `field` at an edge's middle
    cx, cy = (X - W / 2.0 - dx * W) / (W / 2.0), (Y - H / 2.0 - dy * H) / (H / 2.0)
    fld = np.clip(1.0 - fall * (cx * cx + cy * cy), 0.0, 1.0)
    tone = tone_of(gate)
    return (tone + (fld - tone) * a).astype(np.float32)


def holes(gate, W, H, dx=0.0, dy=0.0):
    """v1657: the perforation of a strip at W x H -> (H, W) float32, 1 where light comes through a hole, else 0 (None
    for a gate without one). One hole each side, centred on the frame line: half at the top, half at the bottom."""
    pf = gate.get("perf")
    if not pf:
        return None
    W, H = int(W), int(H)
    hh, hw, r = pf["hole_h"] * H, pf["hole_w"] * H, pf["round"] * pf["hole_h"] * H
    X = np.arange(W, dtype=np.float32)[None, :] + 0.5 - dx * W
    Y = np.arange(H, dtype=np.float32)[:, None] + 0.5 - dy * H
    out = np.zeros((H, W), np.float32)
    soft = max(HOLE_SOFT * H, 0.8)
    sides = pf.get("sides") or ("left", "right")           # v1663
    for cx in [c for s_, c in (("left", (pf["outer"] + 0.5 * pf["hole_w"]) * H), ("right", W - (pf["outer"] + 0.5 * pf["hole_w"]) * H)) if s_ in sides]:
        for cy in [(i + 0.5) * H / pf["n"] for i in range(int(pf["n"]))] if pf.get("n") else ((0.5 * H,) if pf.get("at") == "middle" else (0.0, float(H))):
            qx = np.abs(X - cx) - (0.5 * hw - r)
            qy = np.abs(Y - cy) - (0.5 * hh - r)
            d = np.hypot(np.clip(qx, 0, None), np.clip(qy, 0, None)) + np.minimum(np.maximum(qx, qy), 0.0) - r   # a rounded box
            a = np.clip(-d / (soft * 1.25) + 0.5, 0.0, 1.0)
            out = np.maximum(out, a * a * (3 - 2 * a))
    return out


# v1669: the perforation as a scan shows it. Until now a hole was a flat white box that stood with the window.
# Looked up (archives' inspection sheets, scanning forums) and looked at on two clips (a 35 mm strip with both rows
# of holes on black, a Super 8 leader with its hole):
#   - the hole belongs to the FILM: every picture shows ANOTHER hole (its nicks and chips change from picture to
#     picture) and it goes where the picture goes -- on the Super 8 clip three pictures in four stand within 0.05 of
#     a hole's height of the one before, the others jump (a tenth by more than 0.36): that is the film slipping,
#     which the recipe's "slip" makes; here the hole follows it and trembles a little of its own (TREMBLE, set)
#   - light through a hole is not constant: 0.93 to 0.98 of full over 240 pictures (FLICKER)
#   - it spills: beside the 35 mm holes the black film reads 0.32, falling to 0.26 a tenth of the width on and 0.17
#     in the middle (HALO: how strong at the edge, how far by 1/e -- shares of the hole's height); scanning forums
#     know it as light spill, bloom or a halo around the sprocket hole
#   - the edge: a thin line where the cut edge catches the light (RIM), nicks in it and fluff on it (NICKS); wear
#     as the archives list it: chipped holes, and cracks running from a hole's corner ("crow's feet") -- rare
#     (CHIP a hole, CRACK of those)
#   - what sits in the GATE stays while the holes go by: a clump of dirt or a hair on the opening's edge, specks in
#     the light (the Super 8 clip: a clump at the film's edge stood from picture to picture) -- DIRT, in turns of
#     DIRT_STAYS frames
#   - scratches gather beside the perforation, where sprocket and guides run (the 35 mm clip: bright lines along the
#     holes' inner side) -- TRAM lines, their strength new in every picture
# FLICKER, the halo and the hole's standing are measured; the rest is set by eye from the two clips.
PERF_TREMBLE = 0.012
PERF_FLICKER = 0.016                  # 0.93 to 0.98 between the 5th and the 95th of a hundred pictures
PERF_HALO = (0.16, 0.3)
PERF_RIM = 0.22
PERF_NICKS = (1.6, 0.006, 0.02)       # nicks and fluff a hole (mean), their size (shares of the hole's height)
PERF_CHIP, PERF_CRACK = 0.06, 0.5
PERF_ROUGH = 0.0022                   # v1670: the punched edge is not drawn with a ruler: it wanders by this share of the hole's height
PERF_UNEVEN = 0.05                    # v1670: the light in a hole falls off a little toward its edge and leans to one side
PERF_BASE = (14.0, 0.07)              # v1670: the margin is film too: so many fine light marks a picture on it (for a margin as wide as the frame is high), how light the film's edge
PERF_DIRT, PERF_DIRT_STAYS = 2, (90, 300)
PERF_TRAM = (2, 0.32)                 # lines beside the holes, how light at most
FRAME_LINE = 0.0174                   # the frame line (ph_film_slip.LINE): a hole comes again after 1 + this of the height


def _box(X, Y, cx, cy, hw, hh, r):
    qx = np.abs(X - cx) - (0.5 * hw - r)
    qy = np.abs(Y - cy) - (0.5 * hh - r)
    return np.hypot(np.clip(qx, 0, None), np.clip(qy, 0, None)) + np.minimum(np.maximum(qx, qy), 0.0) - r


def _seg(X, Y, x0, y0, x1, y1):
    vx, vy = x1 - x0, y1 - y0
    t = np.clip(((X - x0) * vx + (Y - y0) * vy) / max(vx * vx + vy * vy, 1e-6), 0.0, 1.0)
    return np.hypot(X - (x0 + t * vx), Y - (y0 + t * vy))


def _centres(pf, W, H, off):
    """the holes in view: [(cx, cy, which hole)] -- off moves them along the film (pixels); a hole that leaves at one
    end comes in at the other, a pitch on."""
    sides = pf.get("sides") or ("left", "right")
    pitch = H * (1.0 + FRAME_LINE)
    hh = pf["hole_h"] * H
    out = []
    for s_, cx in (("left", (pf["outer"] + 0.5 * pf["hole_w"]) * H), ("right", W - (pf["outer"] + 0.5 * pf["hole_w"]) * H)):
        if s_ not in sides:
            continue
        if pf.get("n"):                                    # v1683: n holes a picture, the frame line midway between two
            step = pitch / int(pf["n"])
            for k in range(-2 * int(pf["n"]), 3 * int(pf["n"])):
                cy = -0.5 * FRAME_LINE * H + (k + 0.5) * step + off
                if -hh < cy < H + hh:
                    out.append((cx, cy, k))
            continue
        base = 0.5 * H if pf.get("at") == "middle" else -0.5 * FRAME_LINE * H     # v1670: ONE row of holes a pitch apart, centred on the frame line (v1669 drew that hole twice)
        for k in (-2, -1, 0, 1, 2):
            cy = base + off + k * pitch
            if -hh < cy < H + hh:
                out.append((cx, cy, k))
    return out


# v1683: the print on a 35 mm film's edge, as light letters of 5 x 7 dots (edge printers burn them in with rows of
# lamps): along the film, between the holes and the edge. Words and numbers of no maker. A length of film holds the
# text once; at 24 pictures a second a short piece of it goes by in every picture, as on a real strip.
GLYPHS = {"A": "0E11111F111111", "E": "1F10101E10101F", "F": "1F10101E101010", "I": "0E04040404040E", "L": "1010101010101F", "M": "111B1515111111",
          "S": "0F10100E01011E", "T": "1F040404040404", "Y": "11110A04040404", "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F",
          "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E", "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E",
          "9": "0E11110F01020C", "+": "0004041F040400", ">": "10181C1E1C1810", " ": "00000000000000"}
PRINT_SIZE, PRINT_LIGHT, PRINT_FILM = 0.062, 0.62, 3        # a letter's height across the film (shares of the frame's height), its light, pictures to one text (set)


def edge_text(roll, length, side):
    """the dots of one stretch of edge print: the words on one edge, the running numbers on the other."""
    n = 40 + (int(roll) % 47) + int(length)
    return ("SAFETY FILM  %d" % (4100 + int(roll) % 800)) if side == "left" and int(length) % 2 == 0 else ("> %d" % n if side == "left" else "%d    + %dA" % (n, n))


def _dots(text):
    m = np.zeros((7, 6 * len(text)), np.float32)
    for i, c in enumerate(text):
        b = bytes.fromhex(GLYPHS.get(c, GLYPHS[" "]))
        for r in range(7):
            for k in range(5):
                m[r, 6 * i + k] = (b[r] >> (4 - k)) & 1
    return m


def edge_print(X, Y, pf, W, H, off, frame, roll, sides):
    """the light of the edge print on this picture, where the strip X, Y (pixels) lies."""
    out = np.zeros((Y.shape[0], X.shape[1]), np.float32)
    s = PRINT_SIZE * H / 7.0                                # a dot
    pitch = H * (1.0 + FRAME_LINE)
    run = Y[:, 0] - off                                     # along the film, in this picture
    along = frame * pitch - run                             # the film comes in from below: later film stands lower
    L = PRINT_FILM * pitch
    for side in sides:
        x = X[0] - 0.42 * pf["outer"] * H if side == "left" else X[0] - (W - 0.42 * pf["outer"] * H)      # both edges read the same way
        across = x / s + 3.5                                # 0..7 over the letter's height
        ok = (across > -1) & (across < 8)
        if not ok.any():
            continue
        for q in np.unique(np.floor(along / L)):
            r = np.where(np.floor(along / L) == q)[0]
            dots = _dots(edge_text(roll, int(q), side))
            u = (along[r] - q * L) / s - 4.0
            cu, cv = np.floor(u).astype(int), np.floor(across).astype(int)
            on = np.zeros((len(r), len(across)), np.float32)
            gu, gv = (cu >= 0) & (cu < dots.shape[1]), (cv >= 0) & (cv < 7)
            on[np.ix_(gu, gv)] = dots[np.ix_(cv[gv], cu[gu])].T
            fu, fv = u - cu - 0.5, across - cv - 0.5        # round dots, run together in the emulsion
            d = np.hypot(fu[:, None], fv[None, :])
            out[r] = np.maximum(out[r], on * np.clip((0.86 - d) / 0.45, 0.0, 1.0))
    return PRINT_LIGHT * out


def perf_look(gate, W, H, dx, dy, seed, frame, loop_frames=0, film=0.0):
    """v1669: the perforation of this picture -> dict(hole, level, glow, dark): hole = 1 where light comes through,
    level = how bright that light is, glow = light added around (halo, rim, lines beside the holes), dark = what
    stands in front (dirt in the gate, fluff on a hole's edge). film: how far the film stands off along its run,
    in frame heights (the recipe's slip)."""
    pf = gate["perf"]
    W, H = int(W), int(H)
    gs = int(gate.get("seed", 0)) & 0x7FFFFFFF
    sd = int(seed) & 0x7FFFFFFF
    hh, hw, r = pf["hole_h"] * H, pf["hole_w"] * H, pf["round"] * pf["hole_h"] * H
    rp = np.random.default_rng([sd, gs, abs(int(frame)), 1669])
    sides = pf.get("sides") or ("left", "right")
    reach = int((pf["outer"] + pf["hole_w"] + 2.0 * pf["inner"]) * H + 4.0 * PERF_HALO[1] * hh + abs(dx) * W + 4)
    c0, c1 = (0, min(W, reach)) if tuple(sides) == ("left",) else (max(0, W - reach), W) if tuple(sides) == ("right",) else (0, W)
    WF, W0 = W, c0                                          # only the strip beside the perforation is worked on
    X = (np.arange(c0, c1, dtype=np.float32)[None, :] + 0.5 - dx * W)
    Y = np.arange(H, dtype=np.float32)[:, None] + 0.5
    full = lambda v: v if (c0, c1) == (0, WF) else np.pad(v, ((0, 0), (c0, WF - c1)))
    W = WF
    D = None
    off = dy * H + float(film) * H + float(rp.normal(0, PERF_TREMBLE)) * hh
    D = np.full((H, c1 - c0), 1e6, np.float32)
    fluff = np.zeros((H, c1 - c0), np.float32)
    crack = np.zeros((H, c1 - c0), np.float32)
    for cx, cy, k in _centres(pf, W, H, off):
        rh = np.random.default_rng([sd, gs, int(frame) * int(pf.get("n", 1)) - int(k) + 8 * int(pf.get("n", 1)), 1670])      # THIS hole of the film
        if len(sides) > 1 and cx > 0.5 * WF:                                 # v1683: the hole across the film is another hole (both had the same nicks)
            rh = np.random.default_rng([sd, gs, int(frame) * int(pf.get("n", 1)) - int(k) + 8 * int(pf.get("n", 1)), 1674])
        d = _box(X, Y, cx, cy, hw, hh, r)
        an = np.arctan2(Y - cy, X - cx)                                      # v1670: the punched edge wanders, on every hole its own way
        pr = rh.uniform(0, 6.283, 3)
        d = d + PERF_ROUGH * hh * (np.sin(9 * an + pr[0]) + 0.8 * np.sin(17 * an + pr[1]) + 0.6 * np.sin(31 * an + pr[2])) * rh.uniform(0.5, 1.5)
        for _ in range(int(rh.poisson(PERF_NICKS[0]))):
            t = rh.uniform(0, 2 * (hw + hh))                                 # a point on the edge
            px, py = ((cx - hw / 2 + t, cy - hh / 2) if t < hw else (cx + hw / 2, cy - hh / 2 + t - hw) if t < hw + hh else
                      (cx + hw / 2 - (t - hw - hh), cy + hh / 2) if t < 2 * hw + hh else (cx - hw / 2, cy + hh / 2 - (t - 2 * hw - hh)))
            rn = hh * rh.uniform(PERF_NICKS[1], PERF_NICKS[2])
            px, py = cx + (px - cx) * (1.0 - 0.3 * r / hw), cy + (py - cy) * (1.0 - 0.3 * r / hh)      # onto the edge, round corners too
            dn = np.maximum(np.abs(X - px) * rh.uniform(0.7, 1.8), np.abs(Y - py) * rh.uniform(0.7, 1.8)) - rn     # angular, not round
            if rh.random() < 0.45:
                d = np.minimum(d, dn)                                        # a nick: a little more hole
            else:                                                            # fluff on the edge: a few soft bits together
                for _ in range(int(rh.integers(2, 5))):
                    fx, fy = px + rh.normal(0, 1.2 * rn), py + rh.normal(0, 1.2 * rn)
                    fluff = np.maximum(fluff, np.clip(-(np.hypot(X - fx, (Y - fy) * rh.uniform(0.6, 1.6)) - rn * rh.uniform(0.4, 1.0)) / 1.4 + 0.5, 0.0, 1.0) * rh.uniform(0.4, 0.9))
        if rh.random() < PERF_CHIP:                                          # a chipped corner, maybe with a crack running off
            sx, sy = (-1 if rh.random() < 0.5 else 1), (-1 if rh.random() < 0.5 else 1)
            kx, ky = cx + sx * (hw / 2 - 0.3 * r), cy + sy * (hh / 2 - 0.3 * r)
            for _ in range(int(rh.integers(3, 6))):                          # v1670: a break has corners -- a few angular bits, not a round bite
                bx_, by_ = kx + sx * abs(rh.normal(0, 0.035 * hh)), ky + sy * abs(rh.normal(0, 0.035 * hh))
                t_ = rh.uniform(0, math.pi)
                ux, uy = (X - bx_) * math.cos(t_) + (Y - by_) * math.sin(t_), -(X - bx_) * math.sin(t_) + (Y - by_) * math.cos(t_)
                d = np.minimum(d, np.maximum(np.abs(ux) * rh.uniform(0.8, 2.0), np.abs(uy)) - hh * rh.uniform(0.02, 0.06))
            if rh.random() < PERF_CRACK:                                     # a hair crack running off, in three bends
                a = math.atan2(sy, sx) + rh.normal(0, 0.35)
                px_, py_ = kx, ky
                for _s in range(3):
                    ln = hh * rh.uniform(0.08, 0.22)
                    a += rh.normal(0, 0.45)
                    qx_, qy_ = px_ + ln * math.cos(a), py_ + ln * math.sin(a)
                    crack = np.maximum(crack, np.clip(0.9 - _seg(X, Y, px_, py_, qx_, qy_), 0.0, 1.0) * 0.45 * (1.0 - 0.25 * _s))
                    px_, py_ = qx_, qy_
        D = np.minimum(D, d)
    soft = max(HOLE_SOFT * H, 0.8) * 1.4                    # v1670: a hole full of light blooms a little over its edge
    a = np.clip(-D / (soft * 1.25) + 0.5, 0.0, 1.0)
    hole = a * a * (3 - 2 * a)
    lean = rp.normal(0, 1, 2)                               # v1670: the light in the hole -- a little less toward the edge, leaning to one side
    hole = hole * (1.0 - PERF_UNEVEN * np.clip(1.0 + D / (0.25 * hh), 0.0, 1.0)
                   - 0.5 * PERF_UNEVEN * np.clip(lean[0] * (X - X.mean()) / max(hw, 1.0) + lean[1] * (Y - Y.mean()) / max(H, 1.0), -1.0, 1.0))
    out = np.clip(D, 0.0, None)
    glow = PERF_HALO[0] * np.exp(-out / (PERF_HALO[1] * hh)) + PERF_RIM * np.exp(-(D / (1.5 * soft)) ** 2) + crack
    if pf.get("dark"):                                      # v1683: no light behind the hole -- nothing spills, the cut edge alone catches some
        glow = 0.4 * PERF_RIM * np.exp(-(D / (1.5 * soft)) ** 2) + 0.4 * crack
    if pf.get("print"):
        glow = glow + edge_print(X, Y, pf, WF, H, off, int(frame), gs, sides)
    # lines beside the holes (where sprocket and guides run): their place by the reel, their strength by the picture
    rl = np.random.default_rng([sd, gs, 1671])
    inner = (pf["outer"] + pf["hole_w"]) * H
    for s_ in (pf.get("sides") or ("left", "right")):
        for _ in range(PERF_TRAM[0]):
            x0 = inner + pf["inner"] * H * rl.uniform(0.25, 1.6)
            x0 = x0 if s_ == "left" else W - x0
            ph = rl.uniform(0, 6.283, 3)
            if rp.random() < 0.3:
                continue                                                     # not in this picture
            amp = PERF_TRAM[1] * rp.uniform(0.25, 1.0)
            yy = Y[:, 0] / H
            run = np.clip(0.6 + 0.5 * np.sin(6.283 * (1.3 * yy + rp.random()) + ph[0]) + 0.4 * np.sin(6.283 * (4.1 * yy + rp.random()) + ph[1]), 0.0, 1.0)
            glow = glow + amp * run[:, None] * np.clip(1.0 - np.abs(X - x0 - rp.normal(0, 0.4)) / (0.9 * max(1.0, H / 600.0)), 0.0, 1.0)
    # v1670: the margin is film: fine light specks and short scratches on it, new in every picture; the film's own edge
    strip = (pf["outer"] + pf["hole_w"] + pf["inner"]) * H
    onm = (X < strip) if tuple(sides) == ("left",) else (X > WF - strip) if tuple(sides) == ("right",) else ((X < strip) | (X > WF - strip))
    if pf.get("dark"):                                      # v1683: the film's base in the light that falls on it, its own and not the picture's
        rim_ = np.minimum(X, strip - X) if tuple(sides) == ("left",) else np.minimum(WF - X, X - (WF - strip)) if tuple(sides) == ("right",) else np.where(X < WF / 2.0, np.minimum(X, strip - X), np.minimum(WF - X, X - (WF - strip)))
        glow = glow + pf["base"] * np.clip(rim_ / 1.5 + 0.5, 0.0, 1.0) * (1.0 + 0.06 * np.sin(Y / H * 5.0 + gs % 5))
    for _ in range(int(rp.poisson(PERF_BASE[0] * strip / H * (2 if len(sides) > 1 else 1)))):
        sx_ = rp.uniform(0, strip) if (tuple(sides) == ("left",) or (len(sides) > 1 and rp.random() < 0.5)) else WF - rp.uniform(0, strip)
        sy_ = rp.uniform(0, H)
        if rp.random() < 0.25:
            ln, a_ = hh * rp.uniform(0.05, 0.4), math.pi / 2 + rp.normal(0, 0.2)
            glow = glow + np.clip(0.8 - _seg(X, Y, sx_, sy_, sx_ + ln * math.cos(a_), sy_ + ln * math.sin(a_)), 0.0, 1.0) * rp.uniform(0.06, 0.25) * onm
        else:
            glow = glow + np.clip(-(np.hypot(X - sx_, (Y - sy_) * rp.uniform(0.6, 1.6)) - rp.uniform(0.5, 1.8) * max(1.0, H / 600.0)) + 0.5, 0.0, 1.0) * rp.uniform(0.05, 0.3) * onm
    edge_x = 0.3 * pf["outer"] * H
    ex_ = (X - edge_x) if "left" in sides else None
    if ex_ is not None:
        glow = glow + PERF_BASE[1] * np.exp(-(ex_ / 1.2) ** 2) * (0.6 + 0.4 * np.sin(Y / H * 37.0 + gs % 7))
    # what sits in the gate: it stays while the holes go by, and is another after a while
    dark = fluff
    n = int(loop_frames) if int(loop_frames) > 0 else STAND_PERIOD * 6
    f = int(frame) % n
    Yg = Y - dy * H
    for i in range(PERF_DIRT):
        r0 = np.random.default_rng([sd, gs, i, 1672])
        stays = int(r0.integers(PERF_DIRT_STAYS[0], PERF_DIRT_STAYS[1]))
        rd = np.random.default_rng([sd, gs, i, (f + int(r0.integers(0, stays))) // stays, 1673])
        if rd.random() < 0.35:
            continue                                                         # the gate is clean for this turn
        cs = _centres(pf, W, H, 0.0)
        cx, cy, _k = cs[int(rd.integers(len(cs)))]
        t = rd.uniform(0, 6.283)
        px, py = cx + 0.5 * hw * math.cos(t) * rd.uniform(0.75, 1.05), cy + 0.5 * hh * math.sin(t) * rd.uniform(0.75, 1.05)
        if rd.random() < 0.5:                                                # a clump
            for _ in range(int(rd.integers(3, 7))):
                qx, qy = px + rd.normal(0, 0.03 * hh), py + rd.normal(0, 0.03 * hh)
                dark = np.maximum(dark, np.clip(-(np.hypot(X - qx, Yg - qy) - hh * rd.uniform(0.012, 0.035)) / 1.2 + 0.5, 0.0, 1.0) * 0.9)
        else:                                                                # a hair, bent once
            a0, ln = rd.uniform(0, 6.283), hh * rd.uniform(0.25, 0.8)
            mx, my = px + 0.5 * ln * math.cos(a0), py + 0.5 * ln * math.sin(a0)
            a1 = a0 + rd.normal(0, 0.7)
            ex, ey = mx + 0.5 * ln * math.cos(a1), my + 0.5 * ln * math.sin(a1)
            dh = np.minimum(_seg(X, Yg, px, py, mx, my), _seg(X, Yg, mx, my, ex, ey))
            dark = np.maximum(dark, np.clip(1.4 - dh, 0.0, 1.0) * 0.85)
        for _ in range(int(rd.integers(0, 4))):                              # specks in the light
            qx, qy = cx + rd.uniform(-0.45, 0.45) * hw, cy + rd.uniform(-0.45, 0.45) * hh
            dark = np.maximum(dark, np.clip(-(np.hypot(X - qx, Yg - qy) - rd.uniform(0.8, 2.2) * max(1.0, H / 600.0)) / 1.0 + 0.5, 0.0, 1.0) * rd.uniform(0.4, 0.9))
    if pf.get("dark"):                                      # v1683: nothing behind the hole
        dark = np.maximum(dark, a * a * (3 - 2 * a) * (1.0 - pf["dark"]))
    level = float(np.clip(pf["light"] * (1.0 + PERF_FLICKER * rp.normal()), 0.0, 1.0))
    return {"hole": full(hole.astype(np.float32)), "level": level, "glow": full(np.clip(glow, 0.0, 1.0).astype(np.float32)),
            "dark": full(np.clip(dark, 0.0, 1.0).astype(np.float32))}


def stand(gate, frame, seed, loop_frames=0):
    """where the window stands in this frame, (dx, dy) in shares of the width / the height: a tremble from frame to
    frame and a slow wander, more along the film than across. Closes on itself over a loop."""
    n = int(loop_frames) if int(loop_frames) > 0 else STAND_PERIOD
    f = int(frame) % n
    rs = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(gate.get("seed", 0)) & 0x7FFFFFFF, 1649])
    ph = rs.uniform(0, 2 * math.pi, 4)
    c1, c2 = max(1, round(n / 120.0)), max(2, round(n / 45.0))         # whole turns over the loop
    w = lambda p, q: (math.sin(2 * math.pi * c1 * f / n + p) + 0.5 * math.sin(2 * math.pi * c2 * f / n + q)) / 1.5
    fast = np.random.default_rng([int(seed) & 0x7FFFFFFF, f, 1649]).normal(0, 1, 2)
    dy = STAND_SLOW * w(ph[0], ph[1]) + STAND_FAST * float(fast[0])
    dx = (STAND_SLOW * w(ph[2], ph[3]) + STAND_FAST * float(fast[1])) * STAND_ACROSS
    return float(dx), float(dy)


def entry(gate):
    """what a bank holds in "gates": the numbers, and a small picture of the window for the sheet."""
    g = draw(gate, 768, 512)
    h = holes(gate, 768, 512)                              # v1657: the perforation shows light on the sheet too
    if h is not None:
        g = g * (1.0 - h) + h * float(gate["perf"].get("dark", gate["perf"]["light"]))
    return {"rgb": np.repeat(g[..., None], 3, -1), "mode": "multiply", "source": "made fresh: " + gate["variety"], "made": gate}


_drawn = {}


def seen_at(g, W, H, dx, dy):
    """v1714: the window (H, W) at the quarter pixel nearest to dx, dy, kept -- what lay() and the pane's sheet use. Drawn
    AT that quarter pixel: before, whatever frame came first left its own place there, and two runs differed at the edge."""
    qx, qy = round(dx * W * 4), round(dy * H * 4)
    key = (id(g), W, H, qx, qy)
    got = _drawn.get(key)
    if got is None or got[0] is not g:
        if len(_drawn) > 96:
            _drawn.clear()
        got = _drawn[key] = (g, draw(g, W, H, qx / (4.0 * W), qy / (4.0 * H)))
    return got[1]


def lay(x, g, gate, seed, frame, loop_frames=0, film=0.0):
    """the frame x (H, W, 3) seen through the made gate g, by the strength gate (0..1). film: how far the film stands
    off along its run in this frame (frame heights; the recipe's slip) -- the perforation goes with it."""
    H, W = x.shape[:2]
    dx, dy = stand(g, frame, seed, loop_frames)
    m = seen_at(g, W, H, dx, dy)
    if fits(g):                                             # v1696: the whole picture stands in the window, none of it is cut off
        xf = into(np.asarray(x), box(g, W, H, dx, dy), int(math.ceil(0.02 * W)))
        x = xf if gate >= 1.0 else x * (1.0 - gate) + xf * gate
    y = x * (1.0 - gate + gate * m[..., None])
    if g.get("perf"):                                       # v1657: light through the perforation; v1669: as a scan shows it
        p = perf_look(g, W, H, dx, dy, seed, frame, loop_frames, film)
        y = 1.0 - (1.0 - y) * (1.0 - (gate * p["level"] * p["glow"])[..., None])      # the light that spills, the rim, the lines
        h = (gate * p["hole"])[..., None]
        y = y * (1.0 - h) + h * p["level"]
        y = y * (1.0 - gate * p["dark"])[..., None]                                   # what sits in the gate, the fluff
    return y


def describe(g):
    S = g["sides"]
    more = ""
    if g.get("perf"):
        pf = g["perf"]
        more = ", perforation: %s, %.1f %% of the height%s%s" % (
            "%d holes a picture on each side" % pf["n"] if pf.get("n") else "a hole %s at %s" % ("each side" if len(pf.get("sides") or "12") > 1 else "on the " + pf["sides"][0], "mid-height" if pf.get("at") == "middle" else "the frame line"),
            100 * pf["hole_h"], ", dark" if pf.get("dark") else "", ", print on the film's edge" if pf.get("print") else "")
    elif min(S["left"]["bow"], S["right"]["bow"]) < -0.002:
        more = ", the sides bow outward by %.2f %% of the width" % (-50 * (S["left"]["bow"] + S["right"]["bow"]))
    return "%s -- border %s %% of the width (left, right, top, bottom), edge %.1f %% soft, border tone %.2f, field %.2f at the edge%s" % (
        g["variety"], " / ".join("%.1f" % (100 * S[s]["border"]) for s in SIDES), 100 * g["soft"], tone_of(g), g["field"], more)


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="a frame window made from numbers")
    ap.add_argument("--seed", type=int, default=2094697661)
    ap.add_argument("--variety", default=None, choices=[None] + varieties())
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    g = make(np.random.default_rng([a.seed & 0x7FFFFFFF, 1649]), a.variety)
    print(describe(g))
    if a.out:
        from PIL import Image
        w, h = (int(v) for v in a.size.lower().split("x"))
        Image.fromarray((draw(g, w, h) * 255 + 0.5).astype(np.uint8)).save(a.out)
        print("written " + os.path.abspath(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
