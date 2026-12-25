"""Polyhedron colour-film measure (v1664, line F, stages F0 and F6) -- numbers only.

What a colour overlay clip shows of the light on the film and of the film's format, as numbers; and the same measure
on a film of ours, side by side with the numbers of the clips the looks were derived from.

    measure(src, ...) -> dict
        ramp        hue and saturation of the coloured light against its brightness (dark rim -> bright core)
        tone        the family of ph_film_leak.RAMPS the ramp is nearest to, and how far off (degrees of hue);
                    "other" when it is further than NEAR from every family (tone_near names the nearest)
        episodes    how the light comes over time: how many, how long, the gap between, "flashes" or "glow"
        light_from  which third of the frame the coloured light sits in (left / centre / right)
        cadence     pictures in 24 frames (held frames counted)
        time        (v1667) how the marks run in time: see time_of()
        marks       saturation of light marks against the ground they sit on (1 = as coloured as the ground, 0 = white)
        window      the black margins of the median picture (left, right, top, bottom, shares)
    film(text, ...) -> frames of a film made fresh (a recipe as the Defect Bank's widget keeps it) on a plain ground
    compare(ours, target) -> rows (name, ours, target, within)
    TARGETS     the measure of the clips the looks came from (numbers; no clip is in the pack)

Console:
    python ph_film_colour.py measure CLIP [--frames 360] [--mask x0,y0,x1,y1] [--out FILE.json]
    python ph_film_colour.py compare --look "burnt leader" [--seed N] [--frames 1440] [--out FILE.json]
    python ph_film_colour.py compare --recipe '{"v":2,...}' --target "orange dust"
    python ph_film_colour.py targets
(the same three under `python ph_film_profile.py colour ...`)

Limits, named: a clip's ground and grade are in its numbers; an overlay clip is busier than a film (how often the
light comes is the clip maker's choice); the watermark of a preview has to be masked by hand (--mask).
"""
import json
import os
import sys

import numpy as np

WORK_WIDTH = 256
MAX_FRAMES = 360
COLOURED = 0.15                  # a pixel this saturated counts as coloured light
RAMP_MIN = 0.002                 # a brightness step needs this share of all pixels to count
EPISODE_LIFT = 0.03              # the brightest frames must stand this far over the median for episodes to count
NEAR = 30.0                      # v1665: a ramp further than this (degrees of hue) from every family is none of them: "other"
FLASH_MAX = 5                    # an episode of up to this many frames (median) is a flash, longer a glow
HELD = 0.002                     # mean frame difference below which a frame is the picture before, held
MARK_FRAMES = 40                 # frames the light marks are measured on


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return __import__(name)


def _small(rgb, width):
    a = np.asarray(rgb)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    a = a[..., :3]
    if a.dtype != np.uint8:
        a = (np.clip(a.astype(np.float32), 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    h, w = a.shape[:2]
    if w != width:
        from PIL import Image
        a = np.asarray(Image.fromarray(a).resize((width, max(2, int(round(h * width / w)))), Image.BOX))
    return a.astype(np.float32) / 255.0


def hsv(x):
    """(H, W, 3) 0..1 -> hue in degrees, saturation, value."""
    v = x.max(-1)
    c = v - x.min(-1)
    s = np.where(v > 1e-4, c / np.maximum(v, 1e-4), 0.0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    cs = np.maximum(c, 1e-6)
    h = np.where(v == r, ((g - b) / cs) % 6.0, np.where(v == g, (b - r) / cs + 2.0, (r - g) / cs + 4.0)) * 60.0
    return np.where(c > 1e-6, h % 360.0, 0.0).astype(np.float32), s.astype(np.float32), v.astype(np.float32)


def _runs(b):
    r, n = [], 0
    for v in b:
        if v:
            n += 1
        elif n:
            r.append(n)
            n = 0
    if n:
        r.append(n)
    return r


def _q(v):
    return [round(float(np.percentile(v, p)), 2) for p in (10, 50, 90)] if len(v) else None


def hue_gap(a, b):
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def nearest_tone(ramp):
    """the family of ph_film_leak.RAMPS a measured ramp is nearest to -> (name, mean hue gap in degrees, weighted by
    the share of each brightness step); ("none", None) without coloured light."""
    if not ramp:
        return "none", None
    best = ("none", None)
    for name, stops in _mod("ph_film_leak").RAMPS.items():
        by = {round(s[0], 2): s for s in stops}
        w = d = 0.0
        for v, h, s, share in ramp:
            if round(v, 2) in by:
                w += share
                d += share * hue_gap(h, by[round(v, 2)][1])
        if w > 0 and (best[1] is None or d / w < best[1]):
            best = (name, round(d / w, 1))
    return best


def measure(src, max_frames=MAX_FRAMES, width=WORK_WIDTH, mask=None, fps=None, progress=None):
    """the colour measure of a clip (a video file, a frame folder, or frames (N, H, W, 3)). mask: (x0, y0, x1, y1) as
    shares of the frame, a box left out (a watermark)."""
    FP = _mod("ph_film_profile")
    bins = [round(0.1 * k + 0.05, 2) for k in range(1, 10)]
    acc = np.zeros((len(bins), 4), np.float64)             # sin, cos, saturation, count
    lum, diff, light, med, prev, M, total, n = [], [], None, [], None, None, 0, 0
    mk_sat = mk_ground = 0.0
    for rgb, f in FP.iter_source(src, max_frames):
        x = _small(rgb, width)
        fps = fps or f
        if M is None:
            H, W = x.shape[:2]
            M = np.ones((H, W), bool)
            if mask:
                M[int(mask[1] * H):int(mask[3] * H), int(mask[0] * W):int(mask[2] * W)] = False
            light = np.zeros((H, W), np.float64)
        h, s, v = hsv(x)
        lum.append(float(v[M].mean()))
        col = M & (s > COLOURED)
        k = np.clip(((v - 0.1) / 0.1).astype(np.int32), -1, len(bins) - 1)
        k = np.where(v >= 0.1, k, -1)
        a = np.deg2rad(h)
        for b in range(len(bins)):
            sel = col & (k == b)
            c = int(sel.sum())
            if c:
                acc[b] += (float(np.sin(a[sel]).sum()), float(np.cos(a[sel]).sum()), float(s[sel].sum()), c)
        total += int(M.sum())
        light += s * v * M
        g = x.mean(-1)
        if prev is not None:
            diff.append(float(np.abs(g - prev)[M].mean()))
        prev = g
        if n % max(1, max_frames // MARK_FRAMES) == 0:     # light marks: fine detail over the smooth ground
            hp = g - FP.soft(g, 5.0)
            sig = 1.4826 * float(np.median(np.abs(hp[M]))) + 1e-4
            gs = FP.soft(s, 5.0)
            mm = M & (hp > max(4.5 * sig, 0.07)) & (gs > COLOURED)
            if mm.sum() > 4:
                mk_sat += float(s[mm].sum())
                mk_ground += float(gs[mm].sum())
        if n % max(1, max_frames // 60) == 0:
            med.append(g)
        n += 1
        if progress and n % 60 == 0:
            progress("colour measure: frame %d" % n)
    if not n:
        raise ValueError("no frames to measure")
    fps = float(fps or 24.0)
    ramp = []
    for b, v in enumerate(bins):
        if acc[b, 3] / max(total, 1) >= RAMP_MIN:
            hue = (np.degrees(np.arctan2(acc[b, 0], acc[b, 1])) + 360.0) % 360.0
            ramp.append([v, round(float(hue), 1), round(float(acc[b, 2] / acc[b, 3]), 3), round(float(acc[b, 3] / total), 4)])
    near, off = nearest_tone(ramp)
    tone = "other" if off is not None and off > NEAR else near   # v1665: a picture's own colours are not a leak family
    lum = np.asarray(lum)
    lo, hi = float(np.median(lum)), float(np.percentile(lum, 99.5))   # v1667: by the brightest frames -- one flash in a clip is one episode, not the picture's noise
    if hi - lo >= EPISODE_LIFT:
        on = lum > lo + 0.5 * (hi - lo)
        ro, rg = _runs(on), _runs(~on)
        ep = {"count": len(ro), "a_minute": round(len(ro) * 60.0 * fps / n, 1), "frames": _q(ro), "gap": _q(rg), "share": round(float(on.mean()), 3),
              "kind": "flashes" if float(np.median(ro)) <= FLASH_MAX else "glow"}
    else:
        ep = {"count": 0, "a_minute": 0.0, "frames": None, "gap": None, "share": 0.0, "kind": "none"}
    W = light.shape[1]
    tot = float(light.sum()) + 1e-9
    side = {"left": round(float(light[:, :W // 3].sum() / tot), 2), "centre": round(float(light[:, W // 3:2 * W // 3].sum() / tot), 2),
            "right": round(float(light[:, 2 * W // 3:].sum() / tot), 2)}
    d = np.asarray(diff)
    pictures = 1 + int((d >= HELD).sum()) if len(d) else 1
    blk = np.median(np.asarray(med), 0) < 0.05
    cols, rows = np.where(blk.mean(0) < 0.5)[0], np.where(blk.mean(1) < 0.5)[0]
    win = ({"left": round(float(cols[0] / W), 3), "right": round(float(1 - (cols[-1] + 1) / W), 3), "top": round(float(rows[0] / blk.shape[0]), 3),
            "bottom": round(float(1 - (rows[-1] + 1) / blk.shape[0]), 3)} if len(cols) and len(rows) else None)
    return {"frames": n, "fps": round(fps, 2), "size": [int(W), int(light.shape[0])],
            "coloured_share": round(float(acc[:, 3].sum() / max(total, 1)), 3),
            "ramp": ramp, "tone": tone, "tone_near": near, "tone_off_deg": off, "episodes": ep, "light_from": side,
            "cadence": {"pictures": pictures, "in_24_frames": round(24.0 * pictures / n, 1), "a_second": round(fps * pictures / n, 1)},
            "marks": {"light_saturation_of_ground": round(mk_sat / mk_ground, 2) if mk_ground > 0 else None},
            "window": win, "time": time_of(src, max_frames, width, mask)}


TIME_BOX = 15                    # v1667: marks are what stands out of this many pixels of a row
TIME_FLOOR = 3.0                 # ... by more than this many times the frame's own noise
LINE_OVER = 4.0                  # a column with this many times the median ink is a running line


def _rowbox(a, k):
    c = np.cumsum(np.pad(a, ((0, 0), (k // 2 + 1, k // 2)), mode="edge"), 1)
    return (c[:, k:] - c[:, :-k]) / k


def time_of(src, max_frames=MAX_FRAMES, width=WORK_WIDTH, mask=None):
    """v1667: how the marks of a clip run in time, picture by picture (held frames left out): the ink of the marks,
    how far it follows itself (the next picture, six on, pictures until it has forgotten itself), how far calm and
    bad pictures lie apart, and how long a running line shows and stays away."""
    FP = _mod("ph_film_profile")
    ink, prof, prev, M, held = [], [], None, None, 0
    for rgb, _ in FP.iter_source(src, max_frames):
        g = _small(rgb, width).mean(-1)
        if M is None:
            H, W = g.shape
            M = np.ones((H, W), bool)
            if mask:
                M[int(mask[1] * H):int(mask[3] * H), int(mask[0] * W):int(mask[2] * W)] = False
        if prev is not None and float(np.abs(g - prev)[M].mean()) < HELD:
            held += 1
            continue
        prev = g
        hp = g - _rowbox(g, TIME_BOX)
        sig = 1.4826 * float(np.median(np.abs(hp[M]))) + 1e-4
        m = np.maximum(np.abs(hp) - TIME_FLOOR * sig, 0.0) * M
        ink.append(float(m.sum() / M.sum()))
        prof.append(m.sum(0) / np.maximum(M.sum(0), 1))
    a, P = np.asarray(ink), np.asarray(prof)
    n = len(a)
    if n < 16 or float(a.std()) <= 0:
        return None
    ac = lambda k: float(np.corrcoef(a[:-k], a[k:])[0, 1]) if n > k + 8 else None
    acs = [ac(k) for k in range(1, min(60, n // 3))]
    tau = next((k + 1 for k, v in enumerate(acs) if v is not None and v < 0.3679), None)
    base = np.median(P, 1, keepdims=True) + 1e-6
    pk = (P > LINE_OVER * base) & (P >= np.roll(P, 1, 1)) & (P >= np.roll(P, -1, 1)) & (P > 0.004)
    on, off = [], []
    for x in range(P.shape[1]):
        col = pk[:, max(0, x - 1):x + 2].any(1)
        if col.sum() >= 3:
            on += _runs(col)
            gaps = _runs(~col)
            off += gaps[1:-1] if len(gaps) > 2 else []
    r = lambda v: None if v is None else round(float(v), 2)
    return {"pictures": n, "ink": round(float(a.mean()), 5), "next": r(ac(1)), "six_on": r(ac(6)), "forgets_after": tau,
            "calm_to_bad": round(float(np.percentile(a, 90) / max(np.percentile(a, 10), 1e-6)), 2),
            "swell": round(float(np.log(np.maximum(a, 1e-6) / max(float(np.median(a)), 1e-6)).std()), 2),
            "lines": round(float(pk.sum(1).mean()), 1), "line_shows": float(np.median(on)) if on else None, "line_away": float(np.median(off)) if off else None}


DRIFT = 0.1                      # how far the plain ground's brightness drifts from picture to picture (so the cadence can be read)
ONE_SIDE = 0.45                  # a third of the frame holding more than this share of the coloured light: the light sits there
FEW = 5                          # fewer episodes than this: too few to say how the light comes
GROUNDS = {"black": (0.0, 0.0, 0.0), "leader": (0.42, 0.31, 0.22), "grey": (0.35, 0.35, 0.35)}


def film(text, frames=240, width=WORK_WIDTH, height=192, seed=None, ground="leader", gate=1.0, damage=1.0, progress=None, time=None, light=True):
    """a film made fresh, as FX Film lays it (marks, light, slips, window, the cadence), on a plain ground -> uint8
    frames (N, H, W, 3). text: the recipe as the Defect Bank's widget keeps it."""
    RC = _mod("ph_film_recipe")
    bank = RC.bank_of(text=text)
    if bank is None:
        raise ValueError("not a recipe")
    rec = RC.parse(text)
    if time:                                               # a timing recipe of one's own choice (fitting)
        bank["recipe"]["time"] = time
    seed = int(rec.get("seed", 0) if seed is None else seed)
    cad = (bank.get("recipe") or {}).get("cadence")
    col = np.asarray(GROUNDS.get(ground, GROUNDS["leader"]), np.float32)
    xs = np.arange(width, dtype=np.float32)[None, :, None] / width
    out = np.empty((frames, height, width, 3), np.uint8)
    for k in range(frames):
        f = RC.hold(k, cad)

        def one(f):
            base = np.broadcast_to(col * (1.0 + DRIFT * np.sin(2.0 * np.pi * (xs + f / 11.0))), (height, width, 3)).astype(np.float32)
            y = RC.lay(base, bank, seed, f, frames, damage)     # the ground drifts a little, so a held picture shows as held
            return RC.slip(RC.light(y, bank, damage, seed, f, frames) if light else y, bank, damage, seed, f, frames)
        y = RC.both([(one(g), s) for g, s in RC.taken(bank, damage, k)])   # v1682: two where the picture changes in the exposure
        y = RC.screen(y, bank, damage, seed, k, frames)       # v1673: shown on a wall; v1674: by the frame taken, not the picture held
        out[k] = (np.clip(RC.window(y, bank, gate, seed, f, frames, damage), 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
        if progress and (k + 1) % 60 == 0:
            progress("film of ours: frame %d of %d" % (k + 1, frames))
    return out


# The measure of the preview clips the looks were derived from (22.12.2026; previews at 256 px, the watermark masked).
# Numbers only -- no clip, no frame, no pixel of them is in the pack.
TARGETS = {
    "super 8 home movie": {"frames": 360, "fps": 25.0, "coloured_share": 0.449, "ramp": [[0.15, 13.7, 0.646, 0.1317], [0.25, 17.6, 0.611, 0.0892], [0.35, 19.8, 0.607, 0.0639], [0.45, 20.9, 0.59, 0.0527], [0.55, 22.9, 0.605, 0.0329], [0.65, 25.0, 0.634, 0.0242], [0.75, 26.5, 0.633, 0.0222], [0.85, 26.4, 0.463, 0.032]], "tone": "amber", "tone_near": "amber", "tone_off_deg": 1.4, "episodes": {"count": 0, "a_minute": 0.0, "frames": None, "gap": None, "share": 0.0, "kind": "none"}, "light_from": {"left": 0.77, "centre": 0.19, "right": 0.04}, "cadence": {"pictures": 254, "in_24_frames": 16.9, "a_second": 17.6}, "marks": {"light_saturation_of_ground": 0.85}, "window": {"left": 0.0, "right": 0.359, "top": 0.0, "bottom": 0.0}, "time": {"pictures": 284, "ink": 0.00323, "next": 0.96, "six_on": 0.73, "forgets_after": 23, "calm_to_bad": 1.89, "swell": 0.26, "lines": 5.2, "line_shows": 2.0, "line_away": 3.0}},
    "super 8 violet": {"frames": 360, "fps": 25.0, "coloured_share": 0.786, "ramp": [[0.15, 331.3, 0.636, 0.0107], [0.25, 300.0, 0.925, 0.0438], [0.35, 297.6, 0.844, 0.0695], [0.45, 327.6, 0.582, 0.0504], [0.55, 325.6, 0.448, 0.0859], [0.65, 323.7, 0.384, 0.1327], [0.75, 329.9, 0.362, 0.1391], [0.85, 354.2, 0.373, 0.1291], [0.95, 29.0, 0.317, 0.1249]], "tone": "violet", "tone_near": "violet", "tone_off_deg": 4.4, "episodes": {"count": 8, "a_minute": 33.3, "frames": [1.0, 2.0, 9.6], "gap": [2.8, 9.0, 90.2], "share": 0.094, "kind": "flashes"}, "light_from": {"left": 0.34, "centre": 0.28, "right": 0.38}, "cadence": {"pictures": 346, "in_24_frames": 23.1, "a_second": 24.0}, "marks": {"light_saturation_of_ground": 0.62}, "window": {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}, "time": {"pictures": 346, "ink": 0.00948, "next": 0.62, "six_on": 0.16, "forgets_after": 2, "calm_to_bad": 2.97, "swell": 0.41, "lines": 11.4, "line_shows": 2.0, "line_away": 9.0}},
    "burnt leader": {"frames": 314, "fps": 29.97, "coloured_share": 0.666, "ramp": [[0.15, 341.2, 0.76, 0.0208], [0.25, 355.8, 0.7, 0.0193], [0.35, 12.6, 0.665, 0.0263], [0.45, 21.4, 0.68, 0.0415], [0.55, 23.8, 0.683, 0.063], [0.65, 26.4, 0.692, 0.1034], [0.75, 29.5, 0.69, 0.1058], [0.85, 28.0, 0.697, 0.0972], [0.95, 38.9, 0.725, 0.1891]], "tone": "burn", "tone_near": "burn", "tone_off_deg": 2.7, "episodes": {"count": 13, "a_minute": 74.4, "frames": [1.2, 4.0, 8.0], "gap": [2.3, 11.0, 45.7], "share": 0.166, "kind": "flashes"}, "light_from": {"left": 0.34, "centre": 0.3, "right": 0.36}, "cadence": {"pictures": 276, "in_24_frames": 21.1, "a_second": 26.3}, "marks": {"light_saturation_of_ground": 0.87}, "window": {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}, "time": {"pictures": 276, "ink": 0.00125, "next": 0.61, "six_on": 0.01, "forgets_after": 2, "calm_to_bad": 14.3, "swell": 1.06, "lines": 4.1, "line_shows": 2.0, "line_away": 13.0}},
    "orange dust": {"frames": 360, "fps": 25.0, "coloured_share": 0.999, "ramp": [[0.15, 30.3, 0.858, 0.0083], [0.25, 31.2, 0.82, 0.1175], [0.35, 30.6, 0.799, 0.1295], [0.45, 30.2, 0.766, 0.1256], [0.55, 29.7, 0.722, 0.1194], [0.65, 29.1, 0.664, 0.1277], [0.75, 27.6, 0.627, 0.0945], [0.85, 23.9, 0.688, 0.0668], [0.95, 26.3, 0.666, 0.2095]], "tone": "amber", "tone_near": "amber", "tone_off_deg": 5.3, "episodes": {"count": 17, "a_minute": 70.8, "frames": [2.0, 2.0, 4.8], "gap": [6.0, 16.0, 34.0], "share": 0.144, "kind": "flashes"}, "light_from": {"left": 0.3, "centre": 0.31, "right": 0.39}, "cadence": {"pictures": 204, "in_24_frames": 13.6, "a_second": 14.2}, "marks": {"light_saturation_of_ground": 0.64}, "window": {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}, "time": {"pictures": 204, "ink": 0.00393, "next": 0.34, "six_on": 0.13, "forgets_after": 1, "calm_to_bad": 3.08, "swell": 0.42, "lines": 4.8, "line_shows": 1.0, "line_away": 12.0}},
    "worn black-and-white leader": {"frames": 360, "fps": 25.0, "coloured_share": 0.291, "ramp": [[0.15, 356.4, 0.376, 0.0063], [0.25, 9.3, 0.281, 0.1011], [0.35, 7.6, 0.229, 0.1026], [0.45, 9.5, 0.175, 0.0795]], "tone": "burn", "tone_near": "burn", "tone_off_deg": 10.1, "episodes": {"count": 16, "a_minute": 66.7, "frames": [2.0, 4.0, 8.0], "gap": [3.2, 6.0, 46.4], "share": 0.211, "kind": "flashes"}, "light_from": {"left": 0.34, "centre": 0.28, "right": 0.37}, "cadence": {"pictures": 180, "in_24_frames": 12.0, "a_second": 12.5}, "marks": {"light_saturation_of_ground": 0.46}, "window": {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}, "time": {"pictures": 180, "ink": 0.01019, "next": 0.77, "six_on": 0.45, "forgets_after": 8, "calm_to_bad": 4.59, "swell": 0.55, "lines": 13.3, "line_shows": 1.0, "line_away": 5.0}},
}


def ours_of(text, frames=1440, seed=None, ground="leader", progress=None):
    """a film of ours, measured as a clip: the light on a black ground (its colour, its time, where it sits), the
    cadence and the light marks on a plain coloured ground."""
    ours = measure(film(text, frames, seed=seed, ground="black", progress=progress), frames, fps=24.0)
    m = measure(film(text, min(frames, 240), seed=seed, ground=ground), 240, fps=24.0)
    ours["cadence"], ours["marks"] = m["cadence"], m["marks"]
    # v1668: the time of the marks without window and light (a window's edge and hole are not marks; v1667 read them as ink)
    ours["time"] = time_of(film(text, min(frames, 360), seed=seed, ground=ground, gate=0.0, light=False), 360)
    return ours


def _within(a, b, how):
    if a is None or b is None:
        return None
    if how == "same":
        return a == b
    if isinstance(how, str) and how[0] == "x":                                       # within a factor
        f = float(how[1:])
        return (a == b) if min(a, b) <= 0 else max(a, b) / min(a, b) <= f
    return abs(a - b) <= float(how)                         # within a distance


def compare(ours, target):
    """rows (measure, ours, target, within: True / False / None = not comparable)."""
    eo, et = ours["episodes"], target["episodes"]
    med = lambda e, k: e[k][1] if e.get(k) and min(eo["count"], et["count"]) >= FEW else None
    kind = lambda e: e["kind"] if e["count"] == 0 or min(eo["count"], et["count"]) >= FEW else None
    side = lambda m: (None if m.get("coloured_share", 0) <= 0.01 else
                      max(m["light_from"], key=m["light_from"].get) if max(m["light_from"].values()) > ONE_SIDE else "all over")
    ro = {round(r[0], 2): r for r in ours["ramp"]}
    w = d = 0.0
    for v, h, s, share in target["ramp"]:
        if round(v, 2) in ro:
            w += share
            d += share * hue_gap(h, ro[round(v, 2)][1])
    gap = round(d / w, 1) if w > 0 else None
    rows = [("leak colour: family", ours["tone"], target["tone"], _within(ours["tone"], target["tone"], "same")),
            ("leak colour: hue off, mean over the ramp (deg)", gap, 0.0, None if gap is None else gap <= 25.0),
            ("light comes as", kind(eo), kind(et), _within(kind(eo), kind(et), "same")),
            ("light: frames of one episode (median)", med(eo, "frames"), med(et, "frames"), _within(med(eo, "frames"), med(et, "frames"), "x2")),
            ("light: frames between (median)", med(eo, "gap"), med(et, "gap"), _within(med(eo, "gap"), med(et, "gap"), "x2")),
            ("light: episodes a minute", eo["a_minute"], et["a_minute"], _within(eo["a_minute"], et["a_minute"], "x2")),
            ("light sits in", side(ours), side(target), _within(side(ours), side(target), "same")),
            ("pictures in 24 frames", ours["cadence"]["in_24_frames"], target["cadence"]["in_24_frames"],
             _within(ours["cadence"]["in_24_frames"], target["cadence"]["in_24_frames"], 3.0)),
            ("light marks: saturation of the ground's", ours["marks"]["light_saturation_of_ground"], target["marks"]["light_saturation_of_ground"],
             _within(ours["marks"]["light_saturation_of_ground"], target["marks"]["light_saturation_of_ground"], 0.15))]
    to, tt = ours.get("time"), target.get("time")           # v1667: how the marks run in time
    if to and tt:
        rows += [("marks: ink follows itself, next picture", to["next"], tt["next"], _within(to["next"], tt["next"], 0.2)),
                 ("marks: ink follows itself, six pictures on", to["six_on"], tt["six_on"], _within(to["six_on"], tt["six_on"], 0.2)),
                 ("marks: calm to bad pictures, 1 to", to["calm_to_bad"], tt["calm_to_bad"], _within(to["calm_to_bad"], tt["calm_to_bad"], "x2")),
                 ("marks: ink (how much of the picture)", to["ink"], tt["ink"], _within(to["ink"], tt["ink"], "x3")),
                 ("running line: pictures away (median)", to["line_away"], tt["line_away"], _within(to["line_away"], tt["line_away"], "x2"))]
    return rows


def report(rows, title=""):
    mark = {True: "ok ", False: "OFF", None: " - "}
    lines = ["Polyhedron colour film -- ours against the measure of the clip%s" % (" (%s)" % title if title else "")]
    for name, a, b, ok in rows:
        lines.append("  %s  %-46s ours %-10s clip %s" % (mark[ok], name, "-" if a is None else a, "-" if b is None else b))
    good, n = sum(1 for r in rows if r[3]), sum(1 for r in rows if r[3] is not None)
    lines.append("  %d of %d comparable measures within their bounds (an overlay clip is busier than a film: 'a minute' is the clip maker's choice)" % (good, n))
    return "\n".join(lines)


def target_line(look):
    """one line for the Defect Bank's report: what the clip behind a look measured."""
    t = TARGETS.get(look)
    if not t:
        return ""
    e = t["episodes"]
    return ("  measured on the clip this look came from: light %s (%s), %s; %s pictures in 24 frames" % (
        t["tone"], e["kind"] if e["count"] else "no episodes", "episodes of %g frames, %g between" % (e["frames"][1], e["gap"][1]) if e["count"] else "steady",
        t["cadence"]["in_24_frames"]))


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="ph_film_colour.py", description="colour film: measure a clip, compare a film of ours")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="the colour measure of a clip")
    m.add_argument("src")
    m.add_argument("--frames", type=int, default=MAX_FRAMES)
    m.add_argument("--mask", default="", help="x0,y0,x1,y1 as shares of the frame: a box left out (a watermark)")
    m.add_argument("--out", default="")
    c = sub.add_parser("compare", help="a film of ours, measured the same way, against a clip's numbers")
    c.add_argument("--look", default="")
    c.add_argument("--recipe", default="", help="a recipe as the Defect Bank's widget keeps it (instead of --look)")
    c.add_argument("--target", default="", help="a look's clip (default: --look), or a JSON file written by measure")
    c.add_argument("--seed", type=int, default=2094697661)
    c.add_argument("--frames", type=int, default=1440, help="frames of ours to make and measure (a minute at 24 fps)")
    c.add_argument("--ground", default="leader", choices=list(GROUNDS))
    c.add_argument("--out", default="")
    sub.add_parser("targets", help="the numbers of the clips the looks came from")
    a = ap.parse_args(argv)
    say = lambda s: print("  " + s, flush=True)
    if a.cmd == "targets":
        for k, t in TARGETS.items():
            print("%s\n%s" % (k, target_line(k)))
        return 0
    if a.cmd == "measure":
        mask = tuple(float(v) for v in a.mask.split(",")) if a.mask else None
        r = measure(a.src, a.frames, mask=mask, progress=say)
        print(json.dumps(r, indent=1))
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(r, indent=1) + "\n")
        return 0
    RC = _mod("ph_film_recipe")
    text = a.recipe or RC.fresh_text(level="worn print", seed=a.seed, look=a.look)
    if not a.recipe and not RC.look_of(a.look):
        print("name a look (%s) or give --recipe" % ", ".join(RC.LOOKS))
        return 2
    tn = a.target or a.look
    if tn in TARGETS:
        target = TARGETS[tn]
    elif tn and os.path.isfile(tn):
        target = json.loads(open(tn, encoding="utf-8").read())
    else:
        print("no numbers to compare with: --target is a look (%s) or a JSON file written by measure" % ", ".join(TARGETS))
        return 2
    ours = ours_of(text, a.frames, a.seed, a.ground, say)
    rows = compare(ours, target)
    print(report(rows, tn))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ours": ours, "target": target, "rows": [list(r) for r in rows]}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
