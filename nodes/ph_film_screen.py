# -*- coding: utf-8 -*-
"""Polyhedron Film -- a film SHOWN: thrown on a wall by a projector and filmed off it (v1673, line F).

Numbers only, measured on one clip of a 1970s home movie filmed off the wall (1559 pictures, 720 px wide):

  the veil     stray light lies on the whole picture: black stands at (0.235, 0.184, 0.162) -- the darkest of four
               scenes, the one with deep shadow in it --, white at (0.87, 0.85, 0.75): lifted, warm blacks, a white
               that is no longer white (over the scenes: blacks 0.24..0.35 in red, whites 0.78..0.88)
  the beat     the projector's shutter against the camera: every other picture is darker. A picture stands off the
               mean of its two neighbours by 3.5 to 11 % (the median of four scenes), the sign flips in 9 steps of 10
               -> an amplitude of 1.7 to 5.5 % each way. It swells and sinks (a beat). Under it the lamp breathes
               slowly (set: 3 %; the clip's 7 % holds its changing scenes too).
  stray light  the wall around the picture is not black: it stands at 0.12 and follows the picture's brightness with
               0.25 of it (fit over the clip), warm -- red : green : blue as 1 : 0.76 : 0.66.

  the lamp     (v1682) the light is not even over the wall: brightest near the middle, falling off outward. A cinema
               holds its sides at 75 to 90 % of the middle (SMPTE RP 98); a home projector stands below that. SET, not
               measured: 1 / (1 + K r2)^2 over the width, K and the middle by the seed.
  the change   (v1682) a film at 16 or 18 pictures against a camera at 24: where the picture changes while the shutter
               is open, the camera has both on one frame -- seen at cuts and on fast movement. EXPOSURE is SET.

The window itself -- soft over 8 % of the width, round, uneven -- is the gate variety "projected" (ph_film_gate).
"""
import math

import numpy as np

BLACK = (0.235, 0.184, 0.162)
WHITE = (0.87, 0.85, 0.75)
BEAT = (0.017, 0.055)          # every other picture: this far below / above, each way (low, high over a swell)
BEAT_SWELL = (48, 168)         # frames from one swell of the beat to the next
BREATH = 0.03                  # the lamp's slow breathing (std, set)
BREATH_PERIODS = (37.0, 89.0)  # frames
STRAY = 0.254                  # the wall around the picture follows the picture's brightness by this ...
STRAY_FLOOR = 0.12             # ... on top of this (the room)
STRAY_TINT = (1.0, 0.76, 0.66)
SPOT_K = (0.4, 0.75)           # v1682: the lamp's fall-off: an edge's middle at 0.83 .. 0.71 of the light's middle (set)
SPOT_OFF = 0.06                # the light's middle stands off the picture's by up to this share of its width / height (set)
SPOT_LIFT = 1.12               # the middle stands at most this far above the even light (the mean is kept as far as that allows)
EXPOSURE = 0.75                # v1682: how much of a camera frame's time the shutter is open (set)


def _rng(seed, k):
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, 1673, int(k)])


def _period(p, loop_frames):
    """a period that closes over a loop."""
    n = int(loop_frames)
    return float(p) if n <= 0 else n / float(max(1, round(n / float(p))))


def factor(seed, frame, loop_frames=0, much=1.0):
    """how bright picture `frame` stands (1 = as it is): the shutter's beat and the lamp's breathing."""
    much = float(much)
    if much <= 0.0:
        return 1.0
    r = _rng(seed, 1)
    ph = r.uniform(0, 2 * math.pi, 4)
    f = int(frame) % int(loop_frames) if int(loop_frames) > 0 else int(frame)
    sw = 0.5 + 0.5 * math.sin(2 * math.pi * f / _period(r.uniform(*BEAT_SWELL), loop_frames) + ph[0])
    beat = (BEAT[0] + (BEAT[1] - BEAT[0]) * sw) * (1.0 if f % 2 == 0 else -1.0) * (1.0 if r.random() < 0.5 else -1.0)
    br = BREATH * (math.sin(2 * math.pi * f / _period(BREATH_PERIODS[0], loop_frames) + ph[1])
                   + math.sin(2 * math.pi * f / _period(BREATH_PERIODS[1], loop_frames) + ph[2]))
    return float(1.0 + much * (beat + br))


def spot(seed, aspect=4.0 / 3.0):
    """v1682: the lamp's light on the wall as numbers -> {"cx", "cy", "k", "a", "norm"}: at (u, v) of the picture (0..1)
    norm / (1 + k ((u - cx)^2 + ((v - cy) a)^2))^2, a = height by width."""
    r = _rng(seed, 2)
    a = 1.0 / max(float(aspect), 1e-3)
    o = {"cx": 0.5 + float(r.uniform(-SPOT_OFF, SPOT_OFF)), "cy": 0.5 + float(r.uniform(-SPOT_OFF, SPOT_OFF)), "k": float(r.uniform(*SPOT_K)), "a": a, "norm": 1.0}
    o["norm"] = float(min(1.0 / float(spot_field(o, 64, 64).mean()), SPOT_LIFT))
    return {k: round(v, 6) for k, v in o.items()}


def spot_field(o, w, h, much=1.0):
    """the lamp's light (h, w): `spot` drawn, by `much` (0 = even)."""
    u, v = (np.arange(int(w), dtype=np.float32) + 0.5) / int(w), (np.arange(int(h), dtype=np.float32) + 0.5) / int(h)
    q = 1.0 + o["k"] * ((u[None, :] - o["cx"]) ** 2 + ((v[:, None] - o["cy"]) * o["a"]) ** 2)
    return (1.0 + float(much) * (o["norm"] / (q * q) - 1.0)).astype(np.float32)


def taken(shot, cadence, much=1.0):
    """v1682: which pictures of the film the camera has on frame `shot` -> [(picture, share), ...] in frames of the clip,
    as ph_film_recipe.hold names them; two where the picture changes while the shutter is open."""
    c, s = float(cadence), int(shot)
    k = int(s * c / 24.0 + 1e-9)
    f, t = int(k * 24.0 / c + 1e-9), (k + 1) * 24.0 / c       # the picture held, and when it goes
    w = min(max((s + EXPOSURE - t) / EXPOSURE, 0.0), 1.0) * min(max(float(much), 0.0), 1.0)
    return [(f, 1.0)] if w < 1e-6 else [(f, 1.0 - w), (int(t + 1e-9), w)]


def veil(x, much=1.0):
    """the picture x (H, W, 3; 0..1) under the stray light of the room: blacks lifted and warm, whites held back."""
    much = float(np.clip(much, 0.0, 1.0))
    if much <= 0.0:
        return x
    b, w = np.asarray(BLACK, np.float32), np.asarray(WHITE, np.float32)
    return (x + much * ((b + x * (w - b)) - x)).astype(np.float32)


def shown(x, seed, frame, loop_frames=0, much=1.0, lamp=False):
    """veil and beat: the picture as it stands on the wall in this frame. lamp (v1682): under the lamp's uneven light --
    only the film's light is, the room's stray light lies on top as before."""
    if float(much) <= 0.0:
        return x
    if lamp:
        h, w = x.shape[:2]
        x = x * spot_field(spot(seed, w / float(h)), w, h, min(float(much), 1.0))[..., None]
    return (veil(x, much) * np.float32(factor(seed, frame, loop_frames, much))).astype(np.float32)


def stray(alpha, mean, much=1.0):
    """the light on the wall around the picture: alpha (H, W) = 1 inside the window, mean = the picture's mean
    brightness -> (H, W, 3) to add."""
    k = float(np.clip(much, 0.0, 1.0)) * (STRAY * float(mean) + STRAY_FLOOR)
    return ((1.0 - np.clip(alpha, 0.0, 1.0))[..., None] * (k * np.asarray(STRAY_TINT, np.float32))).astype(np.float32)


def describe(seed, n, loop_frames=0, much=1.0, lamp=False, cadence=None):
    f = [factor(seed, k, loop_frames, much) for k in range(int(n))]
    return ("shown on a wall: blacks lifted to %s, whites held at %s; every other picture darker by up to %d %%, "
            "brightness between %.2f and %.2f over %d frames; the wall around the window follows the picture"
            % (BLACK, WHITE, round(200 * BEAT[1] * float(much)), min(f), max(f), int(n))) + _more(seed, n, much, lamp, cadence)


def _more(seed, n, much, lamp, cadence):
    s = ""
    if lamp:
        o = spot(seed)
        s += "; the lamp: an edge's middle at %d %% of the light's middle, which stands at %d / %d %% of the picture" % (
            round(100 * (1.0 + o["k"] * 0.25) ** -2), round(100 * o["cx"]), round(100 * o["cy"]))
    if isinstance(cadence, (int, float)) and not isinstance(cadence, bool) and 0 < cadence < 24:
        two = sum(len(taken(k, cadence, much)) > 1 for k in range(int(n)))
        s += "; %d of %d frames were taken while the picture changed (both are on them)" % (two, int(n))
    return s
