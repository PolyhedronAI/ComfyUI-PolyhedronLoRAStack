# -*- coding: utf-8 -*-
"""Polyhedron Film Defect Library -- single film defects, harvested from real material, one small file each.

A defect profile (ph_film_profile) keeps the statistics of a clip; a library keeps the defects themselves. Scans of
damaged film and overlay clips are read, every mark that stands clear of its surroundings is taken out, turned into
vector data and drawn back; the drawing is compared with the mark it came from, and only marks that come back well
are kept. Nothing is made up: every entry names the picture or the frame it was taken from.

  line      a running line along the film (tramline): its path, width and opacity along the frame's height; from a
            clip also how long it stays
  scratch   a straight or slightly bent stroke
  hair      a curved stroke: hairs, fibres, lint
  dust      a small light mark
  dirt      a small dark mark
  abrasion  a patch of many fragments: rub marks, smears, residue

Two forms, both numbers, no pictures:
  stroke    path [[x, y], ...] with w (width) and a (opacity) sampled along it
  outline   nested outlines, one set per opacity level, filled even-odd, with a soft edge

All lengths are shares of the source's width, measured from the middle of the mark; y runs along the film (the way
film runs through a projector). Scans of stills carry the film direction sideways; the direction of their long
scratches is measured and the marks are turned.

One file per defect: ComfyUI/user/polyhedron/defects/<set>/<id>.json, beside sheet.png (source | drawing) and
report.txt. The id is made from the shape, so the same mark keeps its id.

Console:  python ph_film_pieces.py harvest <video | picture | folder> --name SET [--out DIR] [--per-kind N]
          python ph_film_pieces.py show <set folder>
"""
import hashlib
import json
import math
import os
import sys
from collections import deque

import numpy as np

PIECE_KIND = "polyhedron.defect"
PIECE_VERSION = 1
TYPES = ("line", "scratch", "hair", "dust", "dirt", "abrasion")
SCAN_WIDTH = 3000                # scans are read at this width
CLIP_WIDTH = 1920                # clips at their own width, up to this
PER_KIND = 32                    # kept per kind and set
MAX_EXTENT = 0.35                # a mark larger than this share of the width is not a single defect (lines excepted)
MIN_FIT = {"line": 0.80, "scratch": 0.80, "hair": 0.80, "dust": 0.90, "dirt": 0.90, "abrasion": 0.80}
LEVELS = (0.12, 0.28, 0.46, 0.64, 0.82)         # outlines at these shares of the mark's peak
STRAIGHT = 0.06                  # a stroke that leaves its chord by more than this share of its length is a hair
WINDING = 1.04                   # ... or is this much longer than its chord
SLENDER = 9.0                    # a stroke is at least this many times longer than it is thick, and unbroken
STROKE_FIT = 0.66                # drawn as one stroke a mark must come back at least this well to be called one
STROKE_MIN = 0.008               # ... and be at least this long (share of the width)
CROWD_INK = 0.004                # a rub mark holds at least this much opacity per area of its square
SPECK = 0.02                     # a mark that is no stroke: up to this share of the width a speck, above a rub mark
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp")


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return __import__(name)


# ------------------------------------------------------------------------------------------------ drawing
def _resample(v, n):
    v = np.asarray(v, np.float64)
    return np.interp(np.linspace(0, len(v) - 1, n), np.arange(len(v)), v) if len(v) > 1 else np.full(n, v[0])


def extent(piece):
    """(half width, half height) of a piece around its middle, in shares of the width."""
    s = piece["shape"]
    if s["form"] == "stroke":
        p = np.abs(np.asarray(s["path"], np.float64))
        m = 1.5 * max(s["w"])
        return float(p[:, 0].max() + m), float(p[:, 1].max() + m)
    q = np.abs(np.concatenate([np.asarray(r, np.float64) for lv in s["levels"] for r in lv["rings"]]))
    m = 3.0 * s.get("soft", 0.0)
    return float(q[:, 0].max() + m), float(q[:, 1].max() + m)


ROUND_SPACING = 2.5   # v1657: px between the points of an outline above which its corners are cut while it is drawn


def _round_ring(x, y):
    """v1657: an outline drawn much larger than it was taken has its points far apart and shows their corners (a speck
    of a few pixels laid three times its size on a 4K frame, a tile of the browser). Corners are cut (Chaikin: each
    side keeps its middle half) until the points lie at most ROUND_SPACING px apart on the mean; a ring drawn at the
    size it was taken is not touched."""
    for _ in range(4):
        if len(x) < 3 or float(np.mean(np.hypot(np.diff(np.r_[x, x[:1]]), np.diff(np.r_[y, y[:1]])))) <= ROUND_SPACING:
            break
        nx, ny = np.roll(x, -1), np.roll(y, -1)
        x = np.column_stack([0.75 * x + 0.25 * nx, 0.25 * x + 0.75 * nx]).ravel()
        y = np.column_stack([0.75 * y + 0.25 * ny, 0.25 * y + 0.75 * ny]).ravel()
    return x, y


def draw(piece, width, cx=None, cy=None, shape=None, size=1.0, angle=0.0, flip=False, line_width=1.0, floor=0.0, smooth=False):
    """a piece as an opacity map (float32 0..1). width: the frame's width in px (the piece's lengths are shares of
    it). shape (H, W): the map's size, the piece's middle at cx, cy; without it the map just holds the piece.
    size, angle (degrees), flip: how it is laid down. line_width scales the thickness of a stroke only. floor (v1639): a
    stroke thinner than a pixel keeps at least this share of its strength (0 = its share of the pixel, as before).
    smooth (v1657): an outline drawn larger than it was taken has its corners cut (_round_ring) -- for the film and the
    browser's tiles; measuring, matching and making a set draw it as taken."""
    s = piece["shape"]
    k = float(width) * float(size)
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))

    def turn(p):
        x = (-p[:, 0] if flip else p[:, 0]) * k
        y = p[:, 1] * k
        return x * ca - y * sa, x * sa + y * ca

    if shape is None:
        ex, ey = extent(piece)
        hx = int(math.ceil(k * (abs(ca) * ex + abs(sa) * ey))) + 3
        hy = int(math.ceil(k * (abs(sa) * ex + abs(ca) * ey))) + 3
        shape, cx, cy = (2 * hy + 1, 2 * hx + 1), hx + 0.5, hy + 0.5
    H, W = shape
    out = np.zeros((H, W), np.float32)
    if s["form"] == "stroke":
        px, py = turn(np.asarray(s["path"], np.float64))
        seg = np.hypot(np.diff(px), np.diff(py))
        arc = np.r_[0.0, np.cumsum(seg)]
        n = max(2, int(arc[-1] * 2) + 1, len(s["a"]))
        u = np.linspace(0, arc[-1], n)
        X, Y = np.interp(u, arc, px) + cx, np.interp(u, arc, py) + cy
        fw = np.maximum(_resample(s["w"], n) * k * line_width, 1e-3)
        A = _resample(s["a"], n)
        sg = fw / 2.355
        thin = np.maximum(sg, 0.42)                       # below that a pixel raster cannot carry the profile:
        A = A * np.maximum(sg / thin, float(floor))       # drawn at the limit, fainter by the same share (v1639: not below floor)
        sg = thin
        R = int(math.ceil(3.0 * float(sg.max()))) + 1
        near = (X > -R - 1) & (X < W + R + 1) & (Y > -R - 1) & (Y < H + R + 1)     # a long line seen through a small window
        if not near.any():
            return out
        X, Y, A, sg = X[near], Y[near], A[near], sg[near]
        xi, yi = np.floor(X).astype(int), np.floor(Y).astype(int)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                d2 = (xi + dx + 0.5 - X) ** 2 + (yi + dy + 0.5 - Y) ** 2
                ok = d2 < (3.2 * sg) ** 2
                ok &= (yi + dy >= 0) & (yi + dy < H) & (xi + dx >= 0) & (xi + dx < W)
                if ok.any():
                    np.maximum.at(out, (yi[ok] + dy, xi[ok] + dx),
                                  (A[ok] * np.exp(-0.5 * d2[ok] / sg[ok] ** 2)).astype(np.float32))
        return np.clip(out, 0.0, 1.0)
    from PIL import Image, ImageChops, ImageDraw
    SS = 4
    allx, ally = [], []
    rings = []
    for lv in s["levels"]:
        rr = []
        for r in lv["rings"]:
            x, y = turn(np.asarray(r, np.float64))
            if smooth:
                x, y = _round_ring(x, y)                  # v1657: drawn larger than taken, it stays round
            rr.append((x + cx, y + cy))
            allx += [x.min() + cx, x.max() + cx]
            ally += [y.min() + cy, y.max() + cy]
        rings.append(rr)
    soft = float(s.get("soft", 0.0)) * k
    pad = int(math.ceil(3 * soft)) + 2
    x0, x1 = max(0, int(min(allx)) - pad), min(W, int(max(allx)) + pad + 1)
    y0, y1 = max(0, int(min(ally)) - pad), min(H, int(max(ally)) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return out
    w, h = x1 - x0, y1 - y0
    acc = np.zeros((h, w), np.float32)
    prev = 0.0
    for lv, rr in zip(s["levels"], rings):
        im = Image.new("L", (w * SS, h * SS), 0)
        for x, y in rr:                                   # even-odd: a ring inside a ring is a hole
            one = Image.new("L", im.size, 0) if len(rr) > 1 else im
            ImageDraw.Draw(one).polygon([(float(a - x0) * SS - 0.5, float(b - y0) * SS - 0.5) for a, b in zip(x, y)],
                                        fill=255)
            if one is not im:
                im = ImageChops.difference(im, one)
        acc += (lv["a"] - prev) * (np.asarray(im.resize((w, h), Image.BOX), np.float32) / 255.0)
        prev = lv["a"]
    if soft > 0.3:
        acc = _mod("ph_film_defects")._blur(acc, soft) if min(h, w) > int(math.ceil(3 * soft)) else acc
    out[y0:y1, x0:x1] = acc
    return np.clip(out, 0.0, 1.0)


# ------------------------------------------------------------------------------------------------ vector data
def rings_at(a, level):
    """closed outlines of a at level (marching squares, subpixel) -> list of (n, 2) arrays of x, y in pixel units
    (a pixel's middle at +0.5). a must be below level along its border."""
    a = np.asarray(a, np.float64)
    b = a >= level
    nxt = {}

    def cut(y0, x0, y1, x1):
        va, vb = a[y0, x0], a[y1, x1]
        f = (level - va) / (vb - va)
        return (x0 + f * (x1 - x0) + 0.5, y0 + f * (y1 - y0) + 0.5)

    code = b[:-1, :-1] * 1 + b[:-1, 1:] * 2 + b[1:, 1:] * 4 + b[1:, :-1] * 8
    ys, xs = np.nonzero((code > 0) & (code < 15))
    # edges of a cell: 0 top, 1 right, 2 bottom, 3 left; each entry leads with the inside on one side throughout
    TAB = {1: ((3, 0),), 2: ((0, 1),), 3: ((3, 1),), 4: ((1, 2),), 5: ((3, 0), (1, 2)), 6: ((0, 2),), 7: ((3, 2),),
           8: ((2, 3),), 9: ((2, 0),), 10: ((0, 1), (2, 3)), 11: ((2, 1),), 12: ((1, 3),), 13: ((1, 0),), 14: ((0, 3),)}
    pts = {}
    for y, x in zip(ys.tolist(), xs.tolist()):
        for e0, e1 in TAB[int(code[y, x])]:
            ks = []
            for e in (e0, e1):
                if e == 0:
                    key, ends = (y, x, 0), (y, x, y, x + 1)
                elif e == 2:
                    key, ends = (y + 1, x, 0), (y + 1, x, y + 1, x + 1)
                elif e == 3:
                    key, ends = (y, x, 1), (y, x, y + 1, x)
                else:
                    key, ends = (y, x + 1, 1), (y, x + 1, y + 1, x + 1)
                if key not in pts:
                    pts[key] = cut(*ends)
                ks.append(key)
            nxt[ks[0]] = ks[1]
    out = []
    while nxt:
        k0, k = next(iter(nxt.items()))
        ring = [pts[k0]]
        del nxt[k0]
        while k != k0 and k in nxt:
            ring.append(pts[k])
            k = nxt.pop(k)
        if len(ring) >= 3:
            out.append(np.array(ring))
    return out


def _thin_ring(r, tol):
    """points of a ring that lie within tol of the line between their kept neighbours are left out."""
    n = len(r)
    if n < 8:
        return r
    keep = np.zeros(n, bool)
    j = int(np.argmax(((r - r[0]) ** 2).sum(1)))
    q = np.concatenate([r, r[:1]])
    keep[0] = keep[j] = True
    stack = [(0, j), (j, n)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = q[b] - q[a]
        v = q[a + 1:b] - q[a]
        L = math.hypot(*d)
        dist = np.abs(v[:, 0] * d[1] - v[:, 1] * d[0]) / L if L > 1e-9 else np.hypot(v[:, 0], v[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = a + 1 + k
            keep[m % n] = True
            stack += [(a, m), (m, b)]
    return r[keep]


def to_outline(O, W, cx, cy):
    """an opacity patch -> outline form; O has a border of zeros; cx, cy the middle in patch px; W the source width."""
    pk = float(np.percentile(O[O > 0], 99)) if (O > 0).any() else 0.0
    if pk <= 0:
        return None
    levels = []
    for f in LEVELS:
        rr = []
        for r in rings_at(O, f * pk):
            x, y = r[:, 0], r[:, 1]
            ar = 0.5 * abs(float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()))
            if ar < 0.35:
                continue
            t = _thin_ring(r, 0.18)
            rr.append([[round((a - cx) / W, 6), round((b - cy) / W, 6)] for a, b in t.tolist()])
        if rr:
            levels.append({"a": round((f + (1.0 if f == LEVELS[-1] else LEVELS[LEVELS.index(f) + 1])) * 0.5 * pk, 4),
                           "rings": rr})
    return {"form": "outline", "levels": levels, "soft": round(0.6 / W, 7)} if levels else None


def to_stroke(O, M, W, cx, cy, step=2.0):
    """an opacity patch with its connected mask -> stroke form: the longest way through the mask, its middle, width
    and opacity read along it. -> (shape, length px, bend, is it one stroke) or None. One stroke: slender, there on
    most of its way, its ink spread along it -- a clump with a tail or a row of specks is none."""
    ys, xs = np.nonzero(M)
    if len(ys) < 6:
        return None
    idx = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(ys, xs))}
    NB = ((0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414))

    def reach(i0):
        d = np.full(len(ys), -1.0)
        d[i0] = 0.0
        q = deque([i0])
        while q:
            i = q.popleft()
            y, x = int(ys[i]), int(xs[i])
            for dy, dx, c in NB:
                j = idx.get((y + dy, x + dx))
                if j is not None and (d[j] < 0 or d[j] > d[i] + c + 1e-6):
                    d[j] = d[i] + c
                    q.append(j)
        return d

    d = reach(int(np.argmax(np.hypot(xs - xs.mean(), ys - ys.mean()))))
    d = reach(int(np.argmax(d)))
    nb = max(3, int(round(d.max() / step)))
    b = np.minimum((d / (d.max() + 1e-6) * nb).astype(int), nb - 1)
    v = O[ys, xs].astype(np.float64)
    wt = v + 1e-4
    sw = np.bincount(b, wt, nb)
    ok = sw > 0
    px = np.bincount(b, wt * (xs + 0.5), nb)[ok] / sw[ok]
    py = np.bincount(b, wt * (ys + 0.5), nb)[ok] / sw[ok]
    ink = np.bincount(b, v, nb)[ok]
    pk = np.zeros(nb)
    np.maximum.at(pk, b, v)
    pk = pk[ok]
    if len(px) < 3:
        return None

    def sm(q, r=1):
        e = np.r_[[q[0]] * r, q, [q[-1]] * r]
        return np.convolve(e, np.ones(2 * r + 1) / (2 * r + 1), mode="valid")

    px, py = sm(px, 2 if len(px) > 12 else 1), sm(py, 2 if len(py) > 12 else 1)
    seg = np.hypot(np.diff(px), np.diff(py))
    L = float(seg.sum())
    if L < 3:
        return None
    each = L / len(px)
    w = 0.94 * ink / np.maximum(pk, 1e-4) / max(each, 1e-6)
    w = sm(np.clip(w, 0.5, None), 1)
    chord = math.hypot(px[-1] - px[0], py[-1] - py[0])
    nx, ny = -(py[-1] - py[0]), px[-1] - px[0]
    dev = np.abs((px - px[0]) * nx + (py - py[0]) * ny) / max(chord, 1e-6)
    bend = float(dev.max() / max(chord, 1.0)) if chord > 0.2 * L else 1.0
    arc = np.r_[0, np.cumsum(seg)]
    few = np.linspace(0, L, 9)
    wind = float(np.hypot(np.diff(np.interp(few, arc, px)), np.diff(np.interp(few, arc, py))).sum()) / max(chord, 1e-6)
    if wind > WINDING:
        bend = max(bend, STRAIGHT * 1.01)
    top = np.sort(ink)[::-1]
    one = (L >= SLENDER * float(np.median(w)) and float((ink > 0.2 * np.median(ink[ink > 0])).mean()) >= 0.8
           and float(top[: max(1, len(top) // 5)].sum() / max(top.sum(), 1e-9)) < 0.6
           and L >= 4.0 * float(np.percentile(w, 95)))
    np_, na = int(np.clip(L / 5, 4, 96)), int(np.clip(L / 2, 4, 256))
    up, ua = np.linspace(0, L, np_), np.linspace(0, L, na)
    P = np.stack([np.interp(up, arc, px), np.interp(up, arc, py)], 1)
    return ({"form": "stroke",
             "path": [[round((a - cx) / W, 6), round((c - cy) / W, 6)] for a, c in P.tolist()],
             "w": [round(x / W, 7) for x in np.interp(np.linspace(0, L, min(na, 64)), arc, w).tolist()],
             "a": [round(min(1.0, x), 4) for x in np.interp(ua, arc, pk).tolist()]}, L, bend, one)


def fit_of(O, D):
    """how well a drawing matches its source, 0..1: the shared part of the two opacity maps (blurred by less than a
    pixel, so a half-pixel step in a hard edge does not count as a miss)."""
    b = _mod("ph_film_defects")._blur
    if min(O.shape) > 6:
        O, D = b(O.astype(np.float32), 0.7), b(D.astype(np.float32), 0.7)
    s = float(O.sum() + D.sum())
    return float(2 * np.minimum(O, D).sum() / s) if s > 0 else 0.0


def _turned(shape):
    """a quarter turn: the source's x becomes the film's y."""
    f = lambda pts: [[-p[1], p[0]] for p in pts]
    s = dict(shape)
    if s["form"] == "stroke":
        s["path"] = f(s["path"])
    else:
        s["levels"] = [dict(lv, rings=[f(r) for r in lv["rings"]]) for lv in s["levels"]]
    return s


# ------------------------------------------------------------------------------------------------ finding marks
def _slide(a, k, axis, fn):
    return _mod("ph_film_profile")._slide(a, k, axis, fn)


def _grow(m, r):
    if r < 1:
        return m
    u = m.astype(np.uint8)
    return _slide(_slide(u, 2 * r + 1, 0, np.maximum), 2 * r + 1, 1, np.maximum) > 0


def opacity_maps(L, sigma):
    """a picture's luma -> (light, dark) opacity against its own smooth ground, and the noise of that ground."""
    soft = _mod("ph_film_profile").soft
    bg = soft(L, sigma)
    d = L - bg
    nz = 1.4826 * float(np.median(np.abs(d[::3, ::3]))) + 1e-4
    near = np.abs(d) < max(4 * nz, 0.02)                  # the ground again without the marks in it: a strong mark
    w = soft(near.astype(np.float32), sigma)              # pulls the smooth ground and leaves a halo
    bg = np.where(w > 0.2, soft(np.where(near, L, 0.0).astype(np.float32), sigma) / np.maximum(w, 0.2), bg)
    d = L - bg
    nz = 1.4826 * float(np.median(np.abs(d[::3, ::3]))) + 1e-4
    light = np.clip(d, 0, None) / np.maximum(1.0 - bg, 0.1)
    dark = np.clip(-d, 0, None) / np.maximum(bg, 0.1)
    return light.astype(np.float32), dark.astype(np.float32), nz / max(0.1, 1.0 - float(np.median(bg))), \
        nz / max(0.1, float(np.median(bg)))


def _groups(lab, n):
    """label -> (slice y, slice x), by one sort of the labelled pixels."""
    W = lab.shape[1]
    idx = np.nonzero(lab.ravel())[0]
    if not len(idx):
        return {}
    lv = lab.ravel()[idx]
    ys, xs = np.divmod(idx, W)
    y0, y1 = np.full(n + 1, 1 << 30), np.zeros(n + 1, int)
    x0, x1 = np.full(n + 1, 1 << 30), np.zeros(n + 1, int)
    np.minimum.at(y0, lv, ys)
    np.maximum.at(y1, lv, ys)
    np.minimum.at(x0, lv, xs)
    np.maximum.at(x1, lv, xs)
    return {i: (slice(int(y0[i]), int(y1[i]) + 1), slice(int(x0[i]), int(x1[i]) + 1)) for i in range(1, n + 1)
            if y1[i] >= y0[i] and y0[i] < (1 << 30)}


def make_piece(O, M, W, light, hint=None):
    """one mark (opacity patch, its mask, no border needed) -> piece dict with its fit, or (None, reason)."""
    O = np.pad(np.where(M, O, 0.0), 4).astype(np.float32)
    M = np.pad(M, 4)
    ys, xs = np.nonzero(O > 0)
    if len(ys) < 4:
        return None, "too small"
    cx, cy = 0.5 * (xs.min() + xs.max() + 1), 0.5 * (ys.min() + ys.max() + 1)
    ext = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
    best = None
    area = float(len(ys))
    if hint != "abrasion" and ext >= max(12, STROKE_MIN * W):
        st = to_stroke(O, M, W, cx, cy)
        if st and st[3] and st[1] > 5 * area / max(st[1], 1.0):     # long against its mean thickness
            p = {"shape": st[0]}
            f = fit_of(O, draw(p, W, cx, cy, O.shape))
            if f >= STROKE_FIT:                           # a trail of specks or a cloud is no stroke
                best = (f, p, st[1], st[2])
    if best is None or best[0] < MIN_FIT["scratch"]:
        ol = to_outline(O, W, cx, cy)
        if ol:
            p = {"shape": ol}
            f = fit_of(O, draw(p, W, cx, cy, O.shape))
            if best is None or f > best[0] + 0.05:
                best = (f, p, best[2] if best else 0.0, best[3] if best else 0.0)
    if best is None:
        return None, "no shape"
    fit, p, length, bend = best
    if hint:
        kind = hint
    elif length:
        kind = "hair" if bend > STRAIGHT else "scratch"
    elif ext > SPECK * W:
        kind = "abrasion"
    else:
        kind = "dust" if light else "dirt"
    p.update(type=kind, light=bool(light), fit=round(fit, 3),
             peak=round(float(np.percentile(O[O > 0], 98)), 4), ink=round(float(O.sum()) / (W * W), 9),
             extent=round(ext / float(W), 6), length=round(length / float(W), 6), bend=round(bend, 4))
    if fit < MIN_FIT[kind]:
        return None, "drawn back badly"
    p["_src"] = O
    return p, ""


def marks_of(O, nz, W, light, free=None, min_peak=0.10):
    """the marks of one opacity map -> (pieces with their box, counts of what was left out and why)."""
    FD = _mod("ph_film_defects")
    H = O.shape[0]
    lo, hi = max(3.5 * nz, 0.03), max(7.0 * nz, min_peak)
    m = O > lo
    barred = None
    if free is not None:
        barred = _grow(m & ~free, 1)                      # what goes on into a left-out zone (a running line, the
        m &= free                                         # film's edge) would be kept with a straight cut
    why = {}

    def no(r):
        why[r] = why.get(r, 0) + 1

    r1, r2 = max(1, int(round(W / 1500.0))), max(3, int(round(W / 250.0)))
    lab, n = FD._label(_grow(m, r1))
    box = _groups(lab, n)
    cell, nc = FD._label(_grow(m, r2))
    home = np.zeros(n + 1, int)
    yy, xx = np.nonzero(m)
    home[lab[yy, xx]] = cell[yy, xx]
    ink = np.bincount(lab[yy, xx], O[yy, xx], n + 1)
    pk = np.zeros(n + 1)
    np.maximum.at(pk, lab[yy, xx], O[yy, xx])
    crowd = np.bincount(home[1:][pk[1:] >= hi], minlength=nc + 1)        # fragments that stand clear themselves
    top, tot = np.zeros(nc + 1), np.bincount(home[1:], ink[1:], nc + 1)
    np.maximum.at(top, home[1:], ink[1:])
    cbox = _groups(cell, nc)
    out, used = [], set()

    def take(sy, sx, sel, hint):
        M = sel & m[sy, sx]
        o = O[sy, sx]
        if not M.any() or float(o[M].max()) < hi:
            return no("faint")
        if sy.start <= 1 or sx.start <= 1 or sy.stop >= H - 1 or sx.stop >= O.shape[1] - 1:
            return no("cut off by the picture's edge")
        if barred is not None and (barred[sy, sx] & M).any():
            return no("cut off by a running line or the film's edge")
        if M.sum() < 5:
            return no("too small")
        p, r = make_piece(np.where(M, o, 0.0), sel if hint != "abrasion" else M, W, light, hint)
        if p is None:
            return no(r)
        p["_box"] = (sy.start, sy.stop, sx.start, sx.stop)
        out.append(p)

    for c in range(1, nc + 1):                            # a crowd of fragments is one rub mark, not many specks
        if crowd[c] >= 10 and c in cbox and top[c] < 0.5 * tot[c]:        # (one mark with some dust around it is not)
            sy, sx = cbox[c]
            e = max(sy.stop - sy.start, sx.stop - sx.start) / float(W)
            if SPECK <= e <= MAX_EXTENT and tot[c] >= CROWD_INK * (e * W) ** 2:
                take(sy, sx, cell[sy, sx] == c, "abrasion")
                used.add(c)
    for i in range(1, n + 1):
        if home[i] in used or i not in box:
            continue
        sy, sx = box[i]
        if max(sy.stop - sy.start, sx.stop - sx.start) > (1.0 if min(sy.stop - sy.start, sx.stop - sx.start) < 0.05 * W
                                                          else MAX_EXTENT) * W:
            no("too large")
            continue
        if pk[i] < hi:
            no("faint")
            continue
        take(sy, sx, lab[sy, sx] == i, None)
    return out, why


# ------------------------------------------------------------------------------------------------ running lines
def track_lines(T, free, thr, bands=36):
    """running lines in one frame's light map: the peaks of 36 bands of the height, linked from band to band (two
    may be missing), kept when the chain covers 60 % of the height -> list of (band middles, x)."""
    H, W = T.shape
    bh = H / float(bands)
    reach = max(3.0, 0.006 * W)
    live, done = [], []
    for b in range(bands):
        a0, a1 = int(b * bh), int((b + 1) * bh)
        col = T[a0:a1].mean(0) * free
        pk = np.nonzero((col > thr) & (col >= np.roll(col, 1)) & (col > np.roll(col, -1)))[0]
        pk = sorted((int(x) for x in pk if 2 <= x < W - 2), key=lambda x: -col[x])
        taken = []
        good = []
        for x in pk:                                      # one peak per line: the strongest within its width
            if all(abs(x - q) > 3 for q in good):
                good.append(x)
        for tr in sorted(live, key=lambda t: -len(t["x"])):
            xs, bs = tr["x"], tr["b"]                     # where it should go on: from its last eight bands, by
            u, v = np.array(xs[-8:], float), np.array(bs[-8:], float)        # medians -- one peak beside the line
            sl = float(np.median(np.diff(u) / np.diff(v))) if len(u) > 2 else 0.0     # (a blot on it) does not lead it off
            want = float(np.median(u + sl * (b - v)))
            c = [x for x in good if x not in taken and abs(x - want) <= reach]
            if c:
                x = min(c, key=lambda q: abs(q - want))
                xs.append(x)
                bs.append(b)
                taken.append(x)
        for x in good:
            if x not in taken:
                live.append({"x": [x], "b": [b]})
        still = []
        for tr in live:
            (still if b - tr["b"][-1] <= 2 else done).append(tr)
        live = still
    out = []
    for tr in done + live:
        if len(tr["x"]) >= 0.6 * bands and tr["b"][-1] - tr["b"][0] >= 0.7 * bands:
            out.append((np.array(tr["b"]) * bh + bh / 2, np.array(tr["x"], float)))
    return out


def read_line(T, by, bx, W, rows=256):
    """one running line read along its path: centre, width and opacity per row -> (piece, opacity strip) or None."""
    H = T.shape[0]
    y = np.arange(H) + 0.5
    x = np.interp(y, by, bx + 0.5)
    r = max(4, int(round(0.006 * W)))
    off = np.arange(-r, r + 1)

    def strip(xc):
        q = np.clip(np.floor(xc).astype(int)[:, None] + off[None], 0, W - 1)
        return q, T[np.arange(H)[:, None], q]

    for _ in range(2):
        q, s = strip(x)
        s = s * np.exp(-0.5 * ((q + 0.5 - x[:, None]) / (0.4 * r)) ** 2)
        k = max(5, H // 40) | 1
        box = np.ones(k) / k
        num = np.convolve(np.pad((s * (q + 0.5)).sum(1), k // 2, mode="edge"), box, "valid")
        den = np.convolve(np.pad(s.sum(1), k // 2, mode="edge"), box, "valid")
        x = np.where(den > 1e-4, num / np.maximum(den, 1e-4), x)
    q, s = strip(x)
    rel = q + 0.5 - x[:, None]
    prof = np.array([s[np.abs(rel - d) < 0.5].mean() if (np.abs(rel - d) < 0.5).any() else 0.0 for d in off])
    c = r
    while 0 < c < 2 * r and prof[c] < max(prof[c - 1], prof[c + 1]):
        c += 1 if prof[c + 1] > prof[c] else -1
    base = float(np.percentile(prof, 15))
    half = base + 0.5 * (prof[c] - base)
    a = c
    while a > 0 and prof[a] > half:
        a -= 1
    b = c
    while b < 2 * r and prof[b] > half:
        b += 1
    core = np.abs(rel) <= max(1.5, 0.75 * (b - a))        # what belongs to this line, not to its neighbour
    s = np.where(core, np.clip(s - base, 0, None), 0.0)
    n = min(rows, H)
    step = H / float(n)
    bi = np.minimum((np.arange(H) / step).astype(int), n - 1)
    pk = np.bincount(bi, s.max(1), n) / np.bincount(bi, minlength=n)
    ink = np.bincount(bi, s.sum(1), n) / np.bincount(bi, minlength=n)
    if float((pk > 0.25 * np.percentile(pk, 90)).mean()) < 0.3:
        return None
    w = np.clip(0.94 * ink / np.maximum(pk, 1e-3), 0.6, 2.0 * (b - a) + 1)
    w = np.where(pk > 0.15 * pk.max(), w, np.median(w[pk > 0.15 * pk.max()]))
    cx = 0.5 * (x.min() + x.max())
    yi = np.linspace(0, H - 1, 49)
    P = [[round((float(x[int(i)]) - cx) / W, 6), round((float(i) + 0.5 - H / 2.0) / W, 6)] for i in yi]
    shape = {"form": "stroke", "path": P, "w": [round(v / W, 7) for v in _resample(w, 96).tolist()],
             "a": [round(float(min(1.0, v)), 4) for v in pk]}
    x0 = int(math.floor(x.min())) - r - 2
    S = np.zeros((H, int(math.ceil(x.max())) + r + 3 - x0), np.float32)
    S[np.arange(H)[:, None], np.clip(q - x0, 0, S.shape[1] - 1)] = s
    p = {"shape": shape, "type": "line", "light": True, "peak": round(float(np.percentile(pk, 95)), 4),
         "ink": round(float(s.sum()) / (W * W), 9), "extent": round(H / float(W), 6), "length": round(H / float(W), 6),
         "bend": round(float(x.max() - x.min()) / H, 4), "place": round(cx / W, 4)}
    p["fit"] = round(fit_of(S, draw(p, W, cx - x0, H / 2.0, S.shape)), 3)
    p["_src"] = S
    return p


# ------------------------------------------------------------------------------------------------ choosing
def signature(p):
    """what makes two marks look the same: size, form, strength and a small picture of the mark."""
    s = p["_src"]
    if p["type"] == "line":
        v = [4 * math.log(max(1e-6, float(np.median(p["shape"]["w"])) * 1000)), 12 * p["bend"], 4 * p["peak"]]
        a = _resample(p["shape"]["a"], 24) / max(p["peak"], 1e-3)
        x = np.array([q[0] for q in p["shape"]["path"]])[::4]
        return np.r_[v, 0.5 * (a - a.mean()), 120 * x]
    h, w = s.shape
    ys, xs = np.mgrid[0:h, 0:w]
    tot = float(s.sum()) + 1e-9
    side = max(h, w)
    n = 8
    g = np.zeros((n, n))
    np.add.at(g, (np.minimum(((ys + (side - h) / 2) * n / side).astype(int), n - 1),
                  np.minimum(((xs + (side - w) / 2) * n / side).astype(int), n - 1)), s)
    return np.r_[1.2 * math.log(p["extent"] * 1000 + 1e-6), 1.5 * p["peak"], 4 * p["bend"], 6 * (g / tot).ravel()]


def choose(pieces, per_kind=PER_KIND, near=0.35):
    """the clearest marks of every kind that differ from one another: first the best one, then whatever is good and
    unlike what is in already -> (kept, number left out as doubles)."""
    keep, doubles = [], 0
    for kind in TYPES:
        c = [p for p in pieces if p["type"] == kind]
        if not c:
            continue
        sig = np.stack([signature(p) for p in c])
        med = float(np.median([p["extent"] for p in c]))
        q = np.array([p["fit"] + 0.35 * min(1.0, p["peak"]) + 0.12 * float(np.clip(math.log(p["extent"] / med), -1.5, 1.5))
                      for p in c])
        dist = np.full(len(c), 1e3)
        left = np.ones(len(c), bool)
        got = 0
        while left.any() and got < per_kind:
            score = np.where(left, q + 0.35 * np.minimum(dist, 3.0), -1e9)
            i = int(np.argmax(score))
            left[i] = False
            if dist[i] < near:
                doubles += 1
                continue
            keep.append(c[i])
            got += 1
            dist = np.minimum(dist, np.sqrt(((sig - sig[i]) ** 2).sum(1)))
    return keep, doubles


# ------------------------------------------------------------------------------------------------ sources
def _turn_sideways(pieces):
    """scans of stills: does the film run sideways in the picture? Read from the long straight scratches: their
    length within 15 degrees of the horizontal against the vertical. -> (turn, length sideways, length upright)."""
    a = b = 0.0
    for p in pieces:
        if p["type"] != "scratch" or p["length"] < 0.02 or p["shape"]["form"] != "stroke":
            continue
        q = np.asarray(p["shape"]["path"])
        dx, dy = np.abs(q[-1] - q[0])
        if dy < 0.27 * dx:
            a += p["length"]
        elif dx < 0.27 * dy:
            b += p["length"]
    return a > 1.5 * b and a > 0.1, a, b


def harvest_scans(files, say=None, per_kind=PER_KIND, width=SCAN_WIDTH):
    """pictures of film damage on an even ground -> (pieces, facts). A frame gate (a window with a border of another
    tone) is left out."""
    from PIL import Image
    FD = _mod("ph_film_defects")
    say = say or (lambda t: None)
    Image.MAX_IMAGE_PIXELS = None
    allp, why, skipped, n = [], {}, [], 0
    for i, f in enumerate(files):
        if isinstance(f, str):
            name = os.path.basename(f)
            im = Image.open(f).convert("RGB")
        else:
            name = "picture %d" % (i + 1)
            im = Image.fromarray((np.clip(np.asarray(f), 0, 1) * 255 + 0.5).astype(np.uint8))
        say("reading scan %d of %d: %s" % (i + 1, len(files), name))
        if im.size[0] > width:
            im = im.resize((width, max(8, int(round(im.size[1] * width / float(im.size[0]))))), Image.BOX)
        small = np.asarray(im.resize((300, max(8, int(300 * im.size[1] / im.size[0]))), Image.BOX), np.float32) / 255.0
        if FD.classify(small) == "gates":
            skipped.append(name)
            continue
        n += 1
        L = np.asarray(im.convert("L"), np.float32) / 255.0
        W = L.shape[1]
        li, da, nl, nd = opacity_maps(L, W / 75.0)
        for O, nz, light in ((li, nl, True), (da, nd, False)):
            ps, w = marks_of(O, nz, W, light)
            for p in ps:
                p["source"] = {"file": name, "width": W}
            for k, v in w.items():
                why[k] = why.get(k, 0) + v
            allp += choose(ps, per_kind=4 * per_kind, near=0.1)[0]   # memory: a scan can hold thousands
        del L, li, da
    turn, sx, sy = _turn_sideways(allp)
    if turn:
        for p in allp:
            p["shape"] = _turned(p["shape"])
            p["_src"] = np.rot90(p["_src"], -1)
            p["source"]["turned"] = True
    return allp, {"what": "%d scans" % n, "gates": skipped, "why": why, "turned": turn, "along": [sx, sy]}


DARK_GROUND = 0.15               # a clip's ground must be at least this light to show dark marks
ODD_GROUND = 0.12                # a frame whose ground differs this much from the clip's is not read
LINE_GAP = 3                     # a running line may be missed for two frames and is still the same one
CLIP_FRAMES = 24                 # frames of a clip read for single marks


def harvest_clip(src, say=None, per_kind=PER_KIND, max_frames=360):
    """an overlay clip (damage on black or on a grey haze) -> (pieces, facts). Running lines are followed from frame
    to frame: a line standing in one place is one entry, taken from its clearest frame, with how long it stays."""
    FP = _mod("ph_film_profile")
    say = say or (lambda t: None)
    name = os.path.basename(str(src)) if isinstance(src, str) else "clip"
    lum, fps = [], None
    for i, (fr, f_) in enumerate(FP.iter_source(src, max_frames)):
        L, _ = FP._to_work(fr, CLIP_WIDTH)
        lum.append((L * 255 + 0.5).astype(np.uint8))
        fps = fps or f_
        if i % 48 == 0:
            say("reading frame %d" % i)
    n = len(lum)
    if n < 2:
        raise ValueError("Defect library: a clip needs at least 2 frames (got %d)" % n)
    H, W = lum[0].shape
    thumbs = [l.astype(np.float32) / 255 for l in lum[:: max(1, n // 40)]]
    edge = FP.edge_columns(thumbs)
    sig = max(4.0, W / 80.0)
    zone = FP.dust_columns(thumbs, edge, sig)
    del thumbs
    free1 = (~edge).astype(np.float32)
    ground = np.array([float(np.median(l[::4, ::4])) / 255.0 for l in lum])
    odd = np.abs(ground - np.median(ground)) > ODD_GROUND     # a flash of bare film, a title, a leader: not damage
    tracks, live, marks, why = [], [], [], {}
    pick = set(np.linspace(0, n - 1, min(n, CLIP_FRAMES)).round().astype(int).tolist())
    gate = max(3.0, 0.004 * W)
    for t in range(n):
        if t % max(1, n // 10) == 0:
            say("frame %d of %d" % (t + 1, n))
        L = lum[t].astype(np.float32) / 255.0
        bg = FP.soft(L, sig)
        T = np.clip(L - bg, 0, None)
        ls = track_lines(T, free1, 0.02) if not odd[t] else []
        nxt = []
        for by, bx in ls:
            full = np.interp(np.linspace(0, H, 13), by, bx)
            hit = next((q for q in live if q["last"] < t and np.median(np.abs(q["x"] - full)) < gate), None)
            if hit:
                live = [q for q in live if q is not hit]   # (by identity: the dicts hold arrays)
            else:
                hit = {"first": t, "best": 0.0, "n": 0}
                tracks.append(hit)
            hit.update(x=full, last=t, n=hit["n"] + 1)
            v = float(np.median(T[np.clip(by.astype(int), 0, H - 1), np.clip(np.round(bx).astype(int), 0, W - 1)]))
            if v > hit["best"]:
                hit.update(best=v, t=t, by=by, bx=bx)
            nxt.append(hit)
        live = nxt + [q for q in live if t - q["last"] < LINE_GAP]   # a blot across it may hide it for a moment
        if t in pick and not odd[t]:
            li, da, nl, nd = opacity_maps(L, sig)
            f = np.repeat(zone[None], H, 0).copy()
            for by, bx in ls:
                x = np.interp(np.arange(H), by, bx).astype(int)
                for d in range(-int(0.006 * W) - 2, int(0.006 * W) + 3):
                    f[np.arange(H), np.clip(x + d, 0, W - 1)] = False
            for O, nz, light in ((li, nl, True), (da, nd, False)):
                if not light and float(np.median(bg[:, zone])) < DARK_GROUND:
                    continue                              # on black the dark between two lines is no mark
                ps, w = marks_of(O, nz, W, light, free=f, min_peak=0.15)
                k = len(ps)
                ps = [p for p in ps if not _upright(p)]
                w["a piece of a running line"] = k - len(ps)
                ps = [p for p in ps if _alone(O, p["_box"], nz)]
                for p in ps:
                    p["source"] = {"file": name, "frame": t, "width": W}
                for k, v in w.items():
                    why[k] = why.get(k, 0) + v
                marks += choose(ps, per_kind=per_kind, near=0.1)[0]
    lines = []
    for q in sorted(tracks, key=lambda q: -q["best"])[: 8 * per_kind]:
        L = lum[q["t"]].astype(np.float32) / 255.0
        p = read_line(np.clip(L - FP.soft(L, sig), 0, None) / np.maximum(1 - FP.soft(L, sig), 0.1) * free1,
                      q["by"], q["bx"], W)
        if p is None or p["fit"] < MIN_FIT["line"]:
            why["drawn back badly"] = why.get("drawn back badly", 0) + 1
            continue
        cut = q["first"] == 0 or q["last"] == n - 1       # already there or still there: it stays at least that long
        p["time"] = {"frames": int(q["last"] - q["first"] + 1), "fps": round(float(fps or 24.0), 3), "at_least": bool(cut)}
        p["source"] = {"file": name, "frame": int(q["t"]), "width": W}
        lines.append(p)
    return lines + marks, {"what": "%d frames at %d x %d%s" % (n, W, H, (
        "; %d left out, their ground is not the clip's (bare film, a flash, a title)" % int(odd.sum())) if odd.any() else ""), "gates": [], "why": why, "turned": False,
                           "tracks": len(tracks)}


def _upright(p):
    """a mark drawn out along the film (v1612's rule: within 12 degrees), whatever its form: in a clip a stretch of
    a running line, not a scratch or a hair of its own."""
    O = p["_src"]
    ys, xs = np.nonzero(O > 0)
    w = O[ys, xs].astype(np.float64)
    c = np.cov(np.stack([xs, ys]), aweights=w) + np.eye(2) * 0.08
    ev, vec = np.linalg.eigh(c)
    if ev[1] < 6.0 * ev[0]:
        return False
    dx, dy = np.abs(vec[:, 1])
    return bool(dx < math.tan(math.radians(12.0)) * dy)


def _alone(O, box, nz):
    """a mark that stands clear: a ring around its box holds little of what else is in the picture."""
    y0, y1, x0, x1 = box
    r = max(4, int(0.15 * max(y1 - y0, x1 - x0)))
    H, W = O.shape
    a, b, c, d = max(0, y0 - r), min(H, y1 + r), max(0, x0 - r), min(W, x1 + r)
    ring = float(O[a:b, c:d].sum() - O[y0:y1, x0:x1].sum())
    area = (b - a) * (d - c) - (y1 - y0) * (x1 - x0)
    inside = float(O[y0:y1, x0:x1].sum()) / max(1, (y1 - y0) * (x1 - x0))
    return ring / max(1, area) < 0.35 * inside


# ------------------------------------------------------------------------------------------------ the set on disk
def piece_id(p):
    s = json.dumps(p["shape"], sort_keys=True, separators=(",", ":"))
    return "%s_%s" % (p["type"], hashlib.sha1(s.encode("ascii")).hexdigest()[:10])


def clean(p, set_name):
    """the dict as saved: no pictures in it."""
    out = {"kind": PIECE_KIND, "version": PIECE_VERSION, "id": piece_id(p), "set": set_name}
    for k in ("type", "light", "peak", "ink", "extent", "length", "bend", "fit", "place", "time", "source", "shape"):
        if k in p:
            out[k] = p[k]
    return out


def save_set(pieces, folder, name):
    """writes one file per piece. The set's own earlier files are replaced; a file that is no defect of this set stays."""
    os.makedirs(folder, exist_ok=True)
    new = {piece_id(p): clean(p, name) for p in pieces}
    for f in os.listdir(folder):
        if f.endswith(".json") and f[:-5] not in new:
            try:
                d = json.loads(open(os.path.join(folder, f), encoding="utf-8").read())
            except Exception:
                continue
            if isinstance(d, dict) and d.get("kind") == PIECE_KIND and d.get("set") == name:
                os.remove(os.path.join(folder, f))
    for i, d in new.items():
        with open(os.path.join(folder, i + ".json"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(d, separators=(",", ":")) + "\n")
    return new


def load_piece(path):
    d = json.loads(open(path, encoding="utf-8").read())
    if not isinstance(d, dict) or d.get("kind") != PIECE_KIND or (d.get("shape") or {}).get("form") not in ("stroke", "outline"):
        raise ValueError("not a Polyhedron film defect: %s" % path)
    return d


def load_set(folder):
    """every defect of a set folder, by kind and id; a foreign or broken file is skipped."""
    out = []
    for f in sorted(os.listdir(folder)):
        if f.endswith(".json"):
            try:
                out.append(load_piece(os.path.join(folder, f)))
            except Exception:
                continue
    return sorted(out, key=lambda d: (TYPES.index(d["type"]) if d["type"] in TYPES else 99, d["id"]))


BLUE, INK, GROUND = (140, 200, 255), (200, 212, 228), (18, 24, 34)


def sheet(pieces, title="", cell=112, cols=8):
    """the control sheet: per kind, each mark as its source shows it and beside it as it is drawn from its numbers."""
    from PIL import Image, ImageDraw
    rows_of = {"line": cols * 2}
    parts = [(k, [p for p in pieces if p["type"] == k and "_src" in p]) for k in TYPES]
    parts = [(k, c) for k, c in parts if c]
    Wt = 20 + cols * (2 * cell + 14)
    tall = 260
    Ht = 44
    for k, c in parts:
        per = rows_of.get(k, cols)
        Ht += 26 + int(math.ceil(len(c) / float(per))) * ((tall if k == "line" else cell) + 22)
    im = Image.new("RGB", (Wt, Ht + 10), GROUND)
    dr = ImageDraw.Draw(im)
    dr.text((12, 12), "Polyhedron film defects  %s   (left: the source, right: drawn from the numbers)" % title, fill=BLUE)
    y = 40

    def tone(a, light):
        g = 0.10 + 0.90 * a if light else 0.72 * (1 - a)
        return Image.fromarray((np.clip(np.stack([g * 0.94, g * 0.98, g], -1), 0, 1) * 255).astype(np.uint8))

    for k, c in parts:
        dr.text((12, y + 6), "%s  (%d)" % (k, len(c)), fill=BLUE)
        y += 26
        per = rows_of.get(k, cols)
        cw = cell // 2 - 2 if k == "line" else cell
        ch = tall if k == "line" else cell
        for i, p in enumerate(c):
            x = 12 + (i % per) * ((Wt - 20) // per)
            yy = y + (i // per) * (ch + 22)
            O = p["_src"]
            h, w = O.shape
            D = draw(p, p["source"]["width"], *_middle(p, O), O.shape)
            for j, a in enumerate((O, D)):
                if k == "line":                           # a line: squeezed to the cell's height, its width kept
                    a = np.asarray(Image.fromarray(a.astype(np.float32)).resize((cw, ch), Image.BILINEAR))
                    q = a
                else:
                    f = (cell - 4) / float(max(h, w))
                    t = Image.fromarray(a.astype(np.float32)).resize((max(1, int(w * f)), max(1, int(h * f))),
                                                                     Image.BOX if f < 1 else Image.BICUBIC)
                    q = np.zeros((ch, cw), np.float32)
                    t = np.asarray(t)
                    oy, ox = (ch - t.shape[0]) // 2, (cw - t.shape[1]) // 2
                    q[oy:oy + t.shape[0], ox:ox + t.shape[1]] = t
                im.paste(tone(q, p["light"]), (x + j * (cw + 2), yy))
            dr.text((x, yy + ch + 3), "%.2f  %.1f%%%s" % (p["fit"], 100 * p["extent"], "  %s%df" % (
                ">" if p["time"]["at_least"] else "", p["time"]["frames"]) if p.get("time") and k != "line" else ""), fill=INK)
        y += int(math.ceil(len(c) / float(per))) * (ch + 22)
    return np.asarray(im).astype(np.float32) / 255.0


def _middle(p, O):
    """where the piece's middle lies in its source patch."""
    if p["type"] == "line":
        ys, xs = np.nonzero(O > 0)
        m = np.array([q[0] for q in p["shape"]["path"]]) * p["source"]["width"]
        mid = (O.sum(0) * (np.arange(O.shape[1]) + 0.5)).sum() / max(1e-6, O.sum())
        a = np.interp(np.arange(O.shape[0]), np.linspace(0, O.shape[0] - 1, len(m)), m)
        return mid - float((a * O.sum(1)).sum() / max(1e-6, O.sum())), O.shape[0] / 2.0
    ys, xs = np.nonzero(O > 0)
    return 0.5 * (xs.min() + xs.max() + 1), 0.5 * (ys.min() + ys.max() + 1)


def report(kept, facts, name, saved="", doubles=0):
    by = {k: [p for p in kept if p["type"] == k] for k in TYPES}
    lines = ["Polyhedron film defects -- set %s" % name, "  read: %s" % facts["what"]]
    if facts["gates"]:
        lines.append("  left out, frame gates: %s" % ", ".join(facts["gates"]))
    if facts["turned"]:
        lines.append("  the film runs sideways in these scans (long scratches: %.1f widths sideways, %.1f upright) -- "
                     "every mark turned a quarter" % tuple(facts["along"]))
    for k in TYPES:
        c = by[k]
        if c:
            e = [100 * p["extent"] for p in c]
            lines.append("  %-9s %3d   size %.2f to %.1f %% of the width, drawn back to %.2f (median; worst %.2f)%s" % (
                k, len(c), min(e), max(e), float(np.median([p["fit"] for p in c])), min(p["fit"] for p in c),
                ", stays %d frames (median)" % int(np.median([p["time"]["frames"] for p in c if p.get("time")]))
                if any(p.get("time") for p in c) else ""))
        else:
            lines.append("  %-9s   0   none found in this source" % k)
    lines.append("  kept %d; %d looked like one already kept; not taken: %s" % (
        len(kept), doubles, ", ".join("%s %d" % kv for kv in sorted(facts["why"].items(), key=lambda q: -q[1])) or "none"))
    if saved:
        lines.append("  saved: %s" % saved)
    return "\n".join(lines)


def harvest(src, name, folder=None, per_kind=PER_KIND, say=None):
    """a clip (video file, list of frames with clip=True), a picture or a folder of pictures -> (pieces, sheet, report).
    With a folder the set is saved there."""
    FP = _mod("ph_film_profile")
    say = say or (lambda t: None)
    clip = isinstance(src, str) and src.lower().endswith(FP.VID_EXT)
    if isinstance(src, dict):                             # {"frames": [...], "clip": bool}
        clip, src = bool(src["clip"]), src["frames"]
    if clip:
        ps, facts = harvest_clip(src, say, per_kind)
    else:
        if isinstance(src, str):
            files = [src] if os.path.isfile(src) else sorted(
                os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(IMG_EXT))
        else:
            files = list(src)
        if not files:
            raise ValueError("Defect library: no pictures in %s" % src)
        ps, facts = harvest_scans(files, say, per_kind)
    say("choosing from %d marks" % len(ps))
    kept, doubles = choose(ps, per_kind)
    if not kept:
        raise ValueError("Defect library: no defect stands clear enough in this source")
    img = sheet(kept, name)
    txt = report(kept, facts, name, folder or "", doubles)
    if folder:
        from PIL import Image
        save_set(kept, folder, name)
        Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(os.path.join(folder, "sheet.png"))
        with open(os.path.join(folder, "report.txt"), "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    return kept, img, txt


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="ph_film_pieces")
    sub = ap.add_subparsers(dest="cmd")
    h = sub.add_parser("harvest")
    h.add_argument("src")
    h.add_argument("--name", required=True)
    h.add_argument("--out", default="defects")
    h.add_argument("--per-kind", type=int, default=PER_KIND)
    s = sub.add_parser("show")
    s.add_argument("set")
    a = ap.parse_args(argv)
    if a.cmd == "harvest":
        stem = _mod("ph_film_defects").safe_stem(a.name)
        print(harvest(a.src, stem, os.path.join(a.out, stem), a.per_kind, lambda t: print("  " + t, flush=True))[2])
        return 0
    if a.cmd == "show":
        for d in load_set(a.set):
            print("%-20s %-8s %-6s fit %.2f  %.2f %% of the width  %s" % (
                d["id"], d["type"], "light" if d["light"] else "dark", d["fit"], 100 * d["extent"],
                d["source"]["file"] + (" frame %d" % d["source"]["frame"] if "frame" in d["source"] else "")))
        return 0
    print(__doc__.split("Console:")[1])
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
