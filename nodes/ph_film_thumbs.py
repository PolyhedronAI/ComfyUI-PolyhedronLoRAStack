# -*- coding: utf-8 -*-
"""Polyhedron Film Defect Library -- a small running picture of every defect.

Each defect of a library set (ph_film_pieces) gets one short loop on an even cool-blue ground -- deep blue for a mark
that lies on light, pale blue for one that lies on dark, so the ground tells the two apart: the mark magnified so
that its form can be seen, with the small weave of film in a gate, grain that runs, and a short gap at the end where
the frame is clean. A running line is followed along its length. A faint mark is lifted so that it can be seen at all (its real strength stays in its file).

A loop is drawn once and kept beside the defects: <set>/thumbs/<id>.webp (animated WebP, 24 frames at 12 a second).
The id comes from the shape, so a loop never goes stale; THUMB_VERSION in its file name retires old looks.

Console:  python ph_film_thumbs.py <set folder> [...]          draws what is missing
"""
import io
import math
import os
import sys

import numpy as np

THUMB_VERSION = 1
TW, TH = 160, 120                # size of a loop
FRAMES, FPS = 24, 12
GONE = 2                         # clean frames at the end of the loop
SHOWN = 0.62                     # a mark fills at most this share of the picture
LIFT = (0.75, 8.0)               # a mark that comes out weaker than this is lifted to it, at most this many times
LIGHT, DARK = np.array([232, 243, 255], np.float32), np.array([3, 7, 14], np.float32)
_ground = {}


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return __import__(name)


def ground(light=True):
    """the running ground all loops share: cool blue (deep under light marks, pale under dark ones), a faint raster,
    grain that changes from frame to frame."""
    if light not in _ground:
        y, x = np.mgrid[0:TH, 0:TW].astype(np.float32)
        v = 1.0 - 0.30 * (((x - TW / 2) / TW) ** 2 + ((y - TH / 2) / TH) ** 2) * 2
        ras = np.where((x % 20 == 0) | (y % 20 == 0), 1.10 if light else 0.955, 1.0)
        v = v if light else 0.55 + 0.45 * v
        base = np.array([30, 62, 100] if light else [150, 186, 216], np.float32)[None, None] * (v * ras)[..., None]
        rng = np.random.default_rng(1627)
        tiles = [rng.normal(0, 3.0, (TH, TW, 1)).astype(np.float32) for _ in range(4)]
        _ground[light] = [base + tiles[k % 4] for k in range(FRAMES)]
    return _ground[light]


def _shift(a, dx, dy):
    """a moved by a part of a pixel (bilinear)."""
    ix, iy = int(math.floor(dx)), int(math.floor(dy))
    fx, fy = dx - ix, dy - iy
    r = lambda i, j: np.roll(np.roll(a, iy + i, 0), ix + j, 1)
    return (r(0, 0) * (1 - fy) * (1 - fx) + r(0, 1) * (1 - fy) * fx + r(1, 0) * fy * (1 - fx) + r(1, 1) * fy * fx)


def magnify(piece):
    """the width in px a whole frame would have at the thumbnail's scale."""
    PC = _mod("ph_film_pieces")
    if piece["type"] == "line":
        w = float(np.median(piece["shape"]["w"]))
        return TW / float(np.clip(40.0 * w, 0.08, 0.45))
    ex, ey = PC.extent(piece)
    return min(SHOWN * TW / max(2 * ex, 1e-6), SHOWN * TH / max(2 * ey, 1e-6), 24000.0)


def loop(piece):
    """the frames of one loop, uint8 (FRAMES, TH, TW, 3)."""
    PC = _mod("ph_film_pieces")
    k = magnify(piece)
    rng = np.random.default_rng(int(piece["id"].split("_")[-1][:8], 16) if "id" in piece else 0)
    ph = rng.uniform(0, 2 * math.pi, 3)
    flick = 1.0 + 0.10 * rng.standard_normal(FRAMES)
    n = FRAMES - GONE
    line = piece["type"] == "line"
    if line:
        p = np.asarray(piece["shape"]["path"], np.float64) * k
        run = min(p[-1, 1] - p[0, 1] - TH, 0.30 * TH * (n - 1))       # so far along the line, its middle stretch
        ys = np.linspace(-run / 2, run / 2, n)
        s = piece["shape"]                                # its strength as drawn: a thin line keeps less than its peak
        came = float(np.percentile(s["a"], 80)) * min(1.0, float(np.median(s["w"])) * k / 2.355 / 0.42)
    else:
        A = PC.draw(piece, k, TW / 2.0, TH / 2.0, (TH, TW), smooth=True)     # v1657
        came = float(np.percentile(A[A > 0.02 * A.max()], 85)) if A.max() > 0 else 1.0
    gain = float(np.clip(LIFT[0] / max(came, 1e-3), 1.0, LIFT[1]))
    out = np.zeros((FRAMES, TH, TW, 3), np.uint8)
    for t, g in enumerate(ground(bool(piece["light"]))):
        a = None
        if t < n:
            w = 2 * math.pi * t / FRAMES
            dx, dy = 0.7 * math.sin(w + ph[0]) + 0.3 * math.sin(3 * w + ph[1]), 0.6 * math.sin(2 * w + ph[2])
            if line:                                       # the film runs past: the stretch of the line moves down
                c = float(np.interp(ys[n - 1 - t], p[:, 1], p[:, 0]))
                a = PC.draw(piece, k, TW / 2.0 - 0.7 * c + dx, TH / 2.0 - ys[n - 1 - t], (TH, TW))
            else:
                a = _shift(A, dx, dy)
            a = np.clip(a * gain * float(np.clip(flick[t], 0.7, 1.2)), 0, 1)[..., None]
            g = g * (1 - a) + (LIGHT if piece["light"] else DARK) * a
        out[t] = np.clip(g + 0.5, 0, 255).astype(np.uint8)
    return out


def encode(frames):
    from PIL import Image
    im = [Image.fromarray(f) for f in frames]
    b = io.BytesIO()
    im[0].save(b, "WEBP", save_all=True, append_images=im[1:], duration=int(round(1000.0 / FPS)), loop=0, quality=62, method=3)
    return b.getvalue()


def thumb_path(folder, pid):
    return os.path.join(folder, "thumbs", "%s.t%d.webp" % (pid, THUMB_VERSION))


def ensure(folder, pieces=None, say=None):
    """draws the loops of a set that are missing and removes the ones whose defect is gone or whose look is old.
    -> (drawn, there already, removed)."""
    import time
    PC = _mod("ph_film_pieces")
    pieces = PC.load_set(folder) if pieces is None else pieces
    d = os.path.join(folder, "thumbs")
    os.makedirs(d, exist_ok=True)
    want = {os.path.basename(thumb_path(folder, p["id"])): p for p in pieces}
    gone = 0
    for f in os.listdir(d):
        if f.endswith(".webp") and f not in want or f.endswith(".part"):
            os.remove(os.path.join(d, f))
            gone += 1
    todo = [(f, p) for f, p in want.items() if not os.path.exists(os.path.join(d, f))]
    last = time.time()
    for i, (f, p) in enumerate(todo):
        data = encode(loop(p))
        with open(os.path.join(d, f + ".part"), "wb") as fh:            # never a half-written loop under its name
            fh.write(data)
        os.replace(os.path.join(d, f + ".part"), os.path.join(d, f))
        if say and (time.time() - last > 10 or i == len(todo) - 1):
            say("thumbnails %d of %d" % (i + 1, len(todo)))
            last = time.time()
    return len(todo), len(want) - len(todo), gone


_loose = {}                       # v1645: loops of marks that lie in no set (made at run time), kept by id


def read_loop(folder, piece):
    """a kept loop as frames; drawn fresh if the file is missing or broken."""
    from PIL import Image
    if folder is None:
        if piece["id"] not in _loose:
            while len(_loose) > 400:
                _loose.pop(next(iter(_loose)))
            _loose[piece["id"]] = loop(piece)
        return _loose[piece["id"]]
    try:
        with Image.open(thumb_path(folder, piece["id"])) as im:
            out = []
            for k in range(im.n_frames):
                im.seek(k)
                out.append(np.asarray(im.convert("RGB")))
        a = np.stack(out)
        if a.shape == (FRAMES, TH, TW, 3):
            return a
    except Exception:
        pass
    return loop(piece)


SHEET_MAX = 168                  # loops on one running sheet
COLS = 12


def running_sheet(sets, title="", limit=SHEET_MAX):
    """[(folder, pieces), ...] -> the loops of all of them side by side, by kind, as one clip (uint8 frames), and how
    many are on it. More than `limit`: every kind is thinned evenly."""
    from PIL import Image, ImageDraw
    PC = _mod("ph_film_pieces")
    by = {k: [(f, p) for f, ps in sets for p in ps if p["type"] == k] for k in PC.TYPES}
    total = sum(len(v) for v in by.values())
    if total > limit:
        share = limit
        fair = {}
        for j, k in enumerate(sorted(by, key=lambda q: len(by[q]))):     # small kinds whole, the rest shares what is left
            fair[k] = min(len(by[k]), share // (len(by) - j))
            share -= fair[k]
        by = {k: [v[int(i)] for i in np.linspace(0, len(v) - 1, fair[k])] if fair[k] else [] for k, v in by.items()}
    cw, ch, lab, head = TW, TH, 14, 26
    W = COLS * (cw + 4) + 12
    H = 36 + sum(head + int(math.ceil(len(v) / float(COLS))) * (ch + lab) for v in by.values() if v) + 6
    H += H % 2
    im = Image.new("RGB", (W, H), PC.GROUND)
    dr = ImageDraw.Draw(im)
    dr.text((10, 11), "Polyhedron film defects  %s   %d loops%s" % (title, sum(len(v) for v in by.values()),
                                                                   " of %d" % total if total > limit else ""), fill=PC.BLUE)
    spots, y = [], 36
    for k, v in by.items():
        if not v:
            continue
        dr.text((10, y + 8), "%s  (%d)" % (k, len(v)), fill=PC.BLUE)
        y += head
        for i, (f, p) in enumerate(v):
            x, yy = 8 + (i % COLS) * (cw + 4), y + (i // COLS) * (ch + lab)
            spots.append((x, yy, f, p))
            s = "%.1f%%" % (100 * p["extent"]) + ("  %s%d frames" % (">" if p["time"]["at_least"] else "", p["time"]["frames"])
                                                 if p.get("time") else "")
            dr.text((x + 1, yy + ch + 1), s, fill=PC.INK)
        y += int(math.ceil(len(v) / float(COLS))) * (ch + lab)
    out = np.repeat(np.asarray(im)[None], FRAMES, 0).copy()
    for x, yy, f, p in spots:
        out[:, yy:yy + ch, x:x + cw] = read_loop(f, p)
    return out, len(spots)


def _main(argv):
    if not argv or argv[0].startswith("-"):
        print(__doc__.split("Console:")[1])
        return 2
    for f in argv:
        print("%s: drawn %d, there already %d, removed %d" % ((f,) + ensure(f, say=lambda t: print("  " + t, flush=True))))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
