# -*- coding: utf-8 -*-
"""Polyhedron Film Defect Profile (v1606) -- film damage measured into numbers, and drawn back from them.

An overlay clip of film damage (scratches and dust on black, or on a grey haze) is measured frame by frame and turned
into a PROFILE: no pictures, only the distributions of what is in it --

  tramlines  the running lines along the film: how many per frame, how long one lives, how far it wanders sideways,
             how bright and how broad it is, how much of the height it covers, how its brightness swells and fades
             along the line, how far all lines slide together (a clip that pans over a still plate does that; real
             film does not)
  scratches  the short scratches across the picture: count, length, angle, thickness, bend, brightness, and how many
             stay in the next frame
  specks     dust and blotches, light and dark: count, size, how many are dashes, whether they gather in clusters,
             how many stay
  haze       the soft grey veil behind it and its flicker
  tint       the colour of the damage (a warm clip stays warm, a grey one grey)

render() draws an overlay frame from a profile with vector objects (lines along a path, Bezier scratches, blobs) --
any size, any number of frames, never the same loop twice. measure() is the same tool for both: a profile's own
rendering is measured again, and the report sets the two side by side (numbers, one frame, the clip over time).

The profile is a small JSON (ComfyUI/user/polyhedron/defect_profiles/<name>/profile.json) beside report.png and
report.txt. The source clip is not copied.

Console:  python ph_film_profile.py measure <video | folder of frames> --name NAME [--out DIR] [--frames N]
          python ph_film_profile.py render <profile.json> --out DIR [--frames N] [--width W] [--seed S]
"""
import json
import math
import os
import sys

import numpy as np

PROFILE_KIND = "polyhedron.defect_profile"
PROFILE_VERSION = 1
WORK_WIDTH = 960                 # frames are measured at this width (aspect kept)
MAX_FRAMES = 360                 # a longer clip: the first MAX_FRAMES frames
VERT_OPEN = 31                   # rows a tramline must run straight to count as one (at WORK_WIDTH)
SAMPLE_PAIRS = 30                # frame pairs measured for scratches and specks
VID_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif")
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp")


# ------------------------------------------------------------------------------------------------ helpers
def _box(a, r, axis):
    """running mean over 2r+1 samples along one axis (edge-padded)."""
    if r < 1:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def soft(a, sigma):
    """three box passes per axis -- close to a Gaussian of `sigma` (numpy only, fast for wide blurs)."""
    r = max(1, int(round(sigma * 0.95)))
    if sigma < 0.8:
        return a
    for ax in (0, 1):
        for _ in range(3):
            a = _box(a, r, ax)
    return a


def _slide(a, k, axis, fn):
    r = k // 2
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, k - 1 - r)
    p = np.pad(a, pad, mode="edge")
    out = None
    for i in range(k):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(i, i + a.shape[axis])
        v = p[tuple(sl)]
        out = v.copy() if out is None else fn(out, v)
    return out


def _label(mask):
    try:
        from scipy import ndimage
        return ndimage.label(mask, structure=np.ones((3, 3)))
    except Exception:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ph_film_defects as _FD
        return _FD._label(mask)


def _stats(v, scale=1.0):
    v = np.asarray(v, np.float64) * scale
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)), "mean": float(v.mean())}


def _lognorm(v, lo=1e-9):
    v = np.asarray(v, np.float64)
    v = v[v > lo]
    if v.size < 3:
        return None
    lg = np.log(v)
    return {"mu": float(lg.mean()), "sigma": float(max(0.05, lg.std())), "n": int(v.size)}


def _rnd(x, k=6):
    if isinstance(x, dict):
        return {a: _rnd(b, k) for a, b in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rnd(b, k) for b in x]
    if isinstance(x, float):
        return float("%.*g" % (k, x))
    return x


# ------------------------------------------------------------------------------------------------ frames
def _to_work(rgb, width):
    """(H, W, 3) uint8 or float -> (luma float32 0..1, mean rgb of the frame) at `width`."""
    from PIL import Image
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    if a.ndim == 2:                                         # v1607: a grey frame (the rendering is measured grey)
        a = np.repeat(a[..., None], 3, -1)
    h, w = a.shape[:2]
    width = min(int(width), w)                              # measured at the clip's own width when it is narrower
    if w != width:
        nh = max(8, int(round(h * width / float(w))))
        a = np.asarray(Image.fromarray(a[..., :3]).resize((width, nh), Image.BOX))
    f = a[..., :3].astype(np.float32) / 255.0
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2], f


def iter_source(src, max_frames=MAX_FRAMES):
    """frames of a source as uint8/float RGB: an array batch (N, H, W, 3), a list of arrays, a video file or a folder
    of frames. Yields (rgb, fps or None)."""
    if isinstance(src, (list, tuple)) or hasattr(src, "shape"):
        for i, fr in enumerate(src):
            if i >= max_frames:
                break
            yield np.asarray(fr), None
        return
    p = str(src)
    if os.path.isdir(p):
        from PIL import Image
        fs = sorted(n for n in os.listdir(p) if n.lower().endswith(IMG_EXT))
        for i, n in enumerate(fs[:max_frames]):
            yield np.asarray(Image.open(os.path.join(p, n)).convert("RGB")), None
        return
    import av
    with av.open(p) as c:
        vs = c.streams.video[0]
        fps = float(vs.average_rate) if vs.average_rate else None
        for i, fr in enumerate(c.decode(video=0)):
            if i >= max_frames:
                break
            yield fr.to_ndarray(format="rgb24"), fps


def edge_columns(lumas):
    """perforation / film edge: columns at the sides whose time-minimum carries strong vertical edges (as the bank)."""
    mn = np.min(np.stack(lumas[:: max(1, len(lumas) // 60)]), axis=0)
    g = np.abs(np.diff(mn, axis=0)).mean(0)
    W = g.shape[0]
    side = (np.arange(W) < 0.16 * W) | (np.arange(W) >= 0.84 * W)
    bad = side & (g > max(0.02, 4.0 * float(np.median(g))))
    if bad.any():
        idx = np.nonzero(bad)[0]
        left, right = idx[idx < W // 2], idx[idx >= W // 2]
        if len(left):
            bad[:min(W, left.max() + 4)] = True
        if len(right):
            bad[max(0, right.min() - 4):] = True
    return bad


DUST_REACH = 0.12             # v1617: how far into the picture a film edge may reach (share of the width, per side)


def dust_columns(lumas, edge, haze_sigma):
    """v1617: the columns dust is counted in. Just inside the perforation a clip can carry bright edge stripes and
    their shadows; against the smoothed background the gaps between them read as dark specks (clip A: 62 a frame,
    87 % of them in the 40 columns next to the edge, none in the picture). From each side the zone starts where
    the standing brightness of the columns has come down to that of the middle of the picture, plus the reach of
    the background smoothing."""
    inner = ~edge
    idx = np.nonzero(inner)[0]
    zone = inner.copy()
    if len(idx) < 16:
        return zone
    med = np.median(np.stack(lumas[:: max(1, len(lumas) // 40)]), axis=0)
    col = np.median(med, axis=0)
    lo, hi = int(idx.min()), int(idx.max())
    w = hi - lo + 1
    mid = col[lo + w // 4: hi - w // 4 + 1]
    ref = float(np.median(mid))
    lim = max(0.03, 4.0 * 1.4826 * float(np.median(np.abs(mid - ref))))
    off = np.abs(col - ref) > lim
    reach = int(DUST_REACH * len(col))
    pad = int(math.ceil(3.0 * haze_sigma))             # the smoothed background carries a stripe that far

    def run_in(seq):                                   # columns from the edge inward until the picture stands calm:
        last, calm = -1, 0                             # the first stretch of 'pad' calm columns ends the edge zone
        for k, o in enumerate(seq):
            if o:
                last, calm = k, 0
            else:
                calm += 1
                if calm >= pad:
                    break
        return last

    a = run_in(off[lo: lo + reach])
    b = run_in(off[hi - reach + 1: hi + 1][::-1])
    if a >= 0:
        zone[: lo + a + 1 + pad] = False
    if b >= 0:
        zone[hi - b - pad:] = False
    if zone.sum() < 0.5 * inner.sum():                 # no clear picture area: count as before
        return inner.copy()
    return zone


# ------------------------------------------------------------------------------------------------ measure
def _layers(L, haze_sigma):
    bg = soft(L, haze_sigma)
    T = np.clip(L - bg, 0.0, None)
    D = np.clip(bg - L, 0.0, None)
    V = _slide(_slide(T, VERT_OPEN, 0, np.minimum), VERT_OPEN, 0, np.maximum)
    return bg, T, D, V


def _coherent_shift(c0, c1, maxs):
    """horizontal shift of profile c1 against c0 (subpixel, within +-maxs) by cross-correlation."""
    a = c0 - c0.mean()
    b = c1 - c1.mean()
    sc = []
    for s in range(-maxs, maxs + 1):
        if s >= 0:
            v = float((a[:len(a) - s] * b[s:]).sum())
        else:
            v = float((a[-s:] * b[:len(b) + s]).sum())
        sc.append(v)
    sc = np.array(sc)
    k = int(np.argmax(sc))
    if sc[k] <= 1.15 * max(sc[maxs], 1e-12) or k in (0, len(sc) - 1):   # no clear slide (v1608: nor one that runs
        return 0.0                                                        # into the edge of the range -- a big speck)
    if 0 < k < len(sc) - 1:
        d = sc[k - 1] - 2 * sc[k] + sc[k + 1]
        off = 0.5 * (sc[k - 1] - sc[k + 1]) / d if d != 0 else 0.0
    else:
        off = 0.0
    return (k - maxs) + off


def _slide_both(h0, h1, maxs):
    """v1608: the gate slides the whole picture, so the upper and the lower half must show the same shift (within
    0.6 px); a scratch field or a big speck sits in one place and only fooled the whole-frame profile."""
    a = _coherent_shift(h0[0], h1[0], maxs)
    b = _coherent_shift(h0[1], h1[1], maxs)
    return 0.5 * (a + b) if abs(a - b) <= 0.6 else 0.0


def _peaks(col, thr):
    """local maxima of a column profile above the local ground by thr -> list of (x subpixel, height, fwhm px)."""
    loc = _box(col[None], 7, 1)[0]
    h = col - loc
    out = []
    W = len(col)
    for x in np.nonzero((h > thr) & (col >= np.roll(col, 1)) & (col > np.roll(col, -1)))[0]:
        if x < 1 or x >= W - 1:
            continue
        d = col[x - 1] - 2 * col[x] + col[x + 1]
        off = 0.5 * (col[x - 1] - col[x + 1]) / d if d != 0 else 0.0
        half = loc[x] + 0.5 * h[x]
        l = x
        while l > 0 and col[l] > half and x - l < 12:
            l -= 1
        r = x
        while r < W - 1 and col[r] > half and r - x < 12:
            r += 1
        out.append((x + off, float(h[x]), float(r - l - 1)))
    return out


def _runs(on):
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return e - s, (s[1:] - e[:-1]) if len(s) > 1 else np.zeros(0)


def _lag1(v):
    """correlation of a series with itself one step on; 0 where either side does not vary (v1608: was NaN)."""
    v = np.asarray(v, np.float64)
    if v.size < 3 or v[:-1].std() < 1e-9 or v[1:].std() < 1e-9:
        return 0.0
    return float(np.corrcoef(v[:-1], v[1:])[0, 1])


def _corr_len(v):
    """distance (samples) where the autocorrelation of v first falls below 1/e."""
    v = np.asarray(v, np.float64)
    if v.size < 8 or v.std() < 1e-6:
        return None
    v = v - v.mean()
    f = np.fft.rfft(v, 2 * v.size)
    ac = np.fft.irfft(f * np.conj(f))[: v.size]
    ac /= ac[0]
    below = np.nonzero(ac < 1 / math.e)[0]
    return float(below[0]) if len(below) else float(v.size)


def _components(mask, R, W, min_area=2, lab=None):
    """components of a mask -> list of dicts (area, length, width, angle deg, bend, amp, cy, cx, lab)."""
    if lab is None:
        lab, n = _label(mask)
    else:
        n = int(lab.max())
    if n == 0:
        return []
    out = []
    idx = np.nonzero(lab.ravel())[0]
    labs = lab.ravel()[idx]
    order = np.argsort(labs, kind="stable")
    idx, labs = idx[order], labs[order]
    cuts = np.nonzero(np.diff(labs))[0] + 1
    for grp in np.split(idx, cuts):
        if grp.size < min_area:
            continue
        lv = int(lab.ravel()[grp[0]])
        ys, xs = np.divmod(grp, W)
        ys = ys.astype(np.float64)
        xs = xs.astype(np.float64)
        cy, cx = ys.mean(), xs.mean()
        if grp.size >= 3:
            cv = np.cov(np.stack([xs - cx, ys - cy]))
            ev, evec = np.linalg.eigh(cv)
            l1, l2 = max(ev[1], 1e-6), max(ev[0], 0.0)
            length = math.sqrt(12 * l1) + 1.0
            width = math.sqrt(12 * l2) + 1.0
            vx, vy = evec[0, 1], evec[1, 1]
            ang = (math.degrees(math.atan2(vy, vx)) + 180.0) % 180.0
            nx, ny = -vy, vx
            dist = (xs - cx) * nx + (ys - cy) * ny
            bend = float(np.abs(dist).max() / max(length, 1.0))
        else:
            length, width, ang, bend = float(grp.size), 1.0, 0.0, 0.0
        vals = R.ravel()[grp]
        out.append({"area": int(grp.size), "length": length, "width": width, "angle": ang, "bend": bend,
                    "amp": float(np.percentile(vals, 90)), "cy": cy, "cx": cx, "lab": lv})
    return out


ANGLES = 12                      # directions of the scratch filter (15 degree steps)
VERTICAL_TOL = 12.0              # v1612: a mark within this many degrees of the film direction belongs to a tramline
LINE_HALF = 12                   # half length (px at WORK_WIDTH) of the segment the scratch filter averages over


def line_filter(R, half=LINE_HALF, angles=ANGLES):
    """oriented line average: per direction the mean of R along a (2*half+1) px segment minus the local mean. A thin
    scratch broken into specks by noise reads as one line again. -> (best response, its angle in degrees, 0..180).
    The vertical is left out (the tramlines have their own measure)."""
    loc = soft(R, 4.0)
    best = np.zeros_like(R)
    ang = np.zeros_like(R)
    for k in range(angles):
        th = k * 180.0 / angles
        if abs(th - 90.0) < 1.0:
            continue
        dx, dy = math.cos(math.radians(th)), math.sin(math.radians(th))
        a1 = np.zeros_like(R)
        a2 = np.zeros_like(R)
        for s in range(1, half + 1):                   # both sides on their own: a line has both, a speck one
            a1 += np.roll(np.roll(R, int(round(s * dy)), 0), int(round(s * dx)), 1)
            a2 += np.roll(np.roll(R, -int(round(s * dy)), 0), -int(round(s * dx)), 1)
        r = np.minimum(a1, a2) / half - loc
        m = r > best
        best[m] = r[m]
        ang[m] = th
    return best, ang


def scratch_runs(R, angle_deg, level, half=40, gap=3, min_len=8):
    """lengths of the scratches along one direction. R is turned so that the direction lies flat; a long window
    along the rows (2*half+1 px) averages the texture between scratches away, so a faint long scratch -- the one the
    eye follows -- stands at half the level; short gaps closed, then the runs counted. A long scratch broken by
    noise or by a crossing one counts once, at its whole length."""
    from PIL import Image
    im = Image.fromarray(R.astype(np.float32))
    r = np.asarray(im.rotate(angle_deg, resample=Image.BILINEAR, expand=True))
    a = _box(r, half, 1) - soft(r, 4.0)
    r = (a > 0.5 * level) & (r > 0)
    r = _slide(_slide(r.astype(np.uint8), 2 * gap + 1, 1, np.maximum), 2 * gap + 1, 1, np.minimum) > 0
    out = []
    for row in r[:: 2]:                                  # every other row: one scratch is ~2 rows thick
        if row.any():
            ln, _ = _runs(row)
            out += [int(v) for v in ln if v >= min_len]
    return out


def _acf_len(dev, axis):
    """correlation length (samples) of a field along one axis: the mean autocorrelation of its rows / columns."""
    a = np.moveaxis(dev, axis, -1).astype(np.float64)
    a = a - a.mean(-1, keepdims=True)
    n = a.shape[-1]
    f = np.fft.rfft(a, 2 * n, axis=-1)
    ac = np.fft.irfft(f * np.conj(f), axis=-1)[..., :n].mean(0)
    if ac[0] <= 1e-12:
        return float(n)
    ac /= ac[0]
    below = np.nonzero(ac < 1 / math.e)[0]
    return float(below[0]) if len(below) else float(n)


def _line_local(V, xi, on, bands=12, reach=8):
    """v1615: a tramline measured where it stands: per band of the height its centre and its width at half height;
    -> (median width px, slant px per px) or (None, None). The profile of the whole column smears a slanted line."""
    H, W = V.shape
    x0, x1 = max(0, xi - reach), min(W, xi + reach + 1)
    if x1 - x0 < 5:
        return None, None
    ws, cs, ys = [], [], []
    bh = max(4, H // bands)
    for b in range(0, H - bh + 1, bh):
        if on[b:b + bh].mean() < 0.6:
            continue
        pr = V[b:b + bh, x0:x1].mean(0)
        k = int(np.argmax(pr))
        pk = float(pr[k])
        base = float(np.median(pr))
        if pk - base <= 1e-4:
            continue
        half = base + 0.5 * (pk - base)
        l = k
        while l > 0 and pr[l] > half:
            l -= 1
        r = k
        while r < len(pr) - 1 and pr[r] > half:
            r += 1
        fl = l + (half - pr[l]) / (pr[l + 1] - pr[l] + 1e-9) if l < k else float(l)
        fr = r - (half - pr[r]) / (pr[r - 1] - pr[r] + 1e-9) if r > k else float(r)
        ws.append(max(0.5, fr - fl))
        wt = np.clip(pr - half, 0, None)
        cs.append(float((wt * np.arange(len(pr))).sum() / (wt.sum() + 1e-9)))
        ys.append(b + bh / 2.0)
    if len(ws) < 2:
        return None, None
    return float(np.median(ws)), float(np.polyfit(ys, cs, 1)[0])


def _sites(dets, n, W, gate):
    """tramline sites: detections (t, x drift-corrected, h, fw) gathered by place over the whole clip. A line that
    flickers on and off at one spot is ONE site with a presence, not many short lines."""
    if not dets:
        return [], []
    xs = np.array([d[1] for d in dets])
    hist = np.bincount(np.clip(np.round(xs).astype(int), 0, W - 1), minlength=W).astype(np.float64)
    k = np.exp(-0.5 * (np.arange(-6, 7) / 1.5) ** 2)
    hs = np.convolve(hist, k / k.sum(), mode="same")
    need = max(3.0, 0.03 * n) * (k / k.sum()).max()
    cand = [x for x in range(1, W - 1) if hs[x] >= need and hs[x] >= hs[x - 1] and hs[x] > hs[x + 1]]
    sites = {x: [] for x in cand}
    loose = []
    cx = np.array(cand, np.float64)
    for d in dets:
        if len(cx):
            j = int(np.argmin(np.abs(cx - d[1])))
            if abs(cx[j] - d[1]) <= gate:
                sites[cand[j]].append(d)
                continue
        loose.append(d)
    out = []
    for x, ds in sites.items():
        frames = sorted(set(d[0] for d in ds))
        if len(frames) < 3:
            loose += ds
            continue
        on = np.zeros(n, bool)
        on[frames] = True
        r_on, r_off = _runs(on)
        out.append({"x": x, "presence": len(frames) / float(n), "on_run": float(np.mean(r_on)),
                    "off_run": float(np.mean(r_off)) if len(r_off) else float(n),
                    "wander": float(np.std([d[1] for d in ds])), "amp": float(np.median([d[2] for d in ds])),
                    "fw": float(np.median([d[3] for d in ds]))})
    return out, loose


def measure(src, name="", max_frames=MAX_FRAMES, width=WORK_WIDTH, progress=None, levels=None):
    """an overlay clip -> profile dict (plus 'timeimage' and 'sample' arrays, not saved into the JSON).
    progress: called with a line of text -- every 48 frames read, every tenth of the frames measured (v1609).
    levels: the thresholds of another measurement (its source.noise and source.line_level) -- a rendering is
    measured with the clip's own thresholds, so both sides count the same things."""
    lumas, fps = [], None
    tint_acc, tint_n = np.zeros(3), 0
    keep_rgb = []
    for i, (fr, f_) in enumerate(iter_source(src, max_frames)):
        L, rgb = _to_work(fr, width)
        lumas.append((L * 255 + 0.5).astype(np.uint8))
        if progress and i % 48 == 0:
            progress("reading frame %d" % i)
        fps = fps or f_
        if i % 8 == 0 and len(keep_rgb) < 40:              # v1607: colour samples in 8 bit, fewer
            keep_rgb.append((rgb * 255 + 0.5).astype(np.uint8))
        del L, rgb
    n = len(lumas)
    if n < 4:
        raise ValueError("Defect profile: the clip needs at least 4 frames (got %d)" % n)
    H, W = lumas[0].shape
    edge = edge_columns([l.astype(np.float32) / 255 for l in lumas])
    inner = ~edge
    haze_sigma = max(4.0, 12.0 * W / 960.0)
    dust = dust_columns([l.astype(np.float32) / 255 for l in lumas], edge, haze_sigma)   # v1617
    dust_k = float(inner.sum()) / max(1.0, float(dust.sum()))   # counted in the dust zone, stated for the picture width
    half = max(6, int(round(LINE_HALF * W / 960.0)))

    step = max(1, (n - 1) // SAMPLE_PAIRS)
    pair_idx = set()
    for t in range(0, n - 1, step):
        pair_idx.update((t, t + 1))
    cols, halves, flick, haze_sp, noise = [], [], [], [], []
    comp_frames, bgs = {}, {}
    for t in range(n):
        L = lumas[t].astype(np.float32) / 255.0
        bg, T, D, V = _layers(L, haze_sigma)
        T[:, edge] = 0.0
        D[:, edge] = 0.0
        V[:, edge] = 0.0
        cols.append(V.mean(0))
        halves.append((V[: H // 2].mean(0), V[H // 2:].mean(0)))
        flick.append(float(bg[:, inner].mean()))
        haze_sp.append(float(soft(np.minimum(L, bg), 2 * haze_sigma)[:, inner].std()))   # v1608: the veil without the
        # lines and scratch fields in it (they made it a cloudy lamp)
        sd = (L - bg)[:, inner]
        noise.append(1.4826 * float(np.median(np.abs(sd - np.median(sd)))) + 1e-4)
        if t in pair_idx:                                   # v1607: kept in half precision (memory)
            comp_frames[t] = (T.astype(np.float16), D.astype(np.float16), V.astype(np.float16))
            bgs[t] = bg.astype(np.float16)
        if progress and (t % max(1, n // 10) == 0 or t == n - 1):
            progress("measuring frame %d of %d" % (t + 1, n))
    col = np.stack(cols)
    nz = float(np.median(noise)) if not levels else float(levels["noise"])

    # -- tint: the mean colour where the damage stands up
    for rgb in keep_rgb:
        rgb = rgb.astype(np.float32) / 255.0
        L = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        T = np.clip(L - soft(L, haze_sigma), 0, None)
        m = (T > max(0.05, 6 * nz))
        m[:, edge] = False
        if m.any():
            tint_acc += rgb[m].mean(0)
            tint_n += 1
    tint = (tint_acc / max(tint_n, 1))
    tint = (tint / max(tint.max(), 1e-6)).tolist() if tint_n else [1.0, 1.0, 1.0]

    # -- all lines sliding together, then the tramline sites (fixed places that go on and off) and loose lines
    maxs = max(3, int(0.025 * W))
    shifts = np.array([0.0] + [_slide_both(halves[t - 1], halves[t], maxs) for t in range(1, n)])
    del halves
    cum = np.cumsum(shifts)
    cmad = float(np.median(np.abs(col - np.median(col))))
    thr = max(4.0 * 1.4826 * cmad, 0.004) if not levels else float(levels["line_level"])
    dets, per_frame = [], np.zeros(n)
    for t in range(n):
        for x, h, fw in _peaks(col[t], thr):
            dets.append((t, x - cum[t], h, fw))
            per_frame[t] += 1
    gate = max(2.5, 0.004 * W)
    sites, loose = _sites(dets, n, W, gate)
    # loose lines: linked frame to frame, their life
    loose.sort()
    live, lives = [], []
    for t in range(n):
        cur = [d for d in loose if d[0] == t]
        nxt = []
        for d in cur:
            hit = None
            for tr in live:
                if tr["t"] == t - 1 and abs(tr["x"] - d[1]) < gate:
                    hit = tr
                    break
            if hit:
                live.remove(hit)
                hit["t"], hit["x"], hit["n"] = t, d[1], hit["n"] + 1
                nxt.append(hit)
            else:
                nxt.append({"t": t, "x": d[1], "n": 1})
        lives += [tr["n"] for tr in live if tr["t"] < t]
        live = [tr for tr in live if tr["t"] == t] + nxt
    lives += [tr["n"] for tr in live]

    # along the line: cover, runs, gaps, brightness, swelling (sampled frames)
    cover, runl, gapl, peakamp, along = [], [], [], [], []
    loc_fw, slants = [], []                             # v1615: band by band -- the column mean widens a slanted line
    vthr = max(3.0 * nz, 0.02)
    for t, (T, D, V) in comp_frames.items():
        V = V.astype(np.float32)
        Tf = T.astype(np.float32)
        for x, h, fw in sorted(_peaks(col[t], thr), key=lambda q: -q[1])[:16]:   # v1608: the strongest, not the leftmost
            xi = int(round(x))
            v = V[:, max(0, xi - 1): xi + 2].max(1)
            on = v > max(vthr * 0.25, 0.15 * float(np.percentile(v, 95)))   # v1612: 0.15 (was 0.35)   # v1608: on where the line itself stands, not
            # against the clip's texture (a bright line through grain read as a tenth of its height)
            cover.append(float(on.mean()))
            r_, g_ = _runs(on)
            runl += list(r_ / float(H))
            gapl += list(g_ / float(H))
            lw, sl = _line_local(V, xi, on)
            if lw is not None:
                loc_fw.append(lw)
                slants.append(sl)
            if on.any():
                # v1615: the brightness from the light layer itself -- the vertical layer dims a beaded line
                peakamp.append(float(np.percentile(Tf[:, max(0, xi - 1): xi + 2].max(1)[on], 90)))
                cl = _corr_len(v)
                if cl is not None:
                    along.append(cl / float(H))

    # -- scratches (oriented line filter on the rest) and specks (what is left), on frame pairs
    rthr = max(5.0 * nz, 0.035)
    dthr = max(5.0 * nz, 0.035)
    scr, spl, spd, masks, lthrs, inks, runs_all = [], [], [], {}, [], [], []
    for t, (T, D, V) in comp_frames.items():
        T, D, V = T.astype(np.float32), D.astype(np.float32), V.astype(np.float32)
        R = np.clip(T - V, 0.0, None)
        near = _slide((V > vthr).astype(np.uint8), 9, 1, np.maximum) > 0   # beads and wobble of a tramline
        R[near] = 0.0
        resp, angs = line_filter(R, half)
        rr = resp[:, inner]
        lthr = max(0.6 * rthr / math.sqrt(half), 4.0 * 1.4826 * float(np.median(np.abs(rr - np.median(rr)))) + 0.004)
        if levels and levels.get("scratch_level"):
            lthr = float(levels["scratch_level"])
        lthrs.append(lthr)
        inks.append(None)
        lo_m = resp > 0.5 * lthr                         # hysteresis: faint stretches hang on strong ones
        lo_m[:, edge] = False
        lab, nl = _label(lo_m)
        if nl:
            keep = np.zeros(nl + 1, bool)
            keep[np.unique(lab[(resp > lthr) & lo_m])] = True
            keep[0] = False
            ms = keep[lab]
        else:
            ms = lo_m
        lab_s, _ = _label(ms)
        cs, vert = [], []
        for c in _components(ms, R, W, min_area=max(6, half), lab=lab_s):
            ln = c["length"] - half                     # the filter reaches half a segment past each end
            if ln >= 0.6 * half and c["length"] / max(c["width"], 1.0) >= 3.0:
                if abs(c["angle"] - 90.0) <= VERTICAL_TOL:  # v1612: along the film = a piece of a running line
                    vert.append(c["lab"])                   # (drawn as short scratches it looked like rain)
                    continue
                c["length"] = ln
                cs.append(c)
        acc = np.isin(lab_s, [c["lab"] for c in cs]) if cs else np.zeros_like(ms)   # only what passed as a scratch
        ms = acc                                        # (a speck's own response is not a scratch, nor cut away)
        inks[-1] = float(ms[:, inner].mean())
        if cs:                                          # thickness: the scratch pixels themselves over their length
            thick = float((ms & (R > 0.5 * rthr)).sum()) / max(1.0, sum(c["length"] for c in cs))
            for c in cs:
                c["width"] = float(np.clip(thick, 0.7, 4.0))
        scr.append(cs)
        if cs:
            hw = np.histogram([c["angle"] for c in cs], bins=12, range=(0, 180),
                              weights=[c["length"] for c in cs])[0]
            for b in np.argsort(hw)[::-1][:2]:
                if hw[b] > 0.15 * hw.sum():
                    runs_all.extend(scratch_runs(R, -(b + 0.5) * 15.0, lthr, half=max(20, int(40 * W / 960.0))))
        sm = _slide(_slide(ms.astype(np.uint8), 5, 0, np.maximum), 5, 1, np.maximum) > 0
        R2 = R.copy()
        R2[sm] = 0.0
        if vert:                                        # v1612: nor are its pieces dust
            R2[_slide(np.isin(lab_s, vert).astype(np.uint8), 5, 1, np.maximum) > 0] = 0.0
        ml = R2 > rthr
        md = (D > dthr) & ~near & (bgs[t].astype(np.float32) > 2.0 * dthr)
        md &= ~(_slide((T > rthr).astype(np.uint8), 5, 1, np.maximum) > 0)
        ml[:, ~dust] = False                            # v1617: no dust counted in the film's edge zone
        md[:, ~dust] = False
        spl.append([c for c in _components(ml, R2, W) if c["area"] >= 2          # v1615: a bead of a faint line
                    and not (abs(c["angle"] - 90.0) <= VERTICAL_TOL and c["length"] >= 2.0 * c["width"])])   # is no dust
        spd.append([c for c in _components(md, D, W) if 2 <= c["area"] < 0.02 * W * H])
        masks[t] = (ms, ml, md)

    def persist(kind):
        vals = []
        for t in sorted(comp_frames):
            if t + 1 in comp_frames:
                a, b = masks[t][kind], masks[t + 1][kind]
                a2 = _slide(_slide(a.astype(np.uint8), 5, 0, np.maximum), 5, 1, np.maximum).astype(bool)
                if b.sum() > 0:
                    vals.append(float((a2 & b).sum() / max(1, b.sum())))
        return float(np.median(vals)) if vals else 0.0

    def clark_evans(frames, area):
        vals = []
        for cs in frames:
            if len(cs) < 6:
                continue
            p = np.array([[c["cx"], c["cy"]] for c in cs])
            if len(p) > 1500:
                p = p[np.random.default_rng(0).choice(len(p), 1500, replace=False)]
            d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))
            np.fill_diagonal(d, np.inf)
            dens = len(p) / float(area)
            vals.append(float(d.min(1).mean() / (0.5 / math.sqrt(dens))))
        return float(np.median(vals)) if vals else 1.0

    # -- the veil: its level, its grain across and along, how it changes
    devs = [bgs[t][:, inner].astype(np.float32) - float(bgs[t][:, inner].astype(np.float32).mean()) for t in sorted(bgs)]
    cx_ = float(np.median([_acf_len(d, 1) for d in devs])) / W
    cy_ = float(np.median([_acf_len(d, 0) for d in devs])) / H
    lag = []
    for t in sorted(bgs):
        if t + 1 in bgs:
            a, b = bgs[t][:, inner].astype(np.float32), bgs[t + 1][:, inner].astype(np.float32)
            a, b = a - a.mean(), b - b.mean()
            den = math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-12
            lag.append(float((a * b).sum() / den))

    area = float(inner.sum() * H)
    flat = lambda ll: [c for cs in ll for c in cs]
    S, SL, SD = flat(scr), flat(spl), flat(spd)
    nfr = max(1, len(scr))
    ang_hist = np.histogram([c["angle"] for c in S], bins=12, range=(0, 180),          # long scratches set the look
                            weights=[c["length"] * c["amp"] for c in S])[0].astype(np.float64)
    ang_hist = (ang_hist / ang_hist.sum()).tolist() if ang_hist.sum() else [1.0 / 12] * 12
    fl = np.array(flick)
    pres = [s["presence"] for s in sites]
    hmed = float(np.median([s["amp"] for s in sites])) + 1e-9 if sites else 1.0
    prof = {
        "kind": PROFILE_KIND, "version": PROFILE_VERSION,
        "source": {"name": str(name), "frames": n, "fps": fps, "work_width": W, "work_height": H,
                   "aspect": H / float(W), "edge_columns": int(edge.sum()), "noise": nz,
                   "inner_share": float(inner.mean()), "dust_share": float(dust.mean()), "line_level": thr,
                   "scratch_level": float(np.median(lthrs)) if lthrs else 0.0},
        "tint": tint,
        "haze": {"level": float(fl.mean()), "space_std": float(np.mean(haze_sp)), "flicker_std": float(fl.std()),
                 "flicker_lag1": _lag1(fl),
                 "corr_x": cx_, "corr_y": cy_, "lag1": float(np.median(lag)) if lag else 0.9},
        "tramlines": {
            "per_frame": float(per_frame.mean()),
            "sites": {"per_width": len(sites) / float(inner.sum()), "count": len(sites),
                      "presence": _stats(pres), "presence_samples": sorted(round(p, 3) for p in pres)[:64],
                      "on_run": _stats([s["on_run"] for s in sites]), "off_run": _stats([s["off_run"] for s in sites]),
                      "wander": _stats([s["wander"] for s in sites], 1.0 / W),
                      # v1608: each place as it is (presence, on-stretch, height against the median, width px) --
                      # a near-permanent bright line and a flickering faint one are not drawn from one median
                      "each": [[round(s["presence"], 3), round(s["on_run"], 2), round(s["amp"] / hmed, 3),
                                round(s["fw"], 2), round(s["x"] / float(W), 4)]          # v1615: + its place
                               for s in sorted(sites, key=lambda s: -s["presence"])[:64]]},
            "loose": {"per_frame": len(loose) / float(n), "life": _lognorm(lives), "life_frames": _stats(lives)},
            "drift": {"std": float(shifts[1:].std() / W), "lag1": _lag1(shifts[1:]), "excursion": float(np.ptp(cum) / W)},
            "amp": _lognorm(peakamp), "amp_frames": _stats(peakamp),
            "fwhm": _lognorm(np.array([s["fw"] for s in sites] + [d[3] for d in loose]) / W),
            "fwhm_px": _stats([s["fw"] for s in sites] + [d[3] for d in loose]),
            "cover": _stats(cover), "run": _lognorm(runl), "gap": _lognorm(gapl), "along": _stats(along),
            "local_fwhm_px": _stats(loc_fw), "slant": _stats(np.abs(slants) if slants else []),
        },
        "scratches": {"per_frame": len(S) / nfr, "ink": float(np.mean(inks)) if inks else 0.0,
                      "runs": _lognorm(np.array(runs_all, np.float64) / W), "runs_px": _stats(runs_all), "length": _lognorm([c["length"] / W for c in S]),
                      "width": _lognorm([c["width"] / W for c in S]), "bend": _stats([c["bend"] for c in S]),
                      "amp": _lognorm([c["amp"] for c in S]), "angle_hist": ang_hist, "persist": persist(0)},
        "specks": {
            "light": {"per_frame": dust_k * len(SL) / nfr, "area": _lognorm([c["area"] / float(W * W) for c in SL]),
                      "dash_share": float(np.mean([c["length"] / max(c["width"], 1) >= 2.5 for c in SL])) if SL else 0.0,
                      "amp": _lognorm([c["amp"] for c in SL]), "cluster": clark_evans(spl, area), "persist": persist(1)},
            "dark": {"per_frame": dust_k * len(SD) / nfr, "area": _lognorm([c["area"] / float(W * W) for c in SD]),
                     "dash_share": float(np.mean([c["length"] / max(c["width"], 1) >= 2.5 for c in SD])) if SD else 0.0,
                     "amp": _lognorm([c["amp"] for c in SD]), "cluster": clark_evans(spd, area), "persist": persist(2)},
        },
    }
    prof = _rnd(prof)
    sample_t = sorted(comp_frames)[len(comp_frames) // 2]
    sample = lumas[sample_t].astype(np.float32) / 255.0
    sample[:, edge] = 0.0
    return prof, {"timeimage": col, "sample": sample, "edge": edge}


# ------------------------------------------------------------------------------------------------ render
def _ln(rng, d, lo, hi, size=None, default=None):
    if not d:
        return np.full(size, default) if size is not None else default
    v = rng.lognormal(d["mu"], d["sigma"], size)
    return np.clip(v, lo, hi)


def _fade(on):
    """v1612: a line comes and goes over a frame or two instead of popping: full while on, 0.55 / 0.2 one / two
    frames before and after."""
    o = np.asarray(on, np.float64)
    f = o.copy()
    for k, w in ((1, 0.35),):                           # v1615: one soft frame -- two on each side doubled the
        f[k:] = np.maximum(f[k:], w * o[:-k])
        f[:-k] = np.maximum(f[:-k], w * o[k:])
    return f


EPISODE_FRAMES = (24, 96)     # v1620: a line episode lasts 1..4 s at 24 fps
EPISODE_RAMP = 6              # frames a line takes to come in and to go


def _ramp(on, k):
    """v1620: 0..1 over k frames at the start and the end of every on-stretch."""
    on = np.asarray(on, bool)
    f = np.zeros(len(on), np.float64)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        i = np.arange(b - a)
        f[a:b] = np.clip(np.minimum(i + 1, (b - a) - i) / float(k), 0.0, 1.0)
    return f


def _smooth_noise(rng, n, corr):
    """1D smooth noise of length n, unit std, correlation length ~corr samples."""
    k = max(2, int(n / max(corr, 1.0)) + 3)
    knots = rng.standard_normal(k)
    xs = np.linspace(0, k - 1, n)
    i = np.clip(xs.astype(int), 0, k - 2)
    f = xs - i
    f = f * f * (3 - 2 * f)
    v = knots[i] * (1 - f) + knots[i + 1] * f
    return (v - v.mean()) / (v.std() + 1e-6)


def _markov(rng, n, p, on_run):
    """on/off states over n frames: present a share p of the time, an on-stretch lasting on_run frames on average."""
    p = float(np.clip(p, 0.01, 0.999))
    on_run = max(1.0, float(on_run))
    off_run = max(1.0, on_run * (1 - p) / p)
    s = np.zeros(n, bool)
    cur = rng.random() < p
    for t in range(n):
        s[t] = cur
        if cur and rng.random() < 1.0 / on_run:
            cur = False
        elif not cur and rng.random() < 1.0 / off_run:
            cur = True
    return s


class World:
    """the damage of a whole clip, decided once from a profile and a seed: tramline sites (fixed places that go on
    and off) and loose lines with their life, path and brightness; scratches and specks are drawn per frame (with
    their carry-over to the next); the veil drifts slowly."""

    def __init__(self, prof, frames, seed=0, width=WORK_WIDTH, height=None, light=None, weight=None, freq=1.0,
                 line_width=1.0):
        """light: per layer (LAYERS) the share of its marks laid on light; the rest is dark. None = as the clip
        (POLARITY_AUTO). weight: per layer a strength factor (1 = as measured). Both leave the random sequence of
        the drawing untouched -- the light/dark choice has its own generator (v1611). v1612: freq < 1 shows only that
        share of the lines' on-stretches and of the new scratches and specks (how OFTEN, FX Film's wear_frequency);
        line_width scales the drawn line width (clip_line_width) -- both from the same own generator."""
        self.p = prof
        self.freq = float(np.clip(freq, 0.0, 1.0))
        self.line_width = float(np.clip(line_width, 0.1, 2.0))
        self.light = dict(POLARITY_AUTO, **(light or {}))
        self.weight = dict({k: 1.0 for k in LAYERS}, **(weight or {}))
        self._pol = np.random.default_rng((int(seed) & 0x7FFFFFFF) ^ 0x0B0B)
        self.d = dict(DRAW_DEFAULT, **(prof.get("draw") or {}))
        self.n = int(frames)
        self.W = int(width)
        self.H = int(height or round(width * prof["source"].get("aspect", 0.5625)))
        self.seed = int(seed) & 0x7FFFFFFF
        rng = np.random.default_rng(self.seed)
        tl = prof["tramlines"]
        W, n = self.W, self.n
        dr = tl.get("drift") or {}
        sd = float(dr.get("std", 0.0)) * W
        lag = float(np.clip(dr.get("lag1", 0.0), -0.95, 0.98))
        sh = np.zeros(n)
        for t in range(1, n):
            sh[t] = lag * sh[t - 1] + math.sqrt(max(1e-9, 1 - lag * lag)) * sd * rng.standard_normal()
        self.drift = np.cumsum(sh)
        self.tracks = []
        st = tl.get("sites") or {}
        ns = int(round(float(st.get("per_width", 0.0)) * W * float(prof["source"].get("inner_share", 1.0))))
        samples = st.get("presence_samples") or [0.3]
        on_med = (st.get("on_run") or {}).get("median", 3.0)
        wan = (st.get("wander") or {}).get("median", 0.0) * W
        each = st.get("each") or []
        # v1615: the places as measured (lines stand in groups), the whole set shifted and mirrored by the seed
        x_off, x_flip = rng.uniform(0, 1), rng.random() < 0.5
        self.x_off, self.x_flip = float(x_off), bool(x_flip)
        lf = (tl.get("local_fwhm_px") or {}).get("median")
        cf = math.exp((tl.get("fwhm") or {}).get("mu", 0.0)) * float(prof["source"].get("work_width", W)) if tl.get("fwhm") else None
        self.fw_local = float(np.clip(lf / cf, 0.15, 1.0)) if lf and cf else 1.0     # local width over column width
        self.slant = float((tl.get("slant") or {}).get("median", 0.004))
        self.cover = float(np.clip((tl.get("cover") or {}).get("median", 1.0), 0.3, 1.0))
        plan = self._episode_plan(ns, each, n) if self.freq < 1.0 else None   # v1620
        for i in range(ns):
            xm = None
            if each:                                     # v1608: the clip's own places, one by one
                e = each[i % len(each)]
                pres, on_run, rel, fw = e[:4]
                xm = e[4] if len(e) > 4 and i < len(each) else None
                on_run *= rng.uniform(0.8, 1.25)
            else:
                pres, on_run, rel, fw = float(rng.choice(samples)), on_med * rng.uniform(0.6, 1.5), 1.0, None
            on = _markov(rng, n, pres, on_run)
            x0 = rng.uniform(0, W)
            if xm is not None:
                xr = (xm + x_off) % 1.0
                x0 = (1.0 - xr if x_flip else xr) * W
            path = x0 + 0.3 * wan * _smooth_noise(rng, n, max(4.0, n / 6.0)) if n > 3 else np.full(n, x0)
            tr = self._track(rng, 0, n, path)    # v1608: 0.3 x the spread -- most of it is the gate, not the line moving
            if plan is not None:                         # v1620: the line comes in for a while, runs and goes --
                on = plan.get(i, np.zeros(n, bool))      # its measured on / off would flicker all through the clip
                tr["on"] = on
                tr["fade"] = _ramp(on, EPISODE_RAMP)
            else:
                tr["on"] = on
                tr["fade"] = _fade(on)
            if rel >= 2.0:
                tr["cover"] = 1.0                        # v1615: the clip's dominant lines run the whole height
            mu = (self.p["tramlines"].get("amp") or {}).get("mu")
            if each and mu is not None:                  # v1610: the median line times the place's own height (a
                tr["amp"] = float(np.clip(math.exp(mu) * float(np.clip(rel, 0.1, 8.0))   # v1615: the full spread --
                                          * rng.uniform(0.85, 1.15), 0.003, 1.0))   # few bright lines, many faint
            if fw:
                tr["fw"] = max(0.6, float(fw) * W / float(self.p["source"].get("work_width", W)) * rng.uniform(0.85, 1.15))
            self.tracks.append(tr)
        lo = tl.get("loose") or {}
        life_d = lo.get("life")
        mean_life = math.exp(life_d["mu"] + 0.5 * life_d["sigma"] ** 2) if life_d else 2.0
        births = float(lo.get("per_frame", 0.0)) / max(mean_life, 1.0)
        for t0 in range(-int(3 * mean_life), n):
            for _ in range(rng.poisson(births)):
                life = int(math.ceil(float(_ln(rng, life_d, 1, 4 * n, default=2.0))))
                if t0 + life <= 0:
                    continue
                if plan is not None and not any(a <= t0 < b for a, b in self.episodes):
                    continue                             # v1620: short-lived lines belong to the worn stretches too
                x0 = rng.uniform(0, W)
                tr = self._track(rng, t0, life, x0 + np.cumsum(rng.standard_normal(life) * 0.4))
                k = np.arange(life)
                tr["fade"] = np.minimum(1.0, np.minimum(k + 1, life - k) / 2.0)   # v1612: in and out over two frames
                self.tracks.append(tr)

    def _track(self, rng, t0, life, path):
        tl, H = self.p["tramlines"], self.H
        amp = float(_ln(rng, tl.get("amp"), 0.005, 1.0, default=0.08))
        flick = np.clip(1.0 + 0.25 * rng.standard_normal(max(1, life)), 0.2, 2.0)
        fw = float(_ln(rng, tl.get("fwhm"), 0.3 / self.W, 0.02, default=2.0 / self.W)) * self.W
        along = max(0.01, (tl.get("along") or {}).get("median", 0.1)) * H
        return self._mark({"t0": t0, "life": life, "path": np.asarray(path, np.float64), "amp": amp, "flick": flick,
                "fw": max(0.6, fw),
                "along": along,
                "slant": rng.normal(0.0, 1.25 * getattr(self, "slant", 0.004)), "seed": int(rng.integers(1 << 30)),
                "on": None}, "lines")

    def _line(self, out, tr, t):
        k = t - tr["t0"]
        if k < 0 or k >= tr["life"]:
            return
        if tr["on"] is not None and tr.get("fade") is None and not tr["on"][min(k, len(tr["on"]) - 1)]:
            return
        if tr.get("fade") is not None and tr["fade"][min(k, len(tr["fade"]) - 1)] < 0.02:
            return
        H, W = out.shape
        rng = np.random.default_rng(tr["seed"] * 7919 + t)
        base = np.random.default_rng(tr["seed"])
        m = 0.6 * _smooth_noise(base, H, tr["along"]) + 0.4 * _smooth_noise(rng, H, tr["along"])
        env = np.clip(0.7 + 0.3 * m, 0.3, 1.0)        # v1612: one scratch over the whole height, ground into the film --
        # only its brightness wanders along it (it was cut into dashes by the measured cover and read as rain)
        cov = tr.get("cover", getattr(self, "cover", 1.0))
        if cov < 0.85:                                # v1615: where the clip's lines show on part of the height only,
            g = _smooth_noise(base, H, max(tr["along"], 0.04 * H))   # they break as measured: beads or long stretches
            q = np.quantile(g, 1.0 - cov)
            env = env * np.clip((g - q) / 0.6 + 0.5, 0.0, 1.0)
        fade = tr["fade"][min(k, len(tr["fade"]) - 1)] if tr.get("fade") is not None else 1.0
        a = tr["amp"] * tr.get("w8", 1.0) * self.d["line_amp"] * tr["flick"][min(k, len(tr["flick"]) - 1)] * env * fade
        x = tr["path"][min(k, len(tr["path"]) - 1)] + self.drift[t] + tr["slant"] * (np.arange(H) - H / 2)
        s = max(0.3, tr["fw"] * self.line_width * getattr(self, "fw_local", 1.0)) / 2.355
        R = int(math.ceil(3 * s)) + 1
        ys = np.arange(H)
        xi = np.floor(x).astype(int)
        for d in range(-R, R + 2):
            cx = xi + d
            ok = (cx >= 0) & (cx < W) & (a > 0)
            w = np.exp(-0.5 * ((cx + 0.5 - x) / s) ** 2)
            out[ys[ok], cx[ok]] += (a * w)[ok]

    def _splat_curve(self, out, pts, amp, width):
        H, W = out.shape
        s = max(0.45, width / 2.355)
        R = int(math.ceil(2.5 * s))
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                w = math.exp(-0.5 * (dx * dx + dy * dy) / (s * s))
                if w < 0.02:
                    continue
                yy = np.round(pts[:, 1]).astype(int) + dy
                xx = np.round(pts[:, 0]).astype(int) + dx
                ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                np.maximum.at(out, (yy[ok], xx[ok]), amp[ok] * w)

    def _scratch(self, rng):
        sc, W = self.p["scratches"], self.W
        ln = float(_ln(rng, sc.get("runs") or sc.get("length"), 6.0 / W, 1.5, default=0.05)) * W * self.d["scr_len"]
        wd = float(_ln(rng, sc.get("width"), 0.6 / W, 0.01, default=1.5 / W)) * W
        hist = np.array(sc.get("angle_hist") or [1.0 / 12] * 12, np.float64)
        b = rng.choice(12, p=hist / hist.sum())
        ang = math.radians((b + 0.5 + 0.6 * (rng.random() - 0.5)) * 15.0)   # within the measured direction
        bend = (sc.get("bend") or {}).get("median", 0.05) * rng.uniform(0.3, 1.7) * rng.choice([-1, 1])
        amp = float(_ln(rng, sc.get("amp"), 0.01, 1.0, default=0.1))
        return {"cx": rng.uniform(0, W), "cy": rng.uniform(0, self.H), "len": ln, "w": max(0.6, 0.4 * wd), "ang": ang,
                "bend": bend, "amp": amp, "seed": int(rng.integers(1 << 30))}

    def _field(self, rng):
        """a scratch field (v1608): the long faint parallel streaks a worn print carries in bands -- measured they
        fall apart into short scratches and dashes, so the field is drawn whole and its amount calibrated."""
        s = self._scratch(rng)
        s.update(field=int(rng.integers(*FIELD_STREAKS)), band=FIELD_WIDTH * self.W * rng.uniform(0.5, 1.5),
                 len=FIELD_LENGTH * self.W * rng.lognormal(0.0, 0.5), amp=s["amp"] * FIELD_AMP,
                 bend=rng.uniform(-0.05, 0.05), w=max(0.5, 0.6 * s["w"]))
        if not hasattr(self, "patches"):                # v1615: wear sits in patches, not evenly over the frame
            pr = np.random.default_rng(self.seed ^ 0x9A7C)
            self.patches = [(pr.uniform(0, self.W), pr.uniform(0, self.H)) for _ in range(5)]
        px, py = self.patches[int(rng.integers(len(self.patches)))]
        s["cx"], s["cy"] = px + rng.normal(0, 0.1 * self.W), py + rng.normal(0, 0.1 * self.W)
        return s

    def _thin(self, on):
        """v1612: keep each on-stretch of a line with the chance freq (wear_frequency)."""
        on = np.array(on, bool)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            if self._pol.random() >= self.freq:
                on[a:b] = False
        return on

    def _episode_plan(self, ns, each, n):
        """v1620: with wear_frequency below 1 the running lines come in EPISODES: a stretch of 1..4 s (at 24 fps) in
        which one to three of the clip's lines come in, run and fade out, clean film between. The frequency is the
        share of the time such a stretch runs. -> {site index: on per frame}; self.episodes = [(a, b)]."""
        rg = np.random.default_rng(self.seed ^ 0xE915)
        self.episodes = []
        plan = {}
        if ns <= 0 or self.freq <= 0.0 or n <= 0:
            return plan
        want = self.freq * n
        got = 0.0
        taken = np.zeros(n, bool)
        for _ in range(64):
            if got >= want:
                break
            L = int(min(n, rg.integers(EPISODE_FRAMES[0], EPISODE_FRAMES[1] + 1)))
            if want - got < L and rg.random() >= (want - got) / L:   # the remainder as a chance, not a stub
                break
            for _try in range(40):
                a = int(rg.integers(0, max(1, n - L + 1)))
                if not taken[max(0, a - 12): a + L + 12].any():
                    break
            else:
                break
            taken[a: a + L] = True
            self.episodes.append((a, a + L))
            got += L
        if each:
            wt = np.array([max(1e-3, float(e[0])) * max(0.1, float(e[2])) for e in (each[i % len(each)] for i in range(ns))])
        else:
            wt = np.ones(ns)
        wt = wt / wt.sum()
        for a, b in self.episodes:
            m = int(min(ns, 1 + (rg.random() < 0.55) + (rg.random() < 0.25)))
            for i in rg.choice(ns, size=m, replace=False, p=wt):
                L = b - a
                a1 = a + int(rg.uniform(0.0, 0.3) * L)
                b1 = b - int(rg.uniform(0.0, 0.3) * L)
                on = plan.setdefault(int(i), np.zeros(n, bool))
                on[a1: max(a1 + 1, b1)] = True
        return plan

    def _often(self):
        return self.freq >= 1.0 or self._pol.random() < self.freq

    def _mark(self, obj, layer):
        """v1611: which way the mark is laid on -- drawn from its own generator only where the layer is mixed."""
        sh = float(self.light[layer])
        obj["lit"] = sh >= 1.0 or (sh > 0.0 and self._pol.random() < sh)
        obj["w8"] = 1.0 if layer in ("specks_light", "specks_dark") else float(self.weight[layer])   # v1620: dust by count
        return obj

    def _draw_scratch(self, out, s):
        if s.get("field"):
            rng = np.random.default_rng(s["seed"])
            c, si = math.cos(s["ang"]), math.sin(s["ang"])
            for _ in range(s["field"]):
                a, b = rng.uniform(-0.5, 0.5) * s["band"], rng.uniform(-0.3, 0.3) * s["len"]
                self._draw_scratch(out, dict(s, field=0, cx=s["cx"] - a * si + b * c, cy=s["cy"] + a * c + b * si,
                                             len=s["len"] * rng.uniform(0.3, 1.0), amp=s["amp"] * rng.uniform(0.4, 1.0),
                                             ang=s["ang"] + math.radians(rng.normal(0.0, 0.8)),
                                             w=max(0.5, s["w"] * rng.uniform(0.7, 1.3)), bend=s["bend"] * rng.uniform(0.5, 1.5),
                                             seed=int(rng.integers(1 << 30))))
            return
        c, si = math.cos(s["ang"]), math.sin(s["ang"])
        npts = max(4, int(s["len"] * 2))
        u = np.linspace(-0.5, 0.5, npts)
        off = s["bend"] * s["len"] * (1 - 4 * u * u)
        px = s["cx"] + u * s["len"] * c - off * si
        py = s["cy"] + u * s["len"] * si + off * c
        rng = np.random.default_rng(s["seed"])
        env = np.clip(0.55 + 0.45 * _smooth_noise(rng, npts, max(4, npts / 4)), 0.0, 1.0) * np.minimum(1, (0.5 - np.abs(u)) * 10)
        self._splat_curve(out, np.stack([px, py], 1), s["amp"] * s.get("w8", 1.0) * env, s["w"])

    def _speck(self, rng, d, cl):
        W, H = self.W, self.H
        ar = d.get("area")                                 # v1610: no blot beyond the clip's 90th percentile (a
        hi = min(0.003, math.exp(ar["mu"] + 1.28 * ar["sigma"])) if ar else 0.003   # wide spread drew dark lakes)
        a = float(_ln(rng, ar, 1.5 / (W * W), max(hi, 1.5 / (W * W)), default=6.0 / (W * W))) * W * W
        dash = rng.random() < d.get("dash_share", 0.1)
        if cl is not None and rng.random() < max(0.0, min(0.85, 1.0 - d.get("cluster", 1.0))):
            cx, cy = cl[rng.integers(len(cl))]
            x, y = cx + rng.normal(0, 0.03 * W), cy + rng.normal(0, 0.03 * W)
        else:
            x, y = rng.uniform(0, W), rng.uniform(0, H)
        return {"x": x, "y": y, "area": a, "dash": dash, "ang": rng.normal(math.pi / 2, 0.25) if dash else rng.uniform(0, math.pi),
                "amp": float(_ln(rng, d.get("amp"), 0.01, 1.0, default=0.15)), "seed": int(rng.integers(1 << 30))}

    def _draw_speck(self, out, s):
        H, W = out.shape
        r = math.sqrt(s["area"] / math.pi)
        ax, ay = (r * 0.45, r * 2.2) if s["dash"] else (r * 1.1, r * 0.9)
        R = int(math.ceil(max(ax, ay) * 1.6)) + 2
        x0, y0 = int(s["x"]), int(s["y"])
        ys, xs = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float64)
        ys += y0 - s["y"]
        xs += x0 - s["x"]
        c, si = math.cos(s["ang"]), math.sin(s["ang"])
        u = (xs * c + ys * si) / max(ay, 0.5)
        v = (-xs * si + ys * c) / max(ax, 0.5)
        th = np.arctan2(v, u)
        rng = np.random.default_rng(s["seed"])
        wob = 1.0 + 0.18 * np.sin(2 * th + rng.uniform(0, 6.3)) + 0.12 * np.sin(3 * th + rng.uniform(0, 6.3))
        d = np.sqrt(u * u + v * v) / wob
        blob = np.clip((1.15 - d) / 0.3, 0.0, 1.0) * s["amp"] * s.get("w8", 1.0)
        yy = np.broadcast_to(np.arange(y0 - R, y0 + R + 1)[:, None], blob.shape)
        xx = np.broadcast_to(np.arange(x0 - R, x0 + R + 1)[None, :], blob.shape)
        ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        np.maximum.at(out, (yy[ok], xx[ok]), blob[ok])

    def frames(self, start=0, count=None):
        """the clip as measured: veil plus light marks, flickering, the dark marks taken off -- one luma per frame."""
        for light, dark in self.layers(start, count, with_veil=True):
            yield np.clip(np.clip(light, 0.0, 1.0) - dark, 0.0, 1.0).astype(np.float32)

    def layers(self, start=0, count=None, with_veil=True):
        """v1611: per frame (light, dark): the marks laid on light (with the veil and the frame flicker: with_veil)
        and the marks laid on dark, each (H, W) for t = start .. start+count-1 -- FX Film lays them on a picture
        (screen / multiply). Scratches and specks carry over, so a run is drawn in order."""
        p, W, H = self.p, self.W, self.H
        count = self.n - start if count is None else count
        rng = np.random.default_rng(self.seed ^ 0x5EED)
        hz = p["haze"]
        gx = int(np.clip(round(0.6 / max(hz.get("corr_x", 0.1), 1e-3)), 2, 160))
        gy = int(np.clip(round(0.6 / max(hz.get("corr_y", 0.1), 1e-3)), 2, 160))
        g = rng.standard_normal((gy, gx))
        hl = float(np.clip(hz.get("lag1", 0.9), 0.0, 0.995))
        scr_prev, spl_prev, spd_prev = [], [], []
        sc, sl, sd = p["scratches"], p["specks"]["light"], p["specks"]["dark"]
        fl = 0.0
        lag = float(np.clip(hz.get("flicker_lag1", 0.0), -0.9, 0.95))
        from PIL import Image
        for t in range(start + count):
            fl = lag * fl + math.sqrt(max(1e-9, 1 - lag * lag)) * rng.standard_normal()
            g = hl * g + math.sqrt(1 - hl * hl) * rng.standard_normal((gy, gx))
            scr = [s for s in scr_prev if rng.random() < min(0.97, sc.get("persist", 0.0) * self.d["scr_keep"])]
            for _ in range(max(0, rng.poisson(sc.get("per_frame", 0.0) * self.d["scr_count"]) - sum(1 for s in scr if not s.get("field")))):
                o = self._scratch(rng)
                if self._often():
                    scr.append(self._mark(o, "scratches"))
            for _ in range(max(0, rng.poisson(sc.get("per_frame", 0.0) * 0.1 * self.d["fields"]) - sum(1 for s in scr if s.get("field")))):
                o = self._field(rng)
                if self._often():
                    scr.append(self._mark(o, "scratches"))
            cl_pts = [(rng.uniform(0, W), rng.uniform(0, H)) for _ in range(max(1, int(sl.get("per_frame", 0) / 8)))]
            spl = [s for s in spl_prev if rng.random() < sl.get("persist", 0.0)]
            # v1620: the dust by its AMOUNT -- the layer weight (clip_dust) counts the specks instead of dimming them,
            # and the frequency of the wear no longer thins them (fewer lines meant less dust, always)
            for _ in range(max(0, rng.poisson(sl.get("per_frame", 0.0) * self.d["light_count"] * self.weight["specks_light"]) - len(spl))):
                o = self._speck(rng, sl, cl_pts)
                spl.append(self._mark(o, "specks_light"))
            spd = [s for s in spd_prev if rng.random() < sd.get("persist", 0.0)]
            for _ in range(max(0, rng.poisson(sd.get("per_frame", 0.0) * self.d["dark_count"] * self.weight["specks_dark"]) - len(spd))):
                o = self._speck(rng, sd, cl_pts)
                spd.append(self._mark(o, "specks_dark"))
            scr_prev, spl_prev, spd_prev = scr, spl, spd
            if t < start:
                continue
            haze = np.asarray(Image.fromarray(g.astype(np.float32)).resize((W, H), Image.BICUBIC))
            haze = (haze - haze.mean()) / (haze.std() + 1e-6)
            dmg = np.zeros((H, W), np.float32)
            dark = np.zeros((H, W), np.float32)
            for tr in self.tracks:
                self._line(dmg if tr["lit"] else dark, tr, t)
            for s in scr:
                self._draw_scratch(dmg if s["lit"] else dark, s)
            for s in spl + spd:
                self._draw_speck(dmg if s["lit"] else dark, s)
            if not with_veil:
                yield np.clip(dmg, 0.0, 1.0), np.clip(dark, 0.0, 1.0)
                continue
            lvl = float(hz.get("level", 0.0))
            base = max(0.0, lvl - float(soft(dmg, 4.0).mean()))   # the level measured holds the damage too
            if base > 1e-5:                                       # a veil that keeps its mean
                k = hz.get("space_std", 0.0) / base
                veil = np.clip(1.0 + min(k, 0.6) * haze, 0.0, None)   # no hot spots: a veil, not a lamp
                veil = base * veil / max(float(veil.mean()), 1e-6)
            else:
                veil = np.zeros((H, W), np.float32)
            gain = 1.0 + (hz.get("flicker_std", 0.0) / max(lvl, 1e-4)) * fl
            yield (veil + dmg) * max(0.0, gain), dark   # v1608: a dark speck takes its measured depth off the ground


def render_rgb(luma, tint):
    t = np.asarray(tint, np.float32).reshape(1, 1, 3)
    return np.clip(luma[..., None] * t, 0.0, 1.0)


# ------------------------------------------------------------------------------------------------ compare + report
CHECKS = [   # (name, value, floor: both below it counts as equal)
    ("tramlines per frame", lambda p: p["tramlines"]["per_frame"], 0.5),
    ("tramline places in the clip", lambda p: p["tramlines"]["sites"]["count"], 1.0),
    ("share of time a place shows a line", lambda p: (p["tramlines"]["sites"]["presence"] or {}).get("median", 0), 0.02),
    ("on-stretch of a place (frames)", lambda p: (p["tramlines"]["sites"]["on_run"] or {}).get("median", 0), 1.0),
    ("tramline brightness", lambda p: (p["tramlines"]["amp_frames"] or {}).get("median", 0), 0.01),
    ("tramline width (px at 960)", lambda p: (p["tramlines"]["fwhm_px"] or {}).get("median", 0) * 960.0 / p["source"]["work_width"], 0.5),
    ("all lines sliding (px per frame at 960)", lambda p: 960 * p["tramlines"]["drift"]["std"], 0.5),
    ("scratches per frame", lambda p: p["scratches"]["per_frame"], 0.5),
    ("scratch length along its direction (px at 960)", lambda p: (p["scratches"].get("runs_px") or {}).get("median", 0) * 960.0 / p["source"]["work_width"], 1.0),
    ("scratches kept next frame", lambda p: p["scratches"]["persist"], 0.05),
    ("scratch ink (share of the frame)", lambda p: p["scratches"].get("ink", 0.0), 0.002),
    ("scratches in the main direction", lambda p: _main_dir(p["scratches"]["angle_hist"]), 0.0),
    ("light specks per frame", lambda p: p["specks"]["light"]["per_frame"], 1.0),
    ("dark specks per frame", lambda p: p["specks"]["dark"]["per_frame"], 1.0),
    ("veil level", lambda p: p["haze"]["level"], 0.01),
    ("veil grain across / along", lambda p: p["haze"]["corr_x"] / max(p["haze"]["corr_y"], 1e-6), 0.0),
    ("flicker", lambda p: p["haze"]["flicker_std"], 0.002),
]


def _main_dir(h):
    """share of the scratches (length-weighted) in the strongest direction and its two neighbours (45 degrees)."""
    h = np.asarray(h, np.float64)
    k = int(np.argmax(h))
    return float(h[k] + h[(k - 1) % len(h)] + h[(k + 1) % len(h)])


def compare(a, b, tol=1.5):
    """rows (name, measured on the clip, measured on the rendering, ratio, ok). ok: within x tol, or both tiny."""
    rows = []
    for name, f, floor in CHECKS:
        try:
            va, vb = float(f(a)), float(f(b))
        except Exception:
            va, vb = float("nan"), float("nan")
        tiny = max(abs(va), abs(vb)) < max(floor, 1e-6)
        r = vb / va if va not in (0.0,) and np.isfinite(va) else float("nan")
        ok = tiny or (np.isfinite(r) and 1.0 / tol <= r <= tol)
        rows.append((name, va, vb, r, bool(ok)))
    return rows


def _timepic(col, w, h):
    from PIL import Image
    c = np.asarray(col, np.float32)
    c = np.clip(c / max(np.percentile(c, 99.5), 1e-6), 0.0, 1.0)
    return np.asarray(Image.fromarray((c * 255).astype(np.uint8)).resize((w, h), Image.BOX)).astype(np.float32) / 255


def report_sheet(raw_prof, raw_aux, gen_prof, gen_aux, rows, gen_sample, title=""):
    """one picture: the clip's frame | the rendering's frame; the clip over time | the rendering over time; numbers."""
    from PIL import Image, ImageDraw
    S = 760
    def fit(a, w):
        h = max(8, int(round(a.shape[0] * w / a.shape[1])))
        return np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BOX))
    f0, f1 = fit(raw_aux["sample"], S), fit(gen_sample, S)
    fh = min(max(f0.shape[0], f1.shape[0]), 900)
    t0 = (_timepic(raw_aux["timeimage"], S, 300) * 255).astype(np.uint8)
    t1 = (_timepic(gen_aux["timeimage"], S, 300) * 255).astype(np.uint8)
    lines_h = 30 + 22 * (len(rows) + 3)
    Wt, Ht = 2 * S + 60, 50 + fh + 40 + 300 + 30 + lines_h
    im = Image.new("RGB", (Wt, Ht), (18, 24, 34))
    dr = ImageDraw.Draw(im)
    dr.text((20, 14), "Polyhedron defect profile  %s" % title, fill=(140, 200, 255))
    for k, (a, lab) in enumerate(((f0, "the clip (measured)"), (f1, "drawn from the profile"))):
        x = 20 + k * (S + 20)
        dr.text((x, 34), lab, fill=(200, 210, 225))
        im.paste(Image.fromarray(a[:fh]).convert("RGB"), (x, 50))
    y = 50 + fh + 14
    for k, (a, lab) in enumerate(((t0, "the clip over time (columns across, time down)"), (t1, "the rendering over time"))):
        x = 20 + k * (S + 20)
        dr.text((x, y), lab, fill=(200, 210, 225))
        im.paste(Image.fromarray(a).convert("RGB"), (x, y + 16))
    y += 16 + 300 + 20
    dr.text((20, y), "%-34s %12s %12s %8s" % ("measure", "clip", "rendering", "ratio"), fill=(140, 200, 255))
    for i, (name, va, vb, r, ok) in enumerate(rows):
        dr.text((20, y + 22 * (i + 1)), "%-34s %12.4g %12.4g %8.2f  %s" % (name, va, vb, r if np.isfinite(r) else 0.0,
                                                                          "ok" if ok else "OFF"),
                fill=(170, 230, 190) if ok else (255, 170, 90))
    good = sum(1 for r_ in rows if r_[4])
    dr.text((20, y + 22 * (len(rows) + 2)), "%d of %d measures within x1.5 of the clip" % (good, len(rows)),
            fill=(140, 200, 255))
    return np.asarray(im).astype(np.float32) / 255.0


def report_text(prof, rows, saved=""):
    tl, sc, sp = prof["tramlines"], prof["scratches"], prof["specks"]
    s = prof["source"]
    lines = ["Polyhedron Defect Profile -- %s" % s.get("name", ""),
             "  measured %d frames at %d x %d (edge strip %d columns left out)" % (s["frames"], s["work_width"],
                                                                                 s["work_height"], s["edge_columns"]),
             "  tramlines %.1f per frame from %d fixed places (each showing %.0f%% of the time, on for %.1f frames) and "
             "%.1f loose ones; all sliding together %.2f px per frame" % (
                 tl["per_frame"], tl["sites"]["count"], 100 * (tl["sites"]["presence"] or {}).get("median", 0),
                 (tl["sites"]["on_run"] or {}).get("median", 0), tl["loose"]["per_frame"], tl["drift"]["std"] * s["work_width"]),
             "  scratches %.1f per frame (%.0f%% stay to the next), light specks %.1f, dark specks %.1f" % (
                 sc["per_frame"], 100 * sc["persist"], sp["light"]["per_frame"], sp["dark"]["per_frame"]),
             "  haze %.3f, flicker %.4f, tint %s" % (prof["haze"]["level"], prof["haze"]["flicker_std"],
                                                    ", ".join("%.2f" % v for v in prof["tint"]))]
    c = prof.get("colour")
    if c:                                                  # v1664
        e = c["episodes"]
        lines.append("  colour film: light %s%s, %s; %g pictures in 24 frames; light marks %s" % (
            "none of the leak families" if c["tone"] == "other" else c["tone"],
            "" if c["tone_off_deg"] is None else (" (nearest: %s, %g deg off)" % (c.get("tone_near"), c["tone_off_deg"]) if c["tone"] == "other"
                                                  else " (%g deg off the family)" % c["tone_off_deg"]),
            "%s, %g a minute, %g frames each" % (e["kind"], e["a_minute"], e["frames"][1]) if e["count"] else "no episodes",
            c["cadence"]["in_24_frames"], "-" if c["marks"]["light_saturation_of_ground"] is None
            else "%g of the ground's saturation" % c["marks"]["light_saturation_of_ground"]))
    if rows:
        good = sum(1 for r in rows if r[4])
        lines.append("  drawn back and measured again: %d of %d measures within x1.5 (%s off)" % (
            good, len(rows), ", ".join(r[0] for r in rows if not r[4]) or "none"))
    if saved:
        lines.append("  saved: %s" % saved)
    return "\n".join(lines)


LAYERS = ("lines", "scratches", "specks_light", "specks_dark")
POLARITY_AUTO = {"lines": 1.0, "scratches": 1.0, "specks_light": 1.0, "specks_dark": 0.0}   # as an overlay clip shows
# them: lines, scratches and light dust lift the picture (through to the base / dirt on the negative), dark dust
# presses it (dirt on the print)
DRAW_DEFAULT = {"scr_count": 1.0, "scr_len": 1.0, "dark_count": 1.0, "light_count": 1.0,
                "scr_keep": 1.0, "fields": 1.0, "line_amp": 1.0}
FIELD_STREAKS = (8, 20)          # a scratch field: this many faint parallel streaks ...
FIELD_WIDTH = 0.05               # ... across a band this wide (share of the width) ...
FIELD_LENGTH = 0.28              # ... this long (share of the width, lognormal spread 0.5) ...
FIELD_AMP = 0.5                  # ... each at this share of a single scratch's brightness


LINE_AMP = 0.84               # v1618: drawn line brightness against the measured one (envelope, flicker and fade lift it)
SCRATCH_EVIDENCE = 20.0       # v1615: scratches expected in the tuning frames before their factors are tuned


def calibrate(prof, frames=10, rounds=4, seed=0, progress=None):
    """the drawing tuned on its own measurement: render a few frames, measure them with the clip's thresholds,
    move the draw factors toward the clip (scratch count and length from count and ink, specks; v1612: the
    tramlines run the whole height, their cover is measured but no longer drawn or checked).
    -> draw dict (stored in the profile)."""
    d = dict(DRAW_DEFAULT)
    W, H = prof["source"]["work_width"], prof["source"]["work_height"]
    f = lambda a, b: float(np.clip((a + 1e-6) / (b + 1e-6), 0.33, 3.0))
    # v1618: the line brightness is no longer tuned here. On 10 frames the tuning was a throw of dice (clip B, three
    # seeds: 1.67 / 2.08 / 3.0; on 40 frames 0.79 / 0.53 / 0.95) -- a light clip shows too few lines in so few
    # frames. Measured over the whole clip both clips ask for the same factor (A 0.83, B 0.84): LINE_AMP.
    d["line_amp"] = LINE_AMP
    for k in range(rounds):
        if progress:
            progress("tuning the drawing, round %d of %d" % (k + 1, rounds))
        pr = dict(prof, draw=d)
        g = list(World(pr, frames, seed=seed + 101, width=W, height=H).frames())
        m, _ = measure([(np.clip(x, 0.0, 1.0) * 255 + 0.5).astype(np.uint8) for x in g],
                       max_frames=frames, levels=prof["source"])
        sc, ms = prof["scratches"], m["scratches"]
        rt = (sc.get("runs_px") or {}).get("median", 0.0)
        rm = (ms.get("runs_px") or {}).get("median", 0.0)
        kl = f(rt, rm) if rt and rm else 1.0
        d["scr_len"] = float(np.clip(d["scr_len"] * kl, 0.2, 8.0))
        # v1608: the count from the count, the ink from the width, the carry-over from the keep -- the count no longer
        # stands in for the ink (it ran to 20 x and the mass of thin strokes read as tramlines and thousands of specks)
        kc = f(sc.get("per_frame", 0.0), ms.get("per_frame", 0.0))
        thin = sc.get("per_frame", 0.0) * frames < SCRATCH_EVIDENCE   # v1615: too few scratches in the tuning frames
        if thin:                                        # to tune on -- the factors ran up on noise (clip B: fields 30 x)
            d["scr_count"], d["scr_keep"], d["fields"] = 1.0, 1.0, 0.0
            kc = 1.0
        d["scr_count"] = float(np.clip(d["scr_count"] * kc, 0.05, 20.0))
        kf = float(np.clip((sc.get("ink", 0.0) + 1e-6) / (ms.get("ink", 0.0) + 1e-6), 0.1, 10.0))
        d["fields"] = 0.0 if thin else float(np.clip(d["fields"] * kf, 0.0, 30.0))   # v1610: a wider step, down to none --
        if d["fields"] < 0.03:                                      # a clip without fields starts at 1 too
            d["fields"] = 0.0
        if sc.get("persist", 0.0) >= 0.05 and not thin:   # v1610: below that a few frames hold no overlap at all and
            d["scr_keep"] = float(np.clip(d["scr_keep"] * f(sc.get("persist", 0.0), ms.get("persist", 0.0)), 0.5, 3.0))
        # the keep ran to its limit on a clip whose scratches last one frame (clip B: 3 x)
        d["dark_count"] = float(np.clip(d["dark_count"] * f(prof["specks"]["dark"]["per_frame"],
                                                              m["specks"]["dark"]["per_frame"]), 0.05, 3.0))   # v1616: back to 3 (1.0 lost clip A's dark dust)
        # v1608: at most 3 x -- a dark speck the clip only shows on its bright patches is not made up for by
        # hundreds of black blots on a dim veil
        d["light_count"] = float(np.clip(d["light_count"] * f(prof["specks"]["light"]["per_frame"],
                                                                m["specks"]["light"]["per_frame"]), 0.05, 3.0))   # v1616: 3 (1.5 left clip B at 0.65 x)
    return _rnd(d)


def build_profile(src, name, folder=None, max_frames=MAX_FRAMES, seed=0, progress=None):
    """measure -> profile, draw it back, measure that again, write profile.json + report.png + report.txt."""
    say = progress or (lambda msg: None)
    say("measuring the clip")
    prof, aux = measure(src, name=name, max_frames=max_frames, progress=progress)
    n = prof["source"]["frames"]
    prof["draw"] = calibrate(prof, seed=seed, progress=progress)
    say("drawing %d frames back from the profile" % n)
    world = World(prof, n, seed=seed, width=prof["source"]["work_width"], height=prof["source"]["work_height"])
    gen, sample = [], None
    for k, g in enumerate(world.frames()):                 # v1607: 8-bit grey, one frame kept for the report
        gen.append((np.clip(g, 0.0, 1.0) * 255 + 0.5).astype(np.uint8))
        if k == n // 2:
            sample = g
    say("measuring the drawing")
    gprof, gaux = measure(gen, name=name + " (rendering)", max_frames=max_frames, levels=prof["source"],
                          progress=progress)
    del gen
    rows = compare(prof, gprof)
    prof["check"] = {"rows": [[r[0], _rnd(r[1]), _rnd(r[2]), bool(r[4])] for r in rows],
                     "within": sum(1 for r in rows if r[4]), "of": len(rows)}
    try:                                                   # v1664: what the clip shows of colour film (light, cadence, window)
        say("measuring the colour of the light and the cadence")
        import importlib
        FC = importlib.import_module(".ph_film_colour", __package__) if __package__ else __import__("ph_film_colour")
        prof["colour"] = FC.measure(src, max_frames=max_frames)
    except Exception as e:                                 # the defect profile stands without it
        say("colour measure left out: %s" % e)
    sheet = report_sheet(prof, aux, gprof, gaux, rows, sample, title=name)
    saved = ""
    if folder:
        from PIL import Image
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "profile.json"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(prof, indent=1) + "\n")
        Image.fromarray((sheet * 255 + 0.5).astype(np.uint8)).save(os.path.join(folder, "report.png"))
        saved = folder
        with open(os.path.join(folder, "report.txt"), "w", encoding="utf-8") as fh:
            fh.write(report_text(prof, rows, saved) + "\n")
    return prof, sheet, report_text(prof, rows, saved)


def load_profile(path):
    p = path if path.endswith(".json") else os.path.join(path, "profile.json")
    prof = json.loads(open(p, encoding="utf-8").read())
    if prof.get("kind") != PROFILE_KIND:
        raise ValueError("not a Polyhedron defect profile: %s" % p)
    return prof


# ------------------------------------------------------------------------------------------------ console
def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="ph_film_profile")
    sub = ap.add_subparsers(dest="cmd")
    m = sub.add_parser("measure")
    m.add_argument("src")
    m.add_argument("--name", required=True)
    m.add_argument("--out", default="defect_profiles")
    m.add_argument("--frames", type=int, default=MAX_FRAMES)
    m.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("render")
    r.add_argument("profile")
    r.add_argument("--out", required=True)
    r.add_argument("--frames", type=int, default=48)
    r.add_argument("--width", type=int, default=WORK_WIDTH)
    r.add_argument("--seed", type=int, default=0)
    if argv and argv[0] == "colour":                       # v1664: the colour-film measure and comparison
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        return __import__("ph_film_colour")._main(argv[1:])
    a = ap.parse_args(argv)
    if a.cmd == "measure":
        folder = os.path.join(a.out, "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in a.name))
        prof, sheet, txt = build_profile(a.src, a.name, folder, max_frames=a.frames, seed=a.seed,
                                         progress=lambda msg: print("  " + msg, flush=True))
        print(txt)
        return 0
    if a.cmd == "render":
        from PIL import Image
        prof = load_profile(a.profile)
        os.makedirs(a.out, exist_ok=True)
        h = int(round(a.width * prof["source"].get("aspect", 0.5625)))
        for i, fr in enumerate(World(prof, a.frames, seed=a.seed, width=a.width, height=h).frames()):
            Image.fromarray((render_rgb(fr, prof["tint"]) * 255 + 0.5).astype(np.uint8)).save(
                os.path.join(a.out, "f%04d.png" % i))
        print("%d frames -> %s" % (a.frames, a.out))
        return 0
    print(__doc__.split("Console:")[1])
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
