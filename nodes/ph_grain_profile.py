# -*- coding: utf-8 -*-
"""Polyhedron Grain Profile (v1575) -- film grain measured once, kept as a small profile, used everywhere.

A grain profile describes grain physically, independent of any one picture:

  spectrum    the radial power spectrum of the luminance grain over spatial frequency in CYCLES PER MM OF FILM
              (64 log-spaced bins) -- the grain's size and texture
  strength    the luminance grain's standard deviation at a reference level (0..1 units)
  colour      the 3 x 3 covariance of the grain in R, G, B (normalised to the luminance variance); black and white
              when the three channels move together
  curve       the grain strength over the brightness (levels + std), when the source shows several levels
  scale       pixels per mm of film of the source -- from `source_format` (the picture fills the frame)

Three ways in (extract):
  plate   an even grain plate (a scanned grain overlay, an evenly exposed film area): the slow trend is removed,
          what is left is grain -- spectrum, strength, colour. A plate holds ONE level, so it has no curve.
  photo   an analogue photo: only areas without structure count (low gradient, not clipped); sorted by their
          brightness they give the curve, their tiles the spectrum.
  video   frames of a film scan: aligned to the middle frame (global shift, phase correlation), their mean is the
          clean picture, each frame minus the mean is pure grain at every brightness; moving parts are masked out.
          The most exact way.

A profile synthesises a clean plate of any size (random phase, its spectrum, its colour covariance): that plate
is ours to share -- the scanned sources stay with the user (models/film_grain).

Console:  python ph_grain_profile.py extract <image|folder|frames folder> [--mode auto|plate|photo|video]
                                             [--format "35 mm (36 x 24)"] [--out DIR] [--name NAME]
          python ph_grain_profile.py show <profile.json>
"""
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as TF

try:
    from . import ph_film_emulsion as FE
except ImportError:                                  # loaded as a plain module (console, guards)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ph_film_emulsion as FE

PROFILE_KIND = "polyhedron.grain_profile"
PROFILE_VERSION = 1
N_BINS = 64
MODES = ["auto", "plate", "photo", "video"]
LUMA = FE.LUMA
PLATE_SIDE = 1024
MAX_VIDEO_FRAMES = 12
CURVE_BINS = 12
PNG_EXT = ".png"
JSON_EXT = ".json"


# ------------------------------------------------------------------------------------------------ basics
def _t(img):
    x = img if torch.is_tensor(img) else torch.as_tensor(np.asarray(img))
    return x.detach().to("cpu", torch.float32)[..., :3]


def luma(x):
    return x[..., 0] * LUMA[0] + x[..., 1] * LUMA[1] + x[..., 2] * LUMA[2]


def _blur2(x, sigma):
    """Gaussian on (H, W) or (H, W, C) via FE.blur."""
    if x.ndim == 2:
        return FE.blur(x[None, None], sigma)[0, 0]
    return FE.blur(x.permute(2, 0, 1)[None], sigma)[0].permute(1, 2, 0)


def trend(x, sigma):
    """The slow trend (a wide Gaussian) computed at a reduced size and scaled back -- the trend is smooth, the cost
    of a 150-tap blur on 24 megapixels is not."""
    f = int(max(1, sigma // 4))
    if f <= 1:
        return _blur2(x, sigma)
    t = x[None, None] if x.ndim == 2 else x.permute(2, 0, 1)[None]
    H, W = t.shape[2], t.shape[3]
    sm = TF.avg_pool2d(t, f, ceil_mode=True)
    sm = FE.blur(sm, sigma / f)
    sm = TF.interpolate(sm, size=(H, W), mode="bilinear", align_corners=False)
    return sm[0, 0] if x.ndim == 2 else sm[0].permute(1, 2, 0)


def detrend_sigma(ppm, photo=False):
    """The blur that separates grain from the picture's slow trend: 0.15 mm on the film (photo: 0.08 mm), in px."""
    s = (0.08 if photo else 0.15) * float(ppm)
    return float(min(max(s, 4.0 if photo else 8.0), 32.0 if photo else 64.0))


def bin_edges(ppm, tile):
    """64 log-spaced frequency bins (cycles per px) from 2 cycles per tile to Nyquist."""
    lo = 2.0 / tile
    return np.exp(np.linspace(math.log(lo), math.log(0.5), N_BINS + 1))


def radial_psd(tiles_fft_power, tile):
    """Averaged periodogram (T, T) -> 64 bins over cycles/px (bin centres, mean power per bin)."""
    fy = np.fft.fftfreq(tile)[:, None]
    fx = np.fft.fftfreq(tile)[None, :]
    fr = np.sqrt(fy * fy + fx * fx)
    e = bin_edges(1.0, tile)
    idx = np.digitize(fr.ravel(), e) - 1
    pw = tiles_fft_power.ravel()
    ok = (idx >= 0) & (idx < N_BINS)
    s = np.bincount(idx[ok], pw[ok], minlength=N_BINS)
    n = np.bincount(idx[ok], minlength=N_BINS)
    c = np.sqrt(e[:-1] * e[1:])
    p = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    # empty bins (low frequencies on small tiles): neighbours
    if np.isnan(p).any():
        good = ~np.isnan(p)
        p = np.interp(np.arange(N_BINS), np.arange(N_BINS)[good], p[good])
    return c, p


def welch(g, mask=None, tile=256, max_tiles=400):
    """Mean Hann-windowed periodogram of a (H, W) grain field over tiles fully (>= 95 %) inside the mask."""
    H, W = g.shape
    tile = int(min(tile, 2 ** int(math.floor(math.log2(max(16, min(H, W)))))))
    win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
    wn = float((win * win).mean())
    acc = np.zeros((tile, tile), np.float64)
    n = 0
    step = tile // 2
    ga = g.numpy() if torch.is_tensor(g) else g
    ma = None if mask is None else (mask.numpy() if torch.is_tensor(mask) else mask)
    cand = [(y, x) for y in range(0, H - tile + 1, step) for x in range(0, W - tile + 1, step)]
    if len(cand) > max_tiles:
        rs = np.random.RandomState(1234)
        cand = [cand[i] for i in sorted(rs.choice(len(cand), max_tiles, replace=False))]
    for y, x in cand:
        if ma is not None and ma[y:y + tile, x:x + tile].mean() < 0.95:
            continue
        t = ga[y:y + tile, x:x + tile]
        t = (t - t.mean()) * win
        acc += np.abs(np.fft.fft2(t)) ** 2 / (tile * tile * wn)
        n += 1
    if n == 0:
        return None, tile, 0
    return acc / n, tile, n


# ------------------------------------------------------------------------------------------------ profile
def _profile(mode, ppm, g_rgb, mask, level, curve, src, extra=None):
    """Assemble a profile from a grain field (H, W, 3), its mask and level info."""
    gl = luma(g_rgb)
    m = mask if mask is not None else torch.ones(gl.shape, dtype=torch.bool)
    v = gl[m]
    sd = float(v.std()) if v.numel() > 16 else 0.0
    P, tile, nt = None, 0, 0
    for t in (256, 128, 64, 32):                         # photos: even areas between edges are small -- smaller tiles
        P, tile, nt = welch(gl, m.float() if mask is not None else None, tile=t)
        if P is not None and nt >= 8:
            break
    if P is None:
        raise ValueError("no area big enough to measure the grain spectrum (need even areas of at least 16 px)")
    fc, pw = radial_psd(P, tile)
    pw = np.maximum(pw, 1e-20)
    pn = pw / pw.max()
    rgb = torch.stack([g_rgb[..., c][m] for c in range(3)], 0).numpy().astype(np.float64)
    cov = np.cov(rgb)
    var_l = max(sd * sd, 1e-12)
    cn = cov / var_l
    sds = np.sqrt(np.maximum(np.diag(cov), 0))
    corr = cov / np.maximum(np.outer(sds, sds), 1e-20)
    bw = bool(np.min(corr[np.triu_indices(3, 1)]) > 0.995 and (sds.max() - sds.min()) < 0.02 * max(sds.max(), 1e-9))
    z = (v - v.mean()) / max(sd, 1e-9)
    skew = float((z ** 3).mean()) if v.numel() > 16 else 0.0
    # where the grain's energy has fallen 20 dB under its low band: the effective resolution of the source
    low = float(np.median(pn[:8]))
    cut = None
    for i in range(N_BINS):
        if i > 4 and pn[i] < low * 0.01:
            cut = float(fc[i] * ppm)
            break
    prof = {
        "kind": PROFILE_KIND, "version": PROFILE_VERSION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": dict(src, mode=mode, px_per_mm=float(ppm)),
        "bw": bw,
        "strength": sd, "ref_level": float(level),
        "spectrum": {"f_cmm": [float(f * ppm) for f in fc], "p": [float(x) for x in pn], "tiles": int(nt),
                     "tile_px": int(tile)},
        "cutoff_cmm": cut,
        "colour": {"cov": [[float(c) for c in row] for row in cn], "corr": [[float(c) for c in row] for row in corr]},
        "curve": curve,
        "skew": skew,
        "fit": None,
    }
    if extra:
        prof.update(extra)
    return prof


def extract_plate(img, ppm, src=None):
    x = _t(img)
    s = detrend_sigma(ppm)
    g = x - trend(x, s)
    e = int(min(3 * s, min(x.shape[0], x.shape[1]) // 4))
    g = g[e:x.shape[0] - e, e:x.shape[1] - e] if e > 0 else g
    lvl = float(luma(x).mean())
    loc = luma(trend(x, s * 2))
    uni = float(loc.std())
    return _profile("plate", ppm, g, None, lvl, None, src or {}, {"uniformity": uni})


def _flat_mask(L, s):
    """Areas without structure. NOT the lowest gradients of the picture -- there the grain itself decides, and the
    calm (low-grain) pixels win: the curve came out ~25 % low (v1575 guard P2). Edges are found on the trend
    (blurred beyond the grain), measured against the local grain strength, and kept 2 s away from."""
    b = trend(L, s)
    gy = torch.zeros_like(b)
    gx = torch.zeros_like(b)
    gy[1:-1] = (b[2:] - b[:-2]) * 0.5
    gx[:, 1:-1] = (b[:, 2:] - b[:, :-2]) * 0.5
    gm = torch.sqrt(gx * gx + gy * gy)
    lsd = torch.sqrt(trend((L - b) ** 2, 2.0 * s).clamp_min(1e-10))
    ratio = gm / lsd.clamp_min(1e-4)
    med = float(torch.quantile(ratio.flatten()[::max(1, ratio.numel() // 2_000_000)], 0.5))
    res = L - b
    sg = 1.4826 * float(torch.quantile(res.abs().flatten()[::max(1, res.numel() // 2_000_000)], 0.5))
    edge = ((ratio > 3.0 * med) | (res.abs() > 5.0 * max(sg, 1e-4))).float()   # + thin lines / specks (the trend misses them)
    k = int(2 * round(2.0 * s) + 1)
    edge = TF.max_pool2d(edge[None, None], k, stride=1, padding=k // 2)[0, 0] > 0
    near_clip = TF.max_pool2d(((L < 0.02) | (L > 0.98)).float()[None, None], k, stride=1, padding=k // 2)[0, 0] > 0
    return (~edge) & (~near_clip)


def _curve(level_map, g_luma, mask, n_bins=CURVE_BINS, min_px=400):
    lv = level_map[mask]
    gv = g_luma[mask]
    if lv.numel() < min_px:
        return None
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    lev, sd, cnt = [], [], []
    for i in range(n_bins):
        sel = (lv >= edges[i]) & (lv < edges[i + 1])
        k = int(sel.sum())
        if k >= min_px:
            lev.append(float(lv[sel].mean()))
            sd.append(float(gv[sel].std()))
            cnt.append(k)
    if len(lev) < 2:
        return None
    return {"level": lev, "sd": sd, "pixels": cnt}


def extract_photo(img, ppm, src=None):
    x = _t(img)
    L = luma(x)
    s = detrend_sigma(ppm, photo=True)
    m = _flat_mask(L, s)
    smooth = trend(x, s)
    g = x - smooth
    curve = _curve(luma(smooth), luma(g), m)
    lvl = float(luma(smooth)[m].mean()) if m.any() else 0.5
    return _profile("photo", ppm, g, m, lvl, curve, src or {}, {"area": float(m.float().mean())})


def _trimmed_cost(a, b, dy, dx, m, keep=0.6, stride=1):
    """Mean of the smallest `keep` share of |a - b shifted by (dy, dx)| over the interior: moving parts fall out."""
    H, W = a.shape
    aa = a[m:H - m:stride, m:W - m:stride]
    bb = b[m - dy:H - m - dy:stride, m - dx:W - m - dx:stride]
    d = (aa - bb).abs().flatten()
    k = max(1, int(d.numel() * keep))
    return float(torch.topk(d, k, largest=False).values.mean())


def _search(a, b, m, centre=(0, 0), r=None, stride=1):
    r = m if r is None else r
    best, arg = None, centre
    for dy in range(centre[0] - r, centre[0] + r + 1):
        for dx in range(centre[1] - r, centre[1] + r + 1):
            if abs(dy) > m or abs(dx) > m:
                continue
            c = _trimmed_cost(a, b, dy, dx, m, stride=stride)
            if best is None or c < best:
                best, arg = c, (dy, dx)
    return arg


def _shift_to(ref, img, max_shift):
    """Integer (dy, dx) that moves img onto ref, searched within +-max_shift (gate weave, camera shake) on the
    grain-free (blurred) luminance with a TRIMMED difference -- moving objects fall out. Correlation (phase or
    plain) took a moving object for the camera (v1575 guard P3). Coarse at 1/4 size, then +-3 px at full size.
    A pan is not a still shot and cannot be measured this way."""
    a = _blur2(ref, 1.5)
    b = _blur2(img, 1.5)
    m = int(max_shift)
    st = max(1, int(math.sqrt(a.numel() / 250_000.0)))
    if m > 6:
        f = 4
        ac = TF.avg_pool2d(a[None, None], f)[0, 0]
        bc = TF.avg_pool2d(b[None, None], f)[0, 0]
        mc = int(math.ceil(m / f))
        cy, cx = _search(ac, bc, mc, stride=max(1, st // f))
        c = (int(max(-m, min(m, cy * f))), int(max(-m, min(m, cx * f))))
        dy, dx = _search(a, b, m, centre=c, r=3, stride=st)
    else:
        dy, dx = _search(a, b, m, stride=st)
    return dy, dx


LOCAL_BLOCK = 64                           # v1581: block size of the local motion search (px)
LOCAL_RADIUS = 6                           # +- px around the global shift


def local_shifts(ref, img, block=LOCAL_BLOCK, radius=LOCAL_RADIUS):
    """v1581: integer (dy, dx) per block that moves img onto ref -- the cost volume of every shift within +-radius
    (blurred, grain-free luminance, mean absolute difference per block), the best per block, a 3 x 3 median over the
    field. Blocks without texture (flat: every shift costs the same) keep (0, 0). -> (2, nby, nbx) int tensor."""
    a = _blur2(ref, 1.5)
    b = _blur2(img, 1.5)
    H, W = a.shape
    r = int(radius)
    nby, nbx = max(1, H // block), max(1, W // block)
    costs = []
    sh = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    bp = TF.pad(b[None, None], (r, r, r, r), mode="replicate")[0, 0]
    for dy, dx in sh:
        bb = bp[r - dy:r - dy + H, r - dx:r - dx + W]
        d = (a - bb).abs()[:nby * block, :nbx * block]
        costs.append(d.reshape(nby, block, nbx, block).mean((1, 3)))
    C = torch.stack(costs, 0)                                    # (S, nby, nbx)
    best = C.argmin(0)
    cmin = C.amin(0)
    cmed = C.median(0).values
    flat = (cmed - cmin) < 0.15 * cmed.clamp_min(1e-6)            # no shift stands out: keep the global one
    sht = torch.as_tensor(sh)
    f = sht[best.flatten()].reshape(nby, nbx, 2).permute(2, 0, 1).clone()
    f[:, flat] = 0
    if nby >= 3 and nbx >= 3:                                    # 3 x 3 median: single wrong blocks fall out
        pf = TF.pad(f[None].float(), (1, 1, 1, 1), mode="replicate")[0]
        win = pf.unfold(1, 3, 1).unfold(2, 3, 1).reshape(2, nby, nbx, 9)
        f = win.median(-1).values.round().long()
    return f


def warp_blocks(img, field, block=LOCAL_BLOCK):
    """img (H, W, C) moved by an integer shift per block (no interpolation: the grain keeps its sharpness)."""
    H, W = img.shape[:2]
    nby, nbx = field.shape[1:]
    by = torch.clamp(torch.arange(H) // block, max=nby - 1)
    bx = torch.clamp(torch.arange(W) // block, max=nbx - 1)
    dy = field[0][by][:, bx]
    dx = field[1][by][:, bx]
    yy = (torch.arange(H)[:, None] - dy).clamp(0, H - 1)
    xx = (torch.arange(W)[None, :] - dx).clamp(0, W - 1)
    return img[yy, xx]


def extract_video(frames, ppm, src=None, local=True):
    f = _t(frames)
    if f.ndim == 3:
        raise ValueError("video mode needs at least 3 frames")
    n = int(f.shape[0])
    if n < 3:
        raise ValueError("video mode needs at least 3 frames (got %d)" % n)
    if n > MAX_VIDEO_FRAMES:
        idx = np.linspace(0, n - 1, MAX_VIDEO_FRAMES).round().astype(int)
        f = f[torch.as_tensor(idx)]
        n = MAX_VIDEO_FRAMES
    mid = n // 2
    Lm = luma(f[mid])
    ms = int(max(4, round(0.03 * min(int(f.shape[1]), int(f.shape[2])))))
    shifts = [_shift_to(Lm, luma(f[i]), ms) if i != mid else (0, 0) for i in range(n)]
    my = max(abs(s[0]) for s in shifts)
    mx = max(abs(s[1]) for s in shifts)
    H, W = int(f.shape[1]), int(f.shape[2])
    al = torch.stack([torch.roll(f[i], shifts=shifts[i], dims=(0, 1)) for i in range(n)], 0)
    al = al[:, my:H - my or None, mx:W - mx or None]
    moved = 0.0
    if local and min(int(al.shape[1]), int(al.shape[2])) >= 2 * LOCAL_BLOCK:
        # v1581: what moves on its own (a pan with parallax, a walking figure) is followed block by block instead
        # of being cut out -- more area for the measurement
        Lr = luma(al[mid])
        out, mv = [], []
        for i in range(n):
            if i == mid:
                out.append(al[i])
                continue
            fld = local_shifts(Lr, luma(al[i]))
            mv.append(float((fld.abs().sum(0) > 0).float().mean()))
            out.append(warp_blocks(al[i], fld))
        al = torch.stack(out, 0)
        moved = float(np.mean(mv)) if mv else 0.0
    mean = al.mean(0)
    res = al - mean
    corr = math.sqrt(n / (n - 1.0))                      # frame minus the mean of n frames holds (n-1)/n of the variance
    # moving parts: a low-pass of the residual far above the grain's own low band
    s = detrend_sigma(ppm, photo=True)
    lowres = torch.stack([_blur2(luma(res[i]).abs(), s) for i in range(n)], 0).amax(0)
    th = float(torch.quantile(lowres.flatten()[::max(1, lowres.numel() // 2_000_000)], 0.5)) * 2.5
    still = (lowres <= th) & (luma(mean) > 0.02) & (luma(mean) < 0.98)
    g = res[mid] * corr
    curve_l = torch.cat([luma(res[i])[still] * corr for i in range(n)])
    lev = luma(mean)[still].repeat(n)
    curve = _curve(lev, curve_l, torch.ones_like(lev, dtype=torch.bool))
    lvl = float(luma(mean)[still].mean()) if still.any() else 0.5
    return _profile("video", ppm, g, still, lvl, curve, dict(src or {}, frames=n),
                    {"still_area": float(still.float().mean()), "max_shift_px": [int(my), int(mx)],
                     "local_blocks_moved": round(moved, 3), "local": bool(local)})


def guess_mode(frames):
    f = _t(frames)
    if f.ndim == 4 and int(f.shape[0]) >= 3:
        return "video"
    x = f[0] if f.ndim == 4 else f
    L = luma(x)
    loc = trend(L, max(8.0, min(L.shape) / 64.0))
    if float(loc.std()) < 0.03 and abs(float(L.mean()) - 0.5) < 0.2:
        return "plate"
    return "photo"


def extract(frames, fmt, mode="auto", src=None):
    """frames: (H, W, 3) or (N, H, W, 3) in [0, 1]; fmt: a film format name. -> profile dict."""
    f = _t(frames)
    if f.ndim == 3:
        f = f[None]
    H, W = int(f.shape[1]), int(f.shape[2])
    ppm = FE.px_per_mm(H, W, fmt if fmt in FE.FORMATS else FE.FORMAT_NAMES[0])
    md = guess_mode(f) if mode == "auto" else mode
    src = dict(src or {}, format=fmt, width=W, height=H)
    if md == "video":
        return extract_video(f, ppm, src)
    if md == "plate":
        return extract_plate(f[0], ppm, src)
    return extract_photo(f[0], ppm, src)


# ------------------------------------------------------------------------------------------------ synthesis
def psd_at(prof, f_cmm):
    """The profile's normalised spectrum at frequencies (cycles/mm), log-log interpolated, 0 beyond its range."""
    fs = np.log(np.asarray(prof["spectrum"]["f_cmm"], np.float64))
    ps = np.log(np.maximum(np.asarray(prof["spectrum"]["p"], np.float64), 1e-20))
    f = np.asarray(f_cmm, np.float64)
    out = np.exp(np.interp(np.log(np.maximum(f, 1e-9)), fs, ps, left=ps[0], right=-46.0))
    return np.where(f > math.exp(fs[-1]) * 1.02, 0.0, out)


def scale_factor(prof, ppm):
    """How much of the profile's grain strength a picture sampled at `ppm` px per mm sees: the grain energy below
    its Nyquist over the energy below the source's (radial integral of the spectrum). 1 when it is as fine or finer."""
    f = np.asarray(prof["spectrum"]["f_cmm"], np.float64)
    p = np.asarray(prof["spectrum"]["p"], np.float64)
    src = 0.5 * float(prof["source"]["px_per_mm"])
    tgt = 0.5 * float(ppm)
    if tgt >= src:
        return 1.0
    fe = np.concatenate([[0.0], np.sqrt(f[:-1] * f[1:]), [f[-1] * 1.05]])
    w = p * f * np.diff(fe)
    num = float(np.sum(w[f <= tgt]))
    den = float(np.sum(w[f <= src]))
    return math.sqrt(num / den) if den > 0 else 1.0


def synth(prof, H, W, ppm, seed=0, frames=1, match_scale=False):
    """Grain fields (frames, H, W, 3), zero mean, with the profile's spectrum (at `ppm` px per mm of film), its
    luminance strength and its colour covariance. Random phase: no tiles, no repeats, new per frame.
    match_scale: the strength a coarser picture of the same film shows (v1576) -- else the profile's own."""
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    fr = np.sqrt(fy * fy + fx * fx) * float(ppm)            # cycles per mm of film
    amp = np.sqrt(psd_at(prof, fr)).astype(np.float32)
    amp[0, 0] = 0.0
    cov = np.asarray(prof["colour"]["cov"], np.float64)
    if prof.get("bw"):
        mix = np.ones((3, 1))
    else:
        w, V = np.linalg.eigh((cov + cov.T) / 2.0)
        mix = V @ np.diag(np.sqrt(np.maximum(w, 0.0)))
    k = mix.shape[1]
    rs = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    sk = scale_factor(prof, ppm) if match_scale else 1.0
    out = np.empty((frames, H, W, 3), np.float32)
    for i in range(frames):
        ch = []
        for _ in range(k):
            wn = rs.standard_normal((H, W)).astype(np.float32)
            g = np.fft.ifft2(np.fft.fft2(wn) * amp).real
            ch.append(g / max(float(g.std()), 1e-12))
        ch = np.stack(ch, -1)
        rgb = ch @ mix.T.astype(np.float32)
        lu = rgb @ np.asarray(LUMA, np.float32)
        rgb *= float(prof["strength"]) * sk / max(float(lu.std()), 1e-12)
        out[i] = rgb
    return torch.from_numpy(out)


def plate(prof, side=PLATE_SIDE, seed=0):
    """A clean grain plate (side x side, mid grey + grain) at the profile's own scale -- shareable, ours."""
    g = synth(prof, side, side, prof["source"]["px_per_mm"], seed)[0]
    return (0.5 + g).clamp(0.0, 1.0)


# ------------------------------------------------------------------------------------------------ fit (v1576)
FIT_VERSION = 1
FIT_SIDE = 512
FIT_PROGRESS_SECONDS = 10.0                 # v1622: a console line at least this often while a profile is fitted
MIN_FIT_PX = 0.35                           # v1622: grid points below this size in pixels are left out of the fit
FIT_BAND = 4_000_000                       # fine pixels per band in the fit renders (8 x supersampled 512^2 hit 3 GB)
GRID_UM = (1.5, 2.5, 4.0, 6.0, 9.0, 14.0, 20.0)
GRID_SCAN = (1.0, 2.0, 3.5, 5.0, 7.0, 10.0, 14.0)


def render_patch(st, ppm, level, side=FIT_SIDE, seed=11, bw=False):
    """A flat patch at `level` rendered by the film model at `ppm` px per mm (no picture blur, no halation) --
    the grain alone, as a plate would show it. (side, side, 3)."""
    r_px = float(st["grain_um"]) / 1000.0 * ppm
    s_px = float(st["scan_um"]) / 1000.0 * ppm
    u = torch.full((side, side), float(level))
    a, sv, cl = float(st["grain"]), float(st["size_variation"]), float(st["clumping"])
    if bw:
        v = FE.render_layer(u, r_px, a, sv, s_px, seed, 0, band_px=FIT_BAND, clump=cl)
        return v[..., None].repeat(1, 1, 3)
    d = u[..., None].repeat(1, 1, 3).contiguous()
    out = FE.render_layer(u, r_px, a, sv, s_px, seed, 0, band_px=FIT_BAND, dyes=d, clump=cl)
    cg = float(st["colour_grain"])
    if cg > 0.0:
        own = torch.stack([FE.render_layer(u, r_px * FE.LAYER_SIZE, a, sv, s_px, seed, 1 + c, band_px=FIT_BAND, clump=cl)
                           for c in range(3)], -1)
        out = (1.0 - cg) * out + cg * own
    return out


def _shape_err(tp, mp):
    """log-RMS distance of two normalised spectra over the bins the target holds (within 30 dB of its peak)."""
    t = np.asarray(tp["spectrum"]["p"], np.float64)
    m = np.asarray(mp["spectrum"]["p"], np.float64)
    if len(t) != len(m):
        m = psd_at(mp, tp["spectrum"]["f_cmm"])
    sel = t > 1e-3 * t.max()
    sel[:2] = False
    lt = np.log(np.maximum(t[sel], 1e-12))
    lm = np.log(np.maximum(m[sel], 1e-12))
    lt -= lt.mean()
    lm -= lm.mean()
    return float(np.sqrt(np.mean((lt - lm) ** 2)))


def _mean_corr(p):
    c = np.asarray(p["colour"]["corr"])
    return float((c[0, 1] + c[1, 2] + c[0, 2]) / 3.0)


def fit_model(prof, log=None):
    """The film model's grain settings that reproduce a profile: spectrum shape (grain_um, clumping, scan_um --
    coordinate search), then the strength (grain), then -- in colour -- the colour coupling (colour_grain).
    Rendered at the profile's own scale and level, measured with the same extraction. -> dict (cache it)."""
    ppm = float(prof["source"]["px_per_mm"])
    lvl = float(min(max(prof.get("ref_level", 0.5), 0.2), 0.8))
    bw = bool(prof.get("bw"))
    f = np.asarray(prof["spectrum"]["f_cmm"])
    q = np.asarray(prof["spectrum"]["p"])
    f50 = float(f[np.argmax(np.cumsum(q * f) / np.sum(q * f) >= 0.5)])
    cut = prof.get("cutoff_cmm") or 0.45 * ppm
    st = {"grain_um": float(min(max(1000.0 / (4.0 * f50), 0.5), 40.0)), "grain": 0.1, "size_variation": 0.4,
          "clumping": 0.2, "scan_um": float(min(max(341.6 / cut, 0.0), 100.0)), "colour_grain": 0.0}
    evals = [0]
    clock = {"t0": time.time(), "last": time.time()}
    name = prof.get("name") or "(unsaved)"

    def say(stage, force=False):                     # v1621/v1622: the fit is no longer silent
        now = time.time()
        if force or now - clock["last"] >= FIT_PROGRESS_SECONDS:
            clock["last"] = now
            print("[PLS] Grain fit %s: %s -- %d renders, %.0f s" % (name, stage, evals[0], now - clock["t0"]))

    def measure(s):
        evals[0] += 1
        img = render_patch(s, ppm, lvl, bw=True)
        return extract_plate(img, ppm, {})

    def err(s):
        return _shape_err(prof, measure(s))

    # 1 shape: a grid of cloud size x scan softness (a coordinate search stuck in a local minimum on the pack's
    #   plates: big clouds, little scan blur, -8 dB at 30 cycles/mm where the plate is flat), then refined
    # v1622: clouds and scan blur below MIN_FIT_PX pixels cannot be told apart on this picture -- they cost the
    #   most (a cloud of 0.06 px means thousands of clouds per pixel) and only repeat the smallest one that can
    grid_um = [g for g in GRID_UM if g / 1000.0 * ppm >= MIN_FIT_PX] or [GRID_UM[-1]]
    small = [g for g in GRID_SCAN if g / 1000.0 * ppm < MIN_FIT_PX]
    grid_scan = ([small[-1]] if small else []) + [g for g in GRID_SCAN if g / 1000.0 * ppm >= MIN_FIT_PX]
    say("shape, a grid of %d x %d" % (len(grid_um), len(grid_scan)), force=True)
    best, arg = None, None
    for gu in grid_um:
        for su in grid_scan:
            t = dict(st, grain_um=gu, scan_um=su, clumping=0.0)
            e = err(t)
            if best is None or e < best:
                best, arg = e, t
            say("shape grid")
    st = arg
    for k, mul in (("grain_um", 1.25), ("scan_um", 1.25), ("clumping", None), ("grain_um", 1.1), ("scan_um", 1.1)):
        for sgn in (1, -1):
            t = dict(st)
            if mul is None:
                t[k] = float(min(max(st[k] + sgn * 0.25, 0.0), 1.0))
            else:
                t[k] = float(min(max(st[k] * mul ** sgn, 0.3), 60.0))
            if t[k] == st[k]:
                continue
            e = err(t)
            if e < best:
                best, st = e, t
            say("shape refined")
    say("strength", force=True)
    # 2 strength: grain std ~ alpha^g (g ~ 0.5 for many faint clouds), the exponent re-measured each round
    target = float(prof["strength"])
    pts = []
    for _ in range(5):
        sd = float(measure(st)["strength"])
        pts.append((st["grain"], sd))
        if sd <= 1e-6 or abs(sd / target - 1.0) < 0.02:
            break
        g = 0.5
        if len(pts) >= 2 and pts[-1][0] != pts[-2][0] and pts[-1][1] > 0 and pts[-2][1] > 0:
            g = math.log(pts[-1][1] / pts[-2][1]) / math.log(pts[-1][0] / pts[-2][0])
            g = min(max(g, 0.25), 1.2)
        st["grain"] = float(min(max(st["grain"] * (target / sd) ** (1.0 / g), 0.001), 0.6))
    if not bw:
        say("colour coupling", force=True)
        rho_t = _mean_corr(prof)
        lo, hi = 0.0, 1.0
        def rho(cg):
            evals[0] += 1
            s2 = dict(st, colour_grain=cg)
            return _mean_corr(extract_plate(render_patch(s2, ppm, lvl, bw=False), ppm, {}))
        if rho(0.0) <= rho_t:
            st["colour_grain"] = 0.0
        else:
            for _ in range(5):
                mid = 0.5 * (lo + hi)
                if rho(mid) > rho_t:
                    lo = mid
                else:
                    hi = mid
            st["colour_grain"] = float(0.5 * (lo + hi))
    say("done: grain_um %.2f, scan_um %.2f, grain %.4f" % (st["grain_um"], st["scan_um"], st["grain"]), force=True)
    out = dict(st, film="black and white" if bw else "colour", shape_error=float(best), evals=int(evals[0]),
               px_per_mm=ppm, level=lvl, fit_version=FIT_VERSION)
    if log is not None:
        log.append("  fitted to the profile in %d renders: grain_um %.2f, clumping %.2f, scan_um %.2f, grain %.3f, "
                   "colour_grain %.3f (spectrum shape error %.3f)" % (out["evals"], out["grain_um"], out["clumping"],
                                                                       out["scan_um"], out["grain"],
                                                                       out["colour_grain"], best))
    return out


def fitted(prof, path=None, log=None):
    """The cached fit of a profile, computed (and written back to `path`) when missing or from an older fit."""
    fit = prof.get("fit")
    if isinstance(fit, dict) and fit.get("fit_version") == FIT_VERSION and \
            abs(float(fit.get("px_per_mm", 0)) - float(prof["source"]["px_per_mm"])) < 1e-6:
        return fit
    fit = fit_model(prof, log)
    prof["fit"] = fit
    if path:
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(prof, indent=1) + "\n")
            os.replace(tmp, path)
        except OSError as e:
            if log is not None:
                log.append("  (fit not cached: %s)" % e)
    return fit


def plate_grain(plate_img, target_hw, plate_ppm, target_ppm, seed, bw=False):
    """A scanned plate's grain (trend removed), brought to the target scale and placed anew for every seed:
    random offset (wrapped), flips and a half turn. (H, W, 3), zero mean, in the plate's own units."""
    x = _t(plate_img)
    if x.ndim == 4:
        x = x[0]
    s = detrend_sigma(plate_ppm)
    g = x - trend(x, s)
    H, W = int(target_hw[0]), int(target_hw[1])
    k = float(target_ppm) / max(float(plate_ppm), 1e-6)            # target px per plate px
    ph, pw = int(g.shape[0]), int(g.shape[1])
    nh, nw = max(8, int(round(ph * k))), max(8, int(round(pw * k)))
    t = g.permute(2, 0, 1)[None]
    if k < 1.0:
        t = TF.interpolate(t, size=(nh, nw), mode="area")
    elif k > 1.0:
        t = TF.interpolate(t, size=(nh, nw), mode="bicubic", align_corners=False)
    t = t[0].permute(1, 2, 0)
    rs = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    if rs.rand() < 0.5:
        t = torch.flip(t, (1,))
    if rs.rand() < 0.5:
        t = torch.flip(t, (0,))
    reps_y = int(math.ceil(H / t.shape[0])) + 1
    reps_x = int(math.ceil(W / t.shape[1])) + 1
    if reps_y > 1 or reps_x > 1:
        tiles = []
        for iy in range(reps_y):
            row = []
            for ix in range(reps_x):
                tt = t
                if (iy + ix) % 2:
                    tt = torch.flip(tt, (0, 1))
                row.append(tt)
            tiles.append(torch.cat(row, 1))
        t = torch.cat(tiles, 0)
    oy = int(rs.randint(0, max(1, t.shape[0] - H + 1)))
    ox = int(rs.randint(0, max(1, t.shape[1] - W + 1)))
    out = t[oy:oy + H, ox:ox + W]
    if bw:
        out = luma(out)[..., None].repeat(1, 1, 3)
    return (out - out.mean((0, 1))).contiguous()


# ------------------------------------------------------------------------------------------------ report
def report_text(prof):
    s = prof["source"]
    lines = ["Polyhedron Grain Profile -- %s" % prof.get("name", "(unsaved)"),
             "  source: %s, %s, %d x %d px, %.1f px per mm of film (the picture fills the frame)"
             % (s.get("mode"), s.get("format"), s.get("width", 0), s.get("height", 0), s.get("px_per_mm", 0)),
             "  grain strength %.4f (= %.1f of 255) at level %.2f; %s; skew %.2f"
             % (prof["strength"], prof["strength"] * 255, prof["ref_level"], "black and white" if prof["bw"] else
                "colour", prof["skew"])]
    f = np.asarray(prof["spectrum"]["f_cmm"])
    p = np.asarray(prof["spectrum"]["p"])
    half = f[np.argmax(np.cumsum(p * f) / np.sum(p * f) >= 0.5)]
    lines.append("  spectrum: median frequency %.1f cycles/mm (grain ~%.0f um), %d tiles of %d px"
                 % (half, 1000.0 / max(2 * half, 1e-9), prof["spectrum"]["tiles"], prof["spectrum"]["tile_px"]))
    if prof.get("cutoff_cmm"):
        lines.append("  the source resolves up to ~%.0f cycles/mm (grain energy 20 dB down there)" % prof["cutoff_cmm"])
    c = prof["colour"]["corr"]
    if not prof["bw"]:
        lines.append("  colour coupling R-G %.2f, G-B %.2f, R-B %.2f" % (c[0][1], c[1][2], c[0][2]))
    if prof.get("curve"):
        cv = prof["curve"]
        lines.append("  curve (level: std x255): " + ", ".join("%.2f: %.1f" % (l, s_ * 255)
                                                               for l, s_ in zip(cv["level"], cv["sd"])))
    else:
        lines.append("  no curve (one brightness only) -- the film model's own curve is used")
    for k in ("uniformity", "area", "still_area"):
        if k in prof:
            lines.append("  %s %.3f" % (k, prof[k]))
    return "\n".join(lines)


def report_image(prof, src_frame=None, W=1024, H=512):
    """Spectrum (log-log), curve, 1:1 crops of the source grain and of the synthetic plate."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), (24, 24, 28))
    d = ImageDraw.Draw(im)
    # spectrum panel
    x0, y0, pw_, ph_ = 40, 30, 440, 200
    d.rectangle([x0, y0, x0 + pw_, y0 + ph_], outline=(90, 90, 100))
    f = np.log10(np.asarray(prof["spectrum"]["f_cmm"]))
    p = 10.0 * np.log10(np.maximum(np.asarray(prof["spectrum"]["p"]), 1e-6))
    fx = (f - f.min()) / max(f.max() - f.min(), 1e-9)
    py = np.clip(-p / 40.0, 0, 1)
    pts = [(x0 + float(a) * pw_, y0 + float(b) * ph_) for a, b in zip(fx, py)]
    d.line(pts, fill=(230, 180, 90), width=2)
    d.text((x0, y0 - 16), "spectrum  (x: %.0f..%.0f cycles/mm log, y: 0..-40 dB)" % (10 ** f.min(), 10 ** f.max()),
           fill=(200, 200, 200))
    # curve panel
    x1, y1 = 40, 280
    d.rectangle([x1, y1, x1 + pw_, y1 + ph_], outline=(90, 90, 100))
    d.text((x1, y1 - 16), "grain over brightness (std x255, 0..1)", fill=(200, 200, 200))
    cv = prof.get("curve")
    if cv:
        mx = max(max(cv["sd"]), 1e-6)
        pts = [(x1 + l * pw_, y1 + ph_ - s_ / mx * ph_ * 0.9) for l, s_ in zip(cv["level"], cv["sd"])]
        if len(pts) > 1:
            d.line(pts, fill=(120, 200, 140), width=2)
        for q in pts:
            d.ellipse([q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3], fill=(120, 200, 140))
        d.text((x1 + 4, y1 + 4), "max %.1f" % (mx * 255), fill=(160, 160, 160))
    else:
        d.text((x1 + 12, y1 + ph_ // 2), "one brightness only (plate)", fill=(160, 160, 160))
    # crops
    def crop(t, side=220):
        a = t.numpy() if torch.is_tensor(t) else t
        h, w = a.shape[:2]
        c = a[max(0, h // 2 - side // 2):h // 2 + side // 2, max(0, w // 2 - side // 2):w // 2 + side // 2]
        c = np.clip((c - 0.5) * 3.0 + 0.5, 0, 1)
        return Image.fromarray((c * 255).astype(np.uint8))
    if src_frame is not None:
        x = _t(src_frame)
        s = detrend_sigma(prof["source"]["px_per_mm"], prof["source"]["mode"] != "plate")
        im.paste(crop(x - trend(x, s) + 0.5), (540, 30))
        d.text((540, 254), "source grain 1:1 (x3)", fill=(200, 200, 200))
    pl = plate(prof, 256, seed=1)
    im.paste(crop(pl), (780, 30))
    d.text((780, 254), "synthetic plate 1:1 (x3)", fill=(200, 200, 200))
    d.multiline_text((540, 290), report_text(prof).replace("Polyhedron Grain Profile -- ", "")[:900],
                     fill=(190, 190, 190), spacing=3)
    return torch.from_numpy(np.asarray(im, np.float32) / 255.0)


# ------------------------------------------------------------------------------------------------ files
def safe_stem(name):
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name or "").strip()).strip("_")[:80]


def save(prof, folder, name):
    """Write <stem>.json and <stem>_plate.png into `folder` (created). -> json path."""
    stem = safe_stem(name)
    if not stem:
        raise ValueError("empty profile name")
    os.makedirs(folder, exist_ok=True)
    prof = dict(prof, name=stem)
    pj = os.path.join(folder, stem + JSON_EXT)
    with open(pj, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(prof, indent=1) + "\n")
    from PIL import Image
    pl = plate(prof)
    Image.fromarray((pl.numpy() * 255.0 + 0.5).astype(np.uint8)).save(os.path.join(folder, stem + "_plate" + PNG_EXT))
    return pj


def validate(prof):
    """A loaded profile, checked: kind, version, the fields the renderers read. Raises ValueError."""
    if not isinstance(prof, dict) or prof.get("kind") != PROFILE_KIND:
        raise ValueError("not a Polyhedron grain profile")
    if int(prof.get("version", 0)) > PROFILE_VERSION:
        raise ValueError("profile version %s is newer than this pack" % prof.get("version"))
    sp = prof.get("spectrum") or {}
    f, p = sp.get("f_cmm"), sp.get("p")
    if not (isinstance(f, list) and isinstance(p, list) and len(f) == len(p) and len(f) >= 8):
        raise ValueError("profile spectrum missing")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in f + p):
        raise ValueError("profile spectrum not numeric")
    cov = (prof.get("colour") or {}).get("cov")
    if not (isinstance(cov, list) and len(cov) == 3 and all(isinstance(r, list) and len(r) == 3 for r in cov)):
        raise ValueError("profile colour missing")
    s = float(prof.get("strength", -1))
    if not (0.0 <= s < 1.0):
        raise ValueError("profile strength out of range")
    if not isinstance((prof.get("source") or {}).get("px_per_mm"), (int, float)):
        raise ValueError("profile scale missing")
    return prof


def load(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return validate(json.loads(fh.read()))


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
IMPORT_MAX_FRAMES = 24                      # v1621: frames read from a video for an imported profile
IMPORT_MAX_SIDE = 6000                      # a larger picture is brought down to this (the scale follows it)


def _video_frames(path, n=IMPORT_MAX_FRAMES):
    """Up to n frames spread over a video, (N, H, W, 3) in [0, 1] (PyAV, as ComfyUI's own video loading)."""
    import av
    with av.open(path) as c:
        st = c.streams.video[0]
        total = int(st.frames or 0)
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(st)] if total <= 0 or total <= n * 4 else None
        if frames is None:
            want = set(int(round(i * (total - 1) / max(1, n - 1))) for i in range(n))
            frames = []
            for i, f in enumerate(c.decode(st)):
                if i in want:
                    frames.append(f.to_ndarray(format="rgb24"))
                if len(frames) >= len(want):
                    break
    if len(frames) > n:
        step = len(frames) / float(n)
        frames = [frames[int(i * step)] for i in range(n)]
    if not frames:
        raise ValueError("no frames in the video")
    return torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0)


def import_file(path, name, fmt, mode="auto", folder=None, log=None, fit=True):
    """v1621: a grain file dropped on the Film Emulsion -> a saved, fitted profile. A picture (plate or photo) or
    a video (up to IMPORT_MAX_FRAMES frames, aligned). -> (profile, json path)."""
    ext = os.path.splitext(path)[1].lower()
    t0 = time.time()
    print("[PLS] Grain import %s: reading %s as a whole %s frame ..." % (name, os.path.basename(path), fmt))
    if ext in VIDEO_EXT:
        f = _video_frames(path)
        if f.shape[0] < 3:
            f = f[:1]
    elif ext in IMG_EXT:
        from PIL import Image
        im = Image.open(path).convert("RGB")
        if max(im.size) > IMPORT_MAX_SIDE:
            k = IMPORT_MAX_SIDE / float(max(im.size))
            im = im.resize((max(1, round(im.size[0] * k)), max(1, round(im.size[1] * k))), Image.BOX)
        f = torch.from_numpy(np.asarray(im, np.float32) / 255.0)
    else:
        raise ValueError("not a picture or video: %s" % os.path.basename(path))
    print("[PLS] Grain import %s: measuring %s of %d x %d px (%.0f s) ..." % (
        name, "%d frames" % f.shape[0] if f.ndim == 4 and f.shape[0] > 1 else "a picture", f.shape[-2], f.shape[-3],
        time.time() - t0))
    prof = extract(f, fmt, mode, {"file": os.path.basename(path), "md5": file_md5(path)})
    if folder is None:
        try:
            from . import ph_userdata as _UD
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import ph_userdata as _UD
        folder = _UD.grain_profile_save_dir()
    pj = save(prof, folder, name)
    prof = load(pj)
    if fit:                                         # fitted once here, so the first run does not wait for it
        print("[PLS] Grain import %s: measured (%s, grain %.4f), fitting the film model ..." % (
            name, "black and white" if prof.get("bw") else "colour", float(prof["strength"])))
        fitted(prof, pj, log)
    print("[PLS] Grain import %s: saved %s (%.0f s)" % (name, pj, time.time() - t0))
    return load(pj), pj


# ------------------------------------------------------------------------------------------------ node
class ULSGrainExtract:
    DESCRIPTION = (
        "Measures film grain and keeps it as a grain profile: from an even grain plate (a scanned grain overlay), "
        "an analogue photo (only its areas without structure count) or the frames of a film scan (aligned, their "
        "mean is the clean picture, the rest is pure grain at every brightness). The profile holds the grain's "
        "spectrum in cycles per mm of film, its strength, its colour and -- from photos and video -- how it "
        "changes with brightness. Give it a name to save it (ComfyUI/user/polyhedron/grain_profiles); the Film "
        "Emulsion reads it. The plate output is a clean synthetic plate made from the profile.")
    CATEGORY = "Polyhedron/FX"
    FUNCTION = "extract"
    RETURN_TYPES = ("GRAIN_PROFILE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("profile", "plate", "report_image", "report")
    OUTPUT_TOOLTIPS = ("The grain profile (for the Film Emulsion).",
                       "A clean synthetic grain plate from the profile (1024 px, mid grey + grain), shareable.",
                       "Spectrum, grain over brightness, 1:1 crops of the source grain and of the synthetic plate.",
                       "The profile in words.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A grain plate, an analogue photo, or a batch of frames from a "
                                    "film scan (video mode needs 3 or more)."}),
                "mode": (MODES, {"default": "auto", "tooltip": "auto: 3+ frames = video, an even grey picture "
                                 "= plate, else photo. plate: the whole picture is grain on one level. photo: only "
                                 "areas without structure count, sorted by brightness. video: frames aligned, their "
                                 "mean is the clean picture, the rest is grain."}),
                "source_format": (FE.FORMAT_NAMES, {"default": FE.FORMAT_NAMES[0], "tooltip": "The film frame the "
                                  "source shows -- the picture is taken to fill it. Sets the scale (px per mm of "
                                  "film), so the profile's grain has its real size on any output. A grain overlay "
                                  "meant for whole photos: the format of the photos it was made for."}),
                "save_as": ("STRING", {"default": "", "tooltip": "A name: the profile is saved as <name>.json "
                            "(+ <name>_plate.png) in ComfyUI/user/polyhedron/grain_profiles, never into the pack. "
                            "Empty = not saved."}),
            },
        }

    def extract(self, image, mode, source_format, save_as=""):
        f = _t(image)
        prof = extract(f, source_format, mode, {"file": "", "md5": ""})
        msg = ""
        if str(save_as or "").strip():
            try:
                from . import ph_userdata as _UD
            except ImportError:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                import ph_userdata as _UD
            pj = save(prof, _UD.grain_profile_save_dir(), save_as)
            prof = dict(prof, name=safe_stem(save_as))
            msg = "\n  saved: %s" % pj
        txt = report_text(prof) + msg
        print("[PLS] " + txt.replace("\n", " |"))
        mid = f[f.shape[0] // 2] if f.ndim == 4 else f
        return (prof, plate(prof)[None], report_image(prof, mid)[None], txt)


# ------------------------------------------------------------------------------------------------ console
def _load_img(p):
    from PIL import Image
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0)


IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp")


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="ph_grain_profile")
    sub = ap.add_subparsers(dest="cmd")
    e = sub.add_parser("extract")
    e.add_argument("src")
    e.add_argument("--mode", default="auto", choices=MODES)
    e.add_argument("--format", default=FE.FORMAT_NAMES[0])
    e.add_argument("--out", default="grain_profiles")
    e.add_argument("--name", default="")
    e.add_argument("--frames", action="store_true", help="the folder holds the frames of ONE clip (video mode)")
    s = sub.add_parser("show")
    s.add_argument("profile")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        print(report_text(load(a.profile)))
        return 0
    if a.cmd != "extract":
        print(__doc__.split("Console:")[1])
        return 2
    if os.path.isdir(a.src) and a.frames:
        files = sorted(os.path.join(a.src, n) for n in os.listdir(a.src) if n.lower().endswith(IMG_EXT))
        fr = torch.stack([_load_img(p) for p in files], 0)
        prof = extract(fr, a.format, "video" if a.mode == "auto" else a.mode, {"file": os.path.basename(a.src),
                                                                                "md5": ""})
        pj = save(prof, a.out, a.name or os.path.basename(os.path.normpath(a.src)))
        print(report_text(load(pj)))
        return 0
    files = [a.src] if os.path.isfile(a.src) else sorted(
        os.path.join(a.src, n) for n in os.listdir(a.src) if n.lower().endswith(IMG_EXT))
    for p in files:
        prof = extract(_load_img(p), a.format, a.mode, {"file": os.path.basename(p), "md5": file_md5(p)})
        nm = a.name if (a.name and len(files) == 1) else os.path.splitext(os.path.basename(p))[0]
        pj = save(prof, a.out, nm)
        print(report_text(load(pj)))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
