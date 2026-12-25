# -*- coding: utf-8 -*-
"""Polyhedron Film Defects (v1578) -- real film damage from scans, kept as a bank, laid on frame by frame.

Scanned dust, hair, scratches and frame gates (an old effects pack, your own scans of a dirty film) carry what a
synthetic speck does not: the irregular outline, the soft fringe, the real mix of sizes. A bank holds them:

  specks   from a scan of damage on an even ground (grey, white or black): the ground is the slow trend, every
           connected patch that stands off it by more than `threshold` x the noise is cut out as a sprite -- its
           colour per pixel and its opacity (how far it stands off the ground, 0..1). Long thin patches are
           scratches (they keep their direction on the film, vertical), the rest dust / hair / stains.
  gates    a scan of the frame gate (the window's edge, its rounded corners, burnt / dirty borders): kept whole,
           with its blend -- 'multiply' when the window is light (the border darkens), 'screen' when it is dark
           (the border lights up).

The bank folder (ComfyUI/user/polyhedron/defect_banks/<name>/): bank.json + one PNG per sprite (RGBA) and per
gate. Sprite sizes are stored against the scan's width, so on any output they keep their size in the frame.

apply(): per frame (seed + frame, loop_frames like FX Film) a new handful of sprites -- position, quarter turn
(scratches only half turns), flips, a size jitter -- blended toward their colour by their opacity; the gate
stretched over the frame with a weave of a few pixels.

Console:  python ph_film_defects.py build <scan|folder> --name NAME [--out DIR] [--kind auto|specks|gates]
          python ph_film_defects.py show <bank folder>
"""
import json
import math
import os
import re
import sys

import numpy as np

BANK_KIND = "polyhedron.defect_bank"
FRESH_SHEET = 48                  # v1646: loops on the running sheet of marks made fresh (a sample; all of them play)
BANK_VERSION = 1
WORK_WIDTH = 2400                          # scans are cut at this width (the bank's own scale)
GATE_WIDTH = 2048
MAX_SPRITES = 600
KINDS = ["auto", "specks", "gates", "overlay clip (frames on black)",   # v1592: overlay clip
         "measure clip -> profile",                                          # v1606: a profile instead of pictures
         "harvest -> single defects",                                        # v1626: every defect a file of its own
         "show defects (running thumbnails)",                                # v1627: a set as a sheet of loops
         "library (pick in the browser)",                                    # v1628: the picked defects, out of all sets
         "measure film with a picture -> profile"]                           # v1695: an old print, a trailer: the picture is taken away first
PICTURE_KIND = KINDS[-1]
HARVEST_CLIP = 24                          # so many pictures on the image input are a clip's frames, fewer are scans
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp")


# ------------------------------------------------------------------------------------------------ helpers
def _np(img):
    a = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
    a = a.astype(np.float32)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    return a[..., :3]


def _resize(a, w, h):
    from PIL import Image
    chans = [np.asarray(Image.fromarray(a[..., c]).resize((int(w), int(h)), Image.BOX if w < a.shape[1] else Image.BICUBIC))
             for c in range(a.shape[2])]
    return np.stack(chans, -1).astype(np.float32)


def _blur(a, sigma):
    """Separable Gaussian, numpy (reflect)."""
    if sigma <= 0.3:
        return a
    r = int(math.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    def conv(v, axis):
        pad = [(0, 0)] * v.ndim
        pad[axis] = (r, r)
        p = np.pad(v, pad, mode="reflect")
        out = np.zeros_like(v)
        for i, w in enumerate(k):
            sl = [slice(None)] * v.ndim
            sl[axis] = slice(i, i + v.shape[axis])
            out += w * p[tuple(sl)]
        return out
    return conv(conv(a, 0), 1)


def _trend(L, sigma):
    """Wide Gaussian at a reduced size (the ground under the specks)."""
    f = max(1, int(sigma // 4))
    H, W = L.shape
    sm = L[: H // f * f, : W // f * f].reshape(H // f, f, W // f, f).mean((1, 3)) if f > 1 else L
    sm = _blur(sm, sigma / f)
    if f > 1:
        from PIL import Image
        sm = np.asarray(Image.fromarray(sm.astype(np.float32)).resize((W, H), Image.BILINEAR))
    return sm


def _label(mask):
    """Connected components (8-neighbourhood) -> (labels, count). scipy if present, else a union-find in numpy."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
        return lab, n
    except Exception:
        pass
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    parent = [0]
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    nxt = 1
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs):
        nb = []
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and lab[yy, xx]:
                nb.append(lab[yy, xx])
        if not nb:
            parent.append(nxt)
            lab[y, x] = nxt
            nxt += 1
        else:
            m = min(find(v) for v in nb)
            lab[y, x] = m
            for v in nb:
                rv = find(v)
                if rv != m:
                    parent[rv] = m
    roots = {}
    for i in range(1, nxt):
        r = find(i)
        roots.setdefault(r, len(roots) + 1)
    remap = np.zeros(nxt, np.int32)
    for i in range(1, nxt):
        remap[i] = roots[find(i)]
    return remap[lab], len(roots)


def blend_from_name(name):
    n = str(name or "").lower()
    if "multiply" in n:
        return "multiply"
    if "screen" in n:
        return "screen"
    return None


# ------------------------------------------------------------------------------------------------ build
def classify(scan):
    """'specks' for damage on an even ground, 'gates' for a frame gate (a window with a border of another tone)."""
    a = _np(scan)
    L = a.mean(-1)
    H, W = L.shape
    inner = L[H // 5: 4 * H // 5, W // 5: 4 * W // 5]
    rim = np.concatenate([L[: H // 30].ravel(), L[-H // 30:].ravel(), L[:, : W // 30].ravel(), L[:, -W // 30:].ravel()])
    if abs(float(np.median(rim)) - float(np.median(inner))) > 0.12:
        return "gates"
    return "specks"


MIN_PEAK = 0.06                            # a patch fainter than this (absolute) is texture, not a speck
COLOURS = ("keep", "neutral", "drop stains")
STAIN_CHROMA = 0.06     # v1585: mean channel spread above the ground that marks a dye stain
SCRATCH_JOIN = 1.0 / 200.0                 # vertical gap (x scan height) a broken scratch is joined over


def cut_specks(scan, threshold=4.0, min_area=6, max_frac=0.03, name="", colour="keep"):
    """Sprites from a scan of damage on an even ground. -> list of dicts (rgba float32, type, area, aspect).
    v1585 colour: keep = as scanned; neutral = every sprite grey (its own luma); drop stains = grey, and patches
    whose colour stands out of the ground (dye stains, coloured leader marks) are left out."""
    a = _np(scan)
    H, W = a.shape[:2]
    if W > WORK_WIDTH:
        a = _resize(a, WORK_WIDTH, round(H * WORK_WIDTH / W))
        H, W = a.shape[:2]
    L = a.mean(-1)
    sig = max(8.0, W / 150.0)
    g = _trend(L, sig)
    d = L - g
    noise = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    out_ = np.abs(d) > 0.75 * threshold * max(noise, 1e-3)   # the specks out of the ground, then the trend again:
    if out_.any():                                            # no halo of the speck's own dip around it
        g = _trend(np.where(out_, g, L), sig)
        d = L - g
    core = np.abs(d) > threshold * max(noise, 1e-3)
    grow = np.abs(d) > 0.75 * threshold * max(noise, 1e-3)    # 3 sigma: no noise percolating into a speck
    try:                                                 # broken vertical scratches become one patch
        from scipy import ndimage
        join = max(3, int(H * SCRATCH_JOIN)) | 1
        grow = ndimage.binary_closing(grow, structure=np.ones((join, 1), bool)) | grow
    except Exception:
        pass
    lab, n = _label(grow)
    keep_core = np.zeros(n + 1, bool)
    keep_core[np.unique(lab[core])] = True
    out = []
    from_name = os.path.splitext(os.path.basename(name))[0] if name else ""
    sl = []
    try:
        from scipy import ndimage
        sl = ndimage.find_objects(lab)
    except Exception:
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            sl.append((slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)) if len(ys) else None)
    for i, s_ in enumerate(sl, start=1):
        if s_ is None or not keep_core[i]:
            continue
        m = lab[s_] == i
        area = int(m.sum())
        hh, ww = m.shape
        if area < min_area or area > max_frac * H * W:
            continue
        pad = 2
        y0, y1 = max(0, s_[0].start - pad), min(H, s_[0].stop + pad)
        x0, x1 = max(0, s_[1].start - pad), min(W, s_[1].stop + pad)
        mm = lab[y0:y1, x0:x1] == i
        dd = d[y0:y1, x0:x1]
        peak = float(np.abs(dd[mm]).max())
        if float(np.percentile(np.abs(dd[mm]), 75)) < MIN_PEAK:     # the body of the patch, not one noisy pixel
            continue
        alpha = np.where(mm, np.clip(np.abs(dd) / max(peak, 1e-4), 0, 1) ** 0.7, 0.0)
        alpha = np.maximum(alpha, _blur(alpha, 0.7) * 0.8)            # the soft fringe of a real speck
        rgb = a[y0:y1, x0:x1]
        if colour != "keep":
            ch = rgb.max(-1) - rgb.min(-1)
            if colour == "drop stains" and float(np.mean(ch[mm])) > STAIN_CHROMA + float(np.median(ch[~mm]) if (~mm).any() else 0.0):
                continue
            rgb = np.repeat(rgb.mean(-1, keepdims=True), 3, -1)
        dark = float(np.mean(dd[mm])) < 0
        aspect = max(hh, ww) / max(1, min(hh, ww))
        typ = "scratch" if (aspect >= 5.0 and hh > ww) else ("hair" if aspect >= 5.0 else "dust")
        out.append({"rgba": np.concatenate([rgb, alpha[..., None]], -1).astype(np.float32), "type": typ,
                    "area": area, "aspect": float(aspect), "polarity": "dark" if dark else "light",
                    "source": from_name})
    return out, W


def cut_gate(scan, name=""):
    a = _np(scan)
    H, W = a.shape[:2]
    if W > GATE_WIDTH:
        a = _resize(a, GATE_WIDTH, round(H * GATE_WIDTH / W))
    L = a.mean(-1)
    inner = float(np.median(L[L.shape[0] // 4: 3 * L.shape[0] // 4, L.shape[1] // 4: 3 * L.shape[1] // 4]))
    mode = blend_from_name(name) or ("multiply" if inner > 0.5 else "screen")
    if mode == "multiply":                               # the window becomes neutral (white), the border stays
        a = np.clip(a / max(inner, 1e-3), 0, 1)
    else:                                                # the window becomes neutral (black)
        a = np.clip((a - inner) / max(1.0 - inner, 1e-3), 0, 1)
    return {"rgb": a.astype(np.float32), "mode": mode, "source": os.path.splitext(os.path.basename(name))[0]}


def build(scans, names=None, kind="auto", threshold=4.0, colour="keep"):
    """scans: list of (H, W, 3) arrays. -> bank dict in memory (sprites with arrays, gates with arrays)."""
    names = names or [""] * len(scans)
    sprites, gates, widths = [], [], []
    for s_, nm in zip(scans, names):
        if isinstance(s_, str):                          # a path: loaded here, one scan in memory at a time
            s_ = _load_img(s_)
        k = classify(s_) if kind == "auto" else kind
        if k == "gates":
            gates.append(cut_gate(s_, nm))
        else:
            sp, w = cut_specks(s_, threshold=threshold, name=nm, colour=colour)
            sprites += sp
            widths.append(w)
    sprites.sort(key=lambda d: -d["area"])
    if len(sprites) > MAX_SPRITES:                       # keep the big ones and a spread of the small ones
        big = sprites[:MAX_SPRITES // 2]
        rest = sprites[MAX_SPRITES // 2:]
        step = len(rest) / (MAX_SPRITES - len(big))
        sprites = big + [rest[int(i * step)] for i in range(MAX_SPRITES - len(big))]
    return {"kind": BANK_KIND, "version": BANK_VERSION, "scan_width": int(widths[0]) if widths else WORK_WIDTH,
            "sprites": sprites, "gates": gates}


def safe_stem(name):
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name or "").strip()).strip("_")[:80]


def save(bank, folder):
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    man = {"kind": BANK_KIND, "version": BANK_VERSION, "scan_width": bank["scan_width"], "sprites": [], "gates": []}
    for i, sp in enumerate(bank["sprites"]):
        fn = "s%04d_%s.png" % (i, sp["type"])
        Image.fromarray((np.clip(sp["rgba"], 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(os.path.join(folder, fn))
        man["sprites"].append({"file": fn, "type": sp["type"], "area": sp["area"], "aspect": round(sp["aspect"], 2),
                               "polarity": sp["polarity"], "source": sp.get("source", "")})
    for i, g in enumerate(bank["gates"]):
        fn = "g%02d_%s.png" % (i, g["mode"])
        Image.fromarray((np.clip(g["rgb"], 0, 1) * 255 + 0.5).astype(np.uint8), "RGB").save(os.path.join(folder, fn))
        man["gates"].append({"file": fn, "mode": g["mode"], "source": g.get("source", "")})
    with open(os.path.join(folder, "bank.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(man, indent=1) + "\n")
    return folder


_CACHE = {}


def load(folder):
    """A saved bank (arrays loaded once per folder and modification time)."""
    from PIL import Image
    pj = os.path.join(folder, "bank.json")
    key = (os.path.abspath(folder), os.path.getmtime(pj))
    if key in _CACHE:
        return _CACHE[key]
    man = json.loads(open(pj, encoding="utf-8").read())
    if man.get("kind") != BANK_KIND:
        raise ValueError("not a Polyhedron defect bank")
    sprites = []
    for e in man.get("sprites", []):
        fn = os.path.basename(e["file"])
        a = np.asarray(Image.open(os.path.join(folder, fn)).convert("RGBA"), np.float32) / 255.0
        sprites.append(dict(e, rgba=a))
    gates = []
    for e in man.get("gates", []):
        fn = os.path.basename(e["file"])
        a = np.asarray(Image.open(os.path.join(folder, fn)).convert("RGB"), np.float32) / 255.0
        gates.append(dict(e, rgb=a))
    bank = {"kind": BANK_KIND, "version": man.get("version", 1), "scan_width": int(man.get("scan_width", WORK_WIDTH)),
            "sprites": sprites, "gates": gates}
    if man.get("clip"):                                 # v1592: an overlay clip -- frames read lazily at the run
        bank["clip"] = dict(man["clip"], folder=os.path.abspath(folder))
    _CACHE.clear()
    _CACHE[key] = bank
    return bank


# ------------------------------------------------------------------------------------------------ v1592 overlay clip
CLIP_WIDTH = 1280                                         # the clip is kept at this width (aspect as given)


def _slide(a, k, axis, fn):
    """running min / max over k samples along one axis (centred, edge-padded)."""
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


def clip_edge_mask(lums):
    """columns of the perforation strip / film edge. The holes sit in every frame at the same place, damage and haze
    move: so the clip's minimum over time keeps the holes, and their edges give a strong vertical gradient there.
    A side column whose gradient stands well above the clip's median is edge; the strip is cut out to the border."""
    mn = np.min(np.stack(lums), axis=0)
    g = np.abs(np.diff(mn, axis=0)).mean(0)
    W = g.shape[0]
    side = (np.arange(W) < 0.16 * W) | (np.arange(W) >= 0.84 * W)
    bad = side & (g > max(0.02, 4.0 * float(np.median(g))))
    if bad.any():
        idx = np.nonzero(bad)[0]
        left = idx[idx < W // 2]
        right = idx[idx >= W // 2]
        if len(left):
            bad[:min(W, left.max() + 6)] = True
        if len(right):
            bad[max(0, right.min() - 6):] = True
    return bad


def clip_tracks(L, edge):
    """one frame of an overlay (luma 0..1, damage light on black) -> (tramlines, scuffs, dust), each 0..1.
    Ground and haze off (minus a wide blur), the edge columns off, a small floor; tramlines = what survives a
    vertical opening of 15 rows; dust = what survives a 3 x 3 opening of the rest; scuffs = the rest."""
    T = np.clip(L - _blur(L, 12.0), 0.0, None)
    T[:, edge] = 0.0
    T = np.where(T < 0.03, 0.0, T)
    lines = _slide(_slide(T, 15, 0, np.minimum), 15, 0, np.maximum)
    rest = np.clip(T - lines, 0.0, None)
    dust = _slide(_slide(_slide(_slide(rest, 3, 0, np.minimum), 3, 1, np.minimum), 3, 0, np.maximum), 3, 1, np.maximum)
    scuffs = np.clip(rest - dust, 0.0, None)
    norm = lambda a: np.clip(a * 2.0, 0.0, 1.0)            # an overlay's damage rarely reaches white -- lift it
    return norm(lines), norm(scuffs), norm(dust)


def build_clip(frames, folder, name=""):
    """frames: list of (H, W, 3) 0..1 (a video through Media Loader). Saves one RGB png per frame (R tramlines,
    G scuffs, B dust) and bank.json into `folder`; returns the bank (frames read lazily at the run)."""
    from PIL import Image
    if not frames:
        raise ValueError("Defect Bank (overlay clip): no frames")
    H0, W0 = frames[0].shape[:2]
    w = min(CLIP_WIDTH, W0)
    h = max(1, int(round(H0 * w / float(W0))))
    lums = []
    for fr in frames:
        a = np.asarray(fr, np.float32)
        if (a.shape[0], a.shape[1]) != (h, w):
            a = _resize(np.ascontiguousarray(a), w, h)
        lums.append(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])
    edge = clip_edge_mask(lums)
    keep = np.nonzero(~edge)[0]
    x0, x1 = (int(keep.min()), int(keep.max()) + 1) if len(keep) else (0, w)
    if x1 - x0 < w // 2:                                  # nothing sensible left -- keep the frame whole
        x0, x1, edge = 0, w, np.zeros(w, bool)
    os.makedirs(folder, exist_ok=True)
    files, sums = [], np.zeros(3)
    for i, L in enumerate(lums):
        tr = clip_tracks(L, edge)
        rgb = np.ascontiguousarray(np.stack(tr, axis=-1)[:, x0:x1])   # the edge strip cut off, not left empty
        sums += rgb.reshape(-1, 3).mean(0)
        fn = "c%04d.png" % i
        Image.fromarray((rgb * 255 + 0.5).astype(np.uint8), "RGB").save(os.path.join(folder, fn))
        files.append(fn)
    man = {"kind": BANK_KIND, "version": BANK_VERSION, "scan_width": w, "sprites": [], "gates": [],
           "clip": {"files": files, "width": x1 - x0, "height": h, "edge_columns": int(edge.sum()), "source": str(name),
                    "mean_tracks": [round(float(v / len(lums)), 5) for v in sums]}}
    with open(os.path.join(folder, "bank.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(man, indent=1) + "\n")
    _CACHE.clear()
    return load(folder)


_CLIP_FRAMES = {}


def clip_frame(bank, idx):
    """frame idx of the bank's clip as float (h, w, 3) -- read from disk, a few kept."""
    from PIL import Image
    cl = bank["clip"]
    fn = os.path.join(cl["folder"], cl["files"][idx % len(cl["files"])])
    if fn not in _CLIP_FRAMES:
        if len(_CLIP_FRAMES) > 8:
            _CLIP_FRAMES.clear()
        _CLIP_FRAMES[fn] = np.asarray(Image.open(fn).convert("RGB"), np.float32) / 255.0
    return _CLIP_FRAMES[fn]


def clip_cover(c, H, W):
    """the clip frame over an H x W picture with its aspect kept: scaled until it covers, the middle cut out --
    a portrait clip on a landscape picture keeps its lines thin instead of being stretched three times wider."""
    h, w = c.shape[:2]
    if (h, w) == (H, W):
        return c
    k = max(H / float(h), W / float(w))
    nh, nw = max(H, int(round(h * k))), max(W, int(round(w * k)))
    c = _resize(np.ascontiguousarray(c), nw, nh)
    y0, x0 = (nh - H) // 2, (nw - W) // 2
    return c[y0:y0 + H, x0:x0 + W]


WEAR_BLENDS = ["auto (scratches light, dirt dark)", "light (screen)", "dark (multiply)", "soft light",
               "as found (each defect as harvested)"]          # v1639: the last one for a recipe
WEAR_BANDS = 48            # tramline bands across the width (frequency switches whole bands in and out)
WEAR_BLOCK = 32            # px blocks for the one-frame tracks (scuffs, dust)
WEAR_FADE = 6              # frames a band fades in and out


def _h01(a, b, c):
    """deterministic hash -> [0, 1) for int arrays / ints (numpy, uint64 arithmetic)."""
    a = np.asarray(a, np.uint64); b = np.asarray(b, np.uint64); c = np.asarray(c, np.uint64)
    x = (a * np.uint64(73856093)) ^ (b * np.uint64(19349663)) ^ (c * np.uint64(83492791)) ^ np.uint64(0x9E3779B9)
    x &= np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16); x = (x * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16); x = (x * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    return x.astype(np.float64) / 4294967296.0


def wear_band_weights(W, frame, seed, freq):
    """per column 0..1: which tramline bands are showing at this frame. Each band lives in epochs of 1..4 s (its
    own length and offset); in an epoch it is on with probability freq, fading in and out over WEAR_FADE frames.
    Between band centres the weight is interpolated, so a band has soft edges. freq >= 1: everything (1.0)."""
    if freq >= 1.0:
        return np.ones(W, np.float32)
    k = np.arange(WEAR_BANDS)
    s = int(seed) & 0xFFFFFF
    L = (24 + np.floor(_h01(k, 7, s) * 72)).astype(np.int64)
    off = np.floor(_h01(k, 8, s) * L).astype(np.int64)
    pos = int(frame) + off
    ep, t = pos // L, pos % L
    on = _h01(k * 977 + ep, 9, s) < freq
    env = np.clip(np.minimum(t + 1, L - t) / float(WEAR_FADE), 0.0, 1.0)
    bw = np.where(on, env, 0.0)
    cx = (k + 0.5) * W / float(WEAR_BANDS)
    return np.interp(np.arange(W) + 0.5, cx, bw).astype(np.float32)


def wear_block_mask(H, W, frame, seed, freq, salt):
    """one-frame tracks (scuffs, dust): WEAR_BLOCK px blocks kept with probability freq, new every frame."""
    if freq >= 1.0:
        return None
    by, bx = np.mgrid[0:(H + WEAR_BLOCK - 1) // WEAR_BLOCK, 0:(W + WEAR_BLOCK - 1) // WEAR_BLOCK]
    keep = (_h01(by * 4099 + bx, int(frame) * 31 + salt, int(seed) & 0xFFFFFF) < freq).astype(np.float32)
    return np.repeat(np.repeat(keep, WEAR_BLOCK, 0), WEAR_BLOCK, 1)[:H, :W]


LINE_THIN_WIN = 11         # px: the neighbourhood whose peak a thinned line keeps


def thin_lines(t, width):
    """narrow the running lines of a track (H, W) to `width` of their breadth, keeping each line's peak: the profile
    is raised to p = 1 / width^2 relative to the local peak along the row (a soft line's breadth goes with
    1 / sqrt(p)), so 0.5 halves it, also below a pixel. width >= 1: unchanged."""
    if width >= 1.0:
        return t
    p = 1.0 / max(float(width), 0.05) ** 2
    t = np.clip(t, 0.0, 1.0)                  # a resized clip rings slightly below 0: no NaN from a fractional power
    m = _slide(t, LINE_THIN_WIN, 1, np.maximum)
    out = np.zeros_like(t)
    nz = m > 1e-6
    out[nz] = m[nz] * np.power(t[nz] / m[nz], p)
    return out


def apply_clip(x, bank, amount, seed, frame, lines=1.0, scuffs=1.0, dust=1.0, freq=1.0, strength=1.0,
               blend="auto", line_width=1.0):
    """the clip's frame on the picture. amount = defects, strength = wear_strength (both scale the opacity),
    freq = wear_frequency (share of tramline bands / damage blocks showing). blend: auto = tramlines and scuffs
    light (scratches through to the base), dust dark (dirt on the print); light = all screen; dark = all
    multiply; soft light = all three as a soft-light layer (light marks lift, dark marks press, mid-tones most)."""
    if not bank.get("clip") or amount <= 0.0 or strength <= 0.0 or freq <= 0.0:
        return x
    H, W = x.shape[:2]
    c = clip_cover(clip_frame(bank, int(frame) + int(seed)), H, W)
    a = amount * strength
    tr, sc, du = c[..., 0], c[..., 1], c[..., 2]
    if line_width < 1.0:
        tr = thin_lines(tr, line_width)
    if freq < 1.0:
        tr = tr * wear_band_weights(W, frame, seed, freq)[None, :]
        sc = sc * wear_block_mask(H, W, frame, seed, freq, 1)
        du = du * wear_block_mask(H, W, frame, seed, freq, 2)
    b = str(blend)
    if b.startswith("light"):
        lt = np.clip(a * (lines * tr + scuffs * sc + dust * du), 0.0, 1.0)[..., None]
        return 1.0 - (1.0 - x) * (1.0 - lt)
    if b.startswith("dark"):
        dk = np.clip(a * (lines * tr + scuffs * sc + dust * du), 0.0, 1.0)[..., None]
        return x * (1.0 - dk)
    lt = np.clip(a * (lines * tr + scuffs * sc), 0.0, 1.0)[..., None]
    dk = np.clip(a * dust * du, 0.0, 1.0)[..., None]
    if b.startswith("soft"):
        bb = np.clip(0.5 + 0.5 * lt - 0.5 * dk, 0.0, 1.0)
        return (1.0 - 2.0 * bb) * x * x + 2.0 * bb * x
    x = 1.0 - (1.0 - x) * (1.0 - lt)
    return x * (1.0 - dk)


# ------------------------------------------------------------------------------------------------ apply
def _rng(seed, frame):
    return np.random.RandomState((int(seed) * 1000003 + int(frame) * 7919 + 17) & 0x7FFFFFFF)


def _lay(x, a, y0, x0, alpha_mul):
    H, W = x.shape[:2]
    hh, ww = a.shape[:2]
    ya, yb = max(0, y0), min(H, y0 + hh)
    xa, xb = max(0, x0), min(W, x0 + ww)
    if yb <= ya or xb <= xa:
        return
    piece = a[ya - y0:yb - y0, xa - x0:xb - x0]
    al = piece[..., 3:4] * alpha_mul
    x[ya:yb, xa:xb] = x[ya:yb, xa:xb] * (1.0 - al) + piece[..., :3] * al


def _scratch_rgba(s, light):
    """v1585: a scanned scratch as dark (emulsion) or light (base) line -- its own outline and strength, the tone
    chosen by the light share. Grey on the scan keeps its shape: the alpha carries the line."""
    a = s["rgba"].copy()
    a[..., :3] = 0.92 if light else 0.04
    return a


def _reel(f, iv, seed):
    """v1590: how soiled the reel is at frame f (as reel_level in ph_fx_core): a slow random curve, no rhythm;
    iv = how uneven (0 = 1.0 everywhere). It sets how many specks a frame carries -- nothing fades in place."""
    if iv <= 0.0:
        return 1.0
    def vn(step, salt):
        k = f // step
        u = (f - k * step) / float(step)
        sm = u * u * (3.0 - 2.0 * u)
        a0 = np.random.RandomState((int(seed) * 2654435 + salt * 40503 + k * 9973 + 7) & 0x7FFFFFFF).rand()
        a1 = np.random.RandomState((int(seed) * 2654435 + salt * 40503 + (k + 1) * 9973 + 7) & 0x7FFFFFFF).rand()
        return a0 + (a1 - a0) * sm
    lv = 0.65 * vn(41, 1) + 0.35 * vn(13, 2)
    return 1.0 - iv + iv * min(max((lv - 0.35) / 0.3, 0.0), 1.0)


PROFILE_PREFIX = "profile: "           # v1611: how a measured profile shows in FX Film's defect_bank list
PROFILE_POLARITIES = ("auto", "light", "dark", "mixed")
_PLAY = {}                              # the one profile being played: key -> {"world", "gen", "next"}


def _fp():
    try:
        from . import ph_film_profile as FP
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ph_film_profile as FP
    return FP


def load_profile(path):
    """a profile.json as a bank FX Film plays: no sprites, no gates, the profile."""
    prof = json.loads(open(path, encoding="utf-8").read())
    if prof.get("kind") != _fp().PROFILE_KIND:
        raise ValueError("not a Polyhedron defect profile")
    return {"kind": BANK_KIND, "version": BANK_VERSION, "scan_width": int(prof["source"]["work_width"]),
            "sprites": [], "gates": [], "profile": prof}


def _light_share(choice, layer, mix):
    return {"light": 1.0, "dark": 0.0, "mixed": float(mix)}.get(str(choice), _fp().POLARITY_AUTO[layer])


def profile_world(prof, seed, w, h, polarity=None, mix=0.5, weight=None, freq=1.0, line_width=1.0):
    """the World a profile is played from (FX Film run and pane preview alike) and its key: the same profile, seed
    and settings give the same marks at any size -- the preview shows what the run lays on (v1612)."""
    FP = _fp()
    n = max(int(prof["source"].get("frames", 1)), 1440)
    light = {k: _light_share((polarity or {}).get(k, "auto"), k, mix) for k in FP.LAYERS}
    w8 = {k: float((weight or {}).get(k, 1.0)) for k in FP.LAYERS}
    key = (prof["source"].get("name"), json.dumps(prof.get("draw"), sort_keys=True), int(seed), int(w), int(h), n,
           tuple(sorted(light.items())), tuple(sorted(w8.items())), round(float(freq), 4), round(float(line_width), 4))
    return key, FP.World(prof, n, seed=seed, width=int(w), height=int(h), light=light, weight=w8, freq=freq,
                         line_width=line_width)


PREVIEW_FRAMES = 121
_PREVIEW = {}                           # the last pane preview: key -> PNG bytes


def profile_preview_png(prof, seed, w, h, polarity=None, mix=0.5, weight=None, freq=1.0, line_width=1.0,
                        frames=PREVIEW_FRAMES):
    """v1612: the first `frames` frames of a profile as one PNG for the FX Film pane: a grid of 11 per row, red =
    the marks laid on light, green = the marks laid on dark. -> (png bytes, columns)."""
    import io
    from PIL import Image
    key, world = profile_world(prof, seed, w, h, polarity, mix, weight, freq, line_width)
    key = key + (int(frames),)
    cols = 11
    if key not in _PREVIEW:
        rows = (int(frames) + cols - 1) // cols
        sheet = np.zeros((rows * int(h), cols * int(w), 3), np.uint8)
        for k, (lt, dk) in enumerate(world.layers(0, int(frames), with_veil=False)):
            y, x = (k // cols) * int(h), (k % cols) * int(w)
            sheet[y:y + int(h), x:x + int(w), 0] = (np.clip(lt, 0, 1) * 255 + 0.5).astype(np.uint8)
            sheet[y:y + int(h), x:x + int(w), 1] = (np.clip(dk, 0, 1) * 255 + 0.5).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(sheet).save(buf, "PNG")
        _PREVIEW.clear()
        _PREVIEW[key] = buf.getvalue()
    return _PREVIEW[key], cols


def apply_profile(x, prof, amount, seed, frame, polarity, mix=0.5, weight=None, freq=1.0, line_width=1.0):
    """v1611: the profile drawn as vector damage on one frame (H, W, 3) 0..1: the marks laid on light lift the
    picture (screen), the dark ones press it (multiply). polarity: per layer (lines, scratches, specks_light,
    specks_dark) auto (as the clip) / light / dark / mixed (a share mix of its marks light). The drawing runs in
    order and repeats after max(clip, 1440) frames; it is made at up to 960 px wide and laid on the picture."""
    FP = _fp()
    a = float(amount)
    if a <= 0.0:
        return x
    H, W = x.shape[:2]
    w = min(W, FP.WORK_WIDTH)
    h = max(1, int(round(w * H / float(W))))
    key, world = profile_world(prof, seed, w, h, polarity, mix, weight, freq, line_width)
    n = world.n
    f = int(frame) % n
    ent = _PLAY.get(key)
    if ent is None:
        _PLAY.clear()
        ent = _PLAY[key] = {"world": world, "gen": None, "next": -1}
    if ent["next"] != f:
        ent["gen"] = ent["world"].layers(start=f, with_veil=False)
    lt, dk = next(ent["gen"])
    ent["next"] = f + 1 if f + 1 < n else -1
    if (w, h) != (W, H):
        lt = _resize(np.ascontiguousarray(lt[..., None]), W, H)[..., 0]
        dk = _resize(np.ascontiguousarray(dk[..., None]), W, H)[..., 0]
    lt = np.clip(a * lt, 0.0, 1.0)[..., None]
    dk = np.clip(a * dk, 0.0, 1.0)[..., None]
    return np.clip((1.0 - (1.0 - x) * (1.0 - lt)) * (1.0 - dk), 0.0, 1.0)


def _gate_mod():
    try:
        from . import ph_film_gate as G
    except ImportError:
        import ph_film_gate as G
    return G


def apply(rgb, bank, defects, gate, seed=0, frame=0, loop_frames=0, size=1.0, light=0.2, intermittency=0.0,
          clip_lines=1.0, clip_scuffs=1.0, clip_dust=1.0, wear_frequency=1.0, wear_strength=1.0,
          wear_blend="auto", clip_line_width=1.0, profile_polarity=None, profile_mix=0.5):
    """One frame (H, W, 3) float in [0, 1] with the bank's damage on it. defects 0..1 = up to ~80 specks per frame
    plus up to 6 scratches, gate 0..1 = how strongly the scanned gate is laid on, size = sprite size x (1 = as
    scanned, on the output width). v1590: scanned scratches run along the film -- tiled over the WHOLE height,
    1..5 s, part-way only in their first and last frame, drifting slowly sideways; dust and hair on the film sit
    on one frame each. light = share of light scratches."""
    x = np.asarray(rgb, np.float32).copy()
    H, W = x.shape[:2]
    f = int(frame) % int(loop_frames) if int(loop_frames) > 0 else int(frame)
    rs = _rng(seed, f)
    sp = bank.get("sprites") or []
    specks = [s for s in sp if s["type"] != "scratch"]
    scrs = [s for s in sp if s["type"] == "scratch"]
    if defects > 0.0 and sp:
        scale = W / float(max(bank.get("scan_width", WORK_WIDTH), 1)) * max(0.1, float(size))
        am = min(1.0, 0.6 + 0.6 * defects)
        n = int(round(defects * 80.0 * (0.6 + 0.8 * rs.rand()))) if specks else 0
        iv = float(intermittency)
        if iv > 0.0:
            n = int(round(n * _reel(f, iv, seed)))                         # v1590: dirty and clean stretches
        if specks:
            w = np.array([1.0 / (1.0 + 0.002 * s["area"]) ** 0.25 for s in specks])
            w /= w.sum()
        for _ in range(n):
            s = specks[int(rs.choice(len(specks), p=w))]
            a = np.rot90(s["rgba"], int(rs.randint(4)))
            if rs.rand() < 0.5:
                a = a[:, ::-1]
            k = scale * (0.8 + 0.45 * rs.rand())
            hh, ww = max(1, int(round(a.shape[0] * k))), max(1, int(round(a.shape[1] * k)))
            if hh * ww > 0.25 * H * W:
                continue
            if (hh, ww) != a.shape[:2]:
                a = _resize(np.ascontiguousarray(a), ww, hh)
            y0 = int(rs.randint(-hh // 2, max(1, H - hh // 2)))
            x0 = int(rs.randint(-ww // 2, max(1, W - ww // 2)))
            _lay(x, a, y0, x0, am)
        for j in range(int(math.ceil(defects * 6.0 - 1e-9)) if scrs else 0):
            r0 = np.random.RandomState((int(seed) * 7907 + j * 104729 + 5) & 0x7FFFFFFF)
            L = 24 + int(r0.randint(96))
            ph = int(r0.randint(L))
            e = (f + ph) // L
            t = (f + ph) - e * L
            if iv > 0.0 and np.random.RandomState((int(seed) * 7907 + j * 104729 + e * 15485863 + 13) & 0x7FFFFFFF).rand() < iv * 0.7:
                continue                                                  # this stretch of film has no scratch here
            r = np.random.RandomState((int(seed) * 7907 + j * 104729 + e * 15485863 + 11) & 0x7FFFFFFF)
            life = max(1, int(L * (0.55 + 0.45 * r.rand())))
            if t >= life:
                continue
            s = scrs[int(r.randint(len(scrs)))]
            a = _scratch_rgba(s, r.rand() < float(light))
            if r.rand() < 0.5:
                a = a[::-1, ::-1]
            k = scale * (0.9 + 0.6 * r.rand())
            hh = max(2, int(round(a.shape[0] * k * (1.0 + 1.5 * r.rand()))))
            ww = max(1, int(round(a.shape[1] * k)))
            if (hh, ww) != a.shape[:2]:
                a = _resize(np.ascontiguousarray(a), ww, hh)
            base = r.rand() * W
            drift = (r.rand() * 2.0 - 1.0) * 0.35
            wob = r.rand() * 2.0 - 1.0
            off0 = int(r.randint(hh))
            ys, ye = int(r.randint(H)), max(1, int(r.randint(H)))
            cx = base + drift * t + wob * 1.5 * (t / float(life))
            # the scratch is tiled along the film: frame f shows rows (f*H .. f*H+H) of its length
            strip = a[(np.arange(H) + (f * H + off0)) % hh].copy()
            if t == 0:
                strip[:ys, :, 3] = 0.0                                    # it starts part-way down
            if t == life - 1:
                strip[ye:, :, 3] = 0.0                                    # ... and ends part-way down
            _lay(x, strip, 0, int(round(cx - ww / 2.0)) % max(W, 1), am)
    if bank.get("clip") and defects > 0.0:                # v1592: the overlay clip, frame by frame
        x = apply_clip(x, bank, float(defects), seed, f, clip_lines, clip_scuffs, clip_dust,
                       float(wear_frequency), float(wear_strength), wear_blend, float(clip_line_width))
    if bank.get("profile") and defects > 0.0:             # v1611: a measured profile, drawn
        x = apply_profile(x, bank["profile"], float(defects) * float(wear_strength), seed, f, profile_polarity,
                          profile_mix, {"lines": clip_lines, "scratches": clip_scuffs, "specks_light": clip_dust,
                                        "specks_dark": clip_dust}, float(wear_frequency), float(clip_line_width))
    gs = bank.get("gates") or []
    if gate > 0.0 and gs:
        g = gs[(int(seed) % len(gs))]
        if g.get("made"):                                  # v1649: a window made from numbers, drawn at this size
            return np.clip(_gate_mod().lay(x, g["made"], float(gate), seed, f, loop_frames), 0.0, 1.0)
        gi = g["rgb"]
        jx = int(round((rs.rand() * 2 - 1) * 0.004 * W))
        jy = int(round((rs.rand() * 2 - 1) * 0.004 * H))
        gg = _resize(gi, W, H)
        gg = np.roll(gg, (jy, jx), (0, 1))
        if g["mode"] == "multiply":
            y = x * gg
        else:
            y = 1.0 - (1.0 - x) * (1.0 - gg)
        x = x * (1.0 - gate) + y * gate
    return np.clip(x, 0.0, 1.0)


def preview_sheet(bank, side=1024):
    """A contact sheet of the bank: the sprites on grey (dark ones) and white (light ones), the gates small."""
    sheet = np.full((side, side, 3), 0.5, np.float32)
    if bank.get("clip") and not bank["sprites"]:      # v1592: four frames of the clip, R tramlines G scuffs B dust
        n = len(bank["clip"]["files"])
        for k in range(4):
            c = clip_frame(bank, (k * n) // 4)
            t = _resize(np.ascontiguousarray(c), side // 2 - 8, max(1, int((side // 2 - 8) * c.shape[0] / c.shape[1])))
            yy, xx = 4 + (k // 2) * (side // 2), 4 + (k % 2) * (side // 2)
            hh = min(t.shape[0], side - yy)
            sheet[yy:yy + hh, xx:xx + t.shape[1]] = t[:hh]
        return sheet
    x = y = 4
    row = 0
    for s in bank["sprites"][:400]:
        a = s["rgba"]
        k = min(1.0, 60.0 / max(a.shape[:2]))
        if k < 1.0:
            a = _resize(np.ascontiguousarray(a), max(1, int(a.shape[1] * k)), max(1, int(a.shape[0] * k)))
        h, w = a.shape[:2]
        if x + w > side - 4:
            x, y = 4, y + row + 4
            row = 0
        if y + h > side * 3 // 4:
            break
        al = a[..., 3:4]
        sheet[y:y + h, x:x + w] = sheet[y:y + h, x:x + w] * (1 - al) + a[..., :3] * al
        x += w + 4
        row = max(row, h)
    gx = 4
    for g in bank["gates"][:6]:
        t = _resize(g["rgb"], side // 6 - 8, int((side // 6 - 8) * g["rgb"].shape[0] / g["rgb"].shape[1]))
        h, w = t.shape[:2]
        if side * 3 // 4 + h < side:
            sheet[side * 3 // 4 + 4: side * 3 // 4 + 4 + h, gx:gx + w] = t
        gx += w + 8
    return sheet


def report(bank, saved=""):
    sp = bank["sprites"]
    by = {}
    for s in sp:
        by[s["type"]] = by.get(s["type"], 0) + 1
    lines = ["Polyhedron Defect Bank", "  sprites: %d (%s), cut at %d px scan width" % (
        len(sp), ", ".join("%s %d" % kv for kv in sorted(by.items())) or "none", bank["scan_width"]),
        "  gates: %d (%s)" % (len(bank["gates"]), ", ".join(g["mode"] for g in bank["gates"]) or "none")]
    if bank.get("clip"):
        cl = bank["clip"]
        mt = cl.get("mean_tracks") or [0, 0, 0]
        lines.append("  overlay clip: %d frames at %d x %d, edge strip %d columns cut; mean tramlines %.4f, scuffs %.4f, "
                     "dust %.4f" % (len(cl["files"]), cl["width"], cl["height"], cl.get("edge_columns", 0), mt[0], mt[1], mt[2]))
    if saved:
        lines.append("  saved: %s" % saved)
    return "\n".join(lines)


def folder_path(path):
    """The full path a scan folder name stands for: absolute as given, else under ComfyUI's input directory."""
    p = str(path or "").strip().strip('"')
    if not p:
        return ""
    if not os.path.isabs(p):
        try:
            import folder_paths
            p = os.path.join(folder_paths.get_input_directory(), p)
        except Exception:
            pass
    return os.path.normpath(p)


def resolve_folder(path):
    """A scan folder: absolute, or relative to ComfyUI's input directory. None if it is not a folder."""
    p = folder_path(path)
    return p if p and os.path.isdir(p) else None


def _mod_recipe():
    if __package__:
        import importlib
        return importlib.import_module(".ph_film_recipe", __package__)
    return __import__("ph_film_recipe")


def _mod_colour():
    if __package__:
        import importlib
        return importlib.import_module(".ph_film_colour", __package__)
    return __import__("ph_film_colour")


def _mod_thumbs():
    try:
        from . import ph_film_thumbs as t
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ph_film_thumbs as t
    return t


# ------------------------------------------------------------------------------------------------ node
class ULSDefectBank:
    DESCRIPTION = (
        "Cuts real film damage out of scans and keeps it as a defect bank for FX Film: dust, hair and scratches from "
        "scans of damage on an even ground (each speck with its own outline and soft fringe), frame gates from "
        "scans of the gate (kept whole, blended as multiply or screen). Saved by name to "
        "ComfyUI/user/polyhedron/defect_banks; FX Film lays them on frame by frame (defect_bank, defects, gate). "
        "measure clip -> profile turns an overlay clip into a profile of numbers (ComfyUI/user/polyhedron/"
        "defect_profiles/<name>: profile.json, report.png, report.txt) and draws it back for a side-by-side check. "
        "harvest -> single defects takes the clearest running lines, scratches, hairs, dust, dirt and rub marks out of "
        "scans or an overlay clip, one by one, and keeps each as a small file of numbers (ComfyUI/user/polyhedron/"
        "defects/<name>) -- the stock of a defect library; every defect gets a small running thumbnail. show defects "
        "lays the thumbnails of a set side by side as one clip. library opens the browser in the node: every harvested "
        "defect as a running tile, filtered by kind, set and light or dark; a click puts it into the selection, which "
        "is kept in the workflow and leaves through `bank`.")
    CATEGORY = "Polyhedron/FX"
    FUNCTION = "build"
    RETURN_TYPES = ("DEFECT_BANK", "IMAGE", "STRING")
    RETURN_NAMES = ("bank", "sheet", "report")
    OUTPUT_TOOLTIPS = ("The bank itself, straight into FX Film's `bank` socket (no reload of the node list needed).",
                       "A contact sheet of the bank: the sprites, the gates below.", "What the bank holds.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "kind": (KINDS, {"default": "auto", "tooltip": "auto: a window with a border of another tone is a gate, "
                             "the rest damage on an even ground. specks / gates: force it. overlay clip: a video of damage "
                             "on black, frame by frame (Media Loader) -- filtered and sorted into tramlines, scuffs and "
                             "dust, played frame by frame in FX Film; needs save_as. measure clip -> profile: the clip "
                             "is measured into numbers (tramlines, scratches, specks, veil, flicker, tint) and drawn back "
                             "from them for a side-by-side report -- no pictures kept; the clip comes from image or from "
                             "scan_folder (a video file or a folder of frames); needs save_as. harvest -> single defects: "
                             "the clearest defects of a video file, a picture or a folder of scans, each one drawn back "
                             "from its numbers and shown beside its source; only those that come back well are kept, "
                             "and none twice; needs save_as. On the image input up to 23 pictures are read as scans, "
                             "24 and more as the frames of a clip. show defects: the harvested set named in "
                             "save_as (several with commas, empty = every set) as one clip of running thumbnails, 24 "
                             "frames at 12 a second; what has no thumbnail yet gets one. library: the defects picked in the "
                             "browser below (kept in picks), the other fields are not used."}),
            "threshold": ("FLOAT", {"default": 4.0, "min": 1.5, "max": 20.0, "step": 0.1, "tooltip": "How far a "
                          "patch must stand off the ground to count (x the scan's noise). Lower = more, fainter specks."}),
            "save_as": ("STRING", {"default": "", "tooltip": "A name: the bank is saved to ComfyUI/user/polyhedron/"
                        "defect_banks/<name>/ (never into the pack). Empty = only the sheet."}),
            "scan_folder": ("STRING", {"default": "", "tooltip": "A folder of scans (full path, or relative to "
                            "ComfyUI/input): every picture in it is read on its own, so scans of different sizes "
                            "go together. Used with or instead of the image input. For measure clip -> profile and "
                            "harvest -> single defects also a video file, e.g. film_overlays/my_scratches.mp4."}),
            "colour": (COLOURS, {"default": "keep", "tooltip": "keep = the specks as scanned; neutral = "
                       "every speck grey (black-and-white stock, or scans with a colour cast); drop stains = grey, "
                       "and coloured patches (dye stains, leader marks) are left out."}),
            "picks": ("STRING", {"default": "", "tooltip": "The selection made in the browser (kind library) with how often "
                      "and how strong it comes, kept in the workflow. Filled by the browser. Left empty, the node takes the starter mix "
                      "of the pack's own set polyhedron_starter (defects made from numbers, no scans in it). A wear level from the "
                      "browser (faint ... badly scratched) draws its defects at random from the library by fixed rules."}),
        }, "optional": {
            "image": ("IMAGE", {"tooltip": "One scan or a batch of scans of one size (Media Loader)."}),
        }}

    def build(self, kind, threshold, save_as="", scan_folder="", image=None, colour="keep", picks=""):
        if str(kind).startswith("library"):                # v1628
            return self._library(picks)
        if str(kind).startswith("measure clip"):           # v1606
            return self._profile(save_as, scan_folder, image)
        if kind == PICTURE_KIND:                             # v1695
            return self._profile(save_as, scan_folder, image, picture=True)
        if str(kind).startswith("harvest"):                # v1626
            return self._harvest(save_as, scan_folder, image)
        if str(kind).startswith("show defects"):           # v1627
            return self._show(save_as)
        if str(kind).startswith("overlay clip"):           # v1592
            if image is None:
                raise ValueError("Defect Bank (overlay clip): connect the clip's frames (Media Loader) to image")
            if not str(save_as or "").strip():
                raise ValueError("Defect Bank (overlay clip): give it a name in save_as -- the frames are kept on disk")
            try:
                from . import ph_userdata as _UD
            except ImportError:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                import ph_userdata as _UD
            a = _np(image)
            frames = [a[i] for i in range(a.shape[0])] if a.ndim == 4 else [a]
            folder = os.path.join(_UD.defect_bank_dir(), safe_stem(save_as))
            bank = build_clip(frames, folder, name=save_as)
            txt = report(bank, folder)
            print("[PLS] " + txt.replace("\n", " |"), flush=True)
            import torch
            return (bank, torch.from_numpy(preview_sheet(bank))[None], txt)
        scans, names = [], []
        if image is not None:
            a = _np(image)
            scans = [a[i] for i in range(a.shape[0])] if a.ndim == 4 else [a]
            names = [""] * len(scans)
        folder = resolve_folder(scan_folder)
        if folder:
            fs = sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.lower().endswith(IMG_EXT))
            scans += fs
            names += fs
        if not scans:
            full = folder_path(scan_folder)
            raise ValueError("Defect Bank: no scans -- connect an image or name a scan_folder (%s)" % (
                "folder not found: %s" % full if full else "scan_folder is empty"))
        bank = build(scans, names=names, kind=kind, threshold=float(threshold),
                     colour=colour if colour in COLOURS else "keep")
        saved = ""
        if str(save_as or "").strip():
            try:
                from . import ph_userdata as _UD
            except ImportError:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                import ph_userdata as _UD
            saved = save(bank, os.path.join(_UD.defect_bank_dir(), safe_stem(save_as)))
        txt = report(bank, saved)
        print("[PLS] " + txt.replace("\n", " |"), flush=True)
        import torch
        return (bank, torch.from_numpy(preview_sheet(bank))[None], txt)


    def _harvest(self, save_as, scan_folder, image):
        try:
            from . import ph_userdata as _UD
            from . import ph_film_pieces as _PC
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import ph_userdata as _UD
            import ph_film_pieces as _PC
        name = str(save_as or "").strip()
        if not name:
            raise ValueError("Defect Bank (harvest): give the set a name in save_as")
        if image is not None:
            a = _np(image)
            fr = [a[i] for i in range(a.shape[0])] if a.ndim == 4 else [a]
            src = {"frames": fr, "clip": len(fr) >= HARVEST_CLIP}
        else:
            full = folder_path(scan_folder)
            if not full or not os.path.exists(full):
                raise ValueError("Defect Bank (harvest): name a video file, a picture or a folder of scans in scan_folder, "
                                 "or connect image (%s)" % ("not found: %s" % full if full else "scan_folder is empty"))
            src = full
        stem = safe_stem(name)
        say = lambda m: print("[PLS] Defect harvest %s: %s" % (stem, m), flush=True)
        kept, sheet, txt = _PC.harvest(src, stem, os.path.join(_UD.defect_library_dir(), stem), say=say)
        try:                                                   # v1627: the set stands without them, show defects draws what is missing
            _mod_thumbs().ensure(os.path.join(_UD.defect_library_dir(), stem), say=say)
        except Exception as e:
            say("the thumbnails were not finished (%s)" % e)
        print("[PLS] " + txt.replace("\n", " |"), flush=True)
        bank = {"kind": BANK_KIND, "version": BANK_VERSION, "scan_width": WORK_WIDTH, "sprites": [], "gates": [],
                "pieces": [_PC.clean(p, stem) for p in kept]}
        import torch
        return (bank, torch.from_numpy(np.ascontiguousarray(sheet, dtype=np.float32))[None], txt)

    def _library(self, picks):
        """v1628: the defects picked in the browser -> a bank of them, their running sheet, a report."""
        try:
            from . import ph_film_library as _LB
            from . import ph_film_pieces as _PC
            from . import ph_film_recipe as _RC
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import ph_film_library as _LB
            import ph_film_pieces as _PC
            import ph_film_recipe as _RC
        rec = _RC.parse(picks)                                 # v1629: the selection with its numbers
        # v1636/v1641: picks; nothing picked: wear level or starter mix; v1645: a wear level made fresh at run time
        found, missing, how = _RC.pieces_of(rec, say=lambda t: print("[PLS] Defect Bank: " + t, flush=True))
        starter = how == "starter"
        if not found and not missing:
            raise ValueError("Defect Bank (library): nothing is picked yet -- click defects in the browser of this node. "
                             + ("Sets there: %s" % ", ".join(_LB.sets()) if _LB.sets() else
                                "The library is empty: harvest a set first (kind harvest -> single defects)"))
        if not found:
            raise ValueError("Defect Bank (library): none of the %d picked defects is in the library any more" % len(missing))
        ps = [p for _, p in found]
        # v1646: marks made fresh are many (three times a library draw) -- the sheet shows a fair sample of them
        fr, shown = _mod_thumbs().running_sheet([(f, [p]) for f, p in found], "made fresh" if how == "fresh" else "picked",
                                                **({"limit": FRESH_SHEET} if how == "fresh" else {}))
        lines = ["Polyhedron film defects -- " + ("nothing picked: the starter mix of %s (pick in the browser to choose)" % _LB.STARTER
                                                   if starter else ("wear level '%s', drawn at random from %s (seed %d)" % (
                                                       rec["level"], ", ".join(rec["sets"]) if rec.get("sets") else "the whole library", rec["seed"])
                                                       if how == "level" else ("wear level '%s', made new from numbers at run time (seed %d) -- no set of the library is used"
                                                                               % (rec["level"], rec["seed"]) if how == "fresh" else "picked from the library"))),
                 "  %d defects (%s)" % (len(ps), ", ".join(
            "%s %d" % (k, sum(p["type"] == k for p in ps)) for k in _PC.TYPES if any(p["type"] == k for p in ps)))]
        if missing:
            lines.append("  not in the library any more: %d (%s%s)" % (len(missing), ", ".join(missing[:4]), " ..." if len(missing) > 4 else ""))
        if shown < len(ps):
            lines.append("  on the sheet: %d of %d" % (shown, len(ps)))
        bank = {"pieces": ps, "recipe": {"name": "", "kinds": rec["kinds"], "text": str(picks or "")}}   # v1691: text -- what a Film Composer reads
        if rec.get("play"):                                    # v1677: which group plays, and what the generator leaves out
            bank["recipe"]["play"], bank["recipe"]["off"] = rec["play"], list(rec.get("off") or [])
            n_p, n_on = len(rec["picks"]), len(_RC.picks_on(rec))
            lines.insert(1, "  plays: " + {"both": "the generator and %d picked defect(s) of the library together, kind by kind" % n_on,
                                           "made": "the generator alone" + (" (%d picked defect(s) stay in the recipe, not played)" % n_p if n_p else ""),
                                           "picked": "%d picked defect(s) of the library alone (the generator is switched off)" % n_on}[rec["play"]]
                         + (" -- %d picked one(s) switched off" % (n_p - n_on) if n_p > n_on and rec["play"] != "made" else ""))
        if rec.get("shape"):                                   # v1679
            bank["recipe"]["shape"] = dict(rec["shape"])
            lines.append("  shape: " + "; ".join("%s%s%s" % (k, " size x%g" % v["size"] if "size" in v else "", " without " + ", ".join(v["no"]) if v.get("no") else "") for k, v in rec["shape"].items()))
        if how == "fresh" and rec.get("off"):
            bank["recipe"]["off"] = list(rec["off"])
            lines.append("  the generator leaves out: " + ", ".join(rec["off"]) + (" (and the fine dust on every picture)" if "dust" in rec["off"] else ""))
        if how == "fresh":
            bank["recipe"]["scene"] = True                     # v1646: FX Film lays them as on film (bundles, gathering, sizes)
            bank["recipe"]["time"] = rec.get("time", "episodes")   # v1648: and when they come
            lines.append("  laid as on film: most scratches one way, some in bundles, debris gathered, specks many small and few large")
            tmn = bank["recipe"]["time"]
            tmv = _mod_recipe().TIMINGS.get(tmn)
            lines.append("  in time: " + ("evenly over the reel (\"time\": \"even\")" if not tmv else
                                          "wear swells and ebbs along the reel, a running line comes and goes at its place" + (
                                              "" if tmn == "episodes" else " -- timing '%s': it forgets itself after %g pictures, swell %g, a line shows %g and is away %g"
                                              % (tmn, tmv["tau"], tmv["swell"], tmv["on"], tmv["off"]))))
        if how == "fresh":                                     # v1651: light leaks, planned over the reel when it runs
            bank["recipe"]["leak"], bank["recipe"]["leak_tone"] = rec.get("leak", 0.0), rec.get("leak_tone", "auto")
            bank["recipe"]["film"] = rec.get("film", "auto")   # v1662: black and white or colour film
            bank["recipe"]["leak_as"] = rec.get("leak_as", "auto")   # v1666: how the light comes
            bank["recipe"]["floor"] = rec.get("floor", "auto")       # v1668: the fine dust on every picture
            fl_ = _mod_recipe().floor_of(bank["recipe"])
            lines.append("  fine dust on every picture: " + ("none" if not fl_ else "%g light and %g dark marks a picture at the wear level 'heavily worn' (fewer below, more above; "
                                                                 "the dust row steers it), as counted on colour clips" % fl_))
            lines.append("  film: " + {"auto": "by the picture (black and white, or colour)", "colour": "colour", "black and white": "black and white"}[bank["recipe"]["film"]]
                         + " -- on colour film a light leak comes in flashes or as a slow glow, and its colour runs with its strength")
            lines.append("  light leaks: " + ("about %g a minute at damage 1 (%s; how often is set, not measured)" % (
                bank["recipe"]["leak"], "colour by the picture: white on black and white, the burn's run of colours on colour" if bank["recipe"]["leak_tone"] == "auto" else bank["recipe"]["leak_tone"]) if bank["recipe"]["leak"] > 0 else "none"))
        if how == "fresh" and bank["recipe"]["leak_as"] != "auto":   # v1666
            lines.append("  the light comes as: " + {"flashes": "flashes (on either film)", "glow": "a slow glow from the perforation side (on either film)",
                                                      "standing glow": "a standing glow from the perforation side in one colour, always there, sinking slowly now and then (strength and falloff as measured on one clip)"}[bank["recipe"]["leak_as"]])
        if how == "fresh":                                     # v1652: the picture slipping in the window
            bank["recipe"]["slip"] = rec.get("slip", 0.0)
            bank["recipe"]["hops"] = bool(rec.get("hops"))   # v1670
            bank["recipe"]["screen"] = rec.get("screen", "auto")   # v1673
            bank["recipe"]["lamp"] = rec.get("lamp", "auto")       # v1682
            if _RC.screen_much(bank, 1.0) > 0.0:
                lines.append("  shown on a wall and filmed off it: the room's stray light on the picture (blacks lifted and warm), every other picture darker (the shutter's beat), the wall around the window follows the picture -- FX Film's damage scales it")
            bank["recipe"]["cadence"], bank["recipe"]["look"] = rec.get("cadence", "as the clip"), rec.get("look", "")   # v1663
            if bank["recipe"]["look"]:
                lines.insert(1, "  look: '%s' -- it sets the wear level and every switch" % bank["recipe"]["look"])
                tl = _mod_colour().target_line(bank["recipe"]["look"])   # v1664: what the clip behind the look measured
                if tl:
                    lines.insert(2, tl)
            if isinstance(bank["recipe"]["cadence"], (int, float)):
                lines.append("  pictures: %g in 24 frames, each held (FX Film)" % bank["recipe"]["cadence"])
            lines.append("  the picture slips in the window: " + ("about %g times a minute at damage 1 (how often and how far are set, not measured)"
                                                               % bank["recipe"]["slip"] if bank["recipe"]["slip"] > 0 else
                                                               "never -- but the PERFORATION HOPS: away for one or two pictures and back, in busy stretches with calm ones between (as followed on a Super 8 clip); it needs a window with a perforation"
                                                               if bank["recipe"]["hops"] else "never"))
        gates = _RC.gates_of(rec)                              # v1649: the frame window, made from numbers
        if gates:
            lines.append("  frame window (FX Film: gate): " + _gate_mod().describe(gates[0]["made"]))
        elif how == "fresh":
            lines.append("  frame window: none (\"gate\": \"none\")")
        lines.append("as a recipe in FX Film (bank):")
        lines += _RC.describe(bank)
        return self._pieces_out(ps, fr, lines, bank["recipe"], gates)

    @staticmethod
    def _pieces_out(pieces, fr, lines, recipe=None, gates=None):
        import torch
        txt = "\n".join(lines)
        print("[PLS] " + txt.replace("\n", " |"), flush=True)
        bank = {"kind": BANK_KIND, "version": BANK_VERSION, "scan_width": WORK_WIDTH, "sprites": [], "gates": list(gates or []),
                "pieces": pieces}
        if recipe:
            bank["recipe"] = recipe
        out = torch.empty(fr.shape, dtype=torch.float32)       # frame by frame: a sheet is large
        for i in range(len(fr)):
            out[i] = torch.from_numpy(fr[i]).float() / 255.0
        return (bank, out, txt)

    def _show(self, save_as):
        """v1627: harvested sets as one clip of running thumbnails."""
        try:
            from . import ph_userdata as _UD
            from . import ph_film_pieces as _PC
            from . import ph_film_library as _LB
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import ph_userdata as _UD
            import ph_film_pieces as _PC
            import ph_film_library as _LB
        _TH = _mod_thumbs()
        hid = _LB.hidden()
        root = _UD.defect_library_dir()
        have = sorted(n for n in (os.listdir(root) if os.path.isdir(root) else []) if os.path.isdir(os.path.join(root, n)))
        names = [safe_stem(n) for n in str(save_as or "").split(",") if n.strip()] or have
        lost = [n for n in names if n not in have]
        if lost or not names:
            raise ValueError("Defect Bank (show defects): %s -- harvest it first (kind harvest -> single defects). Sets there: %s" % (
                "no set %s" % ", ".join(lost) if lost else "no set yet", ", ".join(have) or "none"))
        sets, lines = [], ["Polyhedron film defects -- running thumbnails"]
        for n in names:
            f = os.path.join(root, n)
            ps = _PC.load_set(f)
            new, old, gone = _TH.ensure(f, ps, say=lambda m, n=n: print("[PLS] Defects %s: %s" % (n, m), flush=True))
            out_ = sum(p["id"] in hid for p in ps)
            ps = [p for p in ps if p["id"] not in hid]         # v1628: hidden in the browser = not shown here either
            sets.append((f, ps))
            lines.append("  %-28s %3d defects (%s); thumbnails drawn %d, there already %d%s" % (n, len(ps), ", ".join(
                "%s %d" % (k, sum(p["type"] == k for p in ps)) for k in _PC.TYPES if any(p["type"] == k for p in ps)), new, old,
                "; hidden %d" % out_ if out_ else ""))
        if not any(ps for _, ps in sets):
            raise ValueError("Defect Bank (show defects): no defects in %s" % ", ".join(names))
        fr, shown = _TH.running_sheet(sets, ", ".join(names))
        total = sum(len(ps) for _, ps in sets)
        lines.append("  on the sheet: %d%s; %d frames at %d a second" % (shown, " of %d (every kind thinned evenly -- one set "
                                                                       "at a time shows all)" % total if shown < total else "", len(fr), _TH.FPS))
        return self._pieces_out([p for _, ps in sets for p in ps], fr, lines)

    def _profile(self, save_as, scan_folder, image, picture=False):
        try:
            from . import ph_userdata as _UD
            from . import ph_film_profile as _FP
        except ImportError:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import ph_userdata as _UD
            import ph_film_profile as _FP
        if not str(save_as or "").strip():
            raise ValueError("Defect Bank (measure clip -> profile): give it a name in save_as")
        if image is not None:
            a = _np(image)
            src = [a[i] for i in range(a.shape[0])] if a.ndim == 4 else [a]
        else:
            full = folder_path(scan_folder)
            if not full or not os.path.exists(full):
                raise ValueError("Defect Bank (measure clip -> profile): connect the clip's frames to image or name a "
                                 "video file / frame folder in scan_folder (%s)" % ("not found: %s" % full if full
                                                                                    else "scan_folder is empty"))
            src = full
        folder = os.path.join(_UD.defect_profile_dir(), safe_stem(save_as))
        if picture:                                          # v1695: the picture is taken away, the plates are measured
            try:
                from . import ph_film_plate as _PL
            except ImportError:
                import ph_film_plate as _PL
            build = _PL.build_profile
        else:
            build = _FP.build_profile
        prof, sheet, txt = build(src, str(save_as).strip(), folder, progress=lambda msg: print(
            "[PLS] Defect profile %s: %s" % (str(save_as).strip(), msg), flush=True))
        txt += "\nFilm Composer: under Film settings, 'measured' lists this clip as '%s' -- it sets the film by these numbers and measures the result against them." % str(save_as).strip()   # v1694
        print("[PLS] " + txt.replace("\n", " |"), flush=True)
        bank = {"kind": BANK_KIND, "version": BANK_VERSION, "scan_width": int(prof["source"]["work_width"]),
                "sprites": [], "gates": [], "profile": prof}
        import torch
        return (bank, torch.from_numpy(np.ascontiguousarray(sheet, dtype=np.float32))[None], txt)


# ------------------------------------------------------------------------------------------------ console
def _load_img(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="ph_film_defects")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build")
    b.add_argument("src")
    b.add_argument("--name", required=True)
    b.add_argument("--out", default="defect_banks")
    b.add_argument("--kind", default="auto", choices=KINDS)
    b.add_argument("--threshold", type=float, default=4.0)
    b.add_argument("--colour", default="keep", choices=COLOURS)
    s = sub.add_parser("show")
    s.add_argument("bank")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        print(report(load(a.bank)))
        return 0
    if a.cmd != "build":
        print(__doc__.split("Console:")[1])
        return 2
    files = [a.src] if os.path.isfile(a.src) else sorted(
        os.path.join(a.src, n) for n in os.listdir(a.src) if n.lower().endswith(IMG_EXT))
    if a.kind.startswith("overlay clip"):                  # v1592: a folder of the clip's frames, in order
        bank = build_clip([_load_img(f_) for f_ in files], os.path.join(a.out, safe_stem(a.name)), name=a.name)
        print(report(bank, os.path.join(a.out, safe_stem(a.name))))
        return 0
    bank = build(files, names=files, kind=a.kind, threshold=a.threshold, colour=a.colour)
    folder = save(bank, os.path.join(a.out, safe_stem(a.name)))
    print(report(bank, folder))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
