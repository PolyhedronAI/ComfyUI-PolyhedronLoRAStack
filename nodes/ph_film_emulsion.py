# -*- coding: utf-8 -*-
"""Polyhedron Film Emulsion (v1569) -- the picture rebuilt from grain, not grain laid over the picture.

On film the grain IS the image: every tone is made of dye clouds, and detail finer than the film resolves
never reaches them. So the order is the physical one:

  1 resolution  the lens + emulsion + print chain blurs first (a Gaussian whose MTF50 is resolution_lpmm,
                measured on the film frame -- the frame size comes from `format`, so the same settings give the
                same look at any pixel size)
  2 dye clouds  the luminance is rebuilt from semi-opaque dye clouds placed at random (an inhomogeneous
                Boolean model after Newson, Delon, Galerne 2017, "Realistic Film Grain Rendering", IPOL): the
                more density a spot needs, the more clouds overlap there. Each cloud lets (1 - grain) of the
                light through, so the expected transmission of n clouds is exp(-grain * m) -- the cloud count m
                is chosen so that the MEAN equals the blurred picture (tone-preserving); the deviation from it
                IS the grain. Clouds are rendered on a finer grid (supersampled), with three radius classes
                (log-normal, size_variation), then the scanner / enlarger aperture (scan_um) and an area
                downsample bring them back to the pixel grid.
  1b light      the blur runs in LINEAR light, so a tiny specular (sweat, a catchlight) spreads into a small bright
                halo as on film instead of fading to grey; `halation` adds the red ring of light that went through
                the film base and came back from its rear surface (total internal reflection beyond the critical
                angle: a ring at r_c = 2 d / sqrt(n^2 - 1), d = base thickness, n = 1.5) -- not a glow
  3 colour      (v1573) the picture IS three dye layers: red, green and blue are each rebuilt from clouds and
                nothing of the smooth picture is added back. The layers draw their clouds from one shared stream;
                every cloud carries all three dyes (placed for the densest layer, each dye at the strength that
                keeps that layer's mean), so the grain is one grain in every colour; colour_grain blends in
                each layer's own clouds (0 = one grain, light and dark; 1 = three independent layers). A scanned
                slide's colour noise is far below its luminance grain (Frank's 1982 reference, 11.12.).

Randomness is a counter hash of the ABSOLUTE fine-grid coordinate, the layer and the seed: the result does
not depend on the tiling, the device or the batch position (frame seeds: `per_frame`). The engine is torch and
runs on ComfyUI's device. `film` 'black and white' rebuilds one silver layer from the luminance. `fit_to_reference`
(E4) measures the reference and sets grain size, grain, colour grain and resolution so the result's grain and
sharpness match it (black / white point stay the grade's job). measure() is the yardstick (E0): fine grain, grain structure, edge hardness, colour
grain, black / white point on a 768-px-wide copy -- and the distance to a reference.

Console:  python ph_film_emulsion.py measure picture.png [reference.png]
          python ph_film_emulsion.py render in.png out.png [preset name] [seed]
"""
import math
import sys

import numpy as np
import torch
import torch.nn.functional as TF

LUMA = (0.2126, 0.7152, 0.0722)
U_MIN = 1.0 / 512.0                         # deepest transmission rendered (the densest black, ~2.7 D)
QMAX_CAP = 96
LAYER_SIZE = 1.3                           # the colour layers' clouds against the luminance clouds

FORMATS = {
    "35 mm (36 x 24)": (36.0, 24.0),
    "half frame (24 x 18)": (24.0, 18.0),
    "6 x 6 (56 x 56)": (56.0, 56.0),
    "6 x 7 (70 x 56)": (70.0, 56.0),
    "4 x 5 inch (120 x 95)": (120.0, 95.0),
    "super 35 (24.9 x 18.7)": (24.89, 18.66),
    "16 mm (10.3 x 7.5)": (10.26, 7.49),
    "super 8 (5.8 x 4.0)": (5.79, 4.01),
}
FORMAT_NAMES = list(FORMATS.keys())
PER_FRAME = ["new grain every frame", "same grain every frame"]
FILMS = ["colour", "black and white"]
FITS = ["off", "fit grain + sharpness"]
# v1573: how the grain meets the picture -- both stay, the looks differ (Frank 11.12.: "die Effekte duerfen
# nebeneinander stehen").
BUILDS = ["three dye layers (the picture is the grain)", "grain on the picture (v1572)",
          "scanned plate (a real grain scan on the picture)"]                   # v1576: the third build
# v1576: what the development does to a stock -- multipliers / additions on the effective settings (after preset and
# profile). Not datasheet numbers: directions as darkroom practice knows them (fine-grain = solvent, softer and
# smaller; high-acutance = crisp grain and edge effects; stand = strong edges, compensating; push = coarser,
# clumpier, steeper; pull = finer, flatter). "contrast" bends the mid tones before the grain (0 and 1 stay).
DEVELOPMENTS = {
    "standard (as the stock)": {},
    "fine-grain developer (softer, smaller grain)": {"grain_um": 0.85, "grain": 0.85, "clumping_add": -0.1,
                                                    "resolution_lpmm": 0.9, "contrast": -0.05},
    "high-acutance developer (crisp grain, edges)": {"grain": 1.1, "clumping_add": 0.05, "acutance_add": 0.35,
                                                    "contrast": 0.05},
    "stand development (strong edges, compensating)": {"grain": 1.1, "acutance_add": 0.6, "contrast": -0.1},
    "push +1 stop": {"grain_um": 1.12, "grain": 1.25, "clumping_add": 0.15, "contrast": 0.12},
    "push +2 stops": {"grain_um": 1.25, "grain": 1.5, "clumping_add": 0.3, "contrast": 0.25},
    "push +3 stops": {"grain_um": 1.4, "grain": 1.8, "clumping_add": 0.45, "contrast": 0.38},
    "pull -1 stop": {"grain_um": 0.95, "grain": 0.85, "contrast": -0.1},
}
DEVELOPMENT_NAMES = list(DEVELOPMENTS.keys())
P_NONE = "none"
PROGRESS_SECONDS = 10.0                    # v1621: a console line at least this often while frames are rendered
GAIN_MAX = 4.0                             # v1619: grain_gain, on top of preset, profile and development
PLATE_STRENGTH = 0.1                       # v1576 scanned plate: grain 0.1 = the plate as it was scanned
PROFILE_FIELDS = ["grain_um", "grain", "size_variation", "clumping", "colour_grain", "scan_um", "film"]
BASE_UM = 130.0                            # film base thickness (acetate / polyester 35 mm), micrometres
BASE_N = 1.5                               # its refractive index
P_CUSTOM = "custom (your settings)"

# The widgets after `image`, in order (the WIDGET_ORDER baseline holds this line).
WIDGET_ORDER = ["preset", "format", "grain_um", "grain", "size_variation", "colour_grain", "resolution_lpmm",
                "scan_um", "per_frame", "loop_frames", "seed", "halation", "film", "fit_to_reference", "build",
                "clumping", "development", "acutance", "grain_profile", "grain_gain"]   # v1619: grain_gain; v1570: 3 appended; v1573: build; v1575: clumping; v1576: 3
PRESET_FIELDS = ["format", "grain_um", "grain", "size_variation", "colour_grain", "resolution_lpmm", "scan_um",
                 "halation", "film", "clumping"]

DEFAULTS = {"format": FORMAT_NAMES[0], "grain_um": 4.3, "grain": 0.08, "size_variation": 0.4, "colour_grain": 0.08,
            "resolution_lpmm": 11.0, "scan_um": 10.0, "per_frame": PER_FRAME[0], "loop_frames": 0, "seed": 0,
            "halation": 0.0, "film": FILMS[0], "fit_to_reference": FITS[0], "build": BUILDS[0], "clumping": 0.0,
            "development": DEVELOPMENT_NAMES[0], "acutance": 0.0, "grain_profile": P_NONE, "grain_gain": 1.0}

# Look presets. The first is MATCHED by measurement to Frank's 1982 stadium reference (fine grain, grain
# structure, edge hardness, colour grain; v1570 from Frank's v1569 field run + a full-size sandbox render -- the
# fit_to_reference variant of workflow 01 r2 settles it); the others are steps from it
# (finer / coarser stock, smaller frames), not datasheet claims.
PRESETS = {
    "slide 400 - 1982 press print (matched)": dict(format="35 mm (36 x 24)", grain_um=3.8, grain=0.11,
                                                    size_variation=0.4, colour_grain=0.055, resolution_lpmm=17.0,
                                                    scan_um=8.0, halation=0.3, film="colour", clumping=0.0),
    "slide 100 - clean": dict(format="35 mm (36 x 24)", grain_um=3.0, grain=0.05, size_variation=0.35,
                              colour_grain=0.05, resolution_lpmm=30.0, scan_um=8.0, halation=0.2, film="colour", clumping=0.0),
    "slide 1600 - pushed": dict(format="35 mm (36 x 24)", grain_um=6.5, grain=0.14, size_variation=0.5,
                                colour_grain=0.05, resolution_lpmm=9.0, scan_um=12.0, halation=0.4, film="colour", clumping=0.0),
    "medium format 6 x 6 - slide 100": dict(format="6 x 6 (56 x 56)", grain_um=3.0, grain=0.05,
                                            size_variation=0.35, colour_grain=0.05, resolution_lpmm=35.0,
                                            scan_um=8.0, halation=0.2, film="colour", clumping=0.0),
    # v1573: the motion-picture stocks after Frank's 16 mm field run (11.12.): 25 lp/mm on a 10.3 mm frame is VHS
    # (~260 line pairs) and 4.3 um clouds sit under one pixel there -- the grain now forms visible clumps
    "16 mm reversal": dict(format="16 mm (10.3 x 7.5)", grain_um=8.0, grain=0.06, size_variation=0.4,
                           colour_grain=0.08, resolution_lpmm=45.0, scan_um=8.0, halation=0.3, film="colour", clumping=0.0),
    "super 8 home movie": dict(format="super 8 (5.8 x 4.0)", grain_um=9.0, grain=0.07, size_variation=0.45,
                               colour_grain=0.1, resolution_lpmm=35.0, scan_um=8.0, halation=0.35, film="colour", clumping=0.0),
    "B&W 400 - press": dict(format="35 mm (36 x 24)", grain_um=5.0, grain=0.12, size_variation=0.5,
                            colour_grain=0.0, resolution_lpmm=14.0, scan_um=9.0, halation=0.15, film="black and white", clumping=0.0),
    "B&W 100 - fine": dict(format="35 mm (36 x 24)", grain_um=3.0, grain=0.06, size_variation=0.35,
                           colour_grain=0.0, resolution_lpmm=35.0, scan_um=7.0, halation=0.1, film="black and white", clumping=0.0),
    # v1577: film stocks after their DATASHEETS -- the grain strength calibrated so rms_granularity() (net density 1.0,
    # 48 um circular aperture, the microdensitometer reading) gives the published diffuse rms granularity x 1000:
    # Kodak F-4017 (Tri-X 17), T-Max 100 8 / 400 10 / P3200 18, Double-X 14 (Kodak datasheet), Agfa Pan/APX 100 9,
    # Kodachrome 64 10, Ektachrome 100 11, Velvia 50 9, Provia 100F 9 (Vitale 2007 table / Fuji), Provia 400F 13.
    # Cloud size (grain_um) per speed class and the resolution of the chain are ours, not datasheet values.
    # v1583: the six clumped stocks re-calibrated after the v1582 parent fix (they had been fitted on capped parents):
    # Tri-X 0.0071 -> 0.0059, P3200 0.0024 -> 0.0026, Double-X 0.0065 -> 0.0044, APX 100 0.0102 -> 0.0066,
    # Kodachrome 64 0.011 -> 0.008, Provia 400F 0.0201 -> 0.0097 (mean of seeds 3 / 29 / 57 within 1 %).
    'Kodak Tri-X 400 (B&W, datasheet rms 17)': dict(format='35 mm (36 x 24)', grain_um=4.5, grain=0.0059, size_variation=0.5, colour_grain=0.0, resolution_lpmm=30.0, scan_um=6.0, halation=0.1, film='black and white', clumping=0.15),
    'Kodak T-Max 100 (B&W, rms 8)': dict(format='35 mm (36 x 24)', grain_um=2.6, grain=0.0101, size_variation=0.3, colour_grain=0.0, resolution_lpmm=45.0, scan_um=6.0, halation=0.1, film='black and white', clumping=0.0),
    'Kodak T-Max 400 (B&W, rms 10)': dict(format='35 mm (36 x 24)', grain_um=3.4, grain=0.0101, size_variation=0.3, colour_grain=0.0, resolution_lpmm=35.0, scan_um=6.0, halation=0.1, film='black and white', clumping=0.0),
    'Kodak T-Max P3200 (B&W, rms 18)': dict(format='35 mm (36 x 24)', grain_um=5.5, grain=0.0026, size_variation=0.45, colour_grain=0.0, resolution_lpmm=22.0, scan_um=6.0, halation=0.1, film='black and white', clumping=0.3),
    'Kodak Double-X 5222 (B&W cine, rms 14)': dict(format='super 35 (24.9 x 18.7)', grain_um=4.2, grain=0.0044, size_variation=0.5, colour_grain=0.0, resolution_lpmm=28.0, scan_um=6.0, halation=0.1, film='black and white', clumping=0.15),
    'Agfa APX 100 (B&W, rms 9)': dict(format='35 mm (36 x 24)', grain_um=2.8, grain=0.0066, size_variation=0.45, colour_grain=0.0, resolution_lpmm=40.0, scan_um=6.0, halation=0.1, film='black and white', clumping=0.05),
    'Kodachrome 64 (slide, rms 10)': dict(format='35 mm (36 x 24)', grain_um=3.0, grain=0.008, size_variation=0.4, colour_grain=0.05, resolution_lpmm=40.0, scan_um=6.0, halation=0.15, film='colour', clumping=0.05),
    'Kodak Ektachrome 100 (slide, rms 11)': dict(format='35 mm (36 x 24)', grain_um=3.1, grain=0.011, size_variation=0.4, colour_grain=0.06, resolution_lpmm=38.0, scan_um=6.0, halation=0.25, film='colour', clumping=0.0),
    'Fuji Velvia 50 (slide, rms 9)': dict(format='35 mm (36 x 24)', grain_um=2.6, grain=0.013, size_variation=0.35, colour_grain=0.05, resolution_lpmm=45.0, scan_um=6.0, halation=0.2, film='colour', clumping=0.0),
    'Fuji Provia 100F (slide, rms 9)': dict(format='35 mm (36 x 24)', grain_um=2.6, grain=0.013, size_variation=0.35, colour_grain=0.05, resolution_lpmm=42.0, scan_um=6.0, halation=0.2, film='colour', clumping=0.0),
    'Fuji Provia 400F (slide, rms 13)': dict(format='35 mm (36 x 24)', grain_um=3.6, grain=0.0097, size_variation=0.4, colour_grain=0.07, resolution_lpmm=32.0, scan_um=6.0, halation=0.25, film='colour', clumping=0.05),
    # v1676: the home movie stock. Kodachrome 40 Type A 7268 (Super 8 cartridges, 1975-2005): diffuse rms granularity 9
    # (the Super 8 film database's datasheet entry) -- the emulsion of the Kodachrome 64 row on the Super 8 frame,
    # its grain calibrated to 9 (mean of seeds 3 / 29 / 57). The resolution of the chain (camera lens, film) is ours.
    'Kodachrome 40 super 8 (reversal, rms 9)': dict(format='super 8 (5.8 x 4.0)', grain_um=3.0, grain=0.0064, size_variation=0.4, colour_grain=0.05, resolution_lpmm=50.0, scan_um=6.0, halation=0.15, film='colour', clumping=0.05),
}
PRESET_NAMES = [P_CUSTOM] + list(PRESETS.keys())


def settings_for(preset, widgets):
    st = dict(DEFAULTS)
    st.update({k: v for k, v in (widgets or {}).items() if k in DEFAULTS})
    rec = PRESETS.get(preset)
    if rec:
        st.update(rec)
    if st["format"] not in FORMATS:
        st["format"] = FORMAT_NAMES[0]
    if st["per_frame"] not in PER_FRAME:
        st["per_frame"] = PER_FRAME[0]
    if st["film"] not in FILMS:
        st["film"] = FILMS[0]
    if st["fit_to_reference"] not in FITS:
        st["fit_to_reference"] = FITS[0]
    if st["build"] not in BUILDS:
        st["build"] = BUILDS[0]
    if st["development"] not in DEVELOPMENTS:
        st["development"] = DEVELOPMENT_NAMES[0]
    st["grain_profile"] = str(st.get("grain_profile") or P_NONE)
    try:
        st["grain_gain"] = float(min(max(float(st.get("grain_gain", 1.0)), 0.0), GAIN_MAX))
    except (TypeError, ValueError):
        st["grain_gain"] = 1.0
    for k, lo, hi in (("grain_um", 0.5, 40.0), ("grain", 0.0, 0.6), ("size_variation", 0.0, 1.0),
                      ("colour_grain", 0.0, 1.0), ("resolution_lpmm", 0.0, 400.0), ("scan_um", 0.0, 100.0),
                      ("halation", 0.0, 1.0), ("clumping", 0.0, 1.0), ("acutance", 0.0, 1.0)):
        st[k] = float(min(max(float(st[k]), lo), hi))
    st["loop_frames"] = int(min(max(int(st["loop_frames"]), 0), 4096))
    st["seed"] = int(st["seed"]) & 0x7FFFFFFF
    return st


def apply_profile(st, fit):
    """v1576: a grain profile's fitted values take the grain fields (over the preset's)."""
    out = dict(st)
    for k in PROFILE_FIELDS:
        if k in fit:
            out[k] = fit[k] if k == "film" else float(fit[k])
    return out


def apply_gain(st, log=None):
    """v1619: grain_gain on the effective strength -- after preset, profile and development (a profile takes the
    `grain` field, so with one the strength could only be moved through the development, contrast and size with it)."""
    g = float(st.get("grain_gain", 1.0))
    if g == 1.0:
        return st
    out = dict(st)
    # the rendered grain goes with the root of `grain` (measured: grain x1.5 -> x1.23 on the picture), so the gain
    # is squared -- 1.5 is half as strong again on the picture
    out["grain"] = float(min(max(float(st["grain"]) * g * g, 0.0), 0.6))
    if log is not None:
        log.append("  grain_gain x%.2f: grain %.4f -> %.4f" % (g, float(st["grain"]), out["grain"]))
    return out


def apply_development(st):
    """v1576: the development on the effective settings -> new settings (+ '_contrast')."""
    d = DEVELOPMENTS.get(st.get("development"), {})
    out = dict(st)
    for k in ("grain_um", "grain", "resolution_lpmm"):
        if k in d:
            out[k] = float(st[k]) * d[k]
    out["clumping"] = float(min(max(float(st["clumping"]) + d.get("clumping_add", 0.0), 0.0), 1.0))
    out["acutance"] = float(min(max(float(st["acutance"]) + d.get("acutance_add", 0.0), 0.0), 1.0))
    out["grain_um"] = float(min(max(out["grain_um"], 0.5), 40.0))
    out["grain"] = float(min(max(out["grain"], 0.0), 0.6))
    out["_contrast"] = float(d.get("contrast", 0.0))
    return out


def tone_and_edges(m, st, ppm):
    """v1576: development contrast (mid tones bent, 0 and 1 stay) and acutance (the adjacency effect: developer
    exhausted next to dense areas, fresh next to thin ones -- a dark / light seam about 0.06 mm wide)."""
    c = float(st.get("_contrast", 0.0))
    if c != 0.0:
        m = (m + c * (m - 0.5) * 4.0 * m * (1.0 - m)).clamp(0.0, 1.0)
    a = float(st.get("acutance", 0.0))
    if a > 0.0:
        sig = max(0.6, 0.06 * ppm)
        b = blur(m.permute(2, 0, 1)[None], sig)[0].permute(1, 2, 0)
        m = (m + 1.5 * a * (m - b)).clamp(0.0, 1.0)
    return m


def px_per_mm(H, W, fmt):
    """Pixels per millimetre of film: the picture inside the frame (long side on long side), the tighter fit."""
    fl, fs = FORMATS.get(fmt, FORMATS[FORMAT_NAMES[0]])
    fl, fs = max(fl, fs), min(fl, fs)
    return max(max(H, W) / fl, min(H, W) / fs)


# ------------------------------------------------------------------------------------------------ randomness
_M32 = 0xFFFFFFFF


def _mix(x):
    x = x & _M32
    x = (x ^ (x >> 16)) * 0x7FEB352D & _M32
    x = (x ^ (x >> 15)) * 0x846CA68B & _M32
    return x ^ (x >> 16)


def _uniform(gy, gx, stream, seed):
    """Uniform [0, 1) from absolute integer coordinates, a stream and the seed (int64 tensors, device-stable)."""
    h = _mix(gx + _mix(gy + _mix(torch.as_tensor(stream * 0x9E3779B1 + seed, dtype=torch.int64, device=gy.device))))
    return (h >> 8).to(torch.float32) * (1.0 / 16777216.0)


POISSON_NORMAL = 8.0                       # above this mean a rounded normal stands in (same mean / variance)


def _poisson(mean, u, u2=None):
    """Poisson counts: inverse CDF of u for small means; above POISSON_NORMAL a rounded normal from (u, u2)
    (Box-Muller) -- the counts there are many, their shape normal, and the loop stays short."""
    small = mean.clamp(max=POISSON_NORMAL)
    mmax = float(small.max().item()) if small.numel() else 0.0
    qmax = int(min(QMAX_CAP, math.ceil(mmax + 5.0 * math.sqrt(mmax) + 3.0)))
    term = torch.exp(-small)
    cdf = term.clone()
    count = (u > cdf).to(torch.float32)
    for k in range(1, qmax + 1):
        term = term * small / k
        cdf = cdf + term
        count = count + (u > cdf).to(torch.float32)
    if u2 is not None and float(mean.max().item()) > POISSON_NORMAL:
        z = torch.sqrt(-2.0 * torch.log(u.clamp_min(1e-7))) * torch.cos(6.283185307179586 * u2)
        big = torch.clamp(torch.round(mean + torch.sqrt(mean) * z), min=0.0)
        count = torch.where(mean > POISSON_NORMAL, big, count)
    return count


# ------------------------------------------------------------------------------------------------ filters
def _gauss_kernel(sigma, device):
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def blur(x, sigma):
    """Separable Gaussian on (N, C, H, W), reflected borders; sigma <= 0.05 is the identity."""
    if sigma <= 0.05:
        return x
    k, r = _gauss_kernel(float(sigma), x.device)
    C = x.shape[1]
    r = min(r, x.shape[2] - 1, x.shape[3] - 1)
    if r < 1:
        return x
    k, _ = (k[k.numel() // 2 - r:k.numel() // 2 + r + 1], r)
    k = k / k.sum()
    x = TF.pad(x, (r, r, 0, 0), mode="reflect")
    x = TF.conv2d(x, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    x = TF.pad(x, (0, 0, r, r), mode="reflect")
    return TF.conv2d(x, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


def _disk(r, device):
    R = max(0, int(math.floor(r)))
    yy, xx = torch.meshgrid(torch.arange(-R, R + 1, device=device, dtype=torch.float32),
                            torch.arange(-R, R + 1, device=device, dtype=torch.float32), indexing="ij")
    k = ((yy * yy + xx * xx) <= r * r + 1e-6).to(torch.float32)
    if k.sum() < 1:
        k[R, R] = 1.0
    return k


def _classes(r_hr, size_variation):
    """Three log-normal radius classes (equal weights) with the mean radius r_hr."""
    if size_variation <= 0.0:
        return [(r_hr, 1.0)]
    sl = math.sqrt(math.log(1.0 + size_variation * size_variation))
    return [(r_hr * math.exp(sl * z - 0.5 * sl * sl), 1.0 / 3.0) for z in (-1.2247449, 0.0, 1.2247449)]


# v1575 clumping: how the clusters grow with `clumping` (0..1). k daughters per parent, spread radius against the
# mean cloud radius. 0 -> Poisson (no clusters).
CLUMP_K_MAX = 60.0                         # v1576: 24 -> 60 and 2 -> 6 -- at 0.26 px clouds (35 mm on 2.5 K, Frank's
CLUMP_R_GAIN = 6.0                         # field run PH_100805) clusters of 3 x r stayed under a pixel: no clumps seen


def clump_shape(clump):
    c = float(min(max(clump, 0.0), 1.0))
    return 1.0 + CLUMP_K_MAX * c ** 1.5, 1.0 + CLUMP_R_GAIN * c


def _cluster(cls, r_mean_hr, clump, alpha, dev, n_tab=96):
    """The cluster kernels and the exact coverage integral I(a) on the fine grid (see render_layer)."""
    k_d, rg = clump_shape(clump)
    Rf = max(1.0, r_mean_hr * rg)
    h = _disk(Rf, dev)
    h = h / h.sum()
    Rc = h.shape[0] // 2
    rmax = max(kk.shape[0] // 2 for _, _, kk in cls)
    big = Rc + rmax
    p = torch.zeros((2 * big + 1, 2 * big + 1), device=dev, dtype=torch.float32)
    hp = TF.pad(h.view(1, 1, *h.shape), (rmax, rmax, rmax, rmax))
    for _, w, kk in cls:
        R = kk.shape[0] // 2
        q = TF.conv2d(TF.pad(hp, (R, R, R, R)), kk.view(1, 1, *kk.shape))[0, 0]
        o = (q.shape[0] - p.shape[0]) // 2
        p = p + w * q[o:o + p.shape[0], o:o + p.shape[1]]
    a_tab = torch.linspace(0.0, float(alpha), n_tab, device=dev)
    I_tab = (1.0 - torch.exp(-a_tab.view(-1, 1) * k_d * p.view(1, -1))).sum(dim=1)
    return {"k": k_d, "Rc": Rc, "h": h, "a_tab": a_tab, "I_tab": I_tab, "I_alpha": float(I_tab[-1].item()),
            "p1": float(p.sum().item()), "p2": float((p * p).sum().item())}


def _clump_var_ratio(cls, cl, scan_hr, S, dev):
    """Variance of the clustered grain over the Poisson grain AFTER the aperture A (scan Gaussian, S x S average):
    shot noise with response f_i = A * disk_i -- Poisson: lambda k sum_i w_i sum f_i^2; Neyman-Scott: lambda_p
    [k sum_i w_i sum f_i^2 + k^2 sum (sum_i w_i h * f_i)^2]  ->  1 + k sum(sum_i w_i h*f_i)^2 / sum_i w_i sum f_i^2."""
    S = int(max(1, S))
    box = torch.full((S, S), 1.0 / (S * S), device=dev)
    num_f = None
    den = 0.0
    for _, w, kk in cls:
        f = kk.view(1, 1, *kk.shape)
        f = TF.conv2d(TF.pad(f, (S, S, S, S)), box.view(1, 1, S, S))
        if scan_hr > 0.05:
            f = blur(TF.pad(f, (int(3 * scan_hr) + 1,) * 4), scan_hr)
        hk = cl["h"]
        R = hk.shape[0] // 2
        hf = TF.conv2d(TF.pad(f, (R, R, R, R)), hk.view(1, 1, *hk.shape))
        den += w * float((f * f).sum())
        if num_f is None:
            num_f = w * hf
        else:
            a, b = num_f.shape[-1], hf.shape[-1]
            if a < b:
                num_f = TF.pad(num_f, ((b - a) // 2,) * 4)
            elif b < a:
                hf = TF.pad(hf, ((a - b) // 2,) * 4)
            num_f = num_f + w * hf
    return 1.0 + cl["k"] * float((num_f * num_f).sum()) / max(den, 1e-12)


def _inv_table(xs, ys, y):
    """Monotonic table ys(xs) inverted at y (linear between the rows)."""
    i = torch.searchsorted(ys.contiguous(), y.contiguous().clamp(float(ys[0]), float(ys[-1]))).clamp(1, ys.numel() - 1)
    y0, y1, x0, x1 = ys[i - 1], ys[i], xs[i - 1], xs[i]
    return x0 + (x1 - x0) * ((y - y0) / (y1 - y0).clamp_min(1e-12))


# ------------------------------------------------------------------------------------------------ the layer
def render_layer(u, r_px, alpha, size_variation, scan_px, seed, stream, S=None, band_px=16_000_000, dyes=None,
                 clump=0.0, _edge=True):
    """One dye layer: (H, W) transmission u in [0, 1] (1 = clear) -> (H, W) transmission made of dye clouds.
    E[out] == u (before the clamp at U_MIN); the deviation is the grain. Tiled in row bands with a halo; the
    hash runs on absolute fine-grid coordinates, so the tiling does not show.
    v1573 `dyes` (H, W, C): the clouds are placed for u (the densest layer) and every cloud carries all C dyes
    at the strength that keeps each layer's mean: a cloud over a point that needs m clouds holds back
    a_c = -ln(dyes_c) / m of layer c (E[(1 - a_c)^N] = exp(-m a_c) = dyes_c). Returns (H, W, C): one grain,
    every colour made of it.
    v1575 `clump` (0..1): the clouds come in clusters (a Neyman-Scott process: parents, k daughters spread
    uniformly within Rc). The mean stays exact: for a cluster process E[T] = exp(-lambda_p * I(alpha)) with
    I(a) = sum_y (1 - exp(-a k p(y))), p(y) = the chance that one daughter of a parent at y covers the point
    (the spread disk convolved with the cloud disks) -- so lambda_p = -ln(u) / I(alpha), and each dye layer
    holds back the a_c with I(a_c) = I(alpha) ln(dye_c) / ln(u) (inverted from a table). clump 0 = the Poisson
    clouds of v1574, bit for bit."""
    H, W = int(u.shape[0]), int(u.shape[1])
    dev = u.device
    if alpha <= 0.0:
        return u if dyes is None else dyes
    if S is None:
        S = int(min(8, max(1, math.ceil(1.25 / max(r_px, 1e-3)))))
    cls = [(r * 1.0, w, _disk(r, dev)) for r, w in _classes(r_px * S, size_variation)]
    a_mean = sum(w * float(k.sum().item()) for _, w, k in cls)
    scan_hr = scan_px * S
    rmax = max(k.shape[0] // 2 for _, _, k in cls)
    cl = None
    if float(clump) > 0.0:
        # v1575: clumping changes the STRUCTURE, `grain` stays the strength -- clusters raise the variance, so each
        # cloud holds back less. v1576: the variance AS THE PIXEL SEES IT (scan blur + the supersample average):
        # Frank's field run PH_100805 (0.26 px clouds, S 5) measured +77 % at clump 0.7 with the bare-cloud formula
        cl = _cluster(cls, r_px * S, float(clump), float(alpha), dev)
        alpha = float(alpha) / math.sqrt(_clump_var_ratio(cls, cl, scan_hr, S, dev))
        cl = _cluster(cls, r_px * S, float(clump), alpha, dev)
    halo = int(math.ceil((rmax + (cl["Rc"] if cl else 0) + 3.0 * scan_hr + 2.0) / S)) + 1
    if cl is not None and _edge:
        # v1575: clouds also beyond the picture's edge (the edge continued outwards) -- without them a rim as wide
        # as a cluster lacks the clouds from outside and comes out lighter (measured: +0.005 mean at clump 1)
        e = min(halo, 4 * max(H, W))
        up = TF.pad(u.view(1, 1, H, W), (e, e, e, e), mode="replicate")[0, 0]
        dp = None if dyes is None else TF.pad(dyes.permute(2, 0, 1)[None], (e, e, e, e), mode="replicate")[0].permute(1, 2, 0).contiguous()
        o = render_layer(up, r_px, alpha, size_variation, scan_px, seed, stream, S, band_px, dp, clump, False)
        return o[e:e + H, e:e + W].contiguous()
    log_t = math.log(1.0 - alpha)
    band = max(8, int(band_px // max(W * S * S * (1 if dyes is None else int(dyes.shape[-1])), 1)))
    out = torch.empty_like(u) if dyes is None else torch.empty_like(dyes)
    for y0 in range(0, H, band):
        y1 = min(H, y0 + band)
        a0, a1 = max(0, y0 - halo), min(H, y1 + halo)
        ut = u[a0:a1].clamp(U_MIN, 1.0)
        m = -torch.log(ut) / alpha                                          # clouds over a point, expected
        lam = (m / a_mean).repeat_interleave(S, 0).repeat_interleave(S, 1)   # centres per fine pixel
        hh, ww = lam.shape
        gy = (torch.arange(hh, device=dev, dtype=torch.int64) + a0 * S).view(-1, 1).expand(hh, ww)
        gx = torch.arange(ww, device=dev, dtype=torch.int64).view(1, -1).expand(hh, ww)
        N = torch.zeros((1, 1, hh, ww), device=dev, dtype=torch.float32)
        if cl is not None:                                                  # v1575: clouds in clusters
            lam_p = (-torch.log(ut) / cl["I_alpha"]).repeat_interleave(S, 0).repeat_interleave(S, 1)
            # v1582: the parents get their second uniform too. Without it _poisson capped every mean above
            # POISSON_NORMAL (8) at the inverse CDF of 8 -- a fine datasheet stock (Double-X grain 0.0065, clump 0.15)
            # needs ~100 parents per fine pixel in the shadows, got ~8, and a low-key frame came out grey
            # (Frank's noir run 12.12.: mean 29 -> 164, std 43 -> 6). Means <= 8 keep their counts bit for bit.
            par = _poisson(lam_p, _uniform(gy, gx, stream * 8 + 7, seed ^ 0x5A5A5A5),
                           _uniform(gy, gx, stream * 8 + 7, seed ^ 0x3C3C3C3))
            Rc = cl["Rc"]
            spread = TF.conv2d(TF.pad(par.view(1, 1, hh, ww), (Rc, Rc, Rc, Rc)), cl["h"].view(1, 1, *cl["h"].shape))
            lam = spread[0, 0] * cl["k"]                                     # daughter centres per fine pixel
        for ci, (_, w, k) in enumerate(cls):
            c = _poisson(lam * w, _uniform(gy, gx, stream * 8 + ci, seed), _uniform(gy, gx, stream * 8 + ci + 4, seed))
            R = k.shape[0] // 2
            N = N + TF.conv2d(TF.pad(c.view(1, 1, hh, ww), (R, R, R, R)), k.view(1, 1, *k.shape))
        if dyes is None:
            T = torch.exp(N * log_t)
            T = blur(T, scan_hr)
            T = TF.avg_pool2d(T, S)[0, 0]
            out[y0:y1] = T[y0 - a0:y0 - a0 + (y1 - y0)]
            continue
        dt = dyes[a0:a1].clamp(U_MIN, 1.0)
        if cl is None:
            a = (-torch.log(dt) / m.clamp_min(1e-6)[..., None]).clamp(0.0, alpha)      # per layer, <= alpha
        else:                                                               # v1575: I(a_c) = I(alpha) ln(d_c) / ln(u)
            frac = (torch.log(dt) / torch.log(ut).clamp(max=-1e-6)[..., None]).clamp(0.0, 1.0)
            a = _inv_table(cl["a_tab"], cl["I_tab"], frac * cl["I_alpha"])
        la = torch.log1p(-a).permute(2, 0, 1)[None]
        la = la.repeat_interleave(S, 2).repeat_interleave(S, 3)
        T = torch.exp(N * la)                                                     # (1, C, hh, ww)
        T = blur(T, scan_hr)
        T = TF.avg_pool2d(T, S)[0].permute(1, 2, 0)
        out[y0:y1] = T[y0 - a0:y0 - a0 + (y1 - y0)]
    return out


def to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp_min(0.0) + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-12) ** (1.0 / 2.4) - 0.055)


def fresnel(theta, n=BASE_N):
    """Unpolarised reflectance from inside the base (index n) to air at angle theta; 1 beyond the critical angle."""
    st = n * torch.sin(theta)
    tir = st >= 1.0
    ct = torch.sqrt((1.0 - st * st).clamp_min(0.0))
    ci = torch.cos(theta)
    rs = ((n * ci - ct) / (n * ci + ct).clamp_min(1e-9)) ** 2
    rp = ((n * ct - ci) / (n * ct + ci).clamp_min(1e-9)) ** 2
    return torch.where(tir, torch.ones_like(theta), 0.5 * (rs + rp))


def halation_kernel(px_per_um, device, max_side=65):
    """The halation point spread on a grid of `px_per_um` pixels per micrometre: R(theta) / (1 + (r / 2d)^2)^2 with
    tan(theta) = r / 2d -- a ring at the critical radius, faint inside, falling off outside. Sum 1."""
    rmax_um = 4.0 * 2.0 * BASE_UM / math.sqrt(BASE_N * BASE_N - 1.0)
    R = max(2, min(max_side // 2, int(math.ceil(rmax_um * px_per_um))))
    yy, xx = torch.meshgrid(torch.arange(-R, R + 1, device=device, dtype=torch.float32),
                            torch.arange(-R, R + 1, device=device, dtype=torch.float32), indexing="ij")
    r_um = torch.sqrt(yy * yy + xx * xx) / px_per_um
    t = r_um / (2.0 * BASE_UM)
    k = fresnel(torch.atan(t)) / (1.0 + t * t) ** 2
    k = torch.where(r_um <= rmax_um, k, torch.zeros_like(k))
    return k / k.sum()


def halation_light(lin, ppm, amount):
    """(1, 3, H, W) linear light -> the halation it adds (same shape). The bright part (above 0.5 linear) spreads
    through the ring; red strongest, a little green, almost no blue (the red layer sits next to the base)."""
    if amount <= 0.0:
        return torch.zeros_like(lin)
    H, W = lin.shape[2], lin.shape[3]
    L = (lin[:, 0] * LUMA[0] + lin[:, 1] * LUMA[1] + lin[:, 2] * LUMA[2])[:, None]
    bright = (L - 0.5).clamp_min(0.0)
    r_c_px = 2.0 * BASE_UM / math.sqrt(BASE_N * BASE_N - 1.0) / 1000.0 * ppm
    f = max(1, int(math.floor(r_c_px / 8.0)))               # work at a scale where the ring is ~8 px
    small = TF.avg_pool2d(bright, f, ceil_mode=True) if f > 1 else bright
    k = halation_kernel(ppm / 1000.0 / f, lin.device)
    R = k.shape[0] // 2
    pad = min(R, small.shape[2] - 1, small.shape[3] - 1)
    sm = TF.pad(small, (pad, pad, pad, pad), mode="reflect") if pad > 0 else small
    sm = TF.pad(sm, (R - pad, R - pad, R - pad, R - pad))
    ring = TF.conv2d(sm, k.view(1, 1, *k.shape))
    if f > 1:
        ring = TF.interpolate(ring, size=(H, W), mode="bilinear", align_corners=False)
    tint = torch.tensor([1.0, 0.28, 0.05], device=lin.device).view(1, 3, 1, 1)
    return ring * tint * (2.0 * amount)


def emulsion_frame(img, st, seed, device=None):
    """(H, W, 3) float picture in [0, 1] -> the same picture on film (torch, on `device`)."""
    dev = device or img.device
    x = img.to(dev, torch.float32)[..., :3]
    H, W = int(x.shape[0]), int(x.shape[1])
    ppm = px_per_mm(H, W, st["format"])
    lin = to_linear(x).permute(2, 0, 1)[None]
    res = float(st["resolution_lpmm"])
    if res > 0.0:
        lin = blur(lin, 0.5887 / (math.pi * res) * ppm)      # in linear light: speculars spread, they do not grey
    lin = lin + halation_light(lin, ppm, float(st["halation"]))
    m = to_srgb(lin[0].permute(1, 2, 0))
    bw = st["film"] == FILMS[1]
    if bw:
        m = (m[..., 0] * LUMA[0] + m[..., 1] * LUMA[1] + m[..., 2] * LUMA[2])[..., None].repeat(1, 1, 3)
    m = tone_and_edges(m, st, ppm)
    if float(st["grain"]) <= 0.0:
        return m
    if st.get("build") == BUILDS[2]:
        return scanned_plate(m, st, seed, ppm, bw)
    r_px = float(st["grain_um"]) / 1000.0 * ppm
    cl = float(st.get("clumping", 0.0))
    scan_px = float(st["scan_um"]) / 1000.0 * ppm
    if bw:
        L = m[..., 0] * LUMA[0] + m[..., 1] * LUMA[1] + m[..., 2] * LUMA[2]
        vL = render_layer(L, r_px, float(st["grain"]), float(st["size_variation"]), scan_px, seed, 0, clump=cl)
        return vL.clamp(0.0, 1.0)[..., None].repeat(1, 1, 3)
    # v1573: the picture IS the three dye layers -- each colour is rebuilt from its own clouds and nothing of the
    # smooth picture is added back (up to v1572 the output was picture + luminance deviation: an overlay in
    # structure, the colour never came from grain; Frank's field run 11.12.). The layers share their cloud
    # draws except where colour_grain lets a layer draw on its own.
    cg = float(st["colour_grain"])
    if st.get("build") == BUILDS[1]:                     # v1572: luminance deviation on the picture + colour mix
        L = m[..., 0] * LUMA[0] + m[..., 1] * LUMA[1] + m[..., 2] * LUMA[2]
        vL = render_layer(L, r_px, float(st["grain"]), float(st["size_variation"]), scan_px, seed, 0, clump=cl)
        out = m + (vL - L)[..., None]
        if cg > 0.0:
            for c in range(3):
                vc = render_layer(m[..., c].contiguous(), r_px * LAYER_SIZE, float(st["grain"]),
                                  float(st["size_variation"]), scan_px, seed, 1 + c, clump=cl)
                out[..., c] = out[..., c] + cg * (vc - m[..., c])
        return out.clamp(0.0, 1.0)
    mc = m.clamp(U_MIN, 1.0).contiguous()
    drive = mc.min(dim=-1).values.contiguous()                 # the densest layer sets how many clouds
    out = render_layer(drive, r_px, float(st["grain"]), float(st["size_variation"]), scan_px, seed, 0, dyes=mc, clump=cl)
    if cg > 0.0:                                               # each layer's own clouds: the colour in the grain
        own = torch.stack([render_layer(mc[..., c].contiguous(), r_px * LAYER_SIZE, float(st["grain"]),
                                        float(st["size_variation"]), scan_px, seed, 1 + c, clump=cl) for c in range(3)], -1)
        out = (1.0 - cg) * out + cg * own
    return out.clamp(0.0, 1.0)


def _gp():
    try:
        from . import ph_grain_profile as G
    except ImportError:
        import os as _os
        sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
        import ph_grain_profile as G
    return G


def plate_curve(prof, L):
    """How strong a plate's grain is at brightness L, 1 at the plate's own level: the profile's measured curve, or
    -- for a plate of one level -- 4 L (1 - L) (the film's grain thins out towards clear and towards full density)."""
    cv = (prof or {}).get("curve") if prof else None
    if cv and len(cv.get("level", [])) >= 2:
        lv = torch.tensor(cv["level"], dtype=torch.float32, device=L.device)
        sd = torch.tensor(cv["sd"], dtype=torch.float32, device=L.device)
        ref = float(np.interp(float(prof.get("ref_level", 0.5)), cv["level"], cv["sd"]))
        i = torch.searchsorted(lv, L.clamp(float(lv[0]), float(lv[-1])).contiguous()).clamp(1, lv.numel() - 1)
        w = (L - lv[i - 1]) / (lv[i] - lv[i - 1]).clamp_min(1e-6)
        return (sd[i - 1] + (sd[i] - sd[i - 1]) * w.clamp(0, 1)) / max(ref, 1e-6)
    lv0 = float((prof or {}).get("ref_level", 0.5))
    return (4.0 * L * (1.0 - L)) / max(4.0 * lv0 * (1.0 - lv0), 1e-3)


def scanned_plate(m, st, seed, ppm, bw):
    """v1576 third build: a real grain scan (or a profile's synthetic plate) laid on the softened picture -- new
    placement every frame, at the film's scale, as strong as the grain curve says. grain 0.1 = as scanned."""
    G = _gp()
    H, W = int(m.shape[0]), int(m.shape[1])
    plate = st.get("_plate")
    prof = st.get("_profile")
    if plate is not None:
        ph, pw = int(plate.shape[-3]), int(plate.shape[-2])
        g = G.plate_grain(plate, (H, W), px_per_mm(ph, pw, st["format"]), ppm, seed, bw)
    elif prof is not None:
        g = G.synth(prof, H, W, ppm, seed, match_scale=True)[0]
        if bw:
            g = G.luma(g)[..., None].repeat(1, 1, 3)
    else:
        return m
    g = g.to(m.device, m.dtype)
    c = float(st.get("clumping", 0.0))
    if c > 0.0:                                          # neighbouring specks merge into clumps, strength kept
        sd0 = float(g.std())
        gb = blur(g.permute(2, 0, 1)[None], 1.2 * (1.0 + 2.0 * c))[0].permute(1, 2, 0)
        g = (1.0 - c) * g + c * gb * (sd0 / max(float(gb.std()), 1e-9))
        g = g * (sd0 / max(float(g.std()), 1e-9))
    L = m[..., 0] * LUMA[0] + m[..., 1] * LUMA[1] + m[..., 2] * LUMA[2]
    k = float(st["grain"]) / PLATE_STRENGTH
    return (m + g * (k * plate_curve(prof, L))[..., None]).clamp(0.0, 1.0)


def frame_seed(st, i):
    if st["per_frame"] == PER_FRAME[1]:
        return st["seed"]
    n = int(st["loop_frames"])
    f = i % n if n > 0 else i
    return (st["seed"] + f * 1000003) & 0x7FFFFFFF


# ------------------------------------------------------------------------------------------------ E0 yardstick
MEASURE_KEYS = [("fine_grain", "fine grain"), ("structure", "grain structure (band / fine)"),
                ("edge_hardness", "edge hardness"), ("colour_grain", "colour grain"),
                ("black_point", "black point"), ("white_point", "white point")]


def measure(img, width=768):
    """The yardstick on a `width`-px-wide copy of (H, W, 3) [0, 1]: fine grain and band grain in the flattest
    quarter (std, 8-bit units), their ratio (fine grain < 1, coarse texture > 1), edge hardness (99.5 % of
    the Sobel magnitude), colour grain (fine Oklab a/b std, x1000), black / white point (1 % / 99 % luma)."""
    # v1571: always on the CPU -- the Sobel kernels below are CPU tensors, and fit_to hands in GPU renders
    # (field run PH_154129: "Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor)").
    x = torch.as_tensor(np.asarray(img) if not torch.is_tensor(img) else img).detach().to("cpu", torch.float32)[..., :3]
    H, W = int(x.shape[0]), int(x.shape[1])
    h = max(8, int(round(H * width / max(W, 1))))
    t = TF.interpolate(x.permute(2, 0, 1)[None], size=(h, width), mode="area")[0]
    L = (t[0] * LUMA[0] + t[1] * LUMA[1] + t[2] * LUMA[2])[None, None]
    b1, b3, b4 = blur(L, 1.0), blur(L, 3.0), blur(L, 4.0)
    hp, bp = (L - b1)[0, 0], (b1 - b3)[0, 0]
    sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
    sy = sx.transpose(2, 3)
    g = torch.hypot(TF.conv2d(TF.pad(b4, (1, 1, 1, 1), mode="reflect"), sx),
                    TF.conv2d(TF.pad(b4, (1, 1, 1, 1), mode="reflect"), sy))[0, 0]
    flat = g < torch.quantile(g.flatten(), 0.25)
    G = torch.hypot(TF.conv2d(TF.pad(L, (1, 1, 1, 1), mode="reflect"), sx),
                    TF.conv2d(TF.pad(L, (1, 1, 1, 1), mode="reflect"), sy))[0, 0]
    lin = torch.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4)
    l_ = (0.4122214708 * lin[0] + 0.5363325363 * lin[1] + 0.0514459929 * lin[2]).clamp_min(0) ** (1 / 3)
    m_ = (0.2119034982 * lin[0] + 0.6806995451 * lin[1] + 0.1073969566 * lin[2]).clamp_min(0) ** (1 / 3)
    s_ = (0.0883024619 * lin[0] + 0.2817188376 * lin[1] + 0.6299787005 * lin[2]).clamp_min(0) ** (1 / 3)
    oa = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    ob = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    ab = torch.stack([oa, ob])[None]
    abhp = (ab - blur(ab, 1.0))[0]
    fine = float(hp[flat].std() * 255.0)
    band = float(bp[flat].std() * 255.0)
    Lf = L.flatten()
    return {"fine_grain": fine, "structure": band / max(fine, 1e-6),
            "edge_hardness": float(torch.quantile(G.flatten(), 0.995)),
            "colour_grain": float(abhp[:, flat].std() * 1000.0),
            "black_point": float(torch.quantile(Lf, 0.01) * 255.0),
            "white_point": float(torch.quantile(Lf, 0.99) * 255.0)}


RMS_PPM = 400.0                            # v1577: px per mm for the datasheet yardstick (2.5 um per px)
RMS_SIDE = 512


def rms_granularity(st, seed=3, side=RMS_SIDE):
    """v1577: the datasheet number of a stock -- diffuse rms granularity x 1000, as a microdensitometer reads it: a
    flat patch at net density 1.0 (transmission 0.1) rendered on the film's own scale (no scan, no picture blur),
    read through a circular 48-micrometre aperture (mean transmission -> density), the std of that density."""
    r_px = float(st["grain_um"]) / 1000.0 * RMS_PPM
    u = torch.full((side, side), 0.1)
    T = render_layer(u, r_px, float(st["grain"]), float(st["size_variation"]), 0.0, seed, 0,
                     clump=float(st.get("clumping", 0.0)))
    R = 0.024 * RMS_PPM                                     # 48 um diameter
    k = _disk(R, T.device)
    k = k / k.sum()
    Ta = TF.conv2d(T[None, None], k.view(1, 1, *k.shape))[0, 0]
    D = -torch.log10(Ta.clamp_min(1e-6))
    return float(D.std()) * 1000.0


def measure_text(meas, ref=None):
    lines = []
    for k, name in MEASURE_KEYS:
        if ref is None:
            lines.append("  %-30s %7.2f" % (name, meas[k]))
        else:
            lines.append("  %-30s %7.2f   reference %7.2f   (x %.2f)" % (name, meas[k], ref[k],
                                                                         meas[k] / max(abs(ref[k]), 1e-6)))
    return "\n".join(lines)


FIT_KEYS = ("fine_grain", "structure", "edge_hardness", "colour_grain")
FIT_ROUNDS = 5                             # v1572: 3 -> 5 (each round one full-size render)


def fit_error(meas, ref, bw=False):
    keys = FIT_KEYS[:3] if bw else FIT_KEYS
    return sum(abs(math.log(max(meas[k], 1e-6) / max(ref[k], 1e-6))) for k in keys) / len(keys)


def fit_to(img, ref_meas, st, seed, device, rounds=FIT_ROUNDS, proxy_width=0):
    """E4: grain, grain size, colour grain and resolution so the result's yardstick matches the reference's.
    Renders at FULL size by default (proxy_width 0): the yardstick looks at a 768-px copy, and grain rendered small
    is not grain rendered big and then reduced -- a 768-px proxy fitted to error 0.045 measured 0.165 at full size
    (sandbox 11.12.). proxy_width > 0 renders a reduced copy (tests only).
    Multiplicative steps from the measured ratios (fine grain ~ sqrt(grain), structure ~ cloud size, edge
    hardness ~ resolution, colour grain ~ colour_grain); the best round wins. Returns (settings, log lines)."""
    x = img.to(device, torch.float32)[..., :3]
    H, W = int(x.shape[0]), int(x.shape[1])
    if proxy_width and W > proxy_width:
        h = max(8, int(round(H * proxy_width / W)))
        x = TF.interpolate(x.permute(2, 0, 1)[None], size=(h, proxy_width), mode="area")[0].permute(1, 2, 0)
    bw = st["film"] == FILMS[1]
    cur = dict(st)
    if cur["resolution_lpmm"] <= 0.0:
        cur["resolution_lpmm"] = 40.0
    best, log = None, []
    for r in range(rounds + 1):
        m = measure(emulsion_frame(x, cur, seed, device), width=min(768, int(x.shape[1])))
        err = fit_error(m, ref_meas, bw)
        log.append("    round %d: grain_um %.2f, grain %.3f, colour_grain %.3f, resolution %.1f -> error %.3f"
                   % (r, cur["grain_um"], cur["grain"], cur["colour_grain"], cur["resolution_lpmm"], err))
        if best is None or err < best[0]:
            best = (err, dict(cur))
        if r == rounds:
            break
        cl = lambda v, lo=0.6, hi=1.7: min(max(v, lo), hi)
        cur["grain"] = min(max(cur["grain"] * cl((ref_meas["fine_grain"] / max(m["fine_grain"], 1e-6)) ** 2,
                                                 0.5, 2.0), 0.005), 0.6)
        # v1572 tried a squared cloud-size step: on the guard's case no better than this linear one (0.077 vs
        # 0.071) -- measured, so it stayed out; what helped is FIT_ROUNDS 5 (and starting from the matched preset)
        cur["grain_um"] = min(max(cur["grain_um"] * cl(ref_meas["structure"] / max(m["structure"], 1e-6)), 0.5), 40.0)
        cur["resolution_lpmm"] = min(max(cur["resolution_lpmm"] * cl(ref_meas["edge_hardness"] /
                                                                     max(m["edge_hardness"], 1e-6)), 3.0), 400.0)
        if not bw and cur["colour_grain"] > 0.0:
            cur["colour_grain"] = min(max(cur["colour_grain"] * cl(ref_meas["colour_grain"] /
                                                                   max(m["colour_grain"], 1e-6)), 0.0), 1.0)
        elif not bw:
            cur["colour_grain"] = 0.05
    return best[1], log


# ------------------------------------------------------------------------------------------------ the node
def _device():
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _f(key, lo, hi, step, tip):
    return ("FLOAT", {"default": DEFAULTS[key], "min": lo, "max": hi, "step": step, "tooltip": tip})


class ULSFilmEmulsion:
    DESCRIPTION = (
        "The picture rebuilt from film grain -- not grain laid over it. First the film's resolution blurs what "
        "the film could not hold, then the tones are rebuilt from dye clouds placed at random (the more density, "
        "the more clouds overlap); the mean tone stays, the clouds ARE the grain. The frame size (format) sets "
        "how big the grain is against the picture, so the look holds at any pixel size. A preset sets the whole "
        "stock (format, grain, resolution, scan); the fields jump to it and grey out, 'custom' frees them. "
        "Connect a reference to read in the report how far the result is from it (fine grain, grain "
        "structure, edge hardness, colour grain, black / white point). Put it after the grade (Filter / LUT).")
    CATEGORY = "Polyhedron/FX"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    OUTPUT_TOOLTIPS = ("The picture on film.", "Settings, measurements of the result (and of the reference).")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "A picture or a batch (a clip); the output keeps the size."}),
                "preset": (PRESET_NAMES, {"default": PRESET_NAMES[1], "tooltip": "A whole stock in one: format, "
                           "grain size, grain, size variation, colour grain, resolution, scan. The fields jump to it "
                           "and grey out; 'custom' frees them."}),
                "format": (FORMAT_NAMES, {"default": DEFAULTS["format"], "tooltip": "The film frame the picture "
                           "was shot on. The smaller the frame, the bigger the grain and the softer the picture "
                           "against the whole image."}),
                "grain_um": _f("grain_um", 0.5, 40.0, 0.1, "Mean radius of one dye cloud on the film in "
                               "micrometres (fine slide film ~3, a 400 film ~4-5, pushed ~6-8)."),
                "grain": _f("grain", 0.0, 0.6, 0.005, "How much light one dye cloud holds back. Higher = fewer, "
                            "denser clouds = more visible grain; the mean tone stays. 0 = no grain (only the "
                            "resolution)."),
                "size_variation": _f("size_variation", 0.0, 1.0, 0.01, "Spread of the cloud sizes (0 = all "
                                     "alike, 0.4 = natural mix)."),
                "colour_grain": _f("colour_grain", 0.0, 1.0, 0.01, "Colour in the grain: each dye "
                                   "layer's own clouds blended in (0 = one grain carrying all three dyes, light and "
                                   "dark; 1 = three independent layers, strong colour noise). Scanned slides sit low "
                                   "(~0.1)."),
                "resolution_lpmm": _f("resolution_lpmm", 0.0, 400.0, 0.5, "What lens, film and print resolve: "
                                      "line pairs per mm on the film at half contrast. 10-15 = a 1980s press "
                                      "print, 30-50 = a sharp slide, 0 = off."),
                "scan_um": _f("scan_um", 0.0, 100.0, 0.5, "Softness of the scanner / enlarger that reads the "
                              "clouds, in micrometres on the film."),
                "per_frame": (PER_FRAME, {"default": DEFAULTS["per_frame"], "tooltip": "Film: new clouds on every "
                              "frame (the grain lives). 'same' = one grain for the whole clip."}),
                "loop_frames": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 1, "tooltip": "The grain "
                                "repeats after this many frames (frame N equals frame 0). A still becomes this many "
                                "frames. 0 = one frame per input frame, free-running."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1, "step": 1, "control_after_generate": "fixed",
                                 "tooltip": "Which clouds. The same seed gives the same grain."}),
                "halation": _f("halation", 0.0, 1.0, 0.01, "The red ring around bright lights: light that went "
                               "through the film base and came back from its rear (not a glow -- it stands off the "
                               "light by about a third of a millimetre on the film). 0 = off."),
                "film": (FILMS, {"default": DEFAULTS["film"], "tooltip": "colour = three dye layers; black and "
                         "white = one silver layer rebuilt from the luminance (the output is grey)."}),
                "fit_to_reference": (FITS, {"default": DEFAULTS["fit_to_reference"], "tooltip": "With a reference "
                                     "connected: measure it and set grain, grain size, colour grain and resolution so "
                                     "the result's grain and sharpness match it (six test renders at full size "
                                     "before the real one). The found values stand in the report -- take them into 'custom' to keep "
                                     "them. Black / white point stay the grade's (Filter / LUT)."}),
                "build": (BUILDS, {"default": DEFAULTS["build"], "tooltip": "How the grain meets the picture. "
                          "'three dye layers': red, green and blue are each rebuilt from dye clouds -- the picture "
                          "IS the grain, colour included. 'grain on the picture': the softened picture stays and "
                          "the grain's light-and-dark deviation is laid on it (the older look: finer, calmer, "
                          "closer to an overlay)."}),
                "clumping": _f("clumping", 0.0, 1.0, 0.01, "From fine grain to big grain clumps: the dye clouds "
                               "come in clusters (0 = each cloud on its own, fine and even; 1 = large clumps of "
                               "overlapping clouds, as a coarse or pushed film). Changes the structure, not the "
                               "strength -- `grain` stays the strength; the mean tone stays."),
                "development": (DEVELOPMENT_NAMES, {"default": DEVELOPMENT_NAMES[0], "tooltip": "How the film was "
                                "developed -- works on top of the preset / profile / your settings: fine-grain = "
                                "softer and smaller grain; high-acutance = crisp grain and edge seams; stand = strong "
                                "edges, flatter; push = coarser, clumpier, steeper mid tones (+1..+3 stops); pull = "
                                "finer, flatter. The report lists the values it rendered with."}),
                "acutance": _f("acutance", 0.0, 1.0, 0.01, "The adjacency effect of the developer: a fine dark / "
                               "light seam along edges (developer used up next to dense areas, fresh next to thin "
                               "ones), about 0.06 mm on the film. 0 = off."),
                "grain_profile": (cls._profile_names(), {"default": P_NONE, "tooltip": "A grain profile saved by "
                                  "Grain Extract (ComfyUI/user/polyhedron/grain_profiles): its grain takes the grain "
                                  "fields (size, strength, clumps, colour, scan) -- fitted once, the fields show the "
                                  "values (a black-and-white profile makes the film black and white). With 'scanned "
                                  "plate' its synthetic plate is laid on instead. A profile connected "
                                  "to the 'profile' input wins. Reload the node list after saving a new one. Your own: drop a grain scan, an "
                                  "analogue photo or a short film scan on the node (or use its import button) -- it must show the WHOLE film "
                                  "frame of `format` (a crop reads as far coarser grain)."}),
                "grain_gain": _f("grain_gain", 0.0, GAIN_MAX, 0.05, "Grain strength on top: multiplies "
                                 "it after the preset, the grain profile and the development have set it. 1 = as "
                                 "they say, 1.5 = half as strong again on the picture, 0 = no grain. The way to make the grain of "
                                 "a preset or profile stronger or weaker without changing its size, its clumps or "
                                 "the contrast -- `grain` itself is taken over by a preset or profile."),
            },
            "optional": {
                "reference": ("IMAGE", {"tooltip": "Optional: a picture whose look you want (e.g. a real film "
                              "photo). The report measures both side by side."}),
                "profile": ("GRAIN_PROFILE", {"tooltip": "Optional: a grain profile straight from Grain Extract "
                            "(wins over the grain_profile field)."}),
                "grain_plate": ("IMAGE", {"tooltip": "Optional: a scanned grain plate (Media Loader) for the "
                                "'scanned plate' build -- taken to fill the same film format as the picture, so "
                                "its grain keeps its size. Without it the profile's synthetic plate is used."}),
            },
        }

    @staticmethod
    def _profile_names():
        try:
            try:
                from . import ph_userdata as _UD
            except ImportError:
                import ph_userdata as _UD
            return [P_NONE] + _UD.grain_profile_names()
        except Exception:
            return [P_NONE]

    @classmethod
    def VALIDATE_INPUTS(cls, grain_profile=None, **_):
        return True                                   # a profile saved after the node list was read is still valid

    def apply(self, image, preset, reference=None, profile=None, grain_plate=None, **widgets):
        import time
        st = settings_for(preset, widgets)
        prof_log = []
        prof = None
        if profile is not None:
            prof, ppath = profile, None
        elif st["grain_profile"] != P_NONE:
            try:
                try:
                    from . import ph_userdata as _UD
                except ImportError:
                    import ph_userdata as _UD
                ppath = _UD.grain_profile_path(st["grain_profile"])
                prof = _gp().load(ppath) if ppath else None
                if prof is None:
                    prof_log.append("  grain profile '%s' not found -- the settings as they are" % st["grain_profile"])
            except Exception as e:
                prof_log.append("  grain profile '%s' unreadable: %s" % (st["grain_profile"], e))
                prof = None
        if prof is not None and st["build"] == BUILDS[2]:
            st["_profile"] = prof                       # the plate build takes the spectrum itself -- no fit, no fields
            prof_log.append("  grain profile %s: its synthetic plate (strength %.4f at %.1f px/mm, scaled to this "
                            "picture)" % (prof.get("name", "(connected)"), float(prof["strength"]),
                                          float(prof["source"]["px_per_mm"])))
        elif prof is not None:
            if not isinstance(prof.get("fit"), dict):
                print("[PLS] Film Emulsion: fitting grain profile %s to the film model (once, cached) ..."
                      % prof.get("name", "(connected)"))
            fit = _gp().fitted(prof, ppath, prof_log)
            st = apply_profile(st, fit)
            st["_profile"] = prof
            prof_log.append("  grain profile %s: grain_um %.2f, grain %.3f, clumping %.2f, colour_grain %.3f, "
                            "scan_um %.2f, %s" % (prof.get("name", "(connected)"), st["grain_um"], st["grain"],
                                                  st["clumping"], st["colour_grain"], st["scan_um"], st["film"]))
        if grain_plate is not None:
            st["_plate"] = grain_plate if torch.is_tensor(grain_plate) else torch.as_tensor(np.asarray(grain_plate))
        if st["build"] == BUILDS[2] and grain_plate is None and prof is None:
            prof_log.append("  scanned plate: no grain_plate and no profile -- rendered as 'three dye layers'")
            st["build"] = BUILDS[0]
        st = apply_development(st)
        st = apply_gain(st, prof_log)
        dev = _device()
        fit_log = []
        mr = None
        if reference is not None:
            try:
                mr = measure(reference[0])
            except Exception as e:
                fit_log.append("  reference not measured: %s" % e)
        src0 = image if torch.is_tensor(image) else torch.as_tensor(np.asarray(image))
        if st["fit_to_reference"] == FITS[1] and mr is not None:
            st, fl = fit_to((src0[0] if src0.ndim == 4 else src0), mr, st, st["seed"], dev)
            fit_log = ["  fitted to the reference (use these in 'custom' to keep them):"] + fl + [
                "    -> grain_um %.2f, grain %.3f, colour_grain %.3f, resolution_lpmm %.1f"
                % (st["grain_um"], st["grain"], st["colour_grain"], st["resolution_lpmm"])]
        elif st["fit_to_reference"] == FITS[1]:
            fit_log = ["  fit_to_reference: no reference connected -- the settings as they are"]
        t0 = time.time()
        frames = image if torch.is_tensor(image) else torch.as_tensor(np.asarray(image))
        if frames.ndim == 3:
            frames = frames[None]
        n_in = int(frames.shape[0])
        n = n_in if n_in > 1 else max(int(st["loop_frames"]), 1)
        bar = None
        try:
            from comfy.utils import ProgressBar
            bar = ProgressBar(n)
        except Exception:
            pass
        outs = []
        H0, W0 = int(frames.shape[1]), int(frames.shape[2])
        print("[PLS] Film Emulsion: %d frame(s) of %d x %d on %s -- %s, grain %.4f%s" % (
            n, W0, H0, dev, st["grain_profile"] if st["grain_profile"] != P_NONE else (preset if preset in PRESETS else "custom"),
            float(st["grain"]), ", grain_gain x%.2f" % float(st["grain_gain"]) if float(st["grain_gain"]) != 1.0 else ""))
        last = t0
        for i in range(n):
            src = frames[i if n_in > 1 else 0]
            o = emulsion_frame(src.to(dev, torch.float32), st, frame_seed(st, i), dev)
            if src.shape[-1] > 3:
                o = torch.cat([o, src[..., 3:].to(o.device, o.dtype)], dim=-1)
            outs.append(o.cpu())
            if bar is not None:
                bar.update(1)
            now = time.time()
            if n > 1 and (now - last >= PROGRESS_SECONDS or i + 1 == n):   # v1621: no longer silent on long clips
                last = now
                el = now - t0
                print("[PLS] Film Emulsion: frame %d / %d  (%.0f %%, %.1f s, about %.0f s to go)" % (
                    i + 1, n, 100.0 * (i + 1) / n, el, el / (i + 1) * (n - i - 1)))
        out = torch.stack(outs, 0)
        dt = (time.time() - t0) / max(n, 1)
        H, W = int(out.shape[1]), int(out.shape[2])
        ppm = px_per_mm(H, W, st["format"])
        label = preset if preset in PRESETS else "custom"
        rep = ["Polyhedron Film Emulsion -- %s" % label,
               "  %s: %.1f px per mm of film; dye cloud %.1f um = %.2f px, grain %.3f, size variation %.2f, "
               "colour grain %.2f, clumping %.2f" % (st["format"], ppm, st["grain_um"], st["grain_um"] / 1000.0 * ppm,
                                                      st["grain"], st["size_variation"], st["colour_grain"],
                                                      st["clumping"]),
               "  resolution %.1f lp/mm (blur %.2f px), scan %.1f um (%.2f px); %d frame(s), %s, seed %d"
               % (st["resolution_lpmm"], (0.5887 / (math.pi * st["resolution_lpmm"]) * ppm)
                  if st["resolution_lpmm"] > 0 else 0.0, st["scan_um"], st["scan_um"] / 1000.0 * ppm, n,
                  st["per_frame"], st["seed"]),
               "  halation %.2f, film %s; %.2f s per frame on %s" % (st["halation"], st["film"], dt, dev),
               "  build %s; development %s (contrast %+.2f), acutance %.2f" % (st["build"], st["development"],
                                                                          st.get("_contrast", 0.0), st["acutance"])]
        rep += prof_log + fit_log
        if float(st["grain"]) > 0.0 and st["build"] != BUILDS[2]:
            try:
                rep.append("  datasheet equivalent: diffuse rms granularity %.1f (net density 1.0, 48 um aperture)"
                           % rms_granularity(st))
            except Exception as e:
                rep.append("  rms granularity not measured: %s" % e)
        try:
            mo = measure(out[0])
            rep.append("  measured on frame 0 (768 px wide)%s:" % (" against the reference" if mr else ""))
            rep.append(measure_text(mo, mr))
        except Exception as e:
            rep.append("  measurement failed: %s" % e)
        report = "\n".join(rep)
        print("[PLS] " + report.replace("\n", " |"))
        return (out.to(image.device) if torch.is_tensor(image) else out, report)


# ------------------------------------------------------------------------------------------------ console
def _load(p):
    from PIL import Image
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0)


def _main(argv):
    if len(argv) >= 2 and argv[0] == "measure":
        a = measure(_load(argv[1]))
        r = measure(_load(argv[2])) if len(argv) > 2 else None
        print(argv[1] + (" against " + argv[2] if r else ""))
        print(measure_text(a, r))
        return 0
    if len(argv) >= 3 and argv[0] == "render":
        from PIL import Image
        preset = argv[3] if len(argv) > 3 else PRESET_NAMES[1]
        st = settings_for(preset, {"seed": int(argv[4]) if len(argv) > 4 else 0})
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        o = emulsion_frame(_load(argv[1]).to(dev), st, st["seed"], dev).cpu().numpy()
        Image.fromarray((o * 255.0 + 0.5).astype(np.uint8)).save(argv[2])
        print("written %s (%s)" % (argv[2], preset))
        return 0
    print(__doc__.split("Console:")[1])
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
