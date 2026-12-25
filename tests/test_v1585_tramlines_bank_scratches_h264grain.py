#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1585 -- FX Film tramlines, bank scratches that stay, a colour switch for defect banks, an H.264 grain
save, and a save that never loses its video to the audio encoder.

THE ASK (Frank, 12.12., "go" on v1585 after the noir runs R13/R14): the scratches "look pretty silly" -- every
frame they jumped to a new place (+-6 px, the bank ones anywhere), dashed in 16 px blocks, mostly light. Real
tramlines run over many frames, drift slowly, are dark (emulsion side) with breaks along their length. The H.265
saves show no thumbnail on his Windows (no HEVC extension; installing it did not go cleanly) -> "bend the output
to a sensible file version". Found in the v1584 mutation run: an audio encoder that refuses its settings made
start_encoding raise -> the whole video was lost.

  T1  tramlines stay: within a scratch's life the dark column moves at most 2 px from one frame to the next, and
      it is still there 8 frames later (the old per-frame +-6 px jump fails this)
  T2  scratch_light 0 -> every scratch darkens, 1 -> every scratch lightens
  T3  soft edge: a scratch has partly covered pixels (not only full 1 px lines)
  T4  bank scratches stay: frames 0 and 1 put the scanned scratch in the same columns (+-2 px); bank specks are new
      every frame (frames 0 and 1 differ outside the scratch)
  T5  'H.264 MP4 (delivery, grain)' exists, writes avc1 with an AAC track
  T6  an audio encoder that refuses (opus at 32 kHz) -> the VP9 video is still written, silent
  T7  Defect Bank colour: neutral -> every sprite grey; drop stains -> the coloured stain is left out, the grey speck
      stays; keep -> as scanned; the node carries the widget, the console the flag

MUTATIONS (must turn the run red), run 12.12. on v1585:
  M1 tramline epoch follows the frame (key = i * 977 + f)        -> T1
  M2 scratch_light ignored (always the default)                  -> T2
  M3 bank scratch rng seeded with the frame                      -> T4
  M4 the audio encoder probe always says yes                     -> T6
  M5 the colour switch ignored in cut_specks                     -> T7

Script-style: exit 0 = pass.
"""
import fractions
import importlib
import importlib.util
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NODES = os.path.join(ROOT, "nodes")
_fails = []


def _need(cond, msg):
    if not cond:
        _fails.append(msg)
    print(("  ok    " if cond else "  FAIL  ") + msg)


class _Bar:
    def __init__(self, total, node_id=None):
        pass

    def update(self, *a, **k):
        pass

    def update_absolute(self, value, total=None, preview=None):
        pass


tmp = tempfile.mkdtemp(prefix="pls_v1585_")
comfy = sys.modules.get("comfy") or types.ModuleType("comfy")
utils = types.ModuleType("comfy.utils")
utils.ProgressBar = _Bar
comfy.utils = utils
sys.modules["comfy"] = comfy
sys.modules["comfy.utils"] = utils
fp = types.ModuleType("folder_paths")
fp.get_user_directory = lambda: tmp
fp.get_output_directory = lambda: tmp
fp.get_temp_directory = lambda: tmp
fp.get_input_directory = lambda: tmp
sys.modules["folder_paths"] = fp
pkg = types.ModuleType("plsv1585")
pkg.__path__ = [NODES]
sys.modules["plsv1585"] = pkg
FX = importlib.import_module("plsv1585.ph_fx_core")
FD = importlib.import_module("plsv1585.ph_film_defects")

# ------------------------------------------------------------------ T1-T3 tramlines
H, W = 96, 160
grey = np.full((H, W, 3), 0.5)
base = dict(FX.F_DEFAULTS, scratches=1.0 / 6.0, pattern_seed=3)      # exactly one scratch


def cols(st, f):
    o = FX.film_render(grey, st, frame=f)
    dev = (o - 0.5)[..., 0]
    prof = np.abs(dev).sum(0)
    return o, dev, prof


# AMENDED v1590/v1591: a tramline lives 1..5 s (epoch 24..119 frames) and flash streaks come with it -- follow the
# long line by its strongest column inside its life
L_ = 24 + int(np.floor(FX._hs(0, 211, 3 + 5) * 96.0))
ph = int(np.floor(FX._hs(0, 223, 3 + 5) * L_))
start = L_ - ph                                     # first frame of a fresh epoch
life = max(1, int(np.floor(L_ * (0.55 + 0.45 * FX._hs(0 * 977 + (start + ph) // L_, 10, 3 + 11)))))
pos = []
for f in range(start + 1, start + min(life - 1, 13)):
    _, dev, _ = cols(dict(base, scratch_light=0.0), f)
    lit = np.nonzero((np.abs(dev) > 0.02).sum(0) > 0)[0]
    if len(lit) == 0:
        continue
    if not pos:                                     # start at the long line: the column lit on most rows
        pos.append(float(np.argmax((np.abs(dev) > 0.02).sum(0))))
    else:                                           # then follow it: the lit column nearest to where it was
        dd = np.minimum(np.abs(lit - pos[-1]), W - np.abs(lit - pos[-1]))
        pos.append(float(lit[int(np.argmin(dd))]))
steps = [min(abs(b_ - a_), W - abs(b_ - a_)) for a_, b_ in zip(pos, pos[1:])]
_need(len(steps) >= 8 and max(steps) <= 4.0, "T1 a tramline drifts <= 4 px per frame incl. the rare jump (max %.2f px over %d frames)"
      % (max(steps) if steps else -1, len(steps)))
_need(len(pos) >= 9 and min(abs(pos[8] - pos[0]), W - abs(pos[8] - pos[0])) <= 8.0,
      "T1 still there 8 frames later (%.1f -> %.1f)" % (pos[0], pos[8] if len(pos) > 8 else -1))

dk = [cols(dict(base, scratch_light=0.0, scratches=1.0, pattern_seed=s), 0)[1] for s in range(4)]
lt = [cols(dict(base, scratch_light=1.0, scratches=1.0, pattern_seed=s), 0)[1] for s in range(4)]
_need(all(d.max() <= 1e-9 and d.min() < -0.05 for d in dk), "T2 scratch_light 0 -> every scratch darkens")
_need(all(d.min() >= -1e-9 and d.max() > 0.05 for d in lt), "T2 scratch_light 1 -> every scratch lightens")
_, dev, _ = cols(dict(base, scratches=1.0, scratch_light=0.0), 0)
a = np.abs(dev)
_need(bool(((a > 0.01) & (a < 0.6 * a.max())).any()), "T3 soft edge: partly covered pixels exist")

# ------------------------------------------------------------------ T4 bank scratches stay
sh, sw = 400, 600
scan = np.full((sh, sw, 3), 0.6, np.float32) + np.random.default_rng(1).normal(0, 0.01, (sh, sw, 1)).astype(np.float32)
scan[100:300, 300:302] = 0.2                                         # a scratch
scan[50:56, 100:106] = 0.15                                          # a speck
sp, _ = FD.cut_specks(np.clip(scan, 0, 1))
types_ = sorted(s["type"] for s in sp)
_need("scratch" in types_ and "dust" in types_, "T4 the test scan cuts into a scratch and a speck (%s)" % types_)
bank = {"sprites": sp, "gates": [], "scan_width": sw}
only_scr = {"sprites": [s for s in sp if s["type"] == "scratch"], "gates": [], "scan_width": sw}
pic = np.full((300, 480, 3), 0.6, np.float32)


def scr_cols(f):
    o = FD.apply(pic, only_scr, 1.0 / 6.0, 0.0, seed=4, frame=f)   # AMENDED v1590: one scratch slot
    c = np.nonzero(np.abs(o - 0.6).max(-1).max(0) > 0.1)[0]
    return c


pair = None                                                          # AMENDED v1590: lives and gaps --
for f in range(0, 60):                                                # the first two lit frames in a row
    c0, c1 = scr_cols(f), scr_cols(f + 1)
    if len(c0) and len(c1):
        pair = (f, c0, c1)
        break
_need(pair is not None and abs(float(pair[1].mean()) - float(pair[2].mean())) <= 2.0,
      "T4 a bank scratch stays from one frame to the next (%s)" % ("frame %d: %.1f -> %.1f" % (pair[0], pair[1].mean(), pair[2].mean()) if pair else "none lit"))
only_sp = {"sprites": [s for s in sp if s["type"] != "scratch"], "gates": [], "scan_width": sw}
_need(not np.array_equal(FD.apply(pic, only_sp, 1.0, 0.0, seed=4, frame=0), FD.apply(pic, only_sp, 1.0, 0.0, seed=4, frame=1)),
      "T4 bank specks are new every frame")

# ------------------------------------------------------------------ T7 colour switch
cs = np.full((sh, sw, 3), 0.7, np.float32) + np.random.default_rng(2).normal(0, 0.01, (sh, sw, 1)).astype(np.float32)
cs[60:80, 60:80] = (0.1, 0.5, 0.9)                                   # a dye stain (bright blue-cyan, darker luma)
cs[200:212, 300:312] = 0.2                                           # a grey speck
cs = np.clip(cs, 0, 1)


def chroma(sprites):
    return [float((s["rgba"][..., :3].max(-1) - s["rgba"][..., :3].min(-1))[s["rgba"][..., 3] > 0.5].mean()) for s in sprites]


keep, _ = FD.cut_specks(cs, colour="keep")
neu, _ = FD.cut_specks(cs, colour="neutral")
drop, _ = FD.cut_specks(cs, colour="drop stains")
_need(len(keep) == 2 and max(chroma(keep)) > 0.3, "T7 keep: both patches, the stain in colour (%d, %s)" % (len(keep), chroma(keep)))
_need(len(neu) == 2 and max(chroma(neu)) < 1e-6, "T7 neutral: both patches, all grey (%d, %s)" % (len(neu), chroma(neu)))
_need(len(drop) == 1 and max(chroma(drop)) < 1e-6, "T7 drop stains: only the grey speck (%d)" % len(drop))
it = FD.ULSDefectBank.INPUT_TYPES()
_need(list(it["required"].keys())[4] == "colour" and   # AMENDED v1629: v1628 appended picks
      it["required"]["colour"][1]["default"] == "keep",
      "T7 the node carries colour (appended, default keep)")
src = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
_need('add_argument("--colour"' in src, "T7 the console carries --colour")

# ------------------------------------------------------------------ T5 / T6 saves
for name in ("ph_runclock", "ph_progress", "ph_media_util", "ph_save_util", "ph_media_loader", "ph_save"):
    spec = importlib.util.spec_from_file_location("plsv1585." + name, os.path.join(NODES, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "plsv1585"
    sys.modules["plsv1585." + name] = mod
    spec.loader.exec_module(mod)
S, U = sys.modules["plsv1585.ph_save"], sys.modules["plsv1585.ph_save_util"]
S.Fraction = getattr(S, "Fraction", None) or fractions.Fraction
import av      # noqa: E402
import torch   # noqa: E402
node = S.ULSSave()
frames = np.random.default_rng(1585).random((24, 224, 128, 3)).astype(np.float32)
t = np.arange(32000, dtype=np.float32) / 32000.0
aud = {"waveform": torch.from_numpy(np.stack([np.sin(2 * np.pi * 440 * t)] * 2)[None] * 0.3), "sample_rate": 32000}
p = U.PRESETS.get("H.264 MP4 (delivery, grain)")
_need(p is not None and p["vcodec"] == "libx264" and p["pix_fmt"] == "yuv420p", "T5 the H.264 grain preset exists")
if p is not None:
    path = os.path.join(tmp, "t5.mp4")
    node._write_pyav(frames, None, aud, p, 24.0, 16, path)
    with av.open(path) as c:
        tag = c.streams.video[0].codec_context.codec_tag
        na = len(c.streams.audio)
    _need(str(tag) == "avc1" and na == 1, "T5 H.264 grain writes avc1 with an audio track (%s, %d)" % (tag, na))
if "libvpx-vp9" in av.codecs_available or "vp9" in av.codecs_available:
    real = U.audio_out_rate
    U.audio_out_rate = lambda acodec, sr: int(sr)                   # opus refuses 32 kHz
    path = os.path.join(tmp, "t6.webm")
    err = None
    try:
        node._write_pyav(frames, None, aud, U.PRESETS["WebM VP9"], 24.0, 30, path)
    except Exception as e:
        err = e
    finally:
        U.audio_out_rate = real
    nv = na = -1
    if err is None:
        with av.open(path) as c:
            nv, na = len(c.streams.video), len(c.streams.audio)
            n = sum(1 for _ in c.decode(video=0))
    _need(err is None and nv == 1 and na == 0 and n == 24,
          "T6 a refusing audio encoder -> the video is still written, silent (%r, v%d a%d)" % (err, nv, na))
else:
    print("  skip  T6: no VP9 in this PyAV build")

if _fails:
    print("test_v1585 FAILED (%d checks failed)" % len(_fails))
    sys.exit(1)
print("test_v1585 passed")
