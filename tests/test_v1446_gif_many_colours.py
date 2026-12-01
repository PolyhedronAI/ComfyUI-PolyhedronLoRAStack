# -*- coding: ascii -*-
"""Guard v1446 -- Save: a GIF of more than 255 colours maps per colour, not per pixel.

(Frank, 30.11., run PH_152436: 352 colours, 107 frames of 1280 x 704, 'write gif' not done after five minutes.)

  R  the result: for a clip over the limit every pixel gets the index the distance per pixel gives (old loop),
     with and without alpha; transparent pixels are index 0
  T  the time: 40 frames of 640 x 360 with 2000 colours in under 20 s (the old loop needed minutes)
  E  the exact path (at most 256 colours) is untouched: every colour comes back exactly
  C  the code: no distance over [..., None, :] per frame row block any more; the lookup is built once
  S  ASCII (new lines), stamps
Script-style: exit 0 = pass.
"""
import ast
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FAILS = []


def _need(c, m):
    print(("  ok    " if c else "  FAIL  ") + m)
    if not c:
        FAILS.append(m)


src = (ROOT / "nodes/ph_save.py").read_text(encoding="utf-8")
tree = ast.parse(src)
fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "gif_frames"]
_need(len(fn) == 1, "C gif_frames is there")
ns = {}
exec(compile(ast.Module(body=fn, type_ignores=[]), "gif_frames", "exec"), ns)
gif_frames = ns["gif_frames"]
body = ast.get_source_segment(src, fn[0])


def old_index(arr, pal, with_alpha):
    """The loop of v1426-v1445: the distance of every pixel to every palette colour."""
    rgb = arr[..., :3].astype(np.int64)
    idx = ((rgb[..., None, :] - pal.astype(np.int64)[None, None]) ** 2).sum(-1).argmin(-1)
    idx = idx + (1 if with_alpha else 0)
    if with_alpha:
        idx[arr[..., 3] < 128] = 0
    return idx.astype(np.uint8)


rng = np.random.default_rng(7)
for with_alpha in (False, True):
    cols = rng.integers(0, 256, (900, 3), dtype=np.uint8)
    frames = []
    for _ in range(5):
        a = cols[rng.integers(0, len(cols), (48, 64))]
        if with_alpha:
            al = np.where(rng.random((48, 64)) < 0.3, 0, 255).astype(np.uint8)
            a = np.concatenate([a, al[..., None]], -1)
        frames.append(Image.fromarray(a, "RGBA" if with_alpha else "RGB"))
    out, note = gif_frames(frames, with_alpha)
    off = 1 if with_alpha else 0
    room = 255 if with_alpha else 256
    pal = np.asarray(out[0].getpalette()[:768], np.uint8).reshape(-1, 3)[off:off + room]
    same = all((np.asarray(o) == old_index(np.asarray(f), pal, with_alpha)).all() for o, f in zip(out, frames))
    tag = "with alpha" if with_alpha else "no alpha"
    _need(same, "R %s: every pixel has the index of the per-pixel distance" % tag)
    _need("reduced to" in note and len(out) == 5 and all(o.mode == "P" for o in out), "R %s: note, 5 P frames" % tag)
    if with_alpha:
        _need(all((np.asarray(o)[np.asarray(f)[..., 3] < 128] == 0).all() for o, f in zip(out, frames)),
              "R with alpha: transparent pixels are index 0")
        _need(all((np.asarray(o)[np.asarray(f)[..., 3] >= 128] > 0).all() for o, f in zip(out, frames)),
              "R with alpha: visible pixels never take index 0")

cols = rng.integers(0, 256, (2000, 3), dtype=np.uint8)
big = [Image.fromarray(cols[rng.integers(0, 2000, (360, 640))], "RGB") for _ in range(40)]
t0 = time.time()
out, note = gif_frames(big, False)
dt = time.time() - t0
_need(dt < 20.0, "T 40 frames 640 x 360 with 2000 colours in %.1f s (limit 20)" % dt)

cols = rng.integers(0, 256, (200, 3), dtype=np.uint8)
ex = [Image.fromarray(cols[rng.integers(0, 200, (40, 50))], "RGB") for _ in range(3)]
out, note = gif_frames(ex, False)
back = all((np.asarray(o.convert("RGB")) == np.asarray(f)).all() for o, f in zip(out, ex))
_need(back and note == "", "E 200 colours: exact, no note")

_need("blk[..., None, :]" not in body and "range(0, rgb.shape[0], 64)" not in body, "C no per-pixel distance loop")
_need("near[np.clip(np.searchsorted(allk, k)" in body and body.count("argmin(-1)") == 1, "C one lookup, built once")

TAG = "v14" + "46"
new = [l for l in src.splitlines() if TAG in l]
_need(new and all(ord(ch) < 128 for l in new for ch in l), "S ASCII in the new lines")
import re
_pv = re.search(r'const PLUGIN_VERSION = "v(\d+)";', (ROOT / "web/js/uls_compat.js").read_text(encoding="utf-8"))
# PUBLIC CUT (v410, declared): the public build counts its own way -- vNNN = Major x 100 + Minor (test_v365 V).
_need(_pv is not None and int(_pv.group(1)) >= 410, "S PLUGIN_VERSION v410 or newer (public)")
_need(len(list(ROOT.glob("CHANGELOG_v*.md"))) == 1, "S one changelog at the root (public: the cut's own)")

print("\nRESULT: %s (%d fail)" % ("PASS" if not FAILS else "FAIL", len(FAILS)))
sys.exit(1 if FAILS else 0)
