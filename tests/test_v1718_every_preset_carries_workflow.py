#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1718 -- save_metadata works in EVERY video preset of the Save node.

THE WOUND (a grain clip, 26.12.): Save with "H.264 MP4 (delivery, grain)" and save_metadata on
wrote a clip without its workflow. Only the native preset got the metadata; _write_pyav and _write_pillow_anim were
never handed any, and nothing was said.

Every preset with backend "pyav" or "pillow" goes through ULSSave._save_video (the whole path, not the writer alone):
  M1  on: prompt and workflow read back from the file, equal to what went in (GIF: a console line instead)
  M2  on: MP4 / MOV hold them before the media data, within the first 2 MB (where the frontend looks)
  M3  off: no trace of either in the file
  M4  the decoded pictures are the same with and without
  M5  an MKV says that ComfyUI opens no workflow from it
  M6  the native backend is handed the same metadata (source)

MUTATIONS (must turn the run red):
  X1 _write_pyav called without meta          -> M1
  X2 movflags without faststart               -> M2
  X3 _file_metadata ignores the switch        -> M3
  X4 _write_pillow_anim called without meta   -> M1 (WebP, GIF)

Script-style: exit 0 = pass.
"""
import contextlib
import hashlib
import inspect
import io
import fractions
import importlib.util
import json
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

    def update_absolute(self, value, total=None, preview=None):
        pass


def _pkg(tmp):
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
    sys.modules["folder_paths"] = fp
    pkg = types.ModuleType("plsv1718")
    pkg.__path__ = [NODES]
    sys.modules["plsv1718"] = pkg
    mods = {}
    for name in ("ph_runclock", "ph_progress", "ph_media_util", "ph_save_util", "ph_media_loader", "ph_save"):
        spec = importlib.util.spec_from_file_location("plsv1718." + name, os.path.join(NODES, name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "plsv1718"
        sys.modules["plsv1718." + name] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods


tmp = tempfile.mkdtemp(prefix="pls_v1718_")
import av                                    # noqa: E402
from PIL import Image, ImageSequence         # noqa: E402
mods = _pkg(tmp)
S, U = mods["ph_save"], mods["ph_save_util"]
S.Fraction = getattr(S, "Fraction", None) or fractions.Fraction
S._resolve_out = lambda prefix, w, h, out: (tmp, prefix, 1, "", "output")
node = S.ULSSave()
rng = np.random.default_rng(1718)
frames = rng.random((4, 96, 128, 3)).astype(np.float32)
PROMPT = {"3": {"class_type": "MARK_PROMPT_1718", "inputs": {"text": "a \u00fcber-long line " * 400}}}
FLOW = {"last_node_id": 3, "nodes": [{"id": 3, "type": "MARK_FLOW_1718"}], "links": []}


def run(name, on, i):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r = node._save_video(frames, None, None, None, name, 17, 24.0, False, False, 0, False,
                             "p%d_%s" % (i, "on" if on else "off"), True, on, PROMPT, {"workflow": FLOW})
    return r["result"][0], out.getvalue()


def read(path, ext):
    if ext == "webp":
        ex = Image.open(path).getexif()
        return (json.loads(str(ex.get(0x010f, "Prompt:null"))[7:]), json.loads(str(ex.get(0x010e, "Workflow:null"))[9:]))
    with av.open(path) as c:
        m = {k.lower(): v for k, v in c.metadata.items()}
    return json.loads(m.get("prompt", "null")), json.loads(m.get("workflow", "null"))


def pictures(path, ext):
    h = hashlib.md5()
    if ext in ("webp", "gif"):
        for f in ImageSequence.Iterator(Image.open(path)):
            h.update(f.convert("RGBA").tobytes())
    else:
        with av.open(path) as c:
            for f in c.decode(video=0):
                h.update(f.to_ndarray(format="rgb24").tobytes())
    return h.hexdigest()


tried = 0
for i, (name, p) in enumerate(U.PRESETS.items()):
    if p.get("backend") not in ("pyav", "pillow"):
        continue
    lib = {"hevc": "libx265", "vp9": "libvpx-vp9"}.get(p.get("vcodec"), p.get("vcodec"))
    if p["backend"] == "pyav" and lib not in av.codecs_available and p["vcodec"] not in av.codecs_available:
        print("  skip  %s: codec %s not in this PyAV build" % (name, p["vcodec"]))
        continue
    ext = p["ext"]
    tried += 1
    try:
        on, said = run(name, True, i)
        off, said_off = run(name, False, i)
        raw, raw_off = open(on, "rb").read(), open(off, "rb").read()
        if ext == "gif":
            _need("GIF cannot carry" in said and "GIF cannot carry" not in said_off, "M1 %s: the console says it" % name)
        else:
            _need(read(on, ext) == (PROMPT, FLOW), "M1 %s: prompt and workflow read back" % name)
        if ext in ("mp4", "mov"):
            at = raw.find(b"MARK_FLOW_1718")
            _need(0 < at < min(raw.find(b"mdat"), 2 * 1024 * 1024), "M2 %s: before the media data" % name)
        _need(b"MARK_" not in raw_off, "M3 %s: off leaves no trace" % name)
        _need(pictures(on, ext) == pictures(off, ext), "M4 %s: the same pictures" % name)
        if ext == "mkv":
            _need("opens none from an MKV" in said, "M5 %s: the console says it" % name)
    except Exception as e:                   # noqa: BLE001
        _need(False, "%s: %r" % (name, e))
_need(tried >= 6, "at least six presets tried (%d)" % tried)
src = inspect.getsource(S.ULSSave._save_video)
_need("_write_native(frames, audio_dict, fps, path, meta)" in src, "M6 the native writer gets the same metadata")

print("FAIL" if _fails else "PASS", "test_v1718_every_preset_carries_workflow")
sys.exit(1 if _fails else 0)
