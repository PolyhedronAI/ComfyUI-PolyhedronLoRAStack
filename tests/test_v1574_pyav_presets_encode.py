#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1574 -- every PyAV video preset of the Save node really encodes; Film Emulsion JS presets == Python.

THE WOUND (Frank's run PH_181040, 11.12., v1573): Save with "H.265 MP4 (delivery, grain)" died in avcodec_open2
("Invalid argument", 22): x265-params "deblock=-3,-3:no-sao" -- FFmpeg's key=value parser rejects the bare switch
no-sao. The preset had never worked; no guard ever encoded it. Second find (cold check of v1573): the Film
Emulsion's JS copy of PRESETS still held the v1572 motion-picture stocks, so the locked fields showed 4.3 um /
25 lp/mm while the backend rendered 8 um / 45 lp/mm.

  E1  every preset with backend "pyav" writes a 4-frame 128 x 224 clip through ULSSave._write_pyav and the file
      opens again with the right frame count (skipped only for a codec this PyAV build lacks -- named, not silent)
  E2  no x265-params entry is a bare switch (every ':'-part is key=value)
  J1  web/js/ph_film_emulsion.js PRESETS == ph_film_emulsion.PRESETS (every stock, every field)

MUTATIONS (must turn the run red), run 11.12. on v1574:
  X1 x265-params back to "deblock=-3,-3:no-sao"   -> E1 + E2
  X2 JS 16 mm back to 25 lp/mm                    -> J1

Script-style: exit 0 = pass.
"""
import fractions
import importlib.util
import json
import os
import re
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
    pkg = types.ModuleType("plsv1574")
    pkg.__path__ = [NODES]
    sys.modules["plsv1574"] = pkg
    mods = {}
    for name in ("ph_runclock", "ph_progress", "ph_media_util", "ph_save_util", "ph_media_loader", "ph_save"):
        spec = importlib.util.spec_from_file_location("plsv1574." + name, os.path.join(NODES, name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "plsv1574"
        sys.modules["plsv1574." + name] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods


tmp = tempfile.mkdtemp(prefix="pls_v1574_")
import av                                    # noqa: E402
mods = _pkg(tmp)
S, U = mods["ph_save"], mods["ph_save_util"]
S.Fraction = getattr(S, "Fraction", None) or fractions.Fraction
node = S.ULSSave()
rng = np.random.default_rng(1574)
frames = rng.random((4, 224, 128, 3)).astype(np.float32)
for name, p in U.PRESETS.items():
    if p.get("backend") != "pyav":
        continue
    lib = {"hevc": "libx265", "vp9": "libvpx-vp9"}.get(p["vcodec"], p["vcodec"])
    if lib not in av.codecs_available and p["vcodec"] not in av.codecs_available:
        print("  skip  E1 %s: codec %s not in this PyAV build" % (name, p["vcodec"]))
        continue
    path = os.path.join(tmp, "e1_%d.%s" % (abs(hash(name)) % 10000, p["ext"]))
    try:
        node._write_pyav(frames, None, None, p, 24.0, 17, path)
        with av.open(path) as c:
            n = sum(1 for _ in c.decode(video=0))
        _need(n == 4, "E1 %s encodes and reads back (%d frames)" % (name, n))
    except Exception as e:                   # noqa: BLE001
        _need(False, "E1 %s encodes: %s" % (name, str(e)[:160]))
bare = [(n, part) for n, p in U.PRESETS.items() for part in str((p.get("opts") or {}).get("x265-params", "")).split(":")
        if part and "=" not in part]
_need(not bare, "E2 x265-params are key=value only %s" % (bare or ""))

sys.path.insert(0, NODES)
import ph_film_emulsion as E                 # noqa: E402
js = open(os.path.join(ROOT, "web", "js", "ph_film_emulsion.js"), encoding="utf-8").read()
m = re.search(r"^export const PRESETS = (\{.*\});$", js, re.M)
_need(m is not None and json.loads(m.group(1)) == json.loads(json.dumps(E.PRESETS)),
      "J1 JS PRESETS == Python PRESETS (%d stocks)" % len(E.PRESETS))

print("FAIL" if _fails else "PASS", "test_v1574_pyav_presets_encode")
sys.exit(1 if _fails else 0)
