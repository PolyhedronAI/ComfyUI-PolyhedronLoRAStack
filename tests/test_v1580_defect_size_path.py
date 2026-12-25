#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1580 -- Defect Bank names the full path it looked in; FX Film gets defect_size.

THE ASK (Frank, 12.12., "go" on the field run PH_112422 of workflow 03): the error said only 'film_defect_scans'
(the folder was simply missing); the specks came out small on a 1248 px picture (sizes follow the output width).

  E1  a missing scan_folder: the error names the full path -- a relative name under ComfyUI/input, an absolute
      path as given; an empty scan_folder says so
  E2  apply(size=...): size 2 makes a scratch about twice as tall (x1.6 .. x2.4), size 1 is the v1579 output bit
      for bit (default), the count of sprites stays (same seed -> same number of pieces)
  E3  FX Film: defect_size appended after gate (default 1.0, 0.5 .. 3), the baseline line carries it, the node
      hands it on (the report names 'size x2.00', the picture differs from size 1)

MUTATIONS (must turn the run red), run 12.12. on v1580:
  X1 apply ignores size               -> E2
  X2 FX Film does not hand size on    -> E3
  X3 the error without the path       -> E1

Script-style: exit 0 = pass.
"""
import importlib
import os
import shutil
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAILS = []


def _need(c, m):
    if not c:
        FAILS.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


tmp = tempfile.mkdtemp(prefix="v1580_")
fp = types.ModuleType("folder_paths")
fp.get_input_directory = lambda: os.path.join(tmp, "input")
sys.modules["folder_paths"] = fp
pkg = types.ModuleType("plsn1580")
pkg.__path__ = [os.path.join(ROOT, "nodes")]
sys.modules["plsn1580"] = pkg
FD = importlib.import_module("plsn1580.ph_film_defects")
FX = importlib.import_module("plsn1580.ph_fx_core")
FXN = importlib.import_module("plsn1580.ph_fx_nodes")
try:
    # ------------------------------------------------------------------ E1
    def err(folder):
        try:
            FD.ULSDefectBank().build("auto", 4.0, "", scan_folder=folder)
        except ValueError as e:
            return str(e)
        return ""
    e_rel = err("film_defect_scans")
    want = os.path.normpath(os.path.join(tmp, "input", "film_defect_scans"))
    _need(want in e_rel, "E1 a relative name -> the full path under input (%s)" % e_rel)
    absp = os.path.join(tmp, "nowhere", "scans")
    _need(os.path.normpath(absp) in err(absp), "E1 an absolute path as given")
    _need("scan_folder is empty" in err(""), "E1 an empty scan_folder says so")

    # ------------------------------------------------------------------ E2
    rng = np.random.default_rng(1580)
    H, W = 600, 800
    scan = np.clip(0.6 + rng.normal(0, 0.01, (H, W, 1)), 0, 1).repeat(3, -1).astype(np.float32)
    for y0 in range(200, 400, 40):
        scan[y0:y0 + 38, 400:402] = 0.2
    sp, _ = FD.cut_specks(scan)
    scr = {"sprites": [s for s in sp if s["type"] == "scratch"], "gates": [], "scan_width": W}
    from scipy import ndimage

    def pieces(size):
        # AMENDED v1585/v1587: bank scratches are tramlines now and may run through the whole frame -- a tall canvas
        # keeps the size-2 scratch whole, so its pieces can be counted and measured
        o = FD.apply(np.full((4000, 1600, 3), 0.6, np.float32), scr, 0.02, 0.0, seed=5, frame=0, size=size)
        m = np.abs(o - 0.6).max(-1) > 0.1
        lab, _n = ndimage.label(m, structure=np.ones((3, 3)))
        # AMENDED v1590: a bank scratch is tiled along the film -- count the SCRATCHES (separate column runs), not the tiles
        cl = np.r_[False, m.any(0), False].astype(int)
        n = int((np.diff(cl) == 1).sum())
        return o, n, [b[0].stop - b[0].start for b in ndimage.find_objects(lab)]
    o1, n1, h1 = pieces(1.0)
    o2, n2, h2 = pieces(2.0)
    r = (max(h2) / max(h1)) if h1 and h2 else 0
    _need(1.6 < r < 2.4, "E2 size 2 makes the scratch about twice as tall (x%.2f)" % r)
    _need(n1 == n2 and n1 > 0, "E2 the count of scratches stays (%d / %d)" % (n1, n2))
    _need(np.array_equal(o1, FD.apply(np.full((4000, 1600, 3), 0.6, np.float32), scr, 0.02, 0.0, seed=5, frame=0)),
          "E2 size 1 is the default (v1579 output)")

    # ------------------------------------------------------------------ E3
    it = FXN.ULSFXFilm.INPUT_TYPES()
    req = list(it["required"].keys())
    ds = it["required"]["defect_size"][1]
    # AMENDED v1585/v1587: scratch_light appended after defect_size
    _need(req[req.index("gate"):][:5] == ["gate", "defect_size", "scratch_light", "intermittency", "gate_hair"] and ds["default"] == 1.0 and ds["min"] == 0.5 and ds["max"] == 3.0,   # AMENDED v1611: five profile_* widgets after clip_line_width
          "E3 defect_size appended after gate (1.0, 0.5 .. 3)")
    bl = open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v414.txt"), encoding="utf-8").read()
    _need(",defect_bank,defects,gate,defect_size,scratch_light,intermittency,gate_hair,clip_lines,clip_scuffs,clip_dust,wear_frequency,wear_strength,wear_blend,clip_line_width,profile_lines,profile_scratches,profile_specks_light,profile_specks_dark,profile_mix,damage,vary_by_seed,vary_seed,vary_amount\n" in bl, "E3 baseline line (AMENDED v1590: gate_hair; v1592: clip_*)")   # AMENDED v1611: profile_* appended   # AMENDED v1697: damage and the three vary_* fields were appended after it (v1691)
    fdef = {k: (v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0]) for k, v in it["required"].items()
            if k not in ("image", "preset")}
    flat = np.full((1, 240, 320, 3), 0.55, np.float32)
    big = FD.build([scan])
    a = FXN.ULSFXFilm().apply(flat, FX.P_CUSTOM, bank=big, **dict(fdef, defects=1.0))
    b = FXN.ULSFXFilm().apply(flat, FX.P_CUSTOM, bank=big, **dict(fdef, defects=1.0, defect_size=2.0))
    _need("size x2.00" in b["result"][1] and "size x1.00" in a["result"][1]
          and not np.array_equal(np.asarray(a["result"][0]), np.asarray(b["result"][0])), "E3 the node hands defect_size on")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("test_v1580_defect_size_path %s (%d checks failed)" % ("PASSED" if not FAILS else "FAILED", len(FAILS)))
sys.exit(1 if FAILS else 0)
