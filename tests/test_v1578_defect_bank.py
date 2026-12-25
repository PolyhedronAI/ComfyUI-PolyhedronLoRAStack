#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1578 -- Defect Bank: real dust, hair, scratches and frame gates cut from scans, laid on by FX Film.

THE ASK (Frank, 12.12.): the old film pack (scanned dust / scratches / gates) as data; the public repo gets only a
rebuilt variant -- so the pack ships nothing, the tool cuts a bank from whatever scans the user has (line K, K7).

  D1  specks: on a synthetic scan (grey ground, grain noise) every dark dot is found, a vertical scratch broken
      into dashes comes back as ONE sprite of type scratch, a faint patch (below MIN_PEAK) and a huge blot (over
      the area limit) are dropped; opacity 1 at the core, 0 outside the patch
  D2  gates: a white window in a black border is classified a gate, blended multiply; laid on at gate 1 the border
      darkens the picture, the window keeps it (< 0.02); a dark window becomes screen; the file name wins
  D3  save / load round trip: bank.json kind + version, the same sprites (types, sizes) and gates; save_as is made
      safe (no path parts); ph_userdata knows defect_banks (dir, names, path; a missing bank -> None)
  D4  apply: same seed + frame -> identical, another frame -> other specks, loop_frames repeats, defects 0 and
      gate 0 -> the input bit for bit; scratches stay vertical (only half turns); sizes follow the output width
  D5  FX Film: three widgets appended (defect_bank, defects, gate; baseline line); with 'none' the output is the
      chain's bit for bit; with a bank the specks are there, the report names the bank; a region keeps the
      outside bit for bit; a missing bank is reported, not raised; defect_bank always validates; the JS field
      list (F_FIELDS) is untouched, so the live preview stays in step
  D6  the node ULSDefectBank is registered (__init__, NODE_IDS baseline), builds a sheet and saves by name; its
      bank output feeds FX Film's optional `bank` socket (same run, no reload)

MUTATIONS (must turn the run red), run 12.12. on v1578:
  W1 no join of broken scratches              -> D1
  W2 no faint-patch floor (MIN_PEAK 0)        -> D1
  W3 apply ignores loop_frames                -> D4
  W4 gate blend multiply <-> screen swapped   -> D2

Script-style: exit 0 = pass.
"""
import importlib
import json
import os
import re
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


pkg = types.ModuleType("plsn1578")
pkg.__path__ = [os.path.join(ROOT, "nodes")]
sys.modules["plsn1578"] = pkg
FD = importlib.import_module("plsn1578.ph_film_defects")
UD = importlib.import_module("plsn1578.ph_userdata")
FX = importlib.import_module("plsn1578.ph_fx_core")
FXN = importlib.import_module("plsn1578.ph_fx_nodes")
rng = np.random.default_rng(1578)

# ------------------------------------------------------------------ D1 specks
H, W = 600, 800
scan = np.clip(0.6 + rng.normal(0, 0.01, (H, W, 1)), 0, 1).repeat(3, -1).astype(np.float32)
dots = [(100, 100), (200, 500), (450, 300), (520, 700)]
for y, x in dots:
    yy, xx = np.ogrid[:H, :W]
    scan[(yy - y) ** 2 + (xx - x) ** 2 <= 9] = 0.15
for y0 in range(80, 520, 40):                       # a scratch in dashes 34 px long, gaps 2 px
    scan[y0:y0 + 38, 650:652] = 0.2
yy, xx = np.ogrid[:H, :W]
scan[(yy - 320) ** 2 + (xx - 120) ** 2 <= 12] = 0.552  # a faint dot: over 4 sigma, under MIN_PEAK
scan[20:60, 380:420] = 0.6                          # (reset) nothing here
sp, sw = FD.cut_specks(scan, name="dust_scan.png")
types_ = [s["type"] for s in sp]
scr = [s for s in sp if s["type"] == "scratch"]
dotsp = [s for s in sp if s["type"] == "dust" and s["area"] < 80]
_need(sw == W, "D1 the scan width is kept below WORK_WIDTH (%d)" % sw)
_need(len(scr) == 1 and scr[0]["rgba"].shape[0] > 400, "D1 the broken scratch is one sprite of type scratch "
      "(%d scratches, height %s)" % (len(scr), [s["rgba"].shape[0] for s in scr]))
_need(len(dotsp) == len(dots), "D1 every dot is found (%d of %d)" % (len(dotsp), len(dots)))
_need(len([s for s in sp if s["type"] == "dust"]) == len(dots), "D1 the faint dot is dropped (texture, not a speck)")
big = scan.copy()
big[50:550, 50:500] = 0.1
spb, _ = FD.cut_specks(big)
_need(not any(s["area"] > 0.03 * H * W for s in spb), "D1 a blot over the area limit is dropped")
a = dotsp[0]["rgba"][..., 3] if dotsp else np.zeros((3, 3))
_need(float(a.max()) > 0.95 and float(a[0, 0]) < 0.05, "D1 opacity 1 at the core, 0 outside")

# ------------------------------------------------------------------ D2 gates
gate = np.zeros((300, 400, 3), np.float32)
gate[20:280, 20:380] = 0.95
_need(FD.classify(gate) == "gates", "D2 a white window in a black border is a gate")
g = FD.cut_gate(gate, "g.png")
_need(g["mode"] == "multiply", "D2 light window -> multiply")
pic = np.full((240, 320, 3), 0.6, np.float32)
bank_g = {"sprites": [], "gates": [g], "scan_width": 400}
o = FD.apply(pic, bank_g, 0.0, 1.0, seed=0, frame=0)
_need(float(o[2:6, 2:6].mean()) < 0.1 and abs(float(o[100:140, 140:180].mean()) - 0.6) < 0.02,
      "D2 gate 1: the border darkens (%.3f), the window keeps the picture (%.3f)" % (
          float(o[2:6, 2:6].mean()), float(o[100:140, 140:180].mean())))
dark = 1.0 - gate
_need(FD.cut_gate(dark, "d.png")["mode"] == "screen" and FD.cut_gate(gate, "x_Screen.png")["mode"] == "screen",
      "D2 a dark window -> screen; the file name wins")
_need(FD.classify(scan) == "specks", "D2 an even ground is specks")

# ------------------------------------------------------------------ D3 save / load
tmp = tempfile.mkdtemp(prefix="v1578_")
try:
    bank = FD.build([scan, gate], names=["dust.png", "gate.png"])
    folder = FD.save(bank, os.path.join(tmp, FD.safe_stem("../evil/My Bank!")))
    man = json.loads(open(os.path.join(folder, "bank.json"), encoding="utf-8").read())
    back = FD.load(folder)
    _need(os.path.dirname(folder) == tmp and os.path.basename(folder) == "evil_My_Bank", "D3 save_as made safe (%s)"
          % os.path.basename(folder))
    _need(man["kind"] == FD.BANK_KIND and man["version"] == FD.BANK_VERSION and len(back["sprites"]) == len(bank["sprites"])
          and [s["type"] for s in back["sprites"]] == [s["type"] for s in bank["sprites"]]
          and all(s["rgba"].shape == t["rgba"].shape for s, t in zip(back["sprites"], bank["sprites"]))
          and len(back["gates"]) == 1 and back["gates"][0]["mode"] == "multiply", "D3 round trip")
    ud_tmp = os.path.join(tmp, "user")
    orig = UD.comfy_user_dir
    UD.comfy_user_dir = lambda: ud_tmp
    try:
        FD.save(bank, os.path.join(UD.defect_bank_dir(), "pack"))
        _need(UD.defect_bank_dir() == os.path.join(ud_tmp, "polyhedron", "defect_banks") and UD.defect_bank_names() == ["pack"]
              and UD.defect_bank_path("pack") and UD.defect_bank_path("nope") is None
              and UD.defect_bank_path("../pack") == UD.defect_bank_path("pack"), "D3 ph_userdata: dir, names, path")

        # -------------------------------------------------------------- D4 apply
        pic = np.full((360, 480, 3), 0.55, np.float32)
        b = FD.load(UD.defect_bank_path("pack"))
        f0 = FD.apply(pic, b, 1.0, 0.0, seed=7, frame=0)
        _need(np.array_equal(f0, FD.apply(pic, b, 1.0, 0.0, seed=7, frame=0)), "D4 same seed + frame -> identical")
        _need(not np.array_equal(f0, FD.apply(pic, b, 1.0, 0.0, seed=7, frame=1)), "D4 another frame -> other specks")
        _need(np.array_equal(FD.apply(pic, b, 1.0, 0.5, seed=7, frame=1, loop_frames=4),
                             FD.apply(pic, b, 1.0, 0.5, seed=7, frame=5, loop_frames=4)), "D4 loop_frames repeats")
        _need(np.array_equal(FD.apply(pic, b, 0.0, 0.0, seed=7, frame=3), pic), "D4 defects 0, gate 0 -> the input")
        _need(float(np.abs(f0 - pic).max()) > 0.2, "D4 the specks are visible")
        only = {"sprites": scr, "gates": [], "scan_width": W}
        so = FD.apply(np.full((600, 800, 3), 0.6, np.float32), only, 0.02, 0.0, seed=3, frame=0)
        from scipy import ndimage
        lab, nl = ndimage.label(np.abs(so - 0.6).max(-1) > 0.1, structure=np.ones((3, 3)))
        boxes = [b_ for b_ in ndimage.find_objects(lab) if (b_[0].stop - b_[0].start) > 40]
        _need(nl > 0 and len(boxes) > 0 and all((b_[0].stop - b_[0].start) > 4 * (b_[1].stop - b_[1].start) for b_ in boxes),
              "D4 a scratch stays vertical (%d pieces)" % len(boxes))
        ys = np.nonzero(lab > 0)[0]
        small = FD.apply(np.full((300, 400, 3), 0.6, np.float32), only, 0.02, 0.0, seed=3, frame=0)
        ys2, _ = np.nonzero(np.abs(small - 0.6).max(-1) > 0.1)
        _need(len(ys2) > 0 and (ys2.max() - ys2.min()) < 0.75 * (ys.max() - ys.min()), "D4 sizes follow the output width")

        # -------------------------------------------------------------- D5 FX Film
        it = FXN.ULSFXFilm.INPUT_TYPES()
        req = list(it["required"].keys())
        # AMENDED v1580: defect_size appended after gate
        # AMENDED v1585/v1587: scratch_light appended after defect_size
        _need(req[req.index("defect_bank"):][:19] == ["defect_bank", "defects", "gate", "defect_size", "scratch_light", "intermittency", "gate_hair", "clip_lines", "clip_scuffs", "clip_dust", "wear_frequency", "wear_strength", "wear_blend", "clip_line_width", "profile_lines", "profile_scratches", "profile_specks_light", "profile_specks_dark", "profile_mix"]   # AMENDED v1590, v1592, v1593, v1594   # AMENDED v1611: profile_* appended
               and "pack" in it["required"]["defect_bank"][0]
              and it["required"]["defect_bank"][1]["default"] == "none", "D5 three widgets appended, banks listed")
        bl = open(os.path.join(ROOT, "WIDGET_ORDER_baseline_v414.txt"), encoding="utf-8").read()
        _need("ULSFXFilm\tpreset," + ",".join(FX.F_FIELDS) + ",defect_bank,defects,gate,defect_size,scratch_light,intermittency,gate_hair,clip_lines,clip_scuffs,clip_dust,wear_frequency,wear_strength,wear_blend,clip_line_width,profile_lines,profile_scratches,profile_specks_light,profile_specks_dark,profile_mix,damage,vary_by_seed,vary_seed,vary_amount\n" in bl, "D5 baseline line")   # AMENDED v1592   # AMENDED v1611: profile_* appended   # AMENDED v1697: damage and the three vary_* fields were appended after it (v1691)
        fdef = {k: (v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0]) for k, v in it["required"].items()
                if k not in ("image", "preset")}
        still = rng.random((2, 72, 96, 3)).astype(np.float32)
        base = FXN.ULSFXFilm().apply(still, FX.P_CUSTOM, **dict(fdef, dust=0.3))
        r0 = np.asarray(base["result"][0])
        none = FXN.ULSFXFilm().apply(still, FX.P_CUSTOM, **dict(fdef, dust=0.3, defects=1.0, gate=1.0))
        _need(np.array_equal(np.asarray(none["result"][0]), r0), "D5 'none' -> the chain's output bit for bit")
        flat = np.full((2, 240, 320, 3), 0.55, np.float32)
        withb = FXN.ULSFXFilm().apply(flat, FX.P_CUSTOM, **dict(fdef, defect_bank="pack", defects=1.0, gate=0.0))
        rb = np.asarray(withb["result"][0])
        plain = np.asarray(FXN.ULSFXFilm().apply(flat, FX.P_CUSTOM, **fdef)["result"][0])
        _need(float(np.abs(rb - plain).max()) > 0.1 and "defect bank pack" in withb["result"][1],
              "D5 with a bank the specks are there, the report names it")
        reg = np.zeros((1, 240, 320), np.float32)
        reg[:, :, 160:] = 1.0
        rr = np.asarray(FXN.ULSFXFilm().apply(flat, FX.P_CUSTOM, region=reg,
                                              **dict(fdef, defect_bank="pack", defects=1.0, gate=1.0))["result"][0])
        _need(np.array_equal(rr[:, :, :160], flat[:, :, :160]) and not np.array_equal(rr, flat), "D5 a region keeps the outside bit for bit")
        miss = FXN.ULSFXFilm().apply(flat, FX.P_CUSTOM, **dict(fdef, defect_bank="gone", defects=1.0))
        _need("not found" in miss["result"][1], "D5 a missing bank is reported")
        _need(FXN.ULSFXFilm.VALIDATE_INPUTS(defect_bank="later") is True, "D5 defect_bank always validates")
        js = open(os.path.join(ROOT, "web", "js", "ph_fx_core.js"), encoding="utf-8").read()
        _need("defect_bank" not in js and "defects" not in js, "D5 the JS field list is untouched")

        # -------------------------------------------------------------- D6 node
        node = FD.ULSDefectBank()
        import torch
        from PIL import Image as _I
        sf = os.path.join(tmp, "scans")
        os.makedirs(sf)
        _I.fromarray((gate * 255).astype(np.uint8)).save(os.path.join(sf, "gate_a.png"))   # another size than the scan
        bk, sheet, rep = node.build("auto", 4.0, "node bank", scan_folder=sf, image=torch.from_numpy(scan[None]))
        _need(tuple(sheet.shape) == (1, 1024, 1024, 3) and "gates: 1" in rep and UD.defect_bank_path("node_bank"),
              "D6 the node builds a sheet from image + scan_folder (other sizes) and saves by name")
        try:
            node.build("auto", 4.0, "", scan_folder=os.path.join(tmp, "nowhere"))
            raised = False
        except ValueError:
            raised = True
        _need(raised, "D6 no scans -> a clear error")
        rs_ = FXN.ULSFXFilm().apply(flat, FX.P_CUSTOM, bank=bk, **dict(fdef, defects=1.0))
        _need(list(it["optional"].keys())[-1] == "bank" and "(socket)" in rs_["result"][1]
              and not np.array_equal(np.asarray(rs_["result"][0]), plain), "D6 the bank socket feeds FX Film in the same run")
    finally:
        UD.comfy_user_dir = orig
finally:
    shutil.rmtree(tmp, ignore_errors=True)
init = open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read()
ids = open(os.path.join(ROOT, "NODE_IDS_baseline_v414.txt"), encoding="utf-8").read().split("\n")
_need('NODE_CLASS_MAPPINGS["ULSDefectBank"] = ULSDefectBank' in init and "ULSDefectBank" in ids, "D6 registered")
_need(bool(re.search(r"Polyhedron Defect Bank", init)), "D6 display name")

print("test_v1578_defect_bank %s (%d checks failed)" % ("PASSED" if not FAILS else "FAILED", len(FAILS)))
sys.exit(1 if FAILS else 0)
