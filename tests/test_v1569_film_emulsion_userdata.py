#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Guard v1569 -- Film Emulsion (the picture rebuilt from dye clouds) and the user's files out of the pack folder.

THE WOUNDS (11.12.)
  * Frank's AI renders never looked like 1980s film: grain laid OVER a sharp picture (every grain node we
    read, our own FX Look stage too) leaves the sharp detail under the noise. On film the grain IS the picture.
  * LUTs and Filter presets lived in the pack folder -- the next update deletes them.

  E1  tone-preserving: flat fields 0.02 .. 0.95 keep their mean (|d| < 0.004)
  E2  more `grain` = more visible grain (std rises 0.04 -> 0.08 -> 0.16)
  E3  tiling invariant: row bands of 8 rows == one band (max |d| < 1e-4) -- the hash runs on absolute coordinates
  E4  seeds: same seed same grain, another seed another; 'same grain every frame' repeats, loop_frames 3
      makes frame 3 == frame 0, frame 1 different
  E5  THE GRAIN IS THE IMAGE: the fine detail of a sharp input (input minus its film blur) does not survive --
      its correlation with the output's deviation stays below 0.2 (an overlay would keep it near 1); the edges
      of a sharp step get softer
  E6  resolution independence: the same preset on a picture and on its 2x copy gives the same grain against
      the frame (fine grain on a 128-px copy within 30 %)
  E7  the node: a still with loop_frames 3 -> 3 frames; alpha passes; the report names the stock and, with a
      reference, measures against it
  M1  yardstick: more noise -> more fine grain; blurred noise -> higher structure; a sharp step is harder than
      a soft one; a grey picture has no colour grain, a coloured noise has
  N1  WIDGET_ORDER == the node's widgets, the baseline lines (widgets, node ids), registered in __init__
  N2  presets complete and in range; the JS copies (FIELDS, PRESETS, P_CUSTOM) equal the Python ones; the
      locked-value helper is there (guard v1279 holds it byte-equal)
  U1  LUTs: models/luts is a ComfyUI model folder; the list merges models/luts, an extra_model_paths entry and
      the pack's shipped luts/; the user's file wins on the same name; '../x.cube' stays inside, 'x.txt' is no LUT
  U2  Filter presets: saved into user/polyhedron/filter_presets (not under the pack); listed from both
  U3  rescue: a user's LUT / preset left in the pack folder is copied out once, the shipped files are not, an
      existing user file is never overwritten, nothing in the pack is touched
  U4  static: no function of nodes/ writes into the pack's luts / presets / palettes / motions folders; the
      Filter and the routes read through ph_userdata

MUTATIONS (each must turn the run red), run 11.12. on v1569:
  X1 out = picture + grain (overlay: emulsion_frame adds vL - L to the UNBLURRED picture)  -> E5
  X2 the hash on tile-relative rows (gy without + a0 * S)                                   -> E3
  X3 rescue_pack_files overwrites an existing user file                                     -> U3
  X4 the preset POST route saves into the pack's presets/ again                             -> U4

Script-style: exit 0 = pass.
"""
import ast
import json
import os
import re
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NODES = os.path.join(ROOT, "nodes")
_fails = []


def _need(cond, msg):
    if not cond:
        _fails.append(msg)
    print(("  ok    " if cond else "  FAIL  ") + msg)


TMP = tempfile.mkdtemp(prefix="pls1569_")
fp = types.ModuleType("folder_paths")
fp.models_dir = os.path.join(TMP, "models")
fp.base_path = TMP
fp.folder_names_and_paths = {}
fp.get_user_directory = lambda: os.path.join(TMP, "user")
fp.get_folder_paths = lambda n: list(fp.folder_names_and_paths[n][0])
sys.modules["folder_paths"] = fp
sys.path.insert(0, NODES)

import numpy as np                      # noqa: E402
import torch                            # noqa: E402
import ph_film_emulsion as E            # noqa: E402
import ph_userdata as UD                # noqa: E402

torch.manual_seed(1569)
torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
CPU = torch.device("cpu")

# ------------------------------------------------------------------------------------------------ E
dev = []
for u in (0.02, 0.05, 0.2, 0.5, 0.8, 0.95):
    v = E.render_layer(torch.full((96, 96), u), 0.4, 0.08, 0.4, 0.15, 7, 0)
    dev.append(abs(float(v.mean()) - u))
_need(max(dev) < 0.004, "E1 flat fields keep their mean (worst %.4f)" % max(dev))

sd = [float(E.render_layer(torch.full((96, 96), 0.5), 0.4, a, 0.4, 0.15, 7, 0).std()) for a in (0.04, 0.08, 0.16)]
_need(sd[0] < sd[1] < sd[2], "E2 grain 0.04 / 0.08 / 0.16 -> std %.4f < %.4f < %.4f" % tuple(sd))

ramp = torch.linspace(0.05, 0.95, 80).view(1, -1).repeat(60, 1)
a = E.render_layer(ramp, 0.4, 0.08, 0.4, 0.15, 11, 0, band_px=10 ** 9)
b = E.render_layer(ramp, 0.4, 0.08, 0.4, 0.15, 11, 0, S=4, band_px=8 * 80 * 16)
_need(float((a - b).abs().max()) < 1e-4, "E3 8-row bands == one band (max %.2e)" % float((a - b).abs().max()))

st = E.settings_for(E.PRESET_NAMES[1], {"seed": 5})
img = torch.rand(48, 72, 3)
f0 = E.emulsion_frame(img, st, 5, CPU)
_need(torch.equal(f0, E.emulsion_frame(img, st, 5, CPU)), "E4 same seed, same grain")
_need(not torch.equal(f0, E.emulsion_frame(img, st, 6, CPU)), "E4 another seed, another grain")
st_same = dict(st, per_frame=E.PER_FRAME[1])
_need(E.frame_seed(st_same, 0) == E.frame_seed(st_same, 7), "E4 'same grain every frame' repeats the seed")
st_loop = dict(st, loop_frames=3)
_need(E.frame_seed(st_loop, 3) == E.frame_seed(st_loop, 0) and E.frame_seed(st_loop, 1) != E.frame_seed(st_loop, 0),
      "E4 loop_frames 3: frame 3 == frame 0, frame 1 differs")

# E5 the grain is the image
yy, xx = torch.meshgrid(torch.arange(160), torch.arange(160), indexing="ij")
sharp = (((yy // 2 + xx // 2) % 2).float() * 0.5 + 0.25)                       # 2-px checker: finer than the film
sharp = torch.where(xx < 80, sharp, torch.where(xx < 120, torch.full_like(sharp, 0.3), torch.full_like(sharp, 0.7)))
pic = sharp[..., None].repeat(1, 1, 3)
st5 = E.settings_for(E.P_CUSTOM, dict(E.PRESETS[E.PRESET_NAMES[1]], format="super 8 (5.8 x 4.0)", grain_um=20.0,
                                       resolution_lpmm=5.0, scan_um=20.0))   # film-scale on a 160-px test picture
ppm = E.px_per_mm(160, 160, st5["format"])
m = E.blur(pic.permute(2, 0, 1)[None], 0.5887 / (np.pi * st5["resolution_lpmm"]) * ppm)[0].permute(1, 2, 0)
out = E.emulsion_frame(pic, st5, 3, CPU)
fine_in = (pic - m)[:, :80, 0].flatten()
dev_out = (out - m)[:, :80, 0].flatten()
corr = float(torch.corrcoef(torch.stack([fine_in, dev_out]))[0, 1])
_need(abs(corr) < 0.2, "E5 the input's fine detail is not in the output (corr %.3f, an overlay keeps ~1)" % corr)
step = torch.zeros(64, 64, 3)
step[:, 32:] = 0.8
stp = E.emulsion_frame(step, dict(st5, grain=0.0), 1, CPU)
_need(float((stp[:, 33] - stp[:, 31]).abs().mean()) < 0.75, "E5 a sharp step comes out softer (%.3f < 0.8)"
      % float((stp[:, 33] - stp[:, 31]).abs().mean()))

# E6 resolution independence
base = torch.rand(8, 12, 3) * 0.5 + 0.25
p1 = torch.nn.functional.interpolate(base.permute(2, 0, 1)[None], size=(64, 96), mode="bilinear",
                                     align_corners=False)[0].permute(1, 2, 0)
p2 = torch.nn.functional.interpolate(base.permute(2, 0, 1)[None], size=(128, 192), mode="bilinear",
                                     align_corners=False)[0].permute(1, 2, 0)
st6 = E.settings_for(E.PRESET_NAMES[1], {})
o1, o2 = E.emulsion_frame(p1, st6, 9, CPU), E.emulsion_frame(p2, st6, 9, CPU)
g1 = E.measure(o1, width=48)["fine_grain"]
g2 = E.measure(o2, width=48)["fine_grain"]
_need(0.7 < g2 / max(g1, 1e-6) < 1.3, "E6 1x / 2x picture: fine grain against the frame %.2f / %.2f" % (g1, g2))

# E7 the node
node = E.ULSFilmEmulsion()
rgba = torch.rand(1, 40, 60, 4)
w = {k: E.DEFAULTS[k] for k in E.WIDGET_ORDER if k != "preset"}
w["loop_frames"] = 3
E._device = lambda: CPU
o, rep = node.apply(rgba, E.PRESET_NAMES[1], **w)
_need(tuple(o.shape) == (3, 40, 60, 4), "E7 a still with loop_frames 3 -> 3 frames %s" % (tuple(o.shape),))
_need(torch.equal(o[..., 3], rgba[..., 3].expand(3, -1, -1)), "E7 alpha passes untouched")
_need(E.PRESET_NAMES[1] in rep and "px per mm" in rep, "E7 the report names the stock and the scale")
o, rep = node.apply(rgba[..., :3], E.PRESET_NAMES[1], reference=torch.rand(1, 40, 60, 3), **dict(w, loop_frames=0))
_need("against the reference" in rep and "reference" in rep.split("against the reference")[1],
      "E7 with a reference the report measures against it")

# ------------------------------------------------------------------------------------------------ M yardstick
g = torch.Generator().manual_seed(3)
grey = torch.full((200, 300, 3), 0.5)
n1 = (grey + torch.randn(200, 300, 1, generator=g) * 0.01).clamp(0, 1)
n2 = (grey + torch.randn(200, 300, 1, generator=g) * 0.03).clamp(0, 1)
_need(E.measure(n2, 300)["fine_grain"] > E.measure(n1, 300)["fine_grain"] * 2, "M1 more noise -> more fine grain")
nb = (grey + E.blur(torch.randn(1, 1, 200, 300, generator=g), 2.0)[0, 0][..., None] * 0.1).clamp(0, 1)
_need(E.measure(nb, 300)["structure"] > E.measure(n2, 300)["structure"], "M1 blurred noise -> higher structure")
hard = torch.zeros(100, 300, 3)
hard[:, 150:] = 1.0
soft = E.blur(hard.permute(2, 0, 1)[None], 3.0)[0].permute(1, 2, 0)
_need(E.measure(hard, 300)["edge_hardness"] > E.measure(soft, 300)["edge_hardness"], "M1 a sharp step is harder")
col = (grey + torch.randn(200, 300, 3, generator=g) * 0.03).clamp(0, 1)
_need(E.measure(n2, 300)["colour_grain"] < 0.05 < E.measure(col, 300)["colour_grain"],
      "M1 grey noise has no colour grain, coloured noise has")

# ------------------------------------------------------------------------------------------------ N node / JS
req = E.ULSFilmEmulsion.INPUT_TYPES()["required"]
_need(list(req)[1:] == E.WIDGET_ORDER, "N1 WIDGET_ORDER == the node's widgets")
wo = open([os.path.join(ROOT, f) for f in os.listdir(ROOT) if f.startswith("WIDGET_ORDER_baseline_v")][0]).read()
ids = open([os.path.join(ROOT, f) for f in os.listdir(ROOT) if f.startswith("NODE_IDS_baseline_v")][0]).read()
_need("\nULSFilmEmulsion\t" + ",".join(E.WIDGET_ORDER) + "\n" in wo + "\n", "N1 the widget order in the baseline")
_need("\nULSFilmEmulsion\n" in ids, "N1 the node id in the baseline")
INIT = open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read()
_need('NODE_CLASS_MAPPINGS["ULSFilmEmulsion"] = ULSFilmEmulsion' in INIT, "N1 registered as ULSFilmEmulsion")
_need("reference" in E.ULSFilmEmulsion.INPUT_TYPES()["optional"], "N1 reference is optional")
ok = True
for name, rec in E.PRESETS.items():
    s = E.settings_for(name, {})
    ok &= set(rec) == set(E.PRESET_FIELDS) and rec["format"] in E.FORMATS and all(
        s[k] == rec[k] for k in E.PRESET_FIELDS)
_need(ok, "N2 every preset sets all %d stock fields, in range" % len(E.PRESET_FIELDS))
JS = open(os.path.join(ROOT, "web", "js", "ph_film_emulsion.js"), encoding="utf-8").read()


def _js_const(name):
    mm = re.search(r"export const %s = (.*);\n" % name, JS)
    return json.loads(mm.group(1)) if mm else None


_need(_js_const("P_CUSTOM") == E.P_CUSTOM and _js_const("FIELDS") == E.PRESET_FIELDS
      and _js_const("PRESETS") == E.PRESETS, "N2 JS P_CUSTOM / FIELDS / PRESETS == Python")
_need("function plsShowLockedValue(w, locked)" in JS and "plsShowLockedValue(w, !!locked);" in JS
      and '"ULSFilmEmulsion"' in JS, "N2 the JS locks the preset fields with their values readable")

# ------------------------------------------------------------------------------------------------ U user data
PACK = os.path.join(TMP, "pack")
os.makedirs(os.path.join(PACK, "luts"))
os.makedirs(os.path.join(PACK, "presets"))
for n in ("identity_16.cube", "README.txt", "shared.cube", "franks_old.cube"):
    open(os.path.join(PACK, "luts", n), "w").write("pack " + n)
for n in ("README.txt", "mylook.json"):
    open(os.path.join(PACK, "presets", n), "w").write("{}")
UD.PACK_LUT_DIR = os.path.join(PACK, "luts")
UD.PACK_PRESET_DIR = os.path.join(PACK, "presets")
UD.register_lut_folder()
_need("luts" in fp.folder_names_and_paths and fp.folder_names_and_paths["luts"][0][0] ==
      os.path.join(fp.models_dir, "luts") and ".cube" in fp.folder_names_and_paths["luts"][1],
      "U1 'luts' is a ComfyUI model folder, models/luts first")
os.makedirs(UD.models_lut_dir())
open(os.path.join(UD.models_lut_dir(), "shared.cube"), "w").write("user shared")
extra = os.path.join(TMP, "depot", "luts")
os.makedirs(extra)
open(os.path.join(extra, "depot_look.cube"), "w").write("depot")
fp.folder_names_and_paths["luts"][0].append(extra)
names = UD.lut_names()
_need({"identity_16.cube", "shared.cube", "depot_look.cube"} <= set(names) and names.count("shared.cube") == 1,
      "U1 the list merges models/luts, the extra path and the pack (%s)" % ", ".join(names))
_need(open(UD.lut_path("shared.cube")).read() == "user shared", "U1 the user's file wins on the same name")
_need(UD.lut_path("../../luts/shared.cube") == UD.lut_path("shared.cube") and UD.lut_path("x.txt") is None
      and UD.lut_path("missing.cube") is None, "U1 names stay inside the folders; only .cube is a LUT")
sv = UD.filter_preset_save_dir()
_need(os.path.commonpath([os.path.abspath(sv), os.path.abspath(ROOT)]) != os.path.abspath(ROOT)
      and sv.replace("\\", "/").endswith("user/polyhedron/filter_presets"),
      "U2 presets are saved into user/polyhedron/filter_presets")
moved = UD.rescue_pack_files()
_need(sorted(moved) == ["franks_old.cube", "mylook.json"], "U3 rescued: %s" % ", ".join(sorted(moved)))
_need(open(UD.lut_path("shared.cube")).read() == "user shared", "U3 an existing user file is not overwritten")
_need(sorted(os.listdir(os.path.join(PACK, "luts"))) == ["README.txt", "franks_old.cube", "identity_16.cube",
                                                          "shared.cube"], "U3 nothing in the pack is touched")
_need("mylook.json" in UD.filter_preset_names() and UD.rescue_pack_files() == [], "U2/U3 listed from both, once only")

# U4 static: no writes into the pack's data folders
DATA = {"luts", "presets", "palettes", "motions"}
PACKREF = {"_PACK_ROOT", "PACK_ROOT", "PACK_LUT_DIR", "PACK_PRESET_DIR", "LUT_DIR", "PRESET_DIR"}
bad = []
for fn in sorted(os.listdir(NODES)):
    if not fn.endswith(".py"):
        continue
    tree = ast.parse(open(os.path.join(NODES, fn), encoding="utf-8").read())
    for f in ast.walk(tree):
        if not isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        writes = False
        for c in ast.walk(f):
            if isinstance(c, ast.Call):
                name = getattr(c.func, "attr", getattr(c.func, "id", ""))
                if name == "open" and any(isinstance(a, ast.Constant) and isinstance(a.value, str) and
                                          a.value[:1] in "wax" for a in c.args[1:2] + [k.value for k in c.keywords
                                                                                   if k.arg == "mode"]):
                    writes = True
                if name in ("copy", "copy2", "copyfile", "move", "makedirs", "mkdir", "save", "write_text",
                            "write_bytes"):
                    writes = True
        if not writes:
            continue
        lits = {c.value for c in ast.walk(f) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
        refs = {c.id for c in ast.walk(f) if isinstance(c, ast.Name)} | {c.attr for c in ast.walk(f)
                                                                         if isinstance(c, ast.Attribute)}
        packish = bool(refs & PACKREF) or "__file__" in refs or any("pack_dir" in r for r in refs)
        if packish and (lits & DATA or refs & {"PACK_LUT_DIR", "PACK_PRESET_DIR", "LUT_DIR", "PRESET_DIR"}):
            if fn == "ph_userdata.py" and f.name == "rescue_pack_files":
                continue                      # reads the pack, writes to the user folders (U3 drives it)
            bad.append("%s:%s" % (fn, f.name))
_need(not bad, "U4 no function writes into the pack's data folders%s" % (" (" + ", ".join(bad) + ")" if bad else ""))
FIL = open(os.path.join(NODES, "ph_filter.py"), encoding="utf-8").read()
RTS = open(os.path.join(NODES, "ph_filter_routes.py"), encoding="utf-8").read()
_need("_UD.lut_names()" in FIL and "_UD.filter_preset_names()" in FIL and "_UD.lut_path(name)" in FIL,
      "U4 the Filter lists and loads through ph_userdata")
_need(RTS.count("_UD.lut_path(") == 1 and "_UD.filter_preset_path(" in RTS and "_UD.filter_preset_save_dir()" in RTS,
      "U4 the routes serve and save through ph_userdata")

shutil.rmtree(TMP, ignore_errors=True)
print("[test_v1569] %s (%d failure(s))" % ("PASS" if not _fails else "FAIL", len(_fails)))
sys.exit(1 if _fails else 0)
