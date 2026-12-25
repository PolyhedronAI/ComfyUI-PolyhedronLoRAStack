"""v1606: film damage measured into a profile (numbers, not pictures) and drawn back from it.

A synthetic overlay clip stands in for Frank's clips (md5 + origin only, never in the repo): a faint haze, three
tramlines at fixed places that go on and off, short flat scratches at about 10 degrees, light dust dots.

  P1  the three fixed places are found as tramline sites (not as dozens of short lines)
  P2  their presence is measured (on 3 of 5 frames -> about 0.6)
  P3  the scratches' main direction is the flat one (0-15 degrees), they are counted, the dust too
  P4  a clip narrower than the work width is measured at its own width (no upscaling)
  P5  the profile is plain JSON, loads back, a foreign JSON is refused
  P6  the World draws frames of the asked size; the same seed draws the same, another seed another
  P7  build_profile writes profile.json, report.png, report.txt; the check rows are there; the draw factors are stored
  P8  Defect Bank: the kind is appended after the old four; it asks for save_as and a source; the image path works
      and the bank carries the profile; the profile folder is user/polyhedron/defect_profiles
  S1  a clip of dust only has (almost) no scratches -- a speck is not a line
  M1  the scratch length gate off -> S1 red;  M2 the site gathering off -> P1 red
"""
import importlib.util, json, os, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


def load(name, patch=None):
    src = open(os.path.join(NODES, "ph_film_profile.py"), encoding="utf-8").read()
    for old, new in (patch or []):
        assert old in src, old
        src = src.replace(old, new, 1)
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(NODES, "ph_film_profile.py")
    exec(compile(src, name, "exec"), mod.__dict__)
    return mod


W, H, N = 480, 270, 40
SITES = (100, 220, 360)


def clip(lines=True, scratches=True, dust=True, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for t in range(N):
        f = np.full((H, W), 0.05, np.float32)
        if lines:
            for k, x in enumerate(SITES):
                if (t + k) % 5 < 3:                               # on 3 of 5 frames
                    f += 0.5 * np.exp(-0.5 * ((xx - x - 0.3 * np.sin(t * 0.3 + k)) / 0.9) ** 2)
        if scratches:
            for _ in range(10):
                cx, cy = rng.uniform(40, W - 40), rng.uniform(20, H - 20)
                a = np.radians(rng.uniform(5, 14))
                for s in np.linspace(-40, 40, 240):
                    px, py = int(round(cx + s * np.cos(a))), int(round(cy + s * np.sin(a)))
                    if 0 <= px < W and 0 <= py < H:
                        f[py, px] = max(f[py, px], 0.45)
        if dust:
            for _ in range(15):
                cx, cy = rng.uniform(5, W - 5), rng.uniform(5, H - 5)
                f = np.maximum(f, 0.6 * (((xx - cx) ** 2 + (yy - cy) ** 2) < 2.2).astype(np.float32))
        out.append((np.clip(np.repeat(f[..., None], 3, -1), 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.stack(out)


FP = load("plsv1606")
frames = clip()
tmp = tempfile.mkdtemp(prefix="pls1606_")
try:
    prof, aux = FP.measure(frames, name="synthetic")
    tl = prof["tramlines"]
    _need(2 <= tl["sites"]["count"] <= 5, "P1 the fixed places are found as sites (%d, three drawn)" % tl["sites"]["count"])
    pr = (tl["sites"]["presence"] or {}).get("median", 0)
    _need(0.35 <= pr <= 0.85, "P2 presence about 0.6 (%.2f)" % pr)
    h = prof["scratches"]["angle_hist"]
    _need(int(np.argmax(h)) in (0, 11), "P3 the scratches' main direction is the flat one (bin %d)" % int(np.argmax(h)))
    _need(prof["scratches"]["per_frame"] >= 3 and prof["specks"]["light"]["per_frame"] >= 5,
          "P3 scratches (%.1f) and dust (%.1f) are counted" % (prof["scratches"]["per_frame"],
                                                               prof["specks"]["light"]["per_frame"]))
    _need(prof["source"]["work_width"] == W, "P4 measured at the clip's own width (%d)" % prof["source"]["work_width"])
    pj = os.path.join(tmp, "p.json")
    open(pj, "w").write(json.dumps(prof))
    back = FP.load_profile(pj)
    _need(back["tramlines"]["sites"]["count"] == tl["sites"]["count"], "P5 the profile is plain JSON and loads back")
    open(os.path.join(tmp, "x.json"), "w").write('{"kind": "something else"}')
    try:
        FP.load_profile(os.path.join(tmp, "x.json"))
        _need(False, "P5 a foreign JSON is refused")
    except ValueError:
        _need(True, "P5 a foreign JSON is refused")
    w1 = list(FP.World(prof, 4, seed=3, width=W, height=H).frames())
    w2 = list(FP.World(prof, 4, seed=3, width=W, height=H).frames())
    w3 = list(FP.World(prof, 4, seed=4, width=W, height=H).frames())
    _need(w1[0].shape == (H, W) and len(w1) == 4, "P6 the World draws frames of the asked size")
    _need(all(np.array_equal(a, b) for a, b in zip(w1, w2)) and not np.array_equal(w1[2], w3[2]),
          "P6 same seed -> same frames, another seed -> other frames")
    p2, sheet, txt = FP.build_profile(frames, "synthetic", os.path.join(tmp, "prof"))
    _need(sorted(os.listdir(os.path.join(tmp, "prof"))) == ["profile.json", "report.png", "report.txt"],
          "P7 profile.json, report.png and report.txt are written")
    _need(len(p2["check"]["rows"]) == len(FP.CHECKS) and "drawn back and measured again" in txt and "draw" in p2,
          "P7 the check rows, the report line and the draw factors are there (%d of %d within)" % (
              p2["check"]["within"], p2["check"]["of"]))
    _need(sheet.ndim == 3 and sheet.shape[2] == 3 and sheet.dtype == np.float32, "P7 the report sheet is an RGB picture")

    # P8 the node
    import types
    fp = types.ModuleType("folder_paths"); fp.get_input_directory = lambda: tmp
    sys.modules.setdefault("folder_paths", fp)
    import ph_userdata as UD
    _old_root = UD.user_root
    UD.user_root = lambda: os.path.join(tmp, "user")
    import ph_film_defects as FD
    _need(FD.KINDS[:4] == ["auto", "specks", "gates", "overlay clip (frames on black)"]
          and FD.KINDS[4] == "measure clip -> profile", "P8 the kind is appended after the old four")
    _need(UD.defect_profile_dir() == os.path.join(tmp, "user", "defect_profiles"),
          "P8 profiles go to user/polyhedron/defect_profiles")
    node = FD.ULSDefectBank()
    for args, what in ((("", "", None), "save_as"), (("x", "", None), "a source")):
        try:
            node._profile(*args)
            _need(False, "P8 it asks for %s" % what)
        except ValueError:
            _need(True, "P8 it asks for %s" % what)
    try:
        import torch
        small = torch.from_numpy(frames[:12].astype(np.float32) / 255.0)
        bank, sh, tx = node.build("measure clip -> profile", 4.0, save_as="guard clip", image=small)
        _need("profile" in bank and bank["sprites"] == [] and tuple(sh.shape)[0] == 1 and sh.shape[-1] == 3,
              "P8 the image path works, the bank carries the profile, the sheet is an image")
        _need(os.path.isfile(os.path.join(tmp, "user", "defect_profiles", "guard_clip", "profile.json")),
              "P8 the profile is saved under its name")
    except ImportError:
        print("  skip  P8 image path (no torch)")
    UD.user_root = _old_root

    # S1 / M1 / M2
    dust = clip(lines=False, scratches=False)
    pd, _ = FP.measure(dust, name="dust")
    _need(pd["scratches"]["per_frame"] < 0.2, "S1 a clip of dust only has no scratches (%.2f)" % pd["scratches"]["per_frame"])
    _need(pd["specks"]["light"]["per_frame"] >= 10, "S1 the dust of a dust clip is all there (%.1f of 15)"
          % pd["specks"]["light"]["per_frame"])
    M1 = load("plsv1606m1", [('            if ln >= 0.6 * half and c["length"] / max(c["width"], 1.0) >= 3.0:',
                              "            if True:")])
    pm, _ = M1.measure(dust, name="dust")
    _need(pm["scratches"]["per_frame"] >= 0.2, "M1 length gate off -> specks become scratches (%.2f; S1 would fail)"
          % pm["scratches"]["per_frame"])
    M2 = load("plsv1606m2", [("    need = max(3.0, 0.03 * n) * (k / k.sum()).max()", "    need = 1e9")])
    pm2, _ = M2.measure(frames, name="m2")
    _need(pm2["tramlines"]["sites"]["count"] == 0, "M2 site gathering off -> no sites (P1 would fail)")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("[test_v1606_defect_profile] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
