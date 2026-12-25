"""v1607: the defect profile measures in far less memory -- a clip of 312 frames took ComfyUI to 6.3 GB in v1606.

Peak memory is traced (tracemalloc sees numpy) on the synthetic overlay clip of test_v1606 and set against the size of
the clip itself, so the bound does not depend on the frame size.

  R1  measure() peaks below 9 x the clip's bytes (v1607: 7.6 x; layers in float32: 9.2 x)
  R2  build_profile() (measure, calibrate, draw back, measure again) peaks below 10.5 x (v1607: 7.2 x; drawing kept as float RGB: 10.9 x)
  R3  measure() takes grey frames (H, W) -- the drawing is measured that way
  R4  the profile from grey frames equals the one from the same frames as RGB
  M1  sampled layers kept in full precision -> R1 red;  M2 the drawing kept as float RGB -> R2 red
"""
import importlib.util, os, shutil, sys, tempfile, tracemalloc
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


# the synthetic clip of test_v1606 (taken from its source, so both guards measure the same thing)
_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)
frames = _ns["clip"]()
CLIP = float(frames.nbytes)


def peak_measure(FP):
    tracemalloc.start()
    tracemalloc.reset_peak()
    FP.measure(frames, name="mem")
    p = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return p / CLIP


def peak_build(FP, tmp):
    tracemalloc.start()
    tracemalloc.reset_peak()
    FP.build_profile(frames, "mem", os.path.join(tmp, "p"))
    p = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return p / CLIP


tmp = tempfile.mkdtemp(prefix="pls1607_")
try:
    FP = load("plsv1607")
    r1 = peak_measure(FP)
    _need(r1 < 9.0, "R1 measure() peaks at %.1f x the clip (below 9)" % r1)
    r2 = peak_build(FP, tmp)
    _need(r2 < 10.5, "R2 build_profile() peaks at %.1f x the clip (below 10.5)" % r2)
    grey = [(0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2] + 0.5).astype(np.uint8) for f in frames]
    try:
        pg, _ = FP.measure(grey, name="grey")
        _need(True, "R3 measure() takes grey frames")
        pc, _ = FP.measure(np.stack([np.repeat(g[..., None], 3, -1) for g in grey]), name="grey")
        same = all(pg[k] == pc[k] for k in ("tramlines", "scratches", "specks", "haze"))
        _need(same, "R4 grey frames give the same profile as the same frames in RGB")
    except Exception as e:
        _need(False, "R3 measure() takes grey frames (%s)" % e)
    M1 = load("plsv1607m1", [("comp_frames[t] = (T.astype(np.float16), D.astype(np.float16), V.astype(np.float16))",
                              "comp_frames[t] = (T.astype(np.float32), D.astype(np.float32), V.astype(np.float32))"),
                             ("bgs[t] = bg.astype(np.float16)", "bgs[t] = bg.astype(np.float32)")])
    m1 = peak_measure(M1)
    _need(m1 >= 9.0, "M1 layers in full precision -> %.1f x (R1 would fail)" % m1)
    M2 = load("plsv1607m2", [("        gen.append((np.clip(g, 0.0, 1.0) * 255 + 0.5).astype(np.uint8))",
                              "        gen.append(np.repeat(np.asarray(g, np.float32)[..., None], 3, -1))")])
    m2 = peak_build(M2, tmp)
    _need(m2 >= 10.5, "M2 drawing kept as float RGB -> %.1f x (R2 would fail)" % m2)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("[test_v1607_profile_memory] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
