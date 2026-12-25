"""v1609: a defect profile run says what it is doing. In v1608 the node printed 'measuring frame 0 of 240' and then
nothing for many minutes (it printed only frames that were both sampled and a multiple of 48 -- only frame 0).

  Q1  the stages come in order: measuring the clip, tuning rounds 1..4, drawing back, measuring the drawing
  Q2  the measuring reports at least every tenth of the frames, the last frame included -- for the clip and the drawing
  Q3  the node prints each line with its profile name
  M1  the every-tenth report taken out -> Q2 red
"""
import importlib.util, os, re, shutil, sys, tempfile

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


_src = open(os.path.join(HERE, "test_v1606_defect_profile.py"), encoding="utf-8").read().split('FP = load("plsv1606")')[0]
_ns = {"__file__": os.path.join(HERE, "test_v1606_defect_profile.py")}
exec(compile(_src, "v1606_clip", "exec"), _ns)
frames = _ns["clip"]()
N = len(frames)


def run(FP, tmp):
    msgs = []
    FP.build_profile(frames, "prog", os.path.join(tmp, "p"), progress=msgs.append)
    return msgs


def tenths(msgs):
    """per measuring pass (clip, drawing): the frame numbers reported."""
    passes, cur = [], None
    for m in msgs:
        if m in ("measuring the clip", "measuring the drawing"):
            cur = []
            passes.append(cur)
        k = re.match(r"measuring frame (\d+) of (\d+)", m)
        if k and cur is not None:
            cur.append(int(k.group(1)))
    return passes


def every_tenth(p):
    if not p or p[-1] != N:
        return False
    marks = [0] + p
    return max(b - a for a, b in zip(marks, marks[1:])) <= max(1, N // 10)


tmp = tempfile.mkdtemp(prefix="pls1609_")
try:
    msgs = run(load("plsv1609"), tmp)
    stages = [m for m in msgs if not m.startswith(("measuring frame", "reading frame"))]
    want = (["measuring the clip"] + ["tuning the drawing, round %d of 4" % k for k in range(1, 5)]
            + ["drawing %d frames back from the profile" % N, "measuring the drawing",
               "measuring the colour of the light and the cadence"])   # AMENDED v1665: the colour measure (v1664) is the last stage
    _need(stages == want, "Q1 stages in order (%s)" % " / ".join(stages))
    ps = tenths(msgs)
    _need(len(ps) == 2 and all(every_tenth(p) for p in ps),
          "Q2 every tenth of the frames reported, last included (clip %s, drawing %s)" % tuple((ps + [[], []])[:2]))
    src = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
    _need('"[PLS] Defect profile %s: %s" % (str(save_as).strip(), msg)' in src and "if t % 48 == 0" not in src,
          "Q3 the node prints every line with its profile name")
    m1 = run(load("plsv1609m1", [("        if progress and (t % max(1, n // 10) == 0 or t == n - 1):",
                                   "        if False:")]), tmp)
    _need(not any(every_tenth(p) for p in tenths(m1)), "M1 every-tenth report out -> no pass reports its frames (Q2 red)")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("[test_v1609_profile_progress] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
