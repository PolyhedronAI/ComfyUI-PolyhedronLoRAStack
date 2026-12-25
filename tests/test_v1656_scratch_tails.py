"""v1656: scratches made from numbers reach the long ones and the gathered fragments of the harvest.

The measure (ph_film_measure, 86 harvested scratches of four sources, 20.12.2026; only these numbers are here):
elongation 10th / 50th / 90th percentile 4.96 / 12.9 / 48.0, extent (share of the frame's width) 0.0104 / 0.0245 /
0.0926, the spread of the gaps between the fragments of a mark (4+ pieces) 0.34 / 0.66 / 1.54. v1653 made 4.4 / 12.1 /
24.3, 0.0094 / 0.0198 / 0.0587 and 0.26 / 0.33 / 0.67.

  S1  the split draw: a skewed (median, 10th, 90th) comes out at its 10th, 50th and 90th percentile within 8 %; the
      plain draw (one spread) does not reach the 90th -- that was the gap
  S2  300 scratches made, measured as the bench measures: 90th percentile of the elongation >= 30, of the extent
      >= 0.068; the gaps of the fragments vary (median >= 0.42); the median stays near the harvest's (10-16, 0.020-0.030)
  S3  lines and hairs are drawn as in v1644 (not split; trails of hairs evenly slotted)
  S4  the pack's set polyhedron_wear is of v1656 and its scratches are the scratches made now
  M   mutations: SPLIT emptied -> S2 red; the fragments of a trail evenly slotted for scratches too -> S2 red
"""
import importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


def load(patch=()):
    src = open(os.path.join(NODES, "ph_film_strokes.py"), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("ph_film_strokes", loader=None))
    m.__file__ = os.path.join(NODES, "ph_film_strokes.py")
    sys.modules["ph_film_strokes"] = m
    exec(compile(src, "ph_film_strokes", "exec"), m.__dict__)
    return m


def s1(ST):
    q = (0.0151, 0.0099, 0.0549)
    r = ST._Split(np.random.default_rng(5))
    x = np.array([ST._q(r, q) for _ in range(20000)])
    p = np.percentile(x, [10, 50, 90])
    _need(all(abs(p[i] / q[[1, 0, 2][i]] - 1) < 0.08 for i in range(3)), "S1 split: %s for %s" % (np.round(p, 4), q))
    y = np.array([ST._q(np.random.default_rng(i), q) for i in range(4000)])
    _need(np.percentile(y, 90) < 0.75 * q[2], "S1 the plain draw stays short at the 90th (%.4f) -- kept for lines and hairs" % np.percentile(y, 90))


def s2(ST, quiet=False):
    import ph_film_measure as MS
    rng = np.random.default_rng(11)
    rows = []
    while len(rows) < 300:
        p = ST.make("scratch", rng)
        if p is not None:
            rows.append(MS.measures(p))
    el = np.percentile([r["elong"] for r in rows], [50, 90])
    ex = np.percentile([r["extent"] for r in rows], [50, 90])
    gc = np.median([r["gapcv"] for r in rows if "gapcv" in r])
    _need(el[1] >= 30 and ex[1] >= 0.068, "S2 the long ones: elongation 90th %.1f (harvest 48, v1653 24), extent 90th %.4f (0.093, 0.059)" % (el[1], ex[1]))
    _need(gc >= 0.42, "S2 the fragments gather: gap spread median %.2f (harvest 0.66, v1653 0.33)" % gc)
    _need(10 <= el[0] <= 16 and 0.020 <= ex[0] <= 0.030, "S2 the medians stay: elongation %.1f, extent %.4f" % (el[0], ex[0]))


def s3(ST):
    _need(ST.SPLIT == ("scratch",), "S3 only scratches are drawn split")
    seen = []
    keep = ST._body
    ST._body = lambda rng, kind, V: (seen.append(isinstance(rng, ST._Split)), keep(rng, kind, V))[1]
    try:
        r = np.random.default_rng(3)
        for _ in range(12):
            ST.make("hair", r, "trail of fragments")
            ST.make("scratch", r, "trail of fragments")
    finally:
        ST._body = keep
    _need(seen[0::2] and not any(seen[0::2]) and all(seen[1::2]), "S3 a hair's stream stays plain, a scratch's is split")


def s4(ST):
    import ph_film_pieces as PC, ph_film_synth as SY
    d = os.path.join(ROOT, "defects", SY.WEAR)
    facts = json.loads(open(os.path.join(d, "starter.json"), encoding="utf-8").read())
    ps = [p for p in PC.load_set(d) if p["type"] == "scratch"]
    again, _ = SY.make_set(SY.WEAR_SEED, SY.WEAR_PER_KIND, SY.WEAR, skip={k: v.get("skipped", []) for k, v in facts["facts"].items()},
                           make=SY.make_wear, kinds=("scratch",))
    # AMENDED v1687 (running lines made again, the rest unchanged); v1661: the set was made again (wavy scratches and hairs rare) -- version 1661, scratches still the ones made now
    _need(facts["version"] == SY.WEAR_VERSION == 1687 and sorted(PC.piece_id(p) for p in again) == sorted(p["id"] for p in ps) and len(ps) == 96,
          "S4 the pack's set is of v1661, its 96 scratches the ones made now")


ST = load()
s1(ST)
s2(ST)
s3(ST)
s4(ST)
base = list(_fails)
QUIET[0] = True
for what, patch in (("SPLIT emptied -> S2 red", [('SPLIT = ("scratch",)', 'SPLIT = ()')]),
                    ("the fragments of a trail evenly slotted for scratches too -> S2 red", [("        if isinstance(rng, _Split):\n            g = rng.gamma", "        if False:\n            g = rng.gamma")])):
    _fails.clear()
    try:
        s2(load(patch))
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M " + what)
    if not _fails:
        base.append("M " + what)
load()
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1656_scratch_tails")
sys.exit(1 if base else 0)
