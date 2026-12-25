"""v1642: the measuring bench for film defects (ph_film_measure) -- form measures, varieties, coverage.

  B1  strokes and lines land in their variety: an even straight stroke is a hairline, one with a corner is kinked,
      one in four pieces is dashed, a running line in ten pieces is beaded, an even one is clean
  B2  marks without a path: a ring is a ring, a round speck is compact, a row of crumbs is a rub mark along a line
  B3  coverage: a made set that is the harvest reaches all of it; a made set of one mark repeated reaches little
      and spreads little
  B4  report() over a library: every kind compared, the varieties' shares sum to one, the text names what is missing
  B5  nothing of a mark's form is in the report (no path, no ring, no id)
  M   mutations: NEAR opened wide -> B3 red; the beaded rule taken out -> B1 red
"""
import importlib.util, json, os, shutil, sys, tempfile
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


def load(name, file, patch=()):
    src = open(os.path.join(NODES, file), encoding="utf-8").read()
    for a, b in patch:
        assert src.count(a) >= 1, a
        src = src.replace(a, b, 1)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    m.__file__ = os.path.join(NODES, file)
    exec(compile(src, name, "exec"), m.__dict__)
    return m


def stroke(kind="scratch", n=48, L=0.06, corner=0.0, pieces=1, width=0.0005):
    t = np.linspace(-0.5, 0.5, n)
    x = np.where(t > 0, corner * t * L, 0.0)
    a = np.full(n, 0.6)
    if pieces > 1:
        a = a * ((np.floor((t + 0.5) * (2 * pieces - 1) - 1e-9) % 2) == 0)
    P = [[round(float(p), 6), round(float(q), 6)] for p, q in zip(x, t * L)]
    return {"type": kind, "light": False, "peak": 0.6, "extent": L, "length": L, "bend": 0.0, "fit": 1.0,
            "shape": {"form": "stroke", "path": P, "w": [width] * n, "a": [round(float(v), 4) for v in a]}}


def line(pieces=1):
    p = stroke("line", n=256, L=1.78, pieces=pieces, width=0.003)
    p.update(place=0.5, time={"frames": 2, "fps": 24.0, "at_least": False})
    return p


def outline(SY, O, kind, light):
    return SY._outline_piece(O.astype(np.float32), kind, light)


def run(ME):
    SY = load("ph_film_synth", "ph_film_synth.py")
    fam = lambda p: ME.family(ME.measures(p))[1]
    print("B1 strokes and lines")
    _need(fam(stroke()) == "straight hairline", "an even straight stroke is a hairline (%s)" % fam(stroke()))
    _need(fam(stroke(corner=1.6)) == "kinked (sharp corner)", "a stroke with a corner is kinked (%s)" % fam(stroke(corner=1.6)))
    _need(fam(stroke(pieces=4)) == "dashed (3+ pieces)", "a stroke in four pieces is dashed (%s)" % fam(stroke(pieces=4)))
    _need(fam(line(10)) == "beaded (8+ pieces)", "a running line in ten pieces is beaded (%s)" % fam(line(10)))
    _need(fam(line(1)) == "clean and even", "an even running line is clean (%s)" % fam(line(1)))
    print("B2 marks without a path")
    yy, xx = np.mgrid[0:120, 0:120]; r = np.hypot(xx - 60, yy - 60)
    ring = outline(SY, np.clip(1.5 - np.abs(r - 34) / 4.0, 0, 1) * 0.7, "dust", True)
    disc = outline(SY, np.clip((30 - r) / 3.0, 0, 1) * 0.7, "dirt", False)
    O = np.zeros((60, 700), np.float32)
    for i, cx in enumerate(np.linspace(30, 670, 12)):
        O = np.maximum(O, np.clip((7 - np.hypot(np.mgrid[0:60, 0:700][1] - cx, np.mgrid[0:60, 0:700][0] - 30)) / 2.0, 0, 1) * 0.6)
    chain = outline(SY, O, "abrasion", False)
    _need(ring is not None and fam(ring) == "ring or hollow", "a ring is a ring (%s)" % (ring and fam(ring)))
    _need(disc is not None and fam(disc) == "compact, hard edge", "a round speck is compact (%s)" % (disc and fam(disc)))
    _need(chain is not None and fam(chain) == "regular chain along a line", "evenly spaced crumbs are a regular chain (%s)" % (chain and fam(chain)))
    print("B3 coverage")
    rng = np.random.default_rng(7)
    H = [ME.measures(stroke(L=float(rng.uniform(0.02, 0.15)), corner=float(rng.uniform(0, 0.4)), pieces=int(rng.integers(1, 4)),
                            width=float(rng.uniform(0.0003, 0.0012)))) for _ in range(30)]
    same = ME.coverage(H, H[::2], "scratch")
    one = ME.coverage(H, [H[0]] * 6, "scratch")
    _need(same and same["far"] <= 0.2, "a made set taken from the harvest reaches it (far %.2f)" % (same or {}).get("far", 9))
    _need(one and one["far"] >= 0.5 and one["spread"] < 0.05, "one mark repeated reaches little and spreads little (far %.2f, spread %.2f)"
          % ((one or {}).get("far", -1), (one or {}).get("spread", 9)))
    _need(ME.coverage(H[:3], H, "scratch") is None, "too few marks are not compared")
    print("B4 report over a library")
    tmp = tempfile.mkdtemp()
    try:
        shutil.copytree(os.path.join(ROOT, "defects", "polyhedron_starter"), os.path.join(tmp, "polyhedron_starter"))
        ps, _ = SY.make_set(seed=99, per_kind=10, name="other")
        SY.write_set(ps, os.path.join(tmp, "other"), "other")
        rep = ME.report(tmp)
        txt = ME.as_text(rep)
        _need(rep["harvest"] == 60 and rep["made"] == 144, "sets not named as made count as harvest (%d / %d)" % (rep["harvest"], rep["made"]))
        _need(all(rep["kinds"][k]["coverage"] for k in ME.KINDS), "every kind is compared")
        _need(all(abs(sum(v["harvest"] for v in f.values()) - 1) < 0.01 and abs(sum(v["made"] for v in f.values()) - 1) < 0.01
                  for f in rep["families"].values()), "the varieties' shares sum to one in every group")
        _need(all(set(ME.FAMILIES[g]) == set(rep["families"][g]) for g in ME.FAMILIES), "every variety is listed")
        _need("coverage:" in txt and "varieties:" in txt and "scratch" in txt, "the text carries coverage, varieties and measures")
        print("B5 no form leaves")
        js = json.dumps(rep)
        _need('"path"' not in js and '"rings"' not in js and '"id"' not in js and "scratch_" not in js, "no path, ring or id in the report")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    run(load("ph_film_measure", "ph_film_measure.py"))
    real = list(_fails)
    print("M mutations")
    for name, patch, want in (("NEAR opened wide", [("NEAR = 2.0", "NEAR = 2000.0")], "one mark repeated"),
                              ("the beaded rule taken out", [('if r["runs"] >= 8:', 'if r["runs"] >= 8000:')], "beaded")):
        del _fails[:]; QUIET[0] = True
        try:
            run(load("ph_film_measure", "ph_film_measure.py", patch))
        except Exception as e:
            _fails.append("crash %s" % e)
        QUIET[0] = False
        red = any(want in f for f in _fails)
        print(("  ok    " if red else "  FAIL  ") + "mutation red: " + name)
        if not red:
            real.append("mutation stayed green: " + name)
    del _fails[:]; _fails.extend(real)
    print("\n%s" % ("ALL OK" if not _fails else "FAILED: %d\n  " % len(_fails) + "\n  ".join(_fails)))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
