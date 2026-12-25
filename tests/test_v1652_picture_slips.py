"""v1652: the picture slips in the window (ph_film_slip) -- defect generator D6, third part.

  S1  a plan: as often a minute as asked; a jump stands off by 4 to 45 % of the pitch for 2 to 12 frames, one in four
      rolls through a whole pitch; the same seed the same plan
  S2  a frame standing off: the frame line is in view where it belongs, 1.74 % of the pitch thick and dark; the rows
      on both sides are the picture's own; off by nothing or by a whole pitch it is the frame itself
  S3  in time: nothing outside the episode; a jump holds its place and trembles; a roll runs through steadily
  S4  FX Film itself: the film without slips, changed in the episode's frames only; the frame line stays inside the
      window (the window is laid last); damage 0 and "slip": "none" give none; the reports name it
  M   mutation: the recipe's path without the slip -> S4 red
"""
import importlib, importlib.util, json, os, shutil, sys, tempfile, types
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


import ph_film_slip as S
SEED = 2094697661


def s1():
    eps = [e for s in range(60) for e in S.plan(1440, SEED + s, 4.0)]
    j = [e for e in eps if not e["roll"]]; r = [e for e in eps if e["roll"]]
    _need(len(eps) == 240 and all(0.04 <= abs(e["by"]) <= 0.45 and 2 <= e["n"] <= 12 for e in j) and all(abs(e["by"]) == 1.0 and 5 <= e["n"] <= 14 for e in r),
          "S1 jumps stand off by 4 to 45 % of the pitch for 2 to 12 frames; rolls run a whole pitch in 5 to 14")
    _need(0.15 < len(r) / 240.0 < 0.35 and 0.35 < np.mean([e["by"] > 0 for e in eps]) < 0.65, "S1 one in four rolls through (%.2f); up as often as down" % (len(r) / 240.0))
    c = [len(S.plan(1440, SEED + s, 0.5)) for s in range(200)]
    _need(set(c) == {0, 1} and abs(np.mean(c) - 0.5) < 0.1 and S.plan(1440, SEED, 0.0) == [] and S.plan(1440, SEED, 2.0) == S.plan(1440, SEED, 2.0) != S.plan(1440, SEED + 1, 2.0),
          "S1 as often a minute as asked (0.5 -> %.2f); the same seed the same plan" % np.mean(c))
    _need(S.per_minute("light wear") == 0 and 0 < S.per_minute("worn print") < S.per_minute("badly scratched"), "S1 a film in good shape does not slip")


def s2():
    H = 1000
    x = (np.arange(H, dtype=np.float32)[:, None, None] / H * 0.5 + 0.4) * np.ones((1, 8, 3), np.float32)
    y = S.stand(x, 0.25)
    line = np.where(y[:, 0, 0] < 0.2)[0]; P = H * (1 + S.LINE)
    _need(abs(len(line) - S.LINE * H) <= 1.5 and abs(line.mean() - (H - 0.25 * P + S.LINE * H / 2)) < 1.5 and float(y[line[2]:line[-2], 0, 0].max()) < 0.03,
          "S2 the frame line: %d rows of 1000 (1.74 %%), around row %.0f, dark" % (len(line), line.mean()))
    _need(abs(float(y[0, 0, 0]) - float(x[int(0.25 * P), 0, 0])) < 1e-3 and abs(float(y[-1, 0, 0]) - float(x[int(H - 1 + 0.25 * P - P), 0, 0])) < 2e-3,
          "S2 above the line the picture, below it the next picture's top")
    _need(np.allclose(S.stand(x, 0.0), x, atol=1e-6) and np.allclose(S.stand(x, 1.0), x, atol=1e-4) and np.allclose(S.stand(x, -1.0), x, atol=1e-4) and S.stand(x, -0.3).shape == x.shape,
          "S2 off by nothing or by a whole pitch: the frame itself")


def s3():
    j = {"t": 100, "n": 8, "roll": False, "by": 0.2, "seed": 5}; r = {"t": 300, "n": 10, "roll": True, "by": -1.0, "seed": 6}
    _need(S.shift(j, 99, 1440) is None and S.shift(j, 108, 1440) is None and S.shift(j, 100, 1440) is not None and S.shift(dict(j, t=1438), 2, 1440) is not None,
          "S3 nothing outside the episode; over the end of a loop it goes on")
    a = np.array([S.shift(j, 100 + k, 1440) for k in range(8)]); b = np.array([S.shift(r, 300 + k, 1440) for k in range(10)])
    _need(abs(a.mean() - 0.2) < 0.003 and 0.0005 < a.std() < 0.004, "S3 a jump holds its place and trembles (%.2f %% of the height)" % (100 * a.std()))
    _need(np.all(np.diff(b) < 0) and -1.0 < b[-1] < -0.9 and -0.1 < b[0] < 0, "S3 a roll runs through steadily")
    x = np.random.default_rng(1).random((60, 8, 3)).astype(np.float32)
    _need(S.lay(x, [j], 50, 1440) is x and S.lay(x, [], 100, 1440) is x and not np.array_equal(S.lay(x, [j], 101, 1440), x), "S3 laid only while it slips")


def pack(pk, tmp, patch=()):
    for m in (pk, pk + ".nodes"):
        q = types.ModuleType(m)
        q.__path__ = [ROOT if m == pk else NODES]
        sys.modules[m] = q
    importlib.import_module(pk + ".nodes.ph_userdata").user_root = lambda: tmp
    if patch:
        src = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
        for a, b in patch:
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        m = types.ModuleType(pk + ".nodes.ph_fx_nodes")
        m.__file__ = os.path.join(NODES, "ph_fx_nodes.py"); m.__package__ = pk + ".nodes"
        sys.modules[pk + ".nodes.ph_fx_nodes"] = m
        exec(compile(src, "ph_fx_nodes", "exec"), m.__dict__)
    return importlib.import_module(pk + ".nodes.ph_fx_nodes"), importlib.import_module(pk + ".nodes.ph_film_recipe"), importlib.import_module(pk + ".nodes.ph_film_defects")


def s4(FXN, R, FD, rest=True):
    import torch
    TXT = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "light wear", "seed": SEED, "fresh": True, "leak": "none"}, **k))
    it = FXN.ULSFXFilm.INPUT_TYPES()["required"]
    base = {k: v[1]["default"] if len(v) > 1 and "default" in v[1] else v[0][0] for k, v in it.items() if k != "image"}
    ramp = torch.linspace(0.3, 0.8, 120)[None, :, None, None].expand(48, 120, 240, 3).contiguous()

    def film(text, **kw):
        q = FXN.ULSFXFilm().apply(ramp, **dict(base, bank=R.bank_of(text=text), loop_frames=48, pattern_seed=SEED, **kw))["result"]
        return q[0].numpy(), q[1]
    on, ron = film(TXT(slip=30, gate="none"))
    off, roff = film(TXT(slip="none", gate="none"))
    eps, n = R.slips(R.bank_of(text=TXT(slip=30)), 1.0, SEED, 48)
    lit = np.zeros(48, bool)
    for e in eps:
        lit[[(e["t"] + k) % 48 for k in range(e["n"])]] = True
    d = np.abs(on - off).reshape(48, -1)
    _need(len(eps) == 1 and lit.any() and not lit.all() and d[~lit].max() < 1e-6 and (d[lit].max(1) > 0.2).all(), "S4 FX Film: changed in the episode's %d frames only" % lit.sum())
    f = int(np.where(lit)[0][len(np.where(lit)[0]) // 2])
    _need(float(on[f].mean((1, 2)).min()) < 0.06 and "the picture slips 1 time" in ron and "slips" not in roff, "S4 the frame line is in the picture; the report names the slip")
    if not rest:
        return
    win, _ = film(TXT(slip=30), gate=1.0)
    _need(float(win[f][:, 0].mean()) < 0.12 and float(win[f][:, -1].mean()) < 0.12, "S4 the window stands: its border is laid over the slipped frame")
    z, _ = film(TXT(slip=30, gate="none"), damage=0.0)
    _need(np.allclose(z, ramp.numpy(), atol=1e-6) and R.parse(TXT())["slip"] == 0 and R.parse(TXT(level="worn print"))["slip"] == 0.5 and R.parse(TXT(slip="none", level="worn print"))["slip"] == 0
          and R.bank_of(text=json.dumps({"v": 2, "level": "worn print", "seed": 3}))["recipe"].get("slip") is None, "S4 damage 0: none; the recipe: by the wear level, a number, none")
    _, _, rep = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=TXT(level="worn print"))
    _, _, rep2 = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=TXT())
    _need("the picture slips in the window: about 0.5 times a minute" in rep and "set, not measured" in rep and "the picture slips in the window: never" in rep2, "S4 the Defect Bank's report names it, and that it is set")


s1(); s2(); s3()
base = list(_fails)
if importlib.util.find_spec("torch"):
    tmp = tempfile.mkdtemp(prefix="pls1652_")
    s4(*pack("plsn1652", tmp))
    base = list(_fails)
    QUIET[0] = True
    _fails.clear()
    try:
        s4(*pack("plsm1652", tmp, [("y = _RC.slip(_RC.light(y, recipe, dm, rs, frame, rl), recipe, dm, rs, frame, rl)", "y = _RC.light(y, recipe, dm, rs, frame, rl)")]), rest=False)
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M the recipe's path without the slip -> red")
    if not _fails:
        base.append("M")
    shutil.rmtree(tmp, ignore_errors=True)
else:
    print("  skip  S4 (no torch)")
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1652_picture_slips")
sys.exit(1 if base else 0)
