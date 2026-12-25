"""v1682: the projector's lamp on the wall (a hot spot) and the frames that hold two pictures (a slower film shown on a
wall: the picture changes while the camera's shutter is open -- what a cut on a filmed-off-the-wall reel shows).

  H1  the lamp: brightest near the middle, an edge's middle at 0.70 to 0.84 of it, corners darker still, no step; the
      light's middle within SPOT_OFF; the middle never above SPOT_LIFT; much 0 = even
  H2  the switch: with a film shown on a wall by default, "none" = the picture as before v1682; without a wall nothing
  H3  only the film's light falls off: a black picture under the veil stays even
  T1  taken(): 16 pictures in 24 frames -- one frame in three holds two; the shares sum to 1; 12 pictures: none; as the
      clip and a film not shown: none; the picture held is hold()'s
  T2  a cut in a real FX Film run (at a change that falls into an open shutter -- every second one at 16): exactly one
      frame between the two scenes, and it is a mix of both; "screen": "none":
      no such frame
  T3  the Film Monitor's frame() = FX Film's run on that clip, the frame at the cut included
  J1  FRESH / LOOKS Python = browser, the row "lamp" is there; the console takes --lamp
  M   mutations: an even lamp -> H1; the veil under the lamp -> H3; the second picture not taken -> T2
"""
import json, os, re, subprocess, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
import importlib.util
_fails, QUIET = [], [False]


def _need(c, m):
    if not c:
        _fails.append(m)
    if not QUIET[0]:
        print(("  ok    " if c else "  FAIL  ") + m)
    return bool(c)


import ph_film_recipe as RC
import ph_film_screen as SC0
pk = types.ModuleType("plsfx"); pk.__path__ = [NODES]; sys.modules["plsfx"] = pk
import importlib
FXN = importlib.import_module("plsfx.ph_fx_nodes")
RCP = importlib.import_module("plsfx.ph_film_recipe")
SCP = RCP._mod("ph_film_screen")
SEED = 2094697661
T = lambda **k: json.dumps(dict({"v": 2, "picks": [], "level": "faint (barely visible)", "seed": SEED, "fresh": True, "leak": "none", "slip": "none"}, **k))
JSB = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()


def patched(pairs):
    src = open(os.path.join(NODES, "ph_film_screen.py"), encoding="utf-8").read()
    for a, b in pairs:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    m = types.ModuleType("sc_t"); exec(compile(src, "sc_t", "exec"), m.__dict__)
    return m


def h1(SC):
    ok, lo, hi = True, 1.0, 0.0
    for sd in range(SEED, SEED + 6):
        for a in (4 / 3.0, 16 / 9.0, 9 / 16.0):
            o = SC.spot(sd, a); g = SC.spot_field(o, 320, int(round(320 / a)))
            m = float(g.max()); iy, ix = np.unravel_index(int(g.argmax()), g.shape)
            e = float(1.0 / (1.0 + o["k"] * 0.25) ** 2); lo, hi = min(lo, e), max(hi, e)
            ok = ok and 0.70 <= e <= 0.84 and abs((ix + 0.5) / 320 - 0.5) <= SC.SPOT_OFF + 0.01 and abs((iy + 0.5) / g.shape[0] - 0.5) <= SC.SPOT_OFF + 0.01
            ok = ok and m <= SC.SPOT_LIFT + 1e-3 and max(g[0, 0], g[0, -1], g[-1, 0], g[-1, -1]) < 0.9 * m and float(np.abs(np.diff(g, axis=1)).max()) < 0.01
    _need(ok, "H1 brightest near the middle, an edge at %.2f to %.2f of it, corners darker, no step, the middle held" % (lo, hi))
    _need(np.allclose(SC.spot_field(SC.spot(SEED), 32, 24, 0.0), 1.0), "H1 much 0 = even")


def h2():
    x = np.full((60, 80, 3), 0.5, np.float32)
    wall, none, plain = RC.bank_of(text=T(screen="projected")), RC.bank_of(text=T(screen="projected", lamp="none")), RC.bank_of(text=T(lamp="hot spot", gate="super 8"))
    a, b = RC.screen(x, wall, 1.0, SEED, 0), RC.screen(x, none, 1.0, SEED, 0)
    _need(float(a[30, 40, 0] / a[2, 2, 0]) > 1.1 and np.allclose(b, SC0.shown(x, SEED, 0)) and float(np.ptp(b[..., 0])) < 1e-6 and RC.screen(x, plain, 1.0, SEED, 0) is x,
          "H2 on by default on a wall, none = even as before, without a wall nothing")


def h3(SC):
    k = SC.shown(np.zeros((40, 60, 3), np.float32), SEED, 0, 0, 1.0, True)
    _need(float(np.ptp(k[..., 0])) < 1e-6 and float(k.mean()) > 0.1, "H3 the room's light on a black picture stays even")


def t1(SC):
    t = [SC.taken(s, 16) for s in range(48)]
    two = [s for s, v in enumerate(t) if len(v) == 2]
    _need(two == list(range(1, 48, 3)) and all(abs(sum(w for _, w in v) - 1) < 1e-9 and v[0][0] == RC.hold(s, 16) for s, v in enumerate(t)) and all(t[s][1][0] == RC.hold(s + 1, 16) for s in two),
          "T1 16 in 24: one frame in three holds the next picture too, shares sum to 1")
    _need(all(len(SC.taken(s, 12)) == 1 for s in range(48)) and any(len(SC.taken(s, 18)) == 2 for s in range(8)), "T1 12 in 24: none; 18: some")
    a, b = RC.bank_of(text=T(cadence=16)), RC.bank_of(text=T(screen="projected"))
    _need(all(RC.taken(a, 1.0, s) == [(RC.hold(s, 16), 1.0)] and RC.taken(b, 1.0, s) == [(s, 1.0)] for s in range(12)), "T1 not on a wall, or as the clip: one picture")


def clip(n=12, cut=4, h=48, w=64):
    c = np.full((n, h, w, 3), 0.15, np.float32); c[cut:] = 0.75
    return c


def run(text, c):
    import inspect
    b = RCP.bank_of(text=text)
    kw = {}
    for grp in FXN.ULSFXFilm.INPUT_TYPES().values():
        for k, v in grp.items():
            if isinstance(v, tuple) and len(v) > 1 and isinstance(v[1], dict) and "default" in v[1]:
                kw[k] = v[1]["default"]
    kw.update(pattern_seed=SEED, damage=1.0, gate=0.0, fade=0.0, flicker=0.0, weave=0.0, leak=0.0, burn=0.0, loop_frames=0)
    kw.pop("preset", None); kw.pop("image", None)
    if "wear_blend" in kw:
        kw["wear_blend"] = RC.AS_FOUND if RC.AS_FOUND in FXN.ULSFXFilm.INPUT_TYPES()["required"].get("wear_blend", (kw["wear_blend"],))[0] else kw["wear_blend"]
    import torch
    r = FXN.ULSFXFilm().apply(torch.from_numpy(c), "custom", bank=b, **kw)["result"]
    return np.asarray(r[0]), r[1], kw


def t2():
    c = clip()
    on, rep, kw = run(T(cadence=16, screen="projected", lamp="none"), c)
    off, _r, _k = run(T(cadence=16, screen="none"), c)
    m, q = on[:, 8:40, 8:56].mean((1, 2, 3)), off[:, 8:40, 8:56].mean((1, 2, 3))
    lo, hi = m[:4].mean(), m[-4:].mean()
    mid = [i for i, v in enumerate(m) if lo + 0.15 * (hi - lo) < v < hi - 0.15 * (hi - lo)]
    mq = [i for i, v in enumerate(q) if 0.25 < v < 0.65]
    _need(len(mid) == 1 and not mq and "taken while the picture changed" in rep, "T2 the cut: one frame of both scenes on the wall (frame %s, %.2f between %.2f and %.2f), none otherwise" % (mid, m[mid[0]] if mid else -1, lo, hi))
    return c, on, kw


def t3(c, on, kw):
    b = RC.bank_of(text=T(cadence=16, screen="projected", lamp="none"))
    w = 0.0
    for s in range(len(c)):
        f = RC.hold(s, 16)
        y = RC.frame(c[f], b, SEED, f, 0, 1.0, kw.get("defect_size", 1.0), kw.get("clip_line_width", 1.0), kw["wear_blend"], 0.0, shot=s, other=lambda g: c[min(g, len(c) - 1)])
        w = max(w, float(np.abs(y - on[s]).max()))
    _need(w < 2e-3, "T3 the monitor's frame = the run, the cut included (off by %.5f at most)" % w)


def j1():
    fj = json.loads(re.search(r"export const FRESH = (\{.*?\});", JSB).group(1)); lj = json.loads(re.search(r"export const LOOKS = (\{.*?\}\});", JSB).group(1))
    _need(fj == RC.FRESH and lj == RC.LOOKS and '["lamp", "lamp",' in JSB and all("lamp" in v for v in RC.LOOKS.values()), "J1 FRESH and LOOKS: Python = browser, the row 'lamp' is there")
    r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "fresh", "worn print", "--screen", "projected", "--lamp", "none"], capture_output=True, text=True)
    if r.returncode:
        r = subprocess.run([sys.executable, os.path.join(NODES, "ph_film_recipe.py"), "fresh", "--level", "worn print", "--screen", "projected", "--lamp", "none"], capture_output=True, text=True)
    _need('"lamp":"none"' in r.stdout, "J1 the console takes --lamp %s" % r.stderr[-200:])


h1(SC0); h2(); h3(SC0); t1(SC0); c, on, kw = t2(); t3(c, on, kw); j1()
base = list(_fails); QUIET[0] = True


def no_second():
    keep = SCP.taken
    SCP.taken = lambda s, cad, much=1.0: keep(s, cad, much)[:1] if len(keep(s, cad, much)) == 1 else [(keep(s, cad, much)[0][0], 1.0)]
    try:
        t2()
    finally:
        SCP.taken = keep


for name, fn in (("an even lamp", lambda: h1(patched([('norm / (1 + k', 'norm / (1 + k'), ("return (1.0 + float(much) * (o[\"norm\"] / (q * q) - 1.0))", "return (1.0 + 0.0 * (o[\"norm\"] / (q * q) - 1.0))")]))),
                 ("the veil under the lamp", lambda: h3(patched([("    return (veil(x, much) * np.float32(", "    return (veil(x, much) * spot_field(spot(seed), x.shape[1], x.shape[0])[..., None] * np.float32(")]))),
                 ("the second picture not taken", no_second)):
    _fails.clear(); fn()
    print(("  ok    " if _fails else "  FAIL  ") + "mutation '%s' is caught" % name)
    if not _fails:
        base.append("mutation " + name)
print("test_v1682: %s" % ("RED: " + "; ".join(base) if base else "all green"))
sys.exit(1 if base else 0)
