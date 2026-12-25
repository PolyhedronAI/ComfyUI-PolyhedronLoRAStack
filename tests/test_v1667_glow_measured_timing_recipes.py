"""v1667: the standing glow as measured and in one colour, smooth runs of colours, one flash = one episode in the
measure, and timing recipes by name.

  S1  standing glow: one colour over the whole frame (the tone's at its peak) also with a run of colours (cyan);
      it falls off by 1/e every STAND_FALL of the width; behind a Super 8 window it starts where the picture begins;
      over 600 frames it is mostly at full strength and sinks at least once below a third
  S2  ramp_lut(): no kink -- the second difference of every run of colours stays small
  S3  the colour measure: one flash of 4 frames in a noisy clip is one episode
  T1  TIMINGS: "episodes" keeps the numbers of v1648/v1660; FRESH's time = episodes, even and the named timings;
      the browser's FRESH and LOOKS = Python's; the reel's swell has the timing's numbers ("steady": log std
      0.35, forgotten after six frames; "episodes": 0.5, still there)
  T2  time_of(): held frames are left out; ink that is new in every picture does not follow itself, slow ink does
  T3  every look names a timing; TARGETS carry the time block and compare() its rows; the Defect Bank's report
      names the timing
  M   mutations: the standing glow through the run of colours -> S1 red; no smoothing -> S2 red; the episode
      threshold by the 95th percentile -> S3 red; "steady" with swell 2 -> T1 red
"""
import importlib.util, json, os, re, sys, tempfile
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
    m.__file__ = os.path.join(NODES, file); m.__package__ = ""
    exec(compile(src, name, "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1667_")
UD.user_root = lambda: tmp
import ph_film_recipe as RC
import ph_film_leak as LK0
import ph_film_colour as FC0
SEED = 2094697661


def s1(LK):
    H, W = 60, 200
    x = np.full((H, W, 3), 0.2, np.float32)
    y = LK.lay(x, [], 0, 1440, 1.0, "cyan", "colour", "standing glow", SEED)
    li = 1.0 - (1.0 - y) / (1.0 - x)                        # the light laid on
    on = li.max(-1) > 0.03
    hue = li[on] / li[on].max(-1, keepdims=True)
    _need(float(np.abs(hue - hue.mean(0)).max()) < 0.02, "S1 one colour over the whole frame (spread %.3f)" % float(np.abs(hue - hue.mean(0)).max()))
    a = np.array([float(LK.field_standing(SEED, W, H, 0)[:, c].mean()) for c in (2, 2 + int(LK.STAND_FALL * W))])
    _need(abs(a[1] / a[0] - math_e()) < 0.08, "S1 it falls off by 1/e every STAND_FALL of the width (%.2f)" % (a[1] / a[0]))
    b = RC.bank_of(text=RC.fresh_text(level="worn print", seed=SEED, look="super 8 home movie"))
    st = RC.picture_start(b)
    col = LK.field_standing(SEED, W, H, 0, st).mean(0)
    i0, i1 = int(st * W), int((st + LK.STAND_FALL) * W)
    _need(st > 0.2 and col[i0] > 0.9 * col.max() and abs(col[i1] / col[i0] - math_e()) < 0.1 and RC.picture_start(RC.bank_of(text=RC.fresh_text(level="worn print", seed=SEED, gate="none"))) == 0.0,
          "S1 behind a Super 8 window the glow starts where the picture begins (%.2f)" % st)
    t = np.array([float(LK.field_standing(SEED, 40, 30, f).max()) for f in range(600)])
    _need(np.median(t) > 0.9 * t.max() and t.min() < t.max() / 3.0, "S1 mostly at full strength, sinking now and then (median %.2f, min %.2f of %.2f)" % (np.median(t), t.min(), t.max()))


def math_e():
    return 1.0 / 2.718281828


def s2(LK):
    LK._LUT.clear()
    worst = max(float(np.abs(np.diff(LK.ramp_lut(t), 2, axis=0)).max()) for t in LK.RAMPS)
    LK._LUT.clear()
    _need(worst < 0.0015, "S2 the runs of colours have no kink (largest second difference %.4f)" % worst)


def s3(FC):
    rng = np.random.default_rng(3)
    F = np.clip(0.3 + rng.normal(0, 0.02, (120, 48, 64, 1)) + rng.normal(0, 0.01, (120, 1, 1, 1)), 0, 1).repeat(3, -1).astype(np.float32)
    F[50:54] = np.clip(F[50:54] + 0.3, 0, 1)
    e = FC.measure(F, width=64, fps=24.0)["episodes"]
    _need(e["count"] == 1 and e["frames"][1] == 4.0, "S3 one flash is one episode (%s)" % e)


def t1(RCm, FC):
    e = RCm.TIMINGS["episodes"]
    _need((e["tau"], e["swell"], e["on"], e["off"], e["line_swell"]) == (20.0, 0.5, 3.0, 22.0, 2.5), "T1 'episodes' keeps its numbers")
    _need(RCm.FRESH["time"] == ["episodes", "even"] + [k for k in RCm.TIMINGS if k != "episodes"] and RCm.fresh_choice("time", "nonsense") == "episodes"
          and RCm.parse(RCm.fresh_text(level="worn print", seed=1, time="steady"))["time"] == "steady", "T1 FRESH's time and the recipe carry the named timings")
    js = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
    fj = json.loads(re.search(r"export const FRESH = (\{.*?\});", js).group(1)); lj = json.loads(re.search(r"export const LOOKS = (\{.*?\}\});", js).group(1))
    _need(fj == RC.FRESH and lj == RC.LOOKS, "T1 the browser's FRESH and LOOKS = Python's")
    b = lambda tm: RCm.bank_of(text=RCm.fresh_text(level="badly scratched", seed=SEED, gate="none", leak="none", slip="none", time=tm))
    sw = {tm: np.log(RCm.world(b(tm), 1440, SEED, 64, 48).swell) for tm in ("steady", "episodes")}
    ac6 = lambda v: float(np.corrcoef(v[:-6], v[6:])[0, 1])
    _need(abs(sw["steady"].std() - 0.35) < 0.06 and abs(sw["episodes"].std() - 0.5) < 0.08 and ac6(sw["steady"]) < 0.35 < 0.6 < ac6(sw["episodes"]),
          "T1 the reel's swell: 'steady' %.2f and gone after six frames (%.2f), 'episodes' %.2f and still there (%.2f)" % (sw["steady"].std(), ac6(sw["steady"]), sw["episodes"].std(), ac6(sw["episodes"])))


def t2(FC):
    rng = np.random.default_rng(1)
    def clip(amount):
        F = np.full((len(amount) * 2, 48, 96, 3), 0.3, np.float32)
        for i, k in enumerate(amount):
            for _ in range(int(k)):
                y, x = int(rng.integers(0, 48)), int(rng.integers(0, 94))
                F[2 * i, y, x:x + 2] = 0.9
            F[2 * i + 1] = F[2 * i]                         # every picture held once
        return F
    fast = FC.time_of(clip(rng.integers(5, 60, 80)), width=96)
    slow = FC.time_of(clip(30 + 25 * np.sin(np.arange(80) / 8.0)), width=96)
    _need(fast["pictures"] == 80 and fast["next"] < 0.3 and slow["next"] > 0.7 and slow["forgets_after"] > 3, "T2 held frames left out; new ink %.2f, slow ink %.2f (forgets after %s)" % (fast["next"], slow["next"], slow["forgets_after"]))


def t3(FC):
    _need(all(v["time"] in RC.TIMINGS for v in RC.LOOKS.values()) and RC.LOOKS["super 8 home movie"]["time"] == "slow drift", "T3 every look names a timing")
    t = FC.TARGETS["burnt leader"]
    rows = FC.compare(t, t)
    _need(all(v.get("time") for v in FC.TARGETS.values()) and sum(1 for r in rows if r[0].startswith(("marks: ink", "marks: calm", "running line"))) == 5 and all(r[3] in (True, None) for r in rows),
          "T3 the targets carry the time of the marks and compare() reads it")
    d = open(os.path.join(NODES, "ph_film_defects.py"), encoding="utf-8").read()
    _need("timing '%s': it forgets itself after %g pictures" in d, "T3 the Defect Bank's report names the timing")


def mutations():
    QUIET[0] = True
    for name, fn in (("the standing glow through the run of colours", lambda: s1(load("lk_m", "ph_film_leak.py", [("            if one:  ", "            if False:")]))),
                     ("no smoothing", lambda: s2(load("lk_m2", "ph_film_leak.py", [('mode="valid") if n >= 64 else v', 'mode="valid") if False else v')]))),
                     ("episode threshold by the 95th percentile", lambda: s3(load("fc_m", "ph_film_colour.py", [("np.percentile(lum, 99.5)", "np.percentile(lum, 95)")]))),
                     ("'steady' with swell 2", lambda: t1(load("rc_m", "ph_film_recipe.py", [('"steady": {"tau": 2.5, "swell": 0.35,', '"steady": {"tau": 20.0, "swell": 2.0,')]), FC0))):
        n0 = len(_fails)
        fn()
        red = len(_fails) > n0
        del _fails[n0:]
        QUIET[0] = False
        _need(red, "M  mutation '%s' turns the guard red" % name)
        QUIET[0] = True
    QUIET[0] = False


if __name__ == "__main__":
    s1(LK0); s2(LK0); s3(FC0); t1(RC, FC0); t2(FC0); t3(FC0)
    mutations()
    print("FAILED: " + "; ".join(_fails) if _fails else "PASS test_v1667_glow_measured_timing_recipes")
    sys.exit(1 if _fails else 0)
