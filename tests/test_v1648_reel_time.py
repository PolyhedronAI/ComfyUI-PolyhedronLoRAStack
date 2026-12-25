"""v1648: the time of a film made fresh (ph_film_recipe.World._reel) -- wear in episodes, running lines at places.

  T1  no mark is added or lost by the time: every kind but the lines has the same marks as the even film, and the
      lines show for the same number of frames in all
  T2  wear swells and ebbs: marks per 24 frames vary more than on the even film, the worst stretch at least twice
      the median one; the reel's swell is there frame by frame with mean 1; a bundle's companions stay with it
  T3  a running line that stood longer than two frames is a place: several short shows (median 2 to 5 frames) at
      the same spot of the frame, with breaks between them (median 12 to 40 frames); a line of one or two frames
      stays a single flash
  T4  "time": "even" in the recipe gives the film of v1647 (by digest); a recipe that is not made fresh has no
      time of its own; a loop too short for places keeps its lines whole
  T5  the Defect Bank says in its report how the marks come in time; run and pane take the same; same seed same film
  M   mutations: no swell -> T2 red; places not parted -> T3 red
"""
import collections, hashlib, importlib.util, json, os, shutil, sys, tempfile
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
    sys.modules[name] = m
    exec(compile(src, name, "exec"), m.__dict__)
    return m


import ph_userdata as UD
tmp = tempfile.mkdtemp(prefix="pls1648_")
UD.user_root = lambda: tmp
BLEND = "auto (scratches light, dirt dark)"
TXT = lambda lv="heavily worn", **k: json.dumps(dict({"v": 2, "picks": [], "level": lv, "seed": 2094697661, "fresh": True}, **k))
N = 1440


def film(RC, txt, n=N, seed=2094697661):
    b = RC.bank_of(text=txt)
    RC._worlds.clear()
    return RC.world(b, n, seed, 640, 360, 1.0, 1.0, 1.0, BLEND)


def per24(wd):
    per = np.zeros(wd.n)
    for e in wd.events:
        if e["kind"] != "line":
            per[e["t"] % wd.n] += 1
    return np.convolve(np.r_[per, per[:23]], np.ones(24), "valid")[:wd.n]


def t1(RC):
    ev, ep = film(RC, TXT(time="even")), film(RC, TXT())
    a = collections.Counter((e["kind"], e["p"]["id"]) for e in ev.events if e["kind"] != "line")
    b = collections.Counter((e["kind"], e["p"]["id"]) for e in ep.events if e["kind"] != "line")
    _need(a == b and sum(a.values()) > 500, "T1 the same %d marks as the even film" % sum(b.values()))
    fa, fb = sum(e["n"] for e in ev.events if e["kind"] == "line"), sum(e["n"] for e in ep.events if e["kind"] == "line")
    _need(fa == fb and fa > 100, "T1 the lines show for the same %d frames in all" % fb)
    return ev, ep


def t2(RC, ev=None, ep=None):
    ev, ep = ev or film(RC, TXT(time="even")), ep or film(RC, TXT())
    a, b = per24(ev), per24(ep)
    _need(b.std() / b.mean() > 1.25 * a.std() / a.mean() and b.max() >= 2.0 * np.median(b),
          "T2 marks per 24 frames vary %.2f against %.2f on the even film; the worst stretch %.1f times the median" % (b.std() / b.mean(), a.std() / a.mean(), b.max() / np.median(b)))
    sw = getattr(ep, "swell", None)
    _need(sw is not None and len(sw) == N and abs(float(sw.mean()) - 1) < 1e-6 and float(sw.max() / sw.min()) > 2.5 and not hasattr(ev, "swell"),
          "T2 the reel's swell is there frame by frame (calmest to worst 1 : %.1f)" % (float(sw.max() / sw.min()) if sw is not None else 0))
    comp = [e for e in ep.events if e.get("bundle")]
    _need(len(comp) > 20 and all(0 <= (e["t"] - e["lead"]["t"]) % N <= 1 for e in comp), "T2 the %d companions stay with their scratch" % len(comp))


def t3(RC, ep=None):
    ep = ep or film(RC, TXT())
    pl = collections.defaultdict(list)
    for e in ep.events:
        if e["kind"] == "line" and "place" in e:
            pl[e["place"]].append(e)
    runs = [e["n"] for v in pl.values() for e in v]
    gaps = []
    for v in pl.values():
        v = sorted(v, key=lambda e: e["t"])
        gaps += [b["t"] - a["t"] - a["n"] for a, b in zip(v, v[1:]) if b["t"] > a["t"]]
    _need(len(pl) >= 8 and np.median([len(v) for v in pl.values()]) >= 3 and all(len(set(round(e["x"], 3) for e in v)) == 1 for v in pl.values()),
          "T3 %d places, each showing several times at the same spot (median %d shows)" % (len(pl), np.median([len(v) for v in pl.values()]) if pl else 0))
    _need(runs and 2 <= np.median(runs) <= 5 and gaps and 12 <= np.median(gaps) <= 40, "T3 a show lasts %.0f frames, a break %.0f (medians)" % (np.median(runs) if runs else 0, np.median(gaps) if gaps else 0))
    loose = [e for e in ep.events if e["kind"] == "line" and "place" not in e]
    _need(all(e["n"] <= 2 for e in loose), "T3 a line of one or two frames stays a flash (%d)" % len(loose))


def t4(RC):
    wd = film(RC, TXT("light wear", time="even"), n=480)
    # AMENDED v1656: the scratches are made again (other shapes, ids and own turns) -- the digest holds when, where and
    # how strong every mark comes, of v1647 (computed on v1653's code): the kind instead of the id, no turn
    s = json.dumps([[e["p"]["type"], e["t"], e["n"], round(e["x"], 3), round(e["y"], 3), round(e["amp"], 5), e["flip"],
                     round(e.get("k", 0), 4)] for e in wd.events])
    _need(wd.time == "even" and hashlib.sha1(s.encode()).hexdigest() == "6e2bd6df74559adf77ffc487f1ce81796c122192", "T4 time even: the film of v1647 (%d events)" % len(wd.events))
    import ph_film_library as LB
    LB.listing()
    lib = film(RC, json.dumps({"v": 2, "level": "light wear", "seed": 3}))
    _need(lib.time == "even" and not lib.scene and not any("place" in e for e in lib.events), "T4 a draw from the library has no time of its own")
    short = film(RC, TXT(), n=48)
    _need(short.time == "episodes" and not any("place" in e for e in short.events), "T4 a loop of 48 frames keeps its lines whole")
    _need(RC.parse(TXT(time="EVEN "))["time"] == "even" and RC.parse(TXT(time="x"))["time"] == "episodes" and RC.parse(TXT())["time"] == "episodes", "T4 the recipe reads time: even, anything else is episodes")


def t5(RC):
    import ph_film_defects as FD
    bank, _, rep = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=TXT("light wear"))
    _need(bank["recipe"].get("time") == "episodes" and "in time: wear swells and ebbs along the reel" in rep, "T5 the report says how the marks come in time")
    b2, _, rep2 = FD.ULSDefectBank().build(FD.KINDS[7], 4.0, picks=TXT("light wear", time="even"))
    _need(b2["recipe"].get("time") == "even" and "evenly over the reel" in rep2 and RC.bank_of(text=TXT("light wear", time="even"))["recipe"]["time"] == "even", "T5 time even reaches run and pane")
    key = lambda wd: [(e["p"]["id"], e["t"], e["n"]) for e in wd.events]
    _need(key(film(RC, TXT())) == key(film(RC, TXT())) and key(film(RC, TXT())) != key(film(RC, TXT(), seed=2094697662)), "T5 the same seed the same film, another seed another")


try:
    import torch  # noqa: F401
except Exception:
    torch = None
RC = load("ph_film_recipe", "ph_film_recipe.py")
ev, ep = t1(RC)
t2(RC, ev, ep)
t3(RC, ep)
t4(RC)
if torch is not None:
    t5(RC)
else:
    print("  skip  T5 (no torch)")
base = list(_fails)
QUIET[0] = True
for name, run in (("no swell", lambda: t2(load("ph_film_recipe", "ph_film_recipe.py", [("TIME_SWELL = 0.5 ", "TIME_SWELL = 0.0 ")]))),
                  ("places not parted", lambda: t3(load("ph_film_recipe", "ph_film_recipe.py", [("                r = min(left, max(1, int(round(TIME_ON * math.exp(rs.normal(0, 0.7))))))", "                r = left")])))):
    _fails.clear()
    try:
        run()
    except Exception as e:
        _fails.append("raised %s" % e)
    print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
    if not _fails:
        base.append("M " + name)
shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1648_reel_time")
sys.exit(1 if base else 0)
