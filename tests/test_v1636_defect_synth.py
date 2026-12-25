"""v1636: film defects made from numbers -- the pack's starter set, its copy into the library, the starter mix.

  S1  the shipped set is made again, file for file, from its seed and its starter.json (no harvest needed)
  S2  every shipped file is a defect the library reads: its id from its shape, its source the synth, no picture named
  S3  the set keeps to the measured numbers: per kind the median size / length / width near the measured median,
      light marks in the measured share, 24 of each kind
  S4  install: copied into an empty library once; a newer pack replaces an older copy; a folder of that name the user
      made himself (no starter.json) is left alone
  S5  Defect Bank (library) with nothing picked takes the starter mix: the browser's counts, the same each run,
      hidden defects left out; with no starter set it still says what to do
  S6  the mix's counts are the browser's STARTER
  M   mutations: no fallback -> S5 red; install ignores the version -> S4 red; another seed -> S1 red
"""
import importlib.util, json, os, re, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
SHIP = os.path.join(ROOT, "defects", "polyhedron_starter")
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


import ph_film_pieces as PC
import ph_userdata as UD

tmp = tempfile.mkdtemp(prefix="pls1636_")
UD.user_root = lambda: os.path.join(tmp, "user")


def shipped():
    return {f: open(os.path.join(SHIP, f), "rb").read() for f in sorted(os.listdir(SHIP)) if f.endswith(".json") and f != "starter.json"}


def check_again(SY):
    facts = json.load(open(os.path.join(SHIP, "starter.json")))
    sk = {k: v.get("skipped", []) for k, v in facts["facts"].items()}
    ps, _ = SY.make_set(facts["seed"], facts["per_kind"], SY.STARTER, None, skip=sk)
    out = os.path.join(tmp, "again", SY.STARTER)
    shutil.rmtree(out, ignore_errors=True)
    SY.write_set(ps, out)
    got = {f: open(os.path.join(out, f), "rb").read() for f in sorted(os.listdir(out)) if f.endswith(".json") and f != "starter.json"}
    _need(got == shipped(), "S1 made again from seed %d: %d files, the same bytes" % (facts["seed"], len(got)))


def check_files(SY):
    ok, names = True, set()
    for f, b in shipped().items():
        d = json.loads(b)
        q = PC.load_piece(os.path.join(SHIP, f))
        ok &= d["id"] + ".json" == f and PC.piece_id(q) == d["id"] and d["set"] == SY.STARTER
        ok &= d["source"]["file"] == SY.SOURCE and set(d["source"]) == {"file", "seed", "width"}
        names.add(d["source"]["file"])
    _need(ok and names == {SY.SOURCE}, "S2 every file a library defect, id from its shape, source the synth only")


def check_numbers(SY):
    ds = [json.loads(b) for b in shipped().values()]
    ok, say = True, []
    for k in PC.TYPES:
        g = [d for d in ds if d["type"] == k]
        ok &= len(g) == SY.STARTER_PER_KIND
        S = SY.STATS[k]
        if k in ("scratch", "hair"):
            m = float(np.median([d["length"] for d in g]))
            w = float(np.median([np.mean(d["shape"]["w"]) for d in g]))
            ok &= 0.6 < m / S["length"][0] < 1.6 and 0.6 < w / S["width"][0] < 1.6
            say.append("%s length %.4f width %.5f" % (k, m, w))
        elif k == "line":
            w = float(np.median([np.mean(d["shape"]["w"]) for d in g]))
            ok &= 0.6 < w / S["width"][0] < 1.6 and all(d["time"]["frames"] >= 1 for d in g)
            say.append("line width %.4f" % w)
        else:
            m = float(np.median([d["extent"] for d in g]))
            ok &= 0.6 < m / S["extent"][0] < 1.6
            say.append("%s size %.4f" % (k, m))
        lt = np.mean([d["light"] for d in g])
        ok &= abs(lt - S["light"]) <= 0.2
    _need(ok, "S3 near the measured numbers (%s)" % "; ".join(say))


def check_install(SY):
    lib = os.path.join(tmp, "lib")
    shutil.rmtree(lib, ignore_errors=True)
    a = SY.install(lib)
    b = SY.install(lib)
    n = len([f for f in os.listdir(os.path.join(lib, SY.STARTER)) if f.endswith(".json")])
    st = os.path.join(lib, SY.STARTER, "starter.json")
    d = json.load(open(st))
    d["version"] = 1
    json.dump(d, open(st, "w"))
    os.remove(os.path.join(lib, SY.STARTER, sorted(shipped())[0]))
    c = SY.install(lib)
    back = os.path.isfile(os.path.join(lib, SY.STARTER, sorted(shipped())[0]))
    own = os.path.join(tmp, "own")
    os.makedirs(os.path.join(own, SY.STARTER), exist_ok=True)
    open(os.path.join(own, SY.STARTER, "mine.json"), "w").write("{}")
    e = SY.install(own)
    _need(a and not b and n == len(shipped()) + 1 and c and back and not e
          and os.listdir(os.path.join(own, SY.STARTER)) == ["mine.json"],
          "S4 copied once, an older copy replaced, the user's own folder of that name left alone")


def check_fallback(FDm, LBm):
    shutil.rmtree(os.path.join(tmp, "user"), ignore_errors=True)
    LBm._installed.clear()
    bank, _, txt = FDm.ULSDefectBank().build(FDm.KINDS[7], 4.0, picks="")
    n = {k: sum(p["type"] == k for p in bank["pieces"]) for k in PC.TYPES}
    again = [p["id"] for p in FDm.ULSDefectBank().build(FDm.KINDS[7], 4.0, picks="")[0]["pieces"]]
    first = [p["id"] for p in bank["pieces"]]
    LBm.set_hidden([first[0]])
    hid = [p["id"] for p in FDm.ULSDefectBank().build(FDm.KINDS[7], 4.0, picks="")[0]["pieces"]]
    LBm.set_hidden([first[0]], False)
    _need(n == LBm.STARTER_MIX and first == again and first[0] not in hid and "starter mix" in txt,
          "S5 nothing picked -> the starter mix %s, the same each run, hidden left out" % n)
    LBm.AUTO_STARTER = False
    shutil.rmtree(os.path.join(tmp, "user"), ignore_errors=True)
    try:
        FDm.ULSDefectBank().build(FDm.KINDS[7], 4.0, picks="")
        _need(False, "S5 no starter set: still says what to do")
    except ValueError as e:
        _need("nothing is picked yet" in str(e), "S5 no starter set: still says what to do")
    finally:
        LBm.AUTO_STARTER = True


def check_js(LBm):
    js = open(os.path.join(ROOT, "web", "js", "ph_defect_browser.js"), encoding="utf-8").read()
    m = re.search(r"export const STARTER = \{([^}]*)\}", js)
    got = {k: int(v) for k, v in re.findall(r"(\w+):\s*(\d+)", m.group(1))} if m else {}
    _need(got == LBm.STARTER_MIX, "S6 the mix's counts are the browser's STARTER")


def run_fallback(lib_patch=(), fd_patch=()):
    LBm = load("ph_film_library", "ph_film_library.py", lib_patch)
    sys.modules["ph_film_library"] = LBm
    FDm = load("pls1636_fd", "ph_film_defects.py", fd_patch)
    check_fallback(FDm, LBm)
    return LBm


try:
    import torch  # noqa: F401 (the Defect Bank returns tensors)
except Exception:
    torch = None
try:
    SY = load("pls1636_sy", "ph_film_synth.py")
    check_again(SY)
    check_files(SY)
    check_numbers(SY)
    check_install(SY)
    if torch is not None:
        LBm = run_fallback()
        check_js(LBm)
    else:
        print("  skip  S5 / S6 (no torch)")
    base = list(_fails)
    QUIET[0] = True
    muts = [("install ignores the version", lambda: check_install(load("m1", "ph_film_synth.py", [("_version(dst) >= have", "True")]))),
            ("another seed", lambda: check_again(load("m2", "ph_film_synth.py", [("np.random.default_rng([int(seed), j])", "np.random.default_rng([int(seed) + 1, j])")])))]
    if torch is not None:
        muts.append(("no fallback", lambda: run_fallback(fd_patch=[("want, how = _RC.picks_of(rec) ", "want, how = rec[\"picks\"], \"picked\" ")])))   # AMENDED v1641: picks_of
    for name, run in muts:
        _fails.clear()
        try:
            run()
        except Exception:
            _fails.append("raised")
        print(("  ok    " if _fails else "  FAIL  ") + "M %s -> red" % name)
        if not _fails:
            base.append("M " + name)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("FAILED: %s" % "; ".join(base) if base else "PASS test_v1636_defect_synth")
sys.exit(1 if base else 0)
