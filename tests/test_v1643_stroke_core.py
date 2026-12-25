"""v1643: the stroke core (ph_film_strokes) -- running lines, scratches and hairs in every variety, from numbers.

  S1  every variety of every kind can be made; on the measuring bench (ph_film_measure) most made marks read as the
      variety they were made as (lines 85 %, scratches 75 %, hairs 60 %)
  S2  the three processes do what they say: the way's sharpest kink reads as asked, the contact gives the pieces
      and the marked share asked for, the profile's width variation and end thickness read as asked
  S3  the same seed the same mark, another seed another
  S4  the pack's second set polyhedron_wear: 96 lines, scratches and hairs each, every file a defect the library
      reads, made by this core (its files are what the console makes again), all four line varieties and at least
      eight stroke varieties in it
      AMENDED v1644: the set also carries 96 dust, dirt and rub marks each (speck core, test_v1644) and its version
      follows; the strokes are the same marks as in v1643
  S5  the starter set is untouched; both sets are copied into a fresh library; the starter mix still draws from the
      starter set only, a wear level over the whole library also takes from the new set
  S6  only numbers: no source file other than "polyhedron synth" in the set, no harvested set named in the core
  M   mutations: the contact ignoring its pieces -> S1/S2 red; the restless hand taken out -> S2 red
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
    sys.modules[name] = m
    exec(compile(src, name, "exec"), m.__dict__)
    return m


def run(ST, full=True):
    import ph_film_measure as ME
    print("S1 every variety, read back on the bench")
    hit = {}
    for j, kind in enumerate(("line", "scratch", "hair")):
        ok = n = 0
        for v, name in enumerate(ST.VARIETIES[kind]):
            rng = np.random.default_rng([1643, j, v])
            got = [p for p in (ST.make(kind, rng, name) for _ in range(8)) if p is not None]
            if not _need(len(got) >= 6, "%s / %s: made (%d of 8)" % (kind, name, len(got))):
                continue
            for p in got:
                r = ME.measures(p)
                ok += int(r is not None and ME.family(r)[1] == name)
                n += 1
        hit[kind] = ok / float(max(n, 1))
    for kind, least in (("line", 0.85), ("scratch", 0.75), ("hair", 0.60)):
        _need(hit[kind] >= least, "%s: %.0f %% of the made marks read as their variety (at least %.0f %%)" % (kind, 100 * hit[kind], 100 * least))
    print("S2 the three processes")
    rng = np.random.default_rng(5)
    ks = []
    for want in (0.1, 0.3, 0.8):
        x, y = ST.way(rng, ST.STEPS, 0.05, 0.1, want)
        r = ME._path_measures({"path": np.c_[x, y].tolist(), "a": [0.5] * ST.STEPS, "w": [0.001] * ST.STEPS})
        ks.append(r["kink"] / want)
    _need(all(0.8 < k < 1.25 for k in ks), "the way's sharpest kink reads as asked (x%s)" % ", x".join("%.2f" % k for k in ks))
    x, y = ST.way(rng, ST.STEPS, 0.05, 0.0, 0.0)
    _need(float(np.ptp(x)) < 1e-9 and abs(float(np.ptp(y)) - 0.05) < 1e-9, "no turning asked: a straight way of the asked length")
    got = []
    for pieces, on in ((1, 1.0), (5, 0.8), (14, 0.7)):
        c = ST.contact(rng, 256, pieces, on)
        got.append((ME._runs(c > 0.5), float((c > 0.5).mean())))
    _need([g[0] for g in got] == [1, 5, 14], "the contact gives the pieces asked for (%s)" % [g[0] for g in got])
    _need(all(abs(g[1] - on) < 0.08 for g, on in zip(got, (1.0, 0.8, 0.7))), "... and the marked share (%s)" % ", ".join("%.2f" % g[1] for g in got))
    V = dict(ST.VARIETIES["scratch"]["straight hairline"], wcv=(0.3, 0.3, 0.3), endfat=(0.7, 0.7, 0.7), pieces=(1, 1, 1), on=(1, 1, 1))
    rd = []
    for _ in range(12):
        w, a = ST._profile(rng, V, ST.STEPS)
        m = ST.STEPS // 8
        rd.append((w.std() / w.mean(), max(w[:m].mean(), w[-m:].mean()) / np.median(w)))
    rd = np.median(np.array(rd), 0)
    _need(abs(rd[0] - 0.3) < 0.05 and abs(rd[1] - 0.7) < 0.05, "the profile: width variation %.2f (asked 0.30), thicker end %.2f (asked 0.70)" % (rd[0], rd[1]))
    print("S3 seeds")
    a = ST.make("hair", np.random.default_rng(11)); b = ST.make("hair", np.random.default_rng(11)); c = ST.make("hair", np.random.default_rng(12))
    _need(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), "the same seed the same mark")
    _need(json.dumps(a["shape"], sort_keys=True) != json.dumps(c["shape"], sort_keys=True), "another seed another mark")
    try:
        ST.make("dust", rng)
        _need(False, "a kind the core does not make is refused")
    except ValueError:
        _need(True, "a kind the core does not make is refused")
    if not full:
        return
    import ph_film_pieces as PC, ph_film_synth as SY, ph_film_library as LB
    print("S4 the pack's set polyhedron_wear")
    d = os.path.join(ROOT, "defects", SY.WEAR)
    ps = PC.load_set(d)
    cnt = {k: sum(1 for p in ps if p["type"] == k) for k in PC.TYPES}
    _need(all(cnt[k] == 96 for k in ST.VARIETIES), "96 lines, scratches and hairs (%s)" % cnt)
    _need(all(LB.ID.match(p["id"]) and PC.piece_id(p) == p["id"] and p["set"] == SY.WEAR for p in ps), "every file is a defect of the set, its id from its shape")
    _need(SY._version(d) == SY.WEAR_VERSION >= 1643, "the set carries its version (%s)" % SY._version(d))
    facts = json.loads(open(os.path.join(d, "starter.json"), encoding="utf-8").read())["facts"]
    again, _ = SY.make_set(SY.WEAR_SEED, SY.WEAR_PER_KIND, SY.WEAR, skip={k: v.get("skipped", []) for k, v in facts.items()},
                           make=SY.make_wear, kinds=tuple(ST.VARIETIES))
    mine = [p for p in ps if p["type"] in ST.VARIETIES]
    _need(sorted(PC.piece_id(p) for p in again) == sorted(p["id"] for p in mine), "the console makes the same strokes again (%d marks)" % len(again))
    _need(len(mine) == 288, "288 marks of the set are this core's")
    rows = [ME.measures(p) for p in mine]
    fam = set(ME.family(r) for r in rows if r)
    _need(sum(1 for g, f in fam if g == "line") == 4, "all four varieties of running lines are in it")
    _need(sum(1 for g, f in fam if g == "stroke") >= 8, "at least eight varieties of strokes are in it (%d)" % sum(1 for g, f in fam if g == "stroke"))
    print("S5 beside the starter set")
    st = PC.load_set(os.path.join(ROOT, "defects", SY.STARTER))
    _need(len(st) == 144 and SY._version(os.path.join(ROOT, "defects", SY.STARTER)) == 1636, "the starter set is as it was (144 marks, version 1636)")
    tmp = tempfile.mkdtemp()
    try:
        for n in SY.SHIPPED:
            _need(SY.install(tmp, name=n) and not SY.install(tmp, name=n), "%s is copied into a fresh library once" % n)
        _need(LB.sets(tmp) == sorted(SY.SHIPPED), "both sets are in the library (%s)" % LB.sets(tmp))
        sm = LB.starter_mix(3, tmp)
        _need(sm and all(e["set"] == SY.STARTER for e in sm), "the starter mix draws from the starter set only")
        mx = LB.mix("heavily worn", 3, None, tmp)
        _need(any(e["set"] == SY.WEAR for e in mx) and any(e["set"] == SY.STARTER for e in mx), "a wear level over the whole library takes from both")
        only = LB.mix("worn print", 3, [SY.WEAR], tmp)
        _need(only and all(e["set"] == SY.WEAR for e in only) and set(e["id"].split("_")[0] for e in only) >= set(ST.VARIETIES),
              "a wear level over the new set alone holds lines, scratches and hairs (%d picks)" % len(only))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("S6 only numbers")
    _need(all(p["source"]["file"] == SY.SOURCE and p["source"].get("variety") in ST.VARIETIES[p["type"]] for p in mine), "every mark names the synth as its source and its variety")
    src = open(os.path.join(NODES, "ph_film_strokes.py"), encoding="utf-8").read()
    _need(not any(w in src for w in ("film_scans", "clip_A", "clip_B", "vecteezy", "alb_vdbk", '"rings"')), "no harvested set and no outline in the core")


def main():
    run(load("ph_film_strokes", "ph_film_strokes.py"))
    real = list(_fails)
    print("M mutations")
    for name, patch, want in (("the contact ignoring its pieces", [("    pieces = int(max(1, min(pieces, n // 3)))", "    pieces = 1")], "the contact gives the pieces"),
                              ("the restless hand taken out", [("    noise = _wander(rng, m, 5)", "    noise = np.zeros(m)")], "sharpest kink")):
        del _fails[:]; QUIET[0] = True
        try:
            run(load("ph_film_strokes", "ph_film_strokes.py", patch), full=False)
        except Exception as e:
            _fails.append("crash %s" % e)
        QUIET[0] = False
        red = any(want in f for f in _fails)
        print(("  ok    " if red else "  FAIL  ") + "mutation red: " + name + ("" if red else "  %s" % _fails[:2]))
        if not red:
            real.append("mutation stayed green: " + name)
    load("ph_film_strokes", "ph_film_strokes.py")
    del _fails[:]; _fails.extend(real)
    print("\n%s" % ("ALL OK" if not _fails else "FAILED: %d\n  " % len(_fails) + "\n  ".join(_fails)))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
