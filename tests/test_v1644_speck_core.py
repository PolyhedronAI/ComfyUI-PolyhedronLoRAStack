"""v1644: the speck core (ph_film_specks) -- dust, dirt and rub marks in every variety, from numbers.

  K1  every variety of every kind can be made, and read back on the measuring bench at least 85 % of the made marks
      are the variety they were made as
  K2  the grain: its size reads as asked (within a tenth), a harder edge reads harder than a bell, a halo softer,
      a hollow leaves a hole; sizes of fragments fall off -- many small, few large, none above the largest
  K3  the same seed the same mark, another seed another; a kind the core does not make is refused
  K4  the pack's set polyhedron_wear carries 96 dust, dirt and rub marks each, every file a defect the library reads;
      the console makes the same marks again; every variety of the three kinds is in it
  K5  only numbers: every mark names the synth and its variety, no harvested set is named in the core
  M   mutations: the edge always a bell -> K2 red; the hollow left out -> K1/K2 red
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


def _read(SP, g):
    """size along the long axis, softness and hole share of a grain's map, read as the bench reads a mark."""
    M = g > 0.12 * g.max()
    ys, xs = np.nonzero(M)
    w = g[ys, xs].astype(np.float64)
    c = np.array([(xs * w).sum(), (ys * w).sum()]) / w.sum()
    d = np.c_[xs - c[0], ys - c[1]]
    ev = np.linalg.eigvalsh((d * w[:, None]).T @ d / w.sum())
    mid = g[g.shape[0] // 2, g.shape[1] // 2] / g.max()
    return float(np.sqrt(ev[1])) / SP.WORK, float(M.sum()) / max(float((g > 0.64 * g.max()).sum()), 1.0), float(mid)


def run(SP, full=True):
    import ph_film_measure as ME
    print("K1 every variety, read back on the bench")
    ok = n = 0
    for j, kind in enumerate(("dust", "dirt", "abrasion")):
        for v, name in enumerate(SP.VARIETIES[kind]):
            rng = np.random.default_rng([1644, j, v])
            got = [p for p in (SP.make(kind, rng, name) for _ in range(5)) if p is not None]
            if not _need(len(got) >= 4, "%s / %s: made (%d of 5)" % (kind, name, len(got))):
                continue
            for p in got:
                ok += int(ME.family(ME.measures(p))[1] == name)
                n += 1
    _need(ok >= 0.85 * n, "%.0f %% of the made marks read as their variety (at least 85 %%)" % (100.0 * ok / max(n, 1)))
    print("K2 the grain")
    rng = np.random.default_rng(3)
    sz = [_read(SP, SP.grain(rng, m, 1.5, 4.0, 0.05))[0] / m for m in (0.001, 0.003, 0.006)]
    _need(all(0.9 < s < 1.1 for s in sz), "its size reads as asked (x%s)" % ", x".join("%.2f" % s for s in sz))
    so = [_read(SP, SP.grain(rng, 0.004, 1.2, t, 0.0))[1] for t in (2.5, SP.BELL, 8.0)]
    _need(so[0] < so[1] - 0.5 < so[2] - 1.5, "a hard rim, a bell, a halo read harder to softer (%s)" % ", ".join("%.2f" % s for s in so))
    hole = _read(SP, SP.grain(rng, 0.004, 1.2, 3.0, 0.0, hollow=0.5))[2]
    full_ = _read(SP, SP.grain(rng, 0.004, 1.2, 3.0, 0.0))[2]
    _need(hole < 0.05 and full_ > 0.9, "a hollow leaves the middle empty (%.2f against %.2f)" % (hole, full_))
    s = SP._sizes(rng, 400)
    _need(float(s.max()) == 1.0 and float(np.median(s)) < 0.4 and float(s.min()) >= 0.16, "sizes fall off: many small, few large (median %.2f of the largest)" % float(np.median(s)))
    print("K3 seeds")
    a = SP.make("dirt", np.random.default_rng(21)); b = SP.make("dirt", np.random.default_rng(21)); c = SP.make("dirt", np.random.default_rng(22))
    _need(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), "the same seed the same mark")
    _need(json.dumps(a["shape"], sort_keys=True) != json.dumps(c["shape"], sort_keys=True), "another seed another mark")
    try:
        SP.make("hair", rng)
        _need(False, "a kind the core does not make is refused")
    except ValueError:
        _need(True, "a kind the core does not make is refused")
    if not full:
        return
    import ph_film_pieces as PC, ph_film_synth as SY, ph_film_library as LB
    print("K4 the pack's set")
    d = os.path.join(ROOT, "defects", SY.WEAR)
    ps = [p for p in PC.load_set(d) if p["type"] in SP.VARIETIES]
    cnt = {k: sum(1 for p in ps if p["type"] == k) for k in SP.VARIETIES}
    _need(cnt == {"dust": 96, "dirt": 96, "abrasion": 96}, "96 dust, dirt and rub marks (%s)" % cnt)
    _need(all(LB.ID.match(p["id"]) and PC.piece_id(p) == p["id"] and p["fit"] >= PC.MIN_FIT[p["type"]] for p in ps), "every file is a defect drawn back well, its id from its shape")
    # AMENDED v1656: the set was made again for its scratches (dust, dirt, abrasion unchanged, see the next point)
    # AMENDED v1687 (running lines made again, the rest unchanged); v1661: made again for its scratches and hairs (wavy ones rare); dust, dirt, abrasion unchanged
    _need(SY._version(d) == SY.WEAR_VERSION == 1687, "the set carries its version (%s)" % SY._version(d))
    facts = json.loads(open(os.path.join(d, "starter.json"), encoding="utf-8").read())["facts"]
    again, _ = SY.make_set(SY.WEAR_SEED, SY.WEAR_PER_KIND, SY.WEAR, skip={k: v.get("skipped", []) for k, v in facts.items()},
                           make=SY.make_wear, kinds=tuple(SP.VARIETIES))
    _need(sorted(PC.piece_id(p) for p in again) == sorted(p["id"] for p in ps), "the console makes the same marks again (%d)" % len(again))
    have = set((p["type"], p["source"].get("variety")) for p in ps)
    _need(all((k, v) in have for k in SP.VARIETIES for v in SP.VARIETIES[k]), "every variety of the three kinds is in it (%d)" % len(have))
    print("K5 only numbers")
    _need(all(p["source"]["file"] == SY.SOURCE for p in ps), "every mark names the synth as its source")
    src = open(os.path.join(NODES, "ph_film_specks.py"), encoding="utf-8").read()
    _need(not any(w in src for w in ("film_scans", "clip_A", "clip_B", "vecteezy", "alb_vdbk", '"rings"')), "no harvested set and no outline in the core")


def main():
    run(load("ph_film_specks", "ph_film_specks.py"))
    real = list(_fails)
    print("M mutations")
    for name, patch, want in (("the edge always a bell", [("    p = float(np.clip(2.0 * math.log(BELL) / math.log(max(soft, 1.6)), 0.9, 8.0))", "    p = 2.0")], "harder to softer"),
                              ("the hollow left out", [("        if hollow > 0:", "        if hollow > 9:")], "hollow leaves")):
        del _fails[:]; QUIET[0] = True
        try:
            run(load("ph_film_specks", "ph_film_specks.py", patch), full=False)
        except Exception as e:
            _fails.append("crash %s" % e)
        QUIET[0] = False
        red = any(want in f for f in _fails)
        print(("  ok    " if red else "  FAIL  ") + "mutation red: " + name + ("" if red else "  %s" % _fails[:2]))
        if not red:
            real.append("mutation stayed green: " + name)
    load("ph_film_specks", "ph_film_specks.py")
    del _fails[:]; _fails.extend(real)
    print("\n%s" % ("ALL OK" if not _fails else "FAILED: %d\n  " % len(_fails) + "\n  ".join(_fails)))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
