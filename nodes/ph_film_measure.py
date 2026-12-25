# -*- coding: utf-8 -*-
"""Polyhedron Film Defect Measure -- the bench a defect generator is held against.

A set of marks made from numbers (ph_film_synth) is only as good as the range of forms it reaches. This module reads
any set of the library -- harvested or made -- and says three things, as numbers:

  measures()   the form of one mark: how long, how slender, in how many pieces, how solid, how soft its edge, how it
               turns, kinks and breaks along its way (the mark rastered at 3000 px, the same for every set)
  family()     the variety a mark belongs to, by fixed rules (a clean running line, a beaded one, a hairline, a
               dashed stroke, a kinked fibre, a soft spot, a ring, a regular chain ...) -- 25 varieties in 4 groups
  coverage()   how much of a harvest a made set reaches: the share of harvested marks with no made mark near them
               (farther than twice the usual distance between harvested neighbours), and how wide the made set
               spreads against the harvest (1.0 = as wide)

report() puts the three together for a library: per kind the coverage and the measures side by side, per variety the
share in the harvest and in the made set. Nothing of a harvested mark's form leaves this module -- only counts,
shares and percentiles.

Console:  python ph_film_measure.py report --library DIR [--made SET ...] [--leave SET ...] [--out FILE.json]
          (--made: the sets made from numbers, default the pack's own; --leave: sets left out of the harvest)
"""
import json
import math
import os
import sys

import numpy as np

WIDTH = 3000                      # every mark is rastered at this frame width
FLOOR, CORE = 0.12, 0.64          # a mark's area is counted above these shares of its peak (edge softness = their ratio)
NEAR = 2.0                        # "no made mark near": farther than this times the usual harvested neighbour distance
HOLD = 4.0                        # a measure counts up to this many standard deviations of the harvest (v1643)
MADE = ("polyhedron_starter", "polyhedron_wear")
KINDS = ("line", "scratch", "hair", "dust", "dirt", "abrasion")
GROUP = {"line": "line", "scratch": "stroke", "hair": "stroke", "dust": "speck", "dirt": "speck", "abrasion": "rub"}
# the measures a kind is compared by; LOGS are compared by ratio, the others by difference
COMPARE = {"line": ("width", "wcv", "on", "runs", "acv", "xrange", "peak", "bend"),
           "scratch": ("extent", "elong", "comps", "big", "solid", "soft", "angle_off", "peak"),
           "hair": ("extent", "elong", "comps", "solid", "soft", "holes", "peak"),
           "dust": ("extent", "elong", "comps", "big", "solid", "soft", "holes", "peak"),
           "dirt": ("extent", "elong", "comps", "big", "solid", "soft", "holes", "peak"),
           "abrasion": ("extent", "elong", "comps", "big", "solid", "soft", "angle_off", "peak")}
LINEAR = ("angle_off", "holes", "on", "big", "solid")
FAMILIES = {
    "line": ("clean and even", "broken in 3-7 runs", "beaded (8+ pieces)", "one run, swelling width"),
    "stroke": ("straight hairline", "straight, uneven width or blob end", "dashed (3+ pieces)",
               "trail of fragments", "thick gouge or fibre clump", "thick or soft-edged", "kinked (sharp corner)",
               "wavy or S-shaped", "single arc", "loop, curl or knot"),
    "speck": ("compact, hard edge", "cluster with satellites", "elongated flake", "lumpy, lobed", "soft halo spot",
              "ring or hollow"),
    "rub": ("irregular trail along a line", "one solid mark", "scatter field", "regular chain along a line",
            "patch with a few fragments"),
}


def _mod(name):
    if __package__:
        import importlib
        return importlib.import_module("." + name, __package__)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return __import__(name)


def _hull_area(xs, ys):
    """area of the convex hull of pixel centres (monotone chain)."""
    pts = sorted(set(zip(xs.tolist(), ys.tolist())))
    if len(pts) < 3:
        return float(len(pts))

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h
    # only the outermost pixel of every row can be on the hull
    lo, hi = {}, {}
    for x, y in pts:
        lo[y] = min(lo.get(y, x), x)
        hi[y] = max(hi.get(y, x), x)
    pts = sorted(set([(lo[y], y) for y in lo] + [(hi[y], y) for y in hi]))
    h = half(pts)[:-1] + half(pts[::-1])[:-1]
    a = 0.0
    for i in range(len(h)):
        x0, y0 = h[i]
        x1, y1 = h[(i + 1) % len(h)]
        a += x0 * y1 - x1 * y0
    return abs(a) / 2.0 + 0.5 * len(h) + 1.0       # the pixels' own half borders (Pick)


def _runs(on):
    on = np.asarray(on, bool)
    return int((np.diff(on.astype(np.int8)) == 1).sum() + int(on[0])) if len(on) else 0


def _path_measures(s):
    """how a stroke turns, kinks and breaks along its way -- from its path, widths and strengths."""
    P = np.asarray(s["path"], np.float64)
    a = np.asarray(s["a"], np.float64)
    w = np.asarray(s["w"], np.float64)
    n = len(P)
    if n < 8:
        return {}
    # the same number of steps for every stroke, so a turn per step means the same everywhere
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    t = np.linspace(0.0, d[-1], 48)
    Q = np.c_[np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])]
    v = np.diff(Q, axis=0)
    th = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    dth = np.diff(th)
    k = 5
    sm = np.convolve(dth, np.ones(k) / k, "valid")
    on = a > 0.25 * max(float(a.max()), 1e-9)
    big = sm[np.abs(sm) > 0.01]
    return {"width": float(np.median(w)), "wcv": float(w.std() / max(w.mean(), 1e-12)),
            "turn": float(np.abs(dth).sum()), "net": float(abs(th[-1] - th[0])),
            "flips": int((np.diff(np.sign(big)) != 0).sum()) if len(big) > 1 else 0,
            "kink": float(np.abs(sm).max() * k), "dashes": _runs(on), "on": float(on.mean()),
            "acv": float(a[on].std() / max(a[on].mean(), 1e-12)) if on.any() else 0.0,
            "endfat": float(max(w[:max(2, n // 8)].mean(), w[-max(2, n // 8):].mean()) / max(float(np.median(w)), 1e-12))}


def measures(piece):
    """the form of one mark -> dict of numbers (shares of the frame's width where a length)."""
    PC, FD = _mod("ph_film_pieces"), _mod("ph_film_defects")
    s = piece["shape"]
    r = {"type": piece["type"], "light": bool(piece.get("light")), "peak": float(piece.get("peak", 0.0)),
         "extent": float(piece.get("extent", 0.0)), "bend": float(piece.get("bend", 0.0)), "form": s["form"]}
    if piece["type"] == "line":
        a = np.asarray(s["a"], np.float64)
        w = np.asarray(s["w"], np.float64)
        x = np.asarray(s["path"], np.float64)[:, 0]
        on = a > 0.25 * max(float(a.max()), 1e-9)
        r.update(width=float(np.median(w)), wcv=float(w.std() / max(w.mean(), 1e-12)), on=float(on.mean()), runs=_runs(on),
                 acv=float(a[on].std() / max(a[on].mean(), 1e-12)) if on.any() else 0.0, xrange=float(np.ptp(x)))
        return r
    O = PC.draw(piece, WIDTH)
    pk = float(O.max())
    if pk <= 0:
        return None
    M = O > FLOOR * pk
    ys, xs = np.nonzero(M)
    if len(xs) < 3:
        return None
    lab, n = FD._label(M)
    sizes = np.bincount(lab[M], minlength=n + 1)[1:].astype(np.float64)
    wt = O[ys, xs].astype(np.float64)
    c = np.array([(xs * wt).sum(), (ys * wt).sum()]) / wt.sum()
    d = np.c_[xs - c[0], ys - c[1]]
    ev, evec = np.linalg.eigh((d * wt[:, None]).T @ d / wt.sum())
    maj, mino = math.sqrt(max(ev[1], 1e-9)), math.sqrt(max(ev[0], 1e-9))
    ang = math.degrees(math.atan2(evec[1, 1], evec[0, 1])) % 180.0
    # holes: ground the mark closes in (ground components that do not touch the map's border)
    G = np.pad(~M, 1, constant_values=True)
    gl, gn = FD._label(G)
    edge = set(np.unique(np.r_[gl[0], gl[-1], gl[:, 0], gl[:, -1]]).tolist())
    gs = np.bincount(gl[G], minlength=gn + 1)
    hole = float(sum(gs[i] for i in range(1, gn + 1) if i not in edge))
    area = float(M.sum())
    r.update(area=area / WIDTH / WIDTH, elong=maj / mino, comps=int(n), big=float(sizes.max() / sizes.sum()),
             solid=float(min(1.0, area / max(_hull_area(xs, ys), 1.0))), holes=hole / area,
             soft=float(area / max(float((O > CORE * pk).sum()), 1.0)), angle=ang, angle_off=abs(ang - 90.0),
             maj=maj / WIDTH, mino=mino / WIDTH)
    if n >= 4:                                                      # fragments along the long axis: how even their gaps
        cen = np.array([[xs[lab[ys, xs] == i].mean(), ys[lab[ys, xs] == i].mean()] for i in range(1, n + 1)])
        g = np.diff(np.sort((cen - c) @ evec[:, 1]))
        r["gapcv"] = float(g.std() / max(g.mean(), 1e-9))
    if s["form"] == "stroke":
        r.update(_path_measures(s))
    return r


def family(r):
    """the variety of a measured mark -> (group, name); names as in FAMILIES."""
    g = GROUP[r["type"]]
    F = FAMILIES[g]
    if g == "line":
        if r["runs"] >= 8:
            return g, F[2]
        if r["runs"] >= 3:
            return g, F[1]
        return g, (F[3] if r["wcv"] > 0.22 else F[0])
    if g == "stroke":
        if r["form"] == "outline":
            if r["comps"] >= 4:
                return g, F[3]
            return g, (F[4] if r["elong"] < 4 else F[5])
        if r.get("turn", 0) > 5.5 or r["holes"] > 0.002:
            return g, F[9]
        if r.get("kink", 0) > 1.0:
            return g, F[6]
        if r.get("dashes", 1) >= 3:
            return g, F[2]
        if r.get("flips", 0) >= 2 and r.get("turn", 0) > 0.8:
            return g, F[7]
        if r.get("net", 0) > 0.5:
            return g, F[8]
        if r.get("wcv", 0) > 0.35 or r.get("endfat", 1) > 1.35:
            return g, F[1]
        return g, F[0]
    if g == "speck":
        if r["holes"] > 0.002:
            return g, F[5]
        if r["comps"] >= 3 or r["big"] < 0.8:
            return g, F[1]
        if r["elong"] > 2.8:
            return g, F[2]
        if r["solid"] < 0.8:
            return g, F[3]
        return g, (F[4] if r["soft"] > 4.0 else F[0])
    if r["big"] > 0.85 and r["comps"] <= 3:
        return g, F[1]
    if r["elong"] > 4:
        return g, (F[3] if r.get("gapcv", 9.0) < 0.7 else F[0])
    return g, (F[2] if r["comps"] >= 12 else F[4])


def _matrix(rows, keys):
    return np.array([[r[k] if k in LINEAR else math.log(max(float(r[k]), 1e-6)) for k in keys] for r in rows], np.float64)


def coverage(harvest, made, kind):
    """harvest, made: measured marks. -> {"far": share of harvested marks with no made mark near, "spread": the made
    set's spread against the harvest, "n": (harvested, made)} or None when either side is too small."""
    H = [r for r in harvest if r["type"] == kind]
    S = [r for r in made if r["type"] == kind]
    if len(H) < 8 or len(S) < 4:
        return None
    keys = COMPARE[kind]
    A, B = _matrix(H, keys), _matrix(S, keys)
    mu, sd = A.mean(0), A.std(0) + 1e-9
    A, B = np.clip((A - mu) / sd, -HOLD, HOLD), np.clip((B - mu) / sd, -HOLD, HOLD)
    dh = np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1))
    np.fill_diagonal(dh, 1e9)
    usual = float(np.median(dh.min(1)))
    ds = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).min(1)
    return {"far": float(np.mean(ds > NEAR * usual)), "spread": float(B.std(0).mean()), "n": (len(H), len(S))}


def measure_set(folder):
    """every mark of a set folder -> measured rows (with set, id, family)."""
    PC = _mod("ph_film_pieces")
    out = []
    for p in PC.load_set(folder):
        r = measures(p)
        if r is None:
            continue
        r["set"], r["id"] = p.get("set", os.path.basename(folder)), p.get("id", "")
        r["group"], r["family"] = family(r)
        out.append(r)
    return out


def report(library, made=MADE, leave=(), say=None):
    """-> dict: per kind coverage and measures side by side (10th / 50th / 90th percentile), per variety the shares."""
    rows = []
    for n in sorted(os.listdir(library)):
        d = os.path.join(library, n)
        if os.path.isdir(d) and n not in leave:
            got = measure_set(d)
            rows += got
            if say:
                say("%-28s %4d marks (%s)" % (n, len(got), "made" if n in made else "harvest"))
    H = [r for r in rows if r["set"] not in made]
    S = [r for r in rows if r["set"] in made]
    out = {"kind": "polyhedron.defect_measure", "version": 1, "width": WIDTH, "harvest": len(H), "made": len(S),
           "sets": sorted(set(r["set"] for r in rows)), "kinds": {}, "families": {}}
    for k in KINDS:
        hk, sk = [r for r in H if r["type"] == k], [r for r in S if r["type"] == k]
        ms = {}
        for key in sorted(set(x for r in hk + sk for x in r if isinstance(r[x], (int, float)) and not isinstance(r[x], bool))):
            a = [r[key] for r in hk if key in r]
            b = [r[key] for r in sk if key in r]
            e = {"harvest": [round(float(v), 6) for v in np.percentile(a, [10, 50, 90])] if a else None,
                 "made": [round(float(v), 6) for v in np.percentile(b, [10, 50, 90])] if b else None}
            if a and b:
                e["outside"] = round(float(np.mean([(v < min(b) - 1e-12) or (v > max(b) + 1e-12) for v in a])), 4)
            ms[key] = e
        out["kinds"][k] = {"coverage": coverage(H, S, k), "measures": ms, "harvest": len(hk), "made": len(sk),
                           "light": [round(float(np.mean([r["light"] for r in x])), 3) if x else None for x in (hk, sk)]}
    for g, names in FAMILIES.items():
        nh, ns = sum(1 for r in H if r["group"] == g), sum(1 for r in S if r["group"] == g)
        out["families"][g] = {f: {"harvest": round(sum(1 for r in H if r["group"] == g and r["family"] == f) / max(nh, 1), 4),
                                  "made": round(sum(1 for r in S if r["group"] == g and r["family"] == f) / max(ns, 1), 4)}
                              for f in names}
    return out


def as_text(rep):
    L = ["Polyhedron film defects -- generator against harvest (%d harvested, %d made; sets: %s)"
         % (rep["harvest"], rep["made"], ", ".join(rep["sets"])), "",
         "coverage: harvested marks with no made mark near (lower is better) / spread of the made set (1.0 = as wide)"]
    for k in KINDS:
        c = rep["kinds"][k]["coverage"]
        L.append("  %-9s %s" % (k, "%3.0f %%   spread %.2f   (%d harvested, %d made)" % (100 * c["far"], c["spread"], c["n"][0], c["n"][1])
                                if c else "too few marks to compare (%d harvested, %d made)" % (rep["kinds"][k]["harvest"], rep["kinds"][k]["made"])))
    L += ["", "varieties: share in the harvest / in the made set"]
    for g, fam in rep["families"].items():
        for f, v in fam.items():
            flag = "   MISSING" if v["harvest"] >= 0.03 and v["made"] == 0 else ""
            L.append("  %-7s %-36s %3.0f %% / %3.0f %%%s" % (g, f, 100 * v["harvest"], 100 * v["made"], flag))
    L += ["", "measures per kind: 10th / 50th / 90th percentile, harvest | made | share of the harvest outside the made range"]
    for k in KINDS:
        L.append("  " + k)
        for key, e in rep["kinds"][k]["measures"].items():
            f3 = lambda v: "%9.4g %9.4g %9.4g" % tuple(v) if v else "%29s" % "-"
            L.append("    %-10s %s | %s | %s" % (key, f3(e["harvest"]), f3(e["made"]), "%3.0f %%" % (100 * e["outside"]) if "outside" in e else "-"))
    return "\n".join(L) + "\n"


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="ph_film_measure.py")
    sub = ap.add_subparsers(dest="cmd")
    m = sub.add_parser("report", help="hold the made sets of a defect library against its harvested ones")
    m.add_argument("--library", default="", help="the library folder (default: the user's own)")
    m.add_argument("--made", nargs="*", default=list(MADE))
    m.add_argument("--leave", nargs="*", default=[])
    m.add_argument("--out", default="", help="write the numbers as JSON")
    a = ap.parse_args(argv)
    if a.cmd != "report":
        ap.print_help()
        return 1
    lib = a.library or _mod("ph_film_library").root()
    rep = report(lib, tuple(a.made), tuple(a.leave), say=print)
    print()
    print(as_text(rep))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(rep, indent=1, sort_keys=True) + "\n")
        print("saved: %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
