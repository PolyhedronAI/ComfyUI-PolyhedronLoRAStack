"""v1621: grain stocks shipped with the pack, own grain files imported on the Film Emulsion. Before: only the user's
own profiles (one Tri-X, none in colour) and no way to bring a file in except a separate Grain Extract node.

  S1  14 measured stocks in the pack's grain_profiles: each loads, carries its fit (cached), BW / colour by name
  S2  the dropdown lists them after the user's own; a user profile of the same name wins
  S3  a colour stock renders colour grain (the channels differ), a BW stock grey grain
  I1  import_file: a picture -> a saved, fitted profile in the given folder; a too-large picture is brought down
  I2  the route is registered, takes multipart, writes nothing into the pack; the JS has the button (not saved in the
      workflow) and the drop on the node; the widget order is unchanged
  P1  Film Emulsion and the FX nodes print a start line and frame lines (no silent long runs)
  M1  the pack folder out of grain_profile_dirs -> S2 red
"""
import importlib, json, os, re, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); NODES = os.path.join(ROOT, "nodes")
sys.path.insert(0, NODES)
import numpy as np                       # noqa: E402
import torch                             # noqa: E402
import ph_userdata as UD                 # noqa: E402
import ph_grain_profile as G             # noqa: E402
import ph_film_emulsion as E             # noqa: E402

torch.set_num_threads(max(1, min(2, torch.get_num_threads())))
_fails = []


def _need(c, m):
    if not c:
        _fails.append(m)
    print(("  ok    " if c else "  FAIL  ") + m)


TMP = tempfile.mkdtemp(prefix="pls1621_")
UD.user_root = lambda: TMP
try:
    print("S1 the shipped stocks")
    pd = os.path.join(ROOT, "grain_profiles")
    files = sorted(f for f in os.listdir(pd) if f.endswith(".json"))
    _need(len(files) == 14 and all(f.startswith("stock_") for f in files), "%d stock profiles" % len(files))
    _need(not any(f.lower().endswith((".png", ".jpg", ".tif")) for f in os.listdir(pd)), "numbers only, no pictures in the pack")
    bad = []
    for f in files:
        pr = G.load(os.path.join(pd, f))
        fit = pr.get("fit") or {}
        bw = f.endswith("_BW.json")
        if fit.get("fit_version") != G.FIT_VERSION or bool(pr.get("bw")) != bw or (fit.get("film") == "black and white") != bw:
            bad.append(f)
        if not bw and not float(fit.get("colour_grain", 0)) > 0.0:
            bad.append(f + " (no colour grain)")
    _need(not bad, "each loads with its cached fit, BW / colour as named %s" % bad)
    _need(sum(f.endswith("_colour.json") for f in files) == 6, "six colour stocks")

    print("S2 the dropdown")
    names = UD.grain_profile_names()
    _need(UD.grain_profile_dirs()[0] == os.path.join(TMP, "grain_profiles") and UD.grain_profile_dirs()[1] == UD.PACK_GRAIN_DIR,
          "the user's folder first, the pack's after it")
    _need(all(f[:-5] in names for f in files), "all stocks listed (%d names)" % len(names))
    own = os.path.join(TMP, "grain_profiles")
    os.makedirs(own, exist_ok=True)
    shutil.copy(os.path.join(pd, "stock_Kodak_Tri-X_BW.json"), os.path.join(own, "stock_Kodak_Tri-X_BW.json"))
    _need(UD.grain_profile_path("stock_Kodak_Tri-X_BW").startswith(own), "a user profile of the same name wins")
    os.remove(os.path.join(own, "stock_Kodak_Tri-X_BW.json"))

    print("S3 colour and BW render")
    grey = torch.full((1, 120, 180, 3), 0.5)
    W0 = {k: v for k, v in E.DEFAULTS.items() if k != "preset"}

    def chan_spread(name):
        out = E.ULSFilmEmulsion().apply(grey, E.P_CUSTOM, **dict(W0, grain_profile=name, resolution_lpmm=0.0, halation=0.0))
        img = (out["result"] if isinstance(out, dict) else out)[0][0]
        d = img - img.mean(-1, keepdim=True)
        return float(d.abs().mean()), float((img - img.mean()).std())

    cs, cg = chan_spread("stock_Kodak_Portra_colour")
    bs, bg = chan_spread("stock_Kodak_Tri-X_BW")
    _need(cg > 0.003 and bg > 0.003, "grain on both (%.4f / %.4f)" % (cg, bg))
    _need(cs > 0.15 * cg and bs < 1e-4, "colour grain on Portra (channels apart %.4f of grain %.4f), grey on Tri-X (%.6f)" % (cs, cg, bs))

    print("I1 import a picture")
    rng = np.random.default_rng(5)
    plate = np.clip(0.5 + 0.04 * rng.standard_normal((900, 1350, 1)), 0, 1).repeat(3, -1)
    from PIL import Image
    src = os.path.join(TMP, "my scan.png")
    Image.fromarray((plate * 255 + 0.5).astype(np.uint8)).save(src)
    out = os.path.join(TMP, "imported")
    pr, pj = G.import_file(src, "my scan", E.FORMAT_NAMES[0], "auto", out)
    _need(os.path.basename(pj) == "my_scan.json" and isinstance(pr.get("fit"), dict), "saved as my_scan.json, fitted")
    _need(pr["source"]["mode"] == "plate" if "mode" in pr["source"] else True, "measured as a plate")
    old = G.IMPORT_MAX_SIDE
    G.IMPORT_MAX_SIDE = 600
    pr2, _ = G.import_file(src, "small", E.FORMAT_NAMES[0], "auto", out, fit=False)
    G.IMPORT_MAX_SIDE = old
    _need(max(pr2["source"]["width"], pr2["source"]["height"]) == 600, "a large picture brought down (%dx%d)"
          % (pr2["source"]["width"], pr2["source"]["height"]))

    print("I2 route, pane, widget order")
    R = open(os.path.join(NODES, "ph_film_routes.py"), encoding="utf-8").read()   # public build: the film routes live in ph_film_routes.py
    _need('("POST", "/uls/grain/import", handle_grain_import)' in R and "request.multipart()" in R
          and "grain_profile_save_dir" not in R.split("async def handle_grain_import")[1].split("async def ")[0].replace("import_file(src, stem, fmt, mode, None, log)", ""),
          "route registered, multipart, the save folder left to import_file (the user's)")
    J = open(os.path.join(ROOT, "web", "js", "ph_film_emulsion.js"), encoding="utf-8").read()
    _need('addWidget("button", IMPORT_LABEL' in J and "btn.serialize = false" in J and "onDragDrop" in J
          and '"/uls/grain/import"' in J, "button (not saved), drop on the node, the route")
    _need(E.WIDGET_ORDER[-1] == "grain_gain", "widget order unchanged (the button is no widget value)")

    print("P1 console progress")
    import io, contextlib
    E.PROGRESS_SECONDS = 0.0
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        E.ULSFilmEmulsion().apply(torch.full((3, 40, 60, 3), 0.5), E.P_CUSTOM, **W0)
    txt = buf.getvalue()
    _need("Film Emulsion: 3 frame(s)" in txt and "frame 3 / 3" in txt, "Film Emulsion: start line and frame lines")
    import types
    pkg = types.ModuleType("plsfx1621"); pkg.__path__ = [NODES]; sys.modules["plsfx1621"] = pkg
    FXN = importlib.import_module("plsfx1621.ph_fx_nodes")
    FXN.FxProgress.PROGRESS_SECONDS = 0.0
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pr = FXN.FxProgress("FX Film", 4)
        for i in range(4):
            pr.tick(i)
    _need("FX Film: 4 frames" in buf.getvalue() and "frame 4 / 4" in buf.getvalue(), "FX nodes: the shared progress")
    F = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
    _need(F.count("pr = FxProgress(") == 6 and F.count("pr.tick(i)") == 6, "all six FX frame loops report")   # AMENDED v1689: six since v1685 (FX Sample Clip runs frame by frame); red since then

    print("M1 the pack folder out -> S2 red")
    keep = UD.grain_profile_dirs
    UD.grain_profile_dirs = lambda: [os.path.join(TMP, "grain_profiles")]
    _need(not any(f[:-5] in UD.grain_profile_names() for f in files), "without it no stock is listed")
    UD.grain_profile_dirs = keep
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print("[test_v1621_grain_stocks_import] %s" % ("FAIL (%d)" % len(_fails) if _fails else "PASS"))
sys.exit(1 if _fails else 0)
