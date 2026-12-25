"""v1588: no build numbers in the help texts.

The cold run of v1587 found "v1587" in the description of FX Sample Clip (test_v581) and 18 tooltips carrying
build numbers since v1493 (test_v627, which the cold runner did not run). A tooltip or a node description tells
the user what a widget does, not when it came. This guard reads every tooltip literal and every DESCRIPTION of
nodes/*.py (anchor files and the Bug-B pinned loader excepted, as in test_v581/test_v627) and refuses vNNN(N).
M1/M2: a build number put into a copy of a tooltip and of a description is caught.
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
NODES = os.path.join(PACK, "nodes")
EXEMPT = {"ph_camera.py", "ph_cardinal_cameras.py", "ph_viewport3d.py", "wan_model_bridge.py", "ph_media_loader.py",
          "ph_mesh3d.py", "ph_mesh_render.py", "uls_merge_math.py"}
RX_TT = re.compile(r'"tooltip":\s*((?:"(?:[^"\\]|\\.)*"\s*)+)')
RX_DESC = re.compile(r'DESCRIPTION\s*=\s*\(?\s*((?:[rRuU]?"(?:[^"\\]|\\.)*"\s*)+)')
RX_BUILD = re.compile(r"\bv\d{3,4}\b")


def _fail(msg):
    print("[test_v1588_help_text_build_numbers] FAIL: " + msg)
    sys.exit(1)


def scan(text, name):
    out = []
    for rx, kind in ((RX_TT, "tooltip"), (RX_DESC, "description")):
        for m in rx.finditer(text):
            lit = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1)))
            k = RX_BUILD.search(lit)
            if k:
                out.append("%s:%d %s: %s" % (name, text.count("\n", 0, m.start()) + 1, kind, k.group(0)))
    return out


def main():
    bad, seen = [], 0
    for f in sorted(os.listdir(NODES)):
        if not f.endswith(".py") or f in EXEMPT:
            continue
        t = open(os.path.join(NODES, f), encoding="utf-8").read()
        seen += len(RX_TT.findall(t))
        bad += scan(t, f)
    if seen < 500:
        _fail("only %d tooltips found -- the scanner reads nothing" % seen)
    if bad:
        _fail("build numbers in help texts:\n  " + "\n  ".join(bad))
    # M1 / M2: the scanner catches a build number in a tooltip and in a description
    fx = open(os.path.join(NODES, "ph_fx_nodes.py"), encoding="utf-8").read()
    m1 = fx.replace('"tooltip": "How unevenly the reel', '"tooltip": "v1588: how unevenly the reel', 1)   # AMENDED v1590
    m2 = fx.replace("synthwave (a cool blue vector look:", "synthwave (v1588 cool blue vector look:", 1)
    if m1 == fx or not scan(m1, "M1"):
        _fail("M1: a build number in a tooltip is not caught")
    if m2 == fx or not scan(m2, "M2"):
        _fail("M2: a build number in a description is not caught")
    print("[test_v1588_help_text_build_numbers] PASS: %d tooltips clean, M1 M2 caught" % seen)


if __name__ == "__main__":
    main()
