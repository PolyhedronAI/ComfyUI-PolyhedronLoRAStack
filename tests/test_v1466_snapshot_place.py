#!/usr/bin/env python3
"""
test_v1466_snapshot_place -- the floating Snapshot bar's default place
(web/js/ph_snapshot.js).

Sandbox, frontend 1.58.5, right after v1465: the default top-right place lay
on ComfyUI's own action bar ("0 active", panel button) -- the free-space probe
counted the bar itself as free, because it already lay where it measured.

  P1  the default is the first quarter of the canvas (pure part: test_v1465 D1).
  P2  the probe takes the own bar out of the hit test (pointer-events none) and
      gives it back in a finally; only the canvas itself counts as free.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = "[test_v1466_snapshot_place]"


def main():
    src = open(os.path.join(ROOT, "web", "js", "ph_snapshot.js"), encoding="utf-8").read()
    box = src[src.index("function canvasBox(bar)"):src.index("let BAR = null;")]
    fails = []
    if "dx: Math.round(c.width / 4 - (bar.w || 0) / 2)" not in src:
        fails.append("P1 default not the first quarter")
    if 'bar.style.pointerEvents = "none"' not in box or not re.search(r"finally \{ if \(bar\) bar\.style\.pointerEvents = pe; \}", box):
        fails.append("P2 own bar not taken out of the hit test / not given back")
    if "bar.contains(e)" in box or "return !!e && e === el;" not in box:
        fails.append("P2 the own bar still counts as free")
    if "const mid = r.left + r.width / 4;" not in box:
        fails.append("P2 probe not at the default place")
    for f in fails:
        print(TAG, "FAIL", f)
    print(TAG, "RED" if fails else "GREEN (P1-P2)")
    return 1 if fails else 0


def test_v1466_snapshot_place():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
