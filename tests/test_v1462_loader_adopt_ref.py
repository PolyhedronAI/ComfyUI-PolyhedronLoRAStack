# -*- coding: ascii -*-
"""Guard v1462 -- the Media Loader keeps a pick that a workflow names in media_ref alone (02.12.2026).

Frank 02.12.: the R6 workflow's loaders showed no picture ("Bilder werden nicht ausgewaehlt"). Reproduced in the
sandbox (frontend 1.58.5): the selection lives in node.properties (ph_media_state / ph_media_browse); a workflow
written by a script carries only the media_ref widget -> restore() wrote the empty state back into media_ref and
the grid fell back to the input folder. Now restore() adopts media_ref first.
A  _adoptRef (run in node on the method's own source): an empty selection takes media_ref's folder, file, kind
   (from the name when missing), a video's trim; the browsed folder goes there; a node with its own pick, an empty /
   broken / 'vanished' media_ref -> untouched.
R  restore() calls it BEFORE _syncRef (else the empty mirror is written first).
Script-style: exit 0 = pass.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILS = []


def need(c, m):
    print(("  ok    " if c else "  FAIL  ") + m)
    if not c:
        FAILS.append(m)


JS = (ROOT / "web" / "js" / "ph_media_loader.js").read_text(encoding="utf-8")
m = re.search(r"\n    _adoptRef\(\) \{\n.*?\n    \}\n", JS, re.S)
need(m is not None, "A0 _adoptRef is in the loader")
r = re.search(r"\n    restore\(\) \{\n(.*?)\n    \}\n", JS, re.S)
body = r.group(1) if r else ""
need("this._adoptRef();" in body and body.index("this._adoptRef();") < body.index("this._syncRef();"),
     "R1 restore() adopts media_ref before it writes the mirror back")
node = shutil.which("node")
if m and node:
    d = tempfile.mkdtemp()
    h = os.path.join(d, "h.mjs")
    open(h, "w").write("class T {\n" + m.group(0) + "\n}\n" + r"""
const mk = (props, ref) => { const t = new T(); t.node = { properties: props }; t._refWidget = { value: ref }; return t; };
const out = [];
let t = mk({ ph_media_browse: "C:\\input" }, JSON.stringify({ folder: "D:\\in\\raum", file: "a.png", mtime: 0, vtrimStart: 0, vtrimEnd: 0 }));
out.push([t._adoptRef(), t.node.properties.ph_media_state, t.node.properties.ph_media_browse]);
t = mk({}, JSON.stringify({ folder: "D:\\in", file: "clip.MP4", vtrimStart: 1.5, vtrimEnd: 0.5 }));
out.push([t._adoptRef(), t.node.properties.ph_media_state]);
t = mk({ ph_media_state: { folder: "X", file: "own.png", kind: "image" } }, JSON.stringify({ folder: "D:\\in", file: "a.png" }));
out.push([t._adoptRef(), t.node.properties.ph_media_state.file]);
t = mk({ ph_media_state: { folder: "D:\\in", file: "a.png", kind: "image", trimStart: 2 } }, JSON.stringify({ folder: "D:\\in", file: "a.png" }));
out.push([t._adoptRef(), t.node.properties.ph_media_state.trimStart]);
out.push([mk({}, "")._adoptRef(), mk({}, "{broken")._adoptRef(),
          mk({}, JSON.stringify({ folder: "D:\\in", file: "a.png", vanished: true }))._adoptRef()]);
console.log(JSON.stringify(out));
""")
    rr = subprocess.run([node, h], capture_output=True, text=True, timeout=60)
    try:
        o = json.loads(rr.stdout.strip().splitlines()[-1])
    except Exception:
        o = None
        print(rr.stderr[-600:])
    if o:
        need(o[0][0] is True and o[0][1] == {"folder": "D:\\in\\raum", "file": "a.png", "kind": "image", "mtime": 0}
             and o[0][2] == "D:\\in\\raum", "A1 empty selection adopts folder + file, the grid goes to that folder: %s" % o[0])
        need(o[1][0] is True and o[1][1]["kind"] == "video" and o[1][1]["trimStart"] == 1.5 and o[1][1]["trimEnd"] == 0.5,
             "A2 a video by its name, its trim carried: %s" % o[1][1])
        # AMENDED v1527: media_ref naming ANOTHER file than the stored pick wins (the Z3 r4 loader copied from Berry's
        # master ran the master); the same file keeps the stored pick untouched (A3b)
        need(o[2] == [True, "a.png"], "A3 media_ref naming another file than the stored pick wins: %s" % o[2])
        need(o[3] == [False, 2], "A3b the same file: the stored pick stays, trim included: %s" % o[3])
        need(o[4] == [False, False, False], "A4 empty / broken / vanished media_ref: nothing adopted")
else:
    need(False, "node.js is needed")

print("\n%s: %d failure(s)" % (Path(__file__).name, len(FAILS)))
sys.exit(1 if FAILS else 0)
