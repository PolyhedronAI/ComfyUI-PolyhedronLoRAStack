"""v1398 guard -- two field findings of 25.11. (Frank's run of r24 on v1397):

  T   'ULSMotion: Required input is missing: turn_angle' -- a browser page loaded before the update (or an API prompt
      of an older workflow) sends no value for a widget appended later. turn_angle is now OPTIONAL with its default:
      it stays the last widget (same order, same baseline), the node runs without it (90 degrees)
  V   'MediaLoader: nothing selected' although the workflow named a picture -- the loader's page drops a pick whose
      file is no longer in its folder. It now keeps the name (properties.ph_media_vanished) and hands it on in
      media_ref ({..., "vanished": true}), so the run says 'the selected file vanished from disk: <path> -- put it
      back there or pick another picture'; a new pick clears the note
  Z   ASCII, version stamps
Script-style: exit 0 = pass.
"""
import os
import re
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []


def check(c, m):
    if not c:
        FAILS.append(m)


TMP = tempfile.mkdtemp(prefix="v1398_")
fp = types.ModuleType("folder_paths")
fp.get_temp_directory = fp.get_output_directory = fp.get_input_directory = lambda: TMP
fp.get_user_directory = lambda: os.path.join(TMP, "user")
fp.get_filename_list = lambda kind: []
sys.modules["folder_paths"] = fp
sys.path.insert(0, os.path.join(ROOT, "nodes"))
# PUBLIC CUT (v410, declared): part T checks Polyhedron Motion, which is not part of the public pack.

# ---- V
js = open(os.path.join(ROOT, "web", "js", "ph_media_loader.js"), encoding="utf-8").read()
prune = js[js.index("_pruneVanished() {"):js.index("_announceVanished(gone) {")]
check("ph_media_vanished = { folder: s.folder" in prune and prune.index("ph_media_vanished") < prune.index('this.state = { folder: s.folder, file: ""'),
      "V the pruned pick is remembered before the state is emptied")
setter = js[js.index("set state(s) {"):js.index("get audioSel()")]
check("if (s && s.file) delete this.node.properties.ph_media_vanished" in setter, "V a new pick clears the note")
sync = js[js.index("_syncRef() {"):js.index("get folder() {")]
check("ph_media_vanished" in sync and "vanished: true" in sync and sync.index("vanished: true") > sync.index("} else if (audOn) {"),
      "V media_ref carries the vanished pick only when there is no pick and no audio")
py = open(os.path.join(ROOT, "nodes", "ph_media_loader.py"), encoding="utf-8").read()
check("the selected file vanished from disk: {path} -- put it back" in py, "V the run names the vanished file")

# ---- Z
for rel_ in ("tests/test_v1398_stale_page_vanished.py",):
    with open(os.path.join(ROOT, rel_), "rb") as fh:
        check(all(c_ < 128 for c_ in fh.read()), "Z ASCII-clean: " + rel_)
_pv = re.search(r'PLUGIN_VERSION = "v(\d+)"', open(os.path.join(ROOT, "web", "js", "uls_compat.js")).read())
_pp = re.search(r'^version = "4\.(\d+)\.0"', open(os.path.join(ROOT, "pyproject.toml")).read(), re.M)
# PUBLIC CUT (v410, declared): the public build counts its own way -- vNNN = Major x 100 + Minor (test_v365 V).
check(_pv and _pp and int(_pv.group(1)) >= 410 and int(_pv.group(1)) - 400 == int(_pp.group(1)), "Z version stamps agree")

if FAILS:
    print("FAIL test_v1398_stale_page_vanished:")
    for f in FAILS[:40]:
        print("  - " + f)
    sys.exit(1)
print("test_v1398_stale_page_vanished: all pass")
