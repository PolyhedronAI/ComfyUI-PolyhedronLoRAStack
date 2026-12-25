"""Guard v1270 -- Polyhedron Models: the model list as a node of its own, editable, in the suite's colours.

Frank, 03.11.: "dann wuerde ich die aber anders nennen als Note" -- "editierbar fuer den User" -- "unsere
Modelle-Buttons alle Amber, soweit ich weiss ... bitte pruefen". Measured before the build: the suite's Download
buttons are GREEN (#8fff8f, text #123 -- the model line in ph_world_weights.js, the door notice, the cutout and
TAE notices); amber is the MISSING state's text (#e0a030) and the notice frame (#ff8c00). The list follows that.

  M1  THE NODE: ULSModels has no inputs, no outputs, no OUTPUT_NODE (never executed, costs nothing); its widgets
      are title, source, models (canon line in the widget baseline); registered as "Polyhedron Models"; the node
      id is in the NODE_IDS baseline.
  M2  THE NOTE IS A NOTE AGAIN: no model-list switch in the Note's menu; a v1269 note drops its old property.
  M3  THE USER'S LINES (driven): a file line adds, "| https://page" gives a page (http is refused), "- file" hides
      a workflow entry, "#" is a comment; "my lines only" drops the workflow's list; a page written for a file the
      workflow already lists joins that entry; nothing twice.
  M4  THE COLOURS are the suite's: the Download button = the model line's button (bg + text read from
      ph_world_weights.js), the missing state = the line's amber, the page button = the house's secondary blue.
  M5  THE SERVER takes a user's page only as a PAGE (https only, never a download); a door file keeps its door
      Download even when a line gives it a page.

Script-style: exit 0 = pass.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODES = os.path.join(ROOT, "nodes")
FAILS = []


def _fail(msg):
    FAILS.append(msg)
    print("  FAIL  " + msg)


def _ok(msg):
    print("  ok    " + msg)


def _read(*p):
    return open(os.path.join(ROOT, *p), encoding="utf-8").read()


print("[test_v1270_models_node] Polyhedron Models")
if NODES not in sys.path:
    sys.path.insert(0, NODES)

# ------------------------------------------------------------------ M1
print("M1 the node")
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("ph_note_v1270", os.path.join(NODES, "ph_note.py"))
PN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PN)
M = PN.ULSModels
req = M.INPUT_TYPES()
init = _read("__init__.py")
wo = open([os.path.join(ROOT, f) for f in os.listdir(ROOT) if f.startswith("WIDGET_ORDER_baseline_v")][0], encoding="utf-8").read()
ni = open([os.path.join(ROOT, f) for f in os.listdir(ROOT) if f.startswith("NODE_IDS_baseline_v")][0], encoding="utf-8").read()
if list(req) != ["required"] or list(req["required"]) != ["title", "source", "models"]:
    _fail("M1 inputs %r, want required title, source, models only" % (req,))
elif M.RETURN_TYPES != () or getattr(M, "OUTPUT_NODE", False):
    _fail("M1 the node must have no outputs and no OUTPUT_NODE (never executed)")
elif list(req["required"]["source"][0]) != list(PN.MODELS_SOURCES) or PN.MODELS_SOURCES[1] != "my lines only":
    _fail("M1 source choices drifted: %r" % (req["required"]["source"][0],))
elif not re.search(r'NODE_CLASS_MAPPINGS\["ULSModels"\]\s*=\s*ULSModels', init) \
        or 'NODE_DISPLAY_NAME_MAPPINGS["ULSModels"] = "\u2b21 Polyhedron Models"' not in init:
    _fail("M1 ULSModels is not registered as Polyhedron Models")
elif "\nULSModels\ttitle,source,models\n" not in wo or "\nULSModels\n" not in ni:
    _fail("M1 the baselines do not carry ULSModels")
else:
    _ok("no inputs / outputs, never executed; widgets title, source, models; registered; in both baselines")

# ------------------------------------------------------------------ M2
print("M2 the note is a note again")
js = _read("web", "js", "ph_model_list.js")
note_js = _read("web", "js", "ph_note.js")
if "getExtraMenuOptions" in js or "Show model list" in js or "ph_note_models" in note_js:
    _fail("M2 a model-list switch is still on the Note")
elif "delete this.properties[PROP_V1269]" not in js:
    _fail("M2 a v1269 note keeps its old switch")
elif "Show model list" in PN.ULSNote.DESCRIPTION:
    _fail("M2 the Note's description still offers the model list")
else:
    _ok("no switch on the Note; a v1269 note drops ph_note_models once; the description is the note's again")

# ------------------------------------------------------------------ M3 + M4 (driven)
print("M3 the user's lines, M4 the colours (driven)")
TMP = tempfile.mkdtemp(prefix="v1270_")
js_tree = os.path.join(TMP, "js")
os.makedirs(os.path.join(js_tree, "scripts"))
os.makedirs(os.path.join(js_tree, "ext", "pls"))
with open(os.path.join(js_tree, "scripts", "app.js"), "w") as fh:
    fh.write("export const app = { registerExtension(){}, refreshComboInNodes(){} };\n")
with open(os.path.join(js_tree, "scripts", "api.js"), "w") as fh:
    fh.write("export const api = { addEventListener(){}, async fetchApi(){ return { async json(){ return {ok:true, models:[]}; } }; } };\n")
for f in ("ph_model_door.js", "ph_model_list.js", "ph_note.js"):
    shutil.copy(os.path.join(ROOT, "web", "js", f), os.path.join(js_tree, "ext", "pls", f))
driver = r"""
const M = await import(%s);
const W = (n, v) => ({ name: n, value: v });
const graph = { _nodes: [
  { id: 1, type: "ULSLoadModel", mode: 0, widgets: [W("model_1", "a.safetensors \u00b7 19.5 GB"), W("model_2", "b.safetensors")] },
  { id: 2, type: "ULSLoadVAE", mode: 0, widgets: [W("vae_name", "Sub\\c.safetensors")] },
] };
const node = (src, text) => ({ type: "ULSModels", widgets: [W("title", "MODELS"), W("source", src), W("models", text)] });
const lines = [
  "# my extra files",
  "x.safetensors",
  "y.gguf | https://huggingface.co/someone/y",
  "z.pth | http://insecure.example/z",
  "- b.safetensors",
  "a.safetensors | https://example.org/a",
  "x.safetensors",
  "",
].join("\n");
const L1 = M.listFor(node("this workflow + my lines", lines), graph);
const L2 = M.listFor(node("my lines only", lines), graph);
const P = M.parseLines(lines);
const out = {
  l1: L1.items.map((x) => [x.name, x.page || "", !!x.mine]), hidden1: L1.hidden,
  l2: L2.items.map((x) => [x.name, x.page || "", !!x.mine]),
  parse: [P.add.length, [...P.hide]],
  colours: { download: M.buttonColours("download"), page: M.buttonColours("page"), confirm: M.buttonColours("confirm"),
             none: M.buttonColours("none"), amber: M.C_AMBER, red: M.C_RED },
};
console.log(JSON.stringify(out));
""" % json.dumps("file://" + os.path.join(js_tree, "ext", "pls", "ph_model_list.js"))
dp = os.path.join(TMP, "drive.mjs")
with open(dp, "w") as fh:
    fh.write(driver)
res = subprocess.run(["node", dp], capture_output=True, text=True, timeout=60)
if res.returncode != 0:
    _fail("M3 the driver did not run: %s" % res.stderr.strip()[-600:])
else:
    d = json.loads(res.stdout.strip().splitlines()[-1])
    want_l1 = [["a.safetensors", "https://example.org/a", False], ["Sub\\c.safetensors", "", False],
               ["x.safetensors", "", True], ["y.gguf", "https://huggingface.co/someone/y", True], ["z.pth", "", True]]
    want_l2 = [["x.safetensors", "", True], ["y.gguf", "https://huggingface.co/someone/y", True], ["z.pth", "", True],
               ["a.safetensors", "https://example.org/a", True]]
    if d["l1"] != want_l1 or d["hidden1"] != 1:
        _fail("M3 workflow + my lines -> %r (hidden %r), want %r (hidden 1)" % (d["l1"], d["hidden1"], want_l1))
    elif d["l2"] != want_l2:
        _fail("M3 my lines only -> %r, want %r" % (d["l2"], want_l2))
    elif d["parse"] != [5, ["b.safetensors"]]:
        _fail("M3 parseLines -> %r" % (d["parse"],))
    else:
        _ok("file line adds, https page kept, http page refused, '- file' hides, '#' comment, a page joins the "
            "workflow's own entry, 'my lines only' drops the workflow, nothing twice")
    # M4: the suite's colours, read from the model line and the door notice
    ww = _read("web", "js", "ph_world_weights.js")
    door = _read("web", "js", "ph_model_door.js")
    m_btn = re.search(r"this\.btn\.style\.cssText = .*?background:(#[0-9a-fA-F]{3,6});color:(#[0-9a-fA-F]{3,6})", ww, re.S)
    m_amber = re.search(r'line\.show\(text, "(#[0-9a-fA-F]{6})", "Download "', ww)
    m_red = re.search(r'line\.show\("Download failed[^"]*", "(#[0-9a-fA-F]{6})"', ww)
    m_blue = re.search(r"\.pls-door button\{[^}]*background:linear-gradient\((#[0-9a-fA-F]{6}),[^)]*\);(?:\"\s*\+\s*\")?color:(#[0-9a-fA-F]{6})", door)
    c = d["colours"]
    if not (m_btn and m_amber and m_red and m_blue):
        _fail("M4 could not read the suite's colours from ph_world_weights.js / ph_model_door.js")
    elif c["download"] != [m_btn.group(1), m_btn.group(2)]:
        _fail("M4 Download button %r is not the model line's %r" % (c["download"], [m_btn.group(1), m_btn.group(2)]))
    elif c["amber"] != m_amber.group(1) or c["red"] != m_red.group(1):
        _fail("M4 missing / failure colours %r / %r are not the line's %r / %r"
              % (c["amber"], c["red"], m_amber.group(1), m_red.group(1)))
    elif c["page"] != [m_blue.group(1), m_blue.group(2)]:
        _fail("M4 page button %r is not the house's secondary button %r" % (c["page"], [m_blue.group(1), m_blue.group(2)]))
    elif c["none"] != [None, None]:
        _fail("M4 an on-disk row must have no button")
    else:
        _ok("Download = the model line's green %s / %s; missing = its amber %s; failure = its red %s; page = the "
            "house's secondary %s" % (c["download"][0], c["download"][1], c["amber"], c["red"], c["page"][0]))

# ------------------------------------------------------------------ M5
print("M5 the server takes a user's page as a page only")
MODELS = os.path.join(TMP, "models")
for f in ("diffusion_models", "vae"):
    os.makedirs(os.path.join(MODELS, f), exist_ok=True)
fp = types.ModuleType("folder_paths")
fp.models_dir = MODELS
fp.folder_names_and_paths = {f: ([os.path.join(MODELS, f)], set()) for f in ("diffusion_models", "vae")}
fp.get_folder_paths = lambda f: list(fp.folder_names_and_paths[f][0])
fp.get_filename_list = lambda f: sorted(os.listdir(fp.folder_names_and_paths[f][0][0]))
fp.get_full_path = lambda f, n: os.path.join(fp.folder_names_and_paths[f][0][0], n)
fp.add_model_folder_path = lambda *a, **k: None
sys.modules["folder_paths"] = fp
for k in [k for k in sys.modules if k in ("ph_weights", "ph_world_weights")]:
    del sys.modules[k]
import ph_world_weights as WW  # noqa: E402
r = {m["name"]: m for m in WW.workflow_lookup([
    {"name": "y.gguf", "page": "https://huggingface.co/someone/y"},
    {"name": "z.pth", "page": "http://insecure.example/z"},
    {"name": "q.safetensors", "page": "https://x.org/q withspace"},
    {"name": "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors", "page": "https://example.org/elsewhere"}])}
y, z, q, v = r.get("y.gguf", {}), r.get("z.pth", {}), r.get("q.safetensors", {}), r.get("minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors", {})
if not (y.get("kind") == "page" and y.get("page") == "https://huggingface.co/someone/y" and not y.get("downloadable")):
    _fail("M5 an https page from a line: %r" % y)
elif not (z.get("kind") == "unknown" and not z.get("page")) or q.get("page"):
    _fail("M5 an http / malformed page was taken: %r / %r" % (z, q))
elif not (v.get("kind") == "door" and v.get("downloadable") and v.get("page", "") != "https://example.org/elsewhere"):
    _fail("M5 a door file lost its door Download / page to a line: %r" % v)
else:
    _ok("https page -> Open page (never a download); http / malformed refused; a door file keeps its door")

shutil.rmtree(TMP, ignore_errors=True)
if FAILS:
    print("[test_v1270_models_node] FAIL (%d)" % len(FAILS))
    sys.exit(1)
print("[test_v1270_models_node] PASS -- own node, the note a note again, editable lines, the suite's colours, "
      "pages never downloaded")
