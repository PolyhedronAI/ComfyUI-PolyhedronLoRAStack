"""v1420 guard -- a LoRA trained on the CONTROL net is put on the control net (animal control, C5).

Frank 27.11.: the trainer's 'Control' LoRA (keys lora_unet_control_*) does nothing in a LoRA Stack -- Core maps LoRA
keys from the MAIN model's diffusion_model.* weights only (comfy/lora.py model_lora_keys_unet), the control net is a
separate model patch.

  K  control_lora_keymap: every *.weight of the control model under lora_unet_<path>, lora_unet_control_<path>,
     lycoris_<path> and the plain path; nothing else
  A  DRIVEN on the pinned Core with a small module named like the control net and a plain ModelPatcher: after
     patch_model every hit weight is W + s * up @ down * alpha / rank (s 1.0 and 0.5), other weights untouched,
     unpatch gives the original back, the cached patcher carries no patches
  R  a LoRA that reaches no control weight (a main-model LoRA) raises, naming both sides -- never a silent no-op
  N  the node: control_lora / control_lora_strength APPENDED last (#577), default '(none)' = the file as it is,
     the info line names the LoRA and the layers it hit; the control patch hands its patcher to ComfyUI's loader
     (_ControlBase.models) -- the road that applies the patches
  Z  ASCII, version stamps
Script-style: exit 0 = pass.
"""
import importlib
import os
import re
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.environ.get("PLS_CORE_ROOT", "/home/claude/core_pin")
FAILS = []


def check(c, m):
    print(("  ok    " if c else "  FAIL  ") + m)
    if not c:
        FAILS.append(m)


sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, CORE)
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import torch  # noqa: E402
import comfy.model_patcher  # noqa: E402

pkg = types.ModuleType("plsc1420"); pkg.__path__ = [os.path.join(ROOT, "nodes")]; sys.modules["plsc1420"] = pkg
PC = importlib.import_module("plsc1420.ph_control")


class Blk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.Module(); self.attn.qkv_proj = torch.nn.Linear(16, 48)
        self.mlp = torch.nn.Module(); self.mlp.fc1 = torch.nn.Linear(16, 32)
        self.after_proj = torch.nn.Linear(16, 16)


class Ctl(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.control_proj_in = torch.nn.Linear(8, 16)
        self.control_blocks = torch.nn.ModuleList([Blk(), Blk()])


torch.manual_seed(0)
m = Ctl()
mp = comfy.model_patcher.ModelPatcher(m, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
sd = {k: v.clone() for k, v in m.state_dict().items()}

# ---- K
km = PC.control_lora_keymap(mp)
w = [k for k in sd if k.endswith(".weight")]
check(km["lora_unet_control_blocks_0_attn_qkv_proj"] == "control_blocks.0.attn.qkv_proj.weight", "K lora_unet_<path>")
check(km["lora_unet_control_control_blocks_1_mlp_fc1"] == "control_blocks.1.mlp.fc1.weight", "K lora_unet_control_<path>")
check(km["control_blocks.1.after_proj"] == "control_blocks.1.after_proj.weight", "K the plain path")
check(set(km.values()) == set(w) and len(km) == 4 * len(w), "K every weight, four names each, no bias")

# ---- A
targets = ["control_blocks.0.attn.qkv_proj.weight", "control_blocks.1.mlp.fc1.weight", "control_blocks.1.after_proj.weight"]
lora, want = {}, {}
rank, alpha = 4, 2.0
for i, k in enumerate(targets):
    o, n = sd[k].shape
    up, down = torch.randn(o, rank) * 0.1, torch.randn(rank, n) * 0.1
    name = ("lora_unet_control_" if i == 1 else "lora_unet_") + k[:-len(".weight")].replace(".", "_")
    lora[name + ".lora_up.weight"] = up; lora[name + ".lora_down.weight"] = down; lora[name + ".alpha"] = torch.tensor(alpha)
    want[k] = up @ down * alpha / rank
for s in (1.0, 0.5):
    mp2, rep = PC.apply_control_lora(mp, lora, s, "guard")
    check(rep == {"layers": 3, "modules": 3, "strength": s}, "A report at %.1f: %s" % (s, rep))
    mp2.patch_model()
    got = mp2.model.state_dict()
    err = max((got[k] - (sd[k] + s * d)).abs().max().item() for k, d in want.items())
    check(err < 1e-6, "A s=%.1f: every hit weight = W + s*up@down*alpha/rank (max err %.1e)" % (s, err))
    check(all(torch.equal(got[k], sd[k]) for k in sd if k not in want), "A s=%.1f: the other weights untouched" % s)
    mp2.unpatch_model()
    check(all(torch.equal(mp2.model.state_dict()[k], sd[k]) for k in sd), "A s=%.1f: unpatch gives the original back" % s)
check(len(mp.patches) == 0, "A the cached patcher carries no patches")
check(PC.lora_modules(lora) == {n.rsplit(".", 2)[0] for n in lora if n.endswith(".lora_up.weight")}, "A lora_modules")

# ---- R
try:
    PC.apply_control_lora(mp, {"lora_unet_blocks_0_attn_qkv_proj.lora_up.weight": torch.zeros(1, 1),
                               "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight": torch.zeros(1, 1)}, 1.0, "main")
    check(False, "R a LoRA of the main model is refused")
except ValueError as e:
    t = str(e)
    check("reaches NO weight" in t and "lora_unet_blocks_0_attn_qkv_proj" in t and "control_" in t and "LoRA Stack" in t,
          "R refused, naming both sides and the LoRA Stack")

# ---- N
it = PC.ULSApplyControl.INPUT_TYPES()
opt = list(it["optional"])
check(opt[-2:] == ["control_lora", "control_lora_strength"], "N the two widgets APPENDED last: %s" % opt)
check(it["optional"]["control_lora"][0][0] == PC.NO_LORA == "(none)" and it["optional"]["control_lora"][1]["default"] == "(none)",
      "N default (none)")
src = open(os.path.join(ROOT, "nodes", "ph_control.py"), encoding="utf-8").read()
check("control_lora=NO_LORA, control_lora_strength=1.0" in src, "N apply() runs without the new widgets (old workflows)")
check('lora_note = "; control LoRA %s x%.2f on %d layer(s) of %d module(s)"' in src and "info += lora_note" in src,
      "N the info line names the LoRA and its layers")
core = open(os.path.join(ROOT, "nodes", "ph_control_core.py"), encoding="utf-8").read()
check(re.search(r"def models\(self\):\s*\n\s*return \[self\.model_patch\]", core) is not None,
      "N the control patch hands its patcher to ComfyUI's loader")
bl = [f for f in os.listdir(ROOT) if f.startswith("WIDGET_ORDER_baseline_v")]
check(len(bl) == 1 and "ULSApplyControl\tstrength,start,end,pick,control_lora,control_lora_strength" in
      open(os.path.join(ROOT, bl[0]), encoding="utf-8").read(), "N the widget baseline carries them")

# N2: the node itself (driven): the load and the patch application replaced, the branch is real
seen = {}
_apply, _load = PC.apply, PC.load_control_lora
PC.apply = lambda model, cp, *a, **k: (seen.__setitem__("cp", cp) or model, {"family": "video", "skipped": "guard"})
PC.load_control_lora = lambda name: lora
try:
    node = PC.ULSApplyControl()
    _m, info = node.apply("MODEL", None, "x", 1.0, 0.0, 1.0, control_patch=mp, control_lora="cat_ctl.safetensors",
                          control_lora_strength=0.5)
    check(seen["cp"] is not mp and len(seen["cp"].patches) == 3, "N2 a picked control LoRA reaches the patch the control uses")
    check("control LoRA cat_ctl.safetensors x0.50 on 3 layer(s) of 3 module(s)" in info, "N2 the info line: %s" % info)
    _m, info = node.apply("MODEL", None, "x", 1.0, 0.0, 1.0, control_patch=mp)
    check(seen["cp"] is mp and "control LoRA" not in info, "N2 '(none)' (and old workflows) = the file as it is")
    _m, info = node.apply("MODEL", None, "x", 1.0, 0.0, 1.0, control_patch=mp, control_lora="cat_ctl.safetensors",
                          control_lora_strength=0.0)
    check(seen["cp"] is mp, "N2 strength 0 = no LoRA")
finally:
    PC.apply, PC.load_control_lora = _apply, _load

# ---- Z
for rel_ in ("nodes/ph_control.py", "tests/test_v1420_control_lora.py"):
    with open(os.path.join(ROOT, rel_), "rb") as fh:
        check(all(ch < 128 for ch in fh.read()), "Z ASCII-clean: " + rel_)
_pv = re.search(r'PLUGIN_VERSION = "v(\d+)"', open(os.path.join(ROOT, "web", "js", "uls_compat.js")).read())
_pp = re.search(r'^version = "4\.(\d+)\.0"', open(os.path.join(ROOT, "pyproject.toml")).read(), re.M)
# PUBLIC CUT (v410, declared): the public build counts its own way -- vNNN = Major x 100 + Minor (test_v365 V).
check(_pv and _pp and int(_pv.group(1)) >= 410 and int(_pv.group(1)) - 400 == int(_pp.group(1)), "Z version stamps agree")

if FAILS:
    print("test_v1420_control_lora: %d FAIL" % len(FAILS))
    sys.exit(1)
print("test_v1420_control_lora: PASS")
