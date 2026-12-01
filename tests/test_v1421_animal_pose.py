"""v1421 guard -- Control Map finds real animals: mode 'animal pose (AP-10K)' (animal control).

Frank 27.11.: the cat clips need the community's animal pose control (comfyui_controlnet_aux AnimalPosePreprocessor:
yolox_l finds the animal, rtmpose-m_ap10k reads 17 AP-10K points, 17 coloured lines are drawn). Our chain is
nodes/ph_animal_pose.py, measured step by step against the community source (c2655d2) before this cut.

  P  the pure steps, golden values: detect picture (short side to the resolution, padded to 64), letterbox
     (114 grey, top-left), YOLOX decode (strides 8/16/32), class filter (14..23 only, score > 0.3), box -> centre/
     scale (padding 1.25, aspect fixed to the pose input), SimCC decode (index / 2, mapped back), drawing (17 pairs,
     5 px, no score cut)
  E  DRIVEN with two small synthetic ONNX nets (a detector head with one cat and one person, a pose head with fixed
     peaks) through BOTH backends: onnxruntime and OpenCV dnn agree, the person is dropped, the cat's points land
     where the numbers say
  N  the node: 'animal pose (AP-10K)' APPENDED to the modes, animal_resolution APPENDED last (#577, default 512);
     the control frames come back at the frame size, keypoints as an 'ap10k' POSE_KEYPOINT in frame pixels, the
     info line names the backend; a missing model file raises naming the folder and both sources
  Z  ASCII, version stamps
Script-style: exit 0 = pass.
"""
import importlib
import os
import re
import sys
import tempfile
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
import numpy as np  # noqa: E402
import torch  # noqa: E402

pkg = types.ModuleType("plsc1421"); pkg.__path__ = [os.path.join(ROOT, "nodes")]; sys.modules["plsc1421"] = pkg
AP = importlib.import_module("plsc1421.ph_animal_pose")
PC = importlib.import_module("plsc1421.ph_control")

# ---- P  detect picture
pic, (ht, wt) = AP.detect_picture(np.zeros((360, 640, 3), np.uint8), 512)
check((ht, wt) == (512, 910) and pic.shape[:2] == (512, 960), "P short side 360 -> 512, long 910, padded to 960")
pic2, hw2 = AP.detect_picture(np.zeros((1024, 768, 3), np.uint8), 512)
check(hw2 == (683, 512) and pic2.shape[:2] == (704, 512), "P downscale 768 -> 512 (683 high, padded to 704)")
# letterbox
lb, r = AP.letterbox(np.full((320, 640, 3), 200, np.uint8))
check(lb.shape == (3, 640, 640) and abs(r - 1.0) < 1e-9, "P letterbox 640x320: ratio 1, CHW")
check(float(lb[0, 400, 10]) == 114.0 and float(lb[0, 10, 10]) == 200.0, "P letterbox fill 114 below, picture top-left")
# decode: anchor 0 (stride 8, grid 0/0), raw 0 -> centre 0, size exp(0)*8
raw = np.zeros((1, 8400, 85)); dec = AP.yolox_decode(raw)
check(dec.shape == (8400, 85) and dec[0, 0] == 0 and dec[0, 2] == 8 and dec[6400, 2] == 16 and dec[8000, 2] == 32,
      "P YOLOX decode: 6400/1600/400 anchors on strides 8/16/32")


def head(boxes):
    """[(cx, cy, w, h, cls, score)] -> raw (1, 8400, 85) the decoder turns back into them (stride-32 anchors)."""
    raw = np.full((1, 8400, 85), 0.0, np.float32)
    raw[0, :, 4] = 0.0
    for cx, cy, w, h, c, s in boxes:
        gx, gy = int(cx // 32), int(cy // 32)
        i = 6400 + 1600 + gy * 20 + gx
        raw[0, i, 0] = cx / 32.0 - gx
        raw[0, i, 1] = cy / 32.0 - gy
        raw[0, i, 2] = np.log(w / 32.0)
        raw[0, i, 3] = np.log(h / 32.0)
        raw[0, i, 4] = 1.0
        raw[0, i, 5 + c] = s
    return raw


H0 = head([(300, 200, 200, 120, 15, 0.9), (100, 100, 60, 150, 0, 0.95), (500, 400, 40, 40, 16, 0.25)])
b = AP.animal_boxes(H0, 1.0)
check(b.shape == (1, 4) and np.allclose(b[0], [200, 140, 400, 260], atol=1e-3),
      "P class filter: the cat (15) stays, the person (0) and a weak dog (0.25) go")
c, s = AP.box_cs(b[0])
check(np.allclose(c, [300, 200]) and np.allclose(s, [250, 150]), "P box -> centre, scale x1.25")
inp, c, s = AP.pose_input(np.zeros((512, 960, 3), np.uint8), b[0])
check(inp.shape == (256, 256, 3) and np.allclose(c, [300, 200]) and np.allclose(s, [250, 250]),
      "P pose input 256x256, aspect fixed to the input (250 x 250)")
# simcc: index 256 of 512 = the middle of the input = the box centre
sx = np.zeros((1, 17, 512), np.float32); sy = np.zeros((1, 17, 512), np.float32)
sx[0, :, 256] = 0.8; sy[0, :, 256] = 0.6
sx[0, 3, 256] = 0; sx[0, 3, 384] = 0.8                          # point 4: 3/4 across
kp, sc = AP.simcc_decode(sx, sy, c, s)
check(np.allclose(kp[0], [300, 200]) and np.allclose(kp[3], [300 + 250 * 0.25, 200]),
      "P SimCC decode: index/2 mapped back through centre and scale")
check(np.allclose(sc, 0.6), "P score = the smaller of the two peaks")
img = AP.draw_animals((64, 64), [np.array([[10 + 2 * i, 10 + 2 * i] for i in range(17)], float)])
check(img.shape == (64, 64, 3) and img.max() > 0 and len(AP.PAIRS_1) == 17 and len(AP.COLORS) == 17 and AP.LINE == 5,
      "P drawing: 17 pairs, 17 colours, 5 px")

# ---- E  synthetic nets, both backends
import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402


def const_net(path, in_shape, outs):
    """input -> each output = constant + 0 * mean(input) (so the input is really read)."""
    nodes = [helper.make_node("ReduceMean", ["x"], ["m"], keepdims=0),
             helper.make_node("Mul", ["m", "zero"], ["m0"])]
    inits = [numpy_helper.from_array(np.array(0.0, np.float32), "zero")]
    outputs = []
    for n, arr in outs:
        inits.append(numpy_helper.from_array(arr.astype(np.float32), n + "_c"))
        nodes.append(helper.make_node("Add", [n + "_c", "m0"], [n]))
        outputs.append(helper.make_tensor_value_info(n, TensorProto.FLOAT, list(arr.shape)))
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(in_shape))],
                          outputs, inits)
    mdl = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    mdl.ir_version = 8
    onnx.save(mdl, path)


tmp = tempfile.mkdtemp(prefix="ap1421_")
const_net(os.path.join(tmp, AP.DET_FILE), (1, 3, 640, 640), [("dets", H0)])
const_net(os.path.join(tmp, AP.POSE_FILE), (1, 3, 256, 256), [("simcc_x", sx), ("simcc_y", sy)])
rgb = (np.random.RandomState(0).rand(360, 640, 3) * 255).astype(np.uint8)
det, pose = os.path.join(tmp, AP.DET_FILE), os.path.join(tmp, AP.POSE_FILE)
e1 = AP.Engine(det, pose)
check(e1.backend.startswith("onnxruntime"), "E backend 1: %s" % e1.backend)
i1, a1, hw1 = e1.frame(rgb, 512)
real_ort = sys.modules.get("onnxruntime")
sys.modules["onnxruntime"] = None                               # import -> ImportError: the OpenCV road
try:
    e2 = AP.Engine(det, pose)
finally:
    sys.modules["onnxruntime"] = real_ort
check(e2.backend.startswith("OpenCV"), "E backend 2: %s" % e2.backend)
i2, a2, hw2 = e2.frame(rgb, 512)
check(len(a1) == 1 and len(a2) == 1, "E one animal on both roads (the person dropped)")
check(np.allclose(a1[0], a2[0], atol=1e-4) and np.array_equal(i1, i2), "E onnxruntime and OpenCV agree")
check(hw1 == (512, 910) and i1.shape == (512, 910, 3), "E picture at the detect size, padding cut off")
R = 640.0 / 960.0                                               # letterbox ratio of the 960 x 512 detect picture
check(np.allclose(a1[0][0, :2], [300 / R, 200 / R], atol=1e-3) and
      np.allclose(a1[0][3, :2], [300 / R + 250 / R * 0.25, 200 / R], atol=1e-3),
      "E the cat's points land where the numbers say (letterbox ratio undone)")

# ---- N  the node
modes = PC.MAP_MODES
check(modes[-1] == "animal pose (AP-10K)" and modes[:7] == ["pose (SDPose)", "depth (Depth Anything 3)", "canny",
      "gray", "scribble", "soft edges", "keypoints (draw only)"], "N mode appended, the old ones in place")
it = PC.ULSControlMap.INPUT_TYPES()
opt = list(it["optional"].items())
check(opt[-1][0] == "animal_resolution" and opt[-1][1][0] == "INT" and opt[-1][1][1]["default"] == 512,
      "N animal_resolution appended last, default 512")
wo = [p for p in os.listdir(ROOT) if p.startswith("WIDGET_ORDER_baseline_v")]
line = [l for l in open(os.path.join(ROOT, wo[0])).read().splitlines() if l.startswith("ULSControlMap\t")] if wo else []
check(len(wo) == 1 and line and line[0].endswith(",animal_sticks,animal_resolution"), "N baseline: appended last")
os.environ["ULS_ANIMAL_POSE_HOME"] = tmp
x = torch.from_numpy(rgb.astype(np.float32) / 255.0)[None].repeat(2, 1, 1, 1)
res = PC.ULSControlMap().make("animal pose (AP-10K)", "(none)", "(none)", False, False, 4, 0.1, 0.3, 504, images=x,
                              preview=False, animal_resolution=512)
out, kps, info = res if isinstance(res, tuple) else res["result"]
check(tuple(out.shape) == (2, 360, 640, 3) and float(out.max()) > 0.5, "N control frames at the frame size")
check(len(kps) == 2 and kps[0]["version"] == "ap10k" and kps[0]["canvas_width"] == 640 and len(kps[0]["animals"]) == 1,
      "N keypoints: one ap10k frame per frame, canvas = frame")
fx = kps[0]["animals"][0][0]
check(abs(fx - 450 * 640 / 910.0) < 0.01, "N keypoints in frame pixels (detect 910 -> frame 640)")
check("animal" in info and "onnxruntime" in info, "N info names the backend: %s" % info)
res2 = PC.ULSControlMap().make("animal pose (AP-10K)", "(none)", "(none)", False, False, 4, 0.1, 0.3, 504, images=x[:1],
                               preview=False, animal_resolution=256)
out2, kps2, info2 = res2 if isinstance(res2, tuple) else res2["result"]
check("detect 256 px" in info2 and tuple(out2.shape) == (1, 360, 640, 3), "N animal_resolution reaches the engine")
os.environ["ULS_ANIMAL_POSE_HOME"] = tempfile.mkdtemp(prefix="ap1421_empty_")
PC._CACHE.clear() if hasattr(PC, "_CACHE") else None
try:
    import folder_paths
    saved = folder_paths.folder_names_and_paths.pop("animal_pose", None)
    AP._registered.append(True)                                  # keep the real models dir out of this probe
    AP.model_paths()
    check(False, "N a missing file raises")
except ValueError as e:
    check(AP.DET_FILE in str(e) and "huggingface.co" in str(e) and "animal pose" in str(e),
          "N a missing file raises naming the file and the source")

# ---- Z
for f in ("nodes/ph_animal_pose.py", "tests/test_v1421_animal_pose.py"):
    check(all(ord(ch) < 128 for ch in open(os.path.join(ROOT, f), encoding="utf-8").read()), "Z ASCII " + f)
js = open(os.path.join(ROOT, "web/js/uls_compat.js"), encoding="utf-8").read()
pp = open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()
# v1425 amended: the stamps of the build this guard came with (v1421) were pinned word for word;
# every later carrier is newer -- what must hold is that the two stamps agree and are not older
_pv = re.search(r'const PLUGIN_VERSION = "v(\d+)";', js)
_pp = re.search(r'^version\s*=\s*"4\.(\d+)\.0"', pp, re.M)
# PUBLIC CUT (v410, declared): the public build counts its own way -- vNNN = Major x 100 + Minor (test_v365 V).
check(_pv is not None and int(_pv.group(1)) >= 410, "Z PLUGIN_VERSION v410 or newer (public)")
check(_pv is not None and _pp is not None and int(_pp.group(1)) == int(_pv.group(1)) - 400, "Z pyproject agrees with PLUGIN_VERSION")

print("FAIL %d" % len(FAILS) if FAILS else "PASS")
sys.exit(1 if FAILS else 0)
