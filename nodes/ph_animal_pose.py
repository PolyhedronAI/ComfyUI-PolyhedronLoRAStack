# -*- coding: ascii -*-
"""Polyhedron animal pose (v1421) -- the 17 AP-10K points of real animals in real frames, drawn as the community
draws them.

Frank 27.11.2026 (animal control): a control LoRA for animals must be fed from real animal videos with the tools the
community already has -- comfyui_controlnet_aux "Animal Pose Estimator (AP10K)". This module rebuilds that chain in
the pack (read in its source, Fannovel16/comfyui_controlnet_aux commit c2655d2970d810d8a3d71deed204cdf416b66132,
Apache-2.0: src/custom_controlnet_aux/util.py resize_image_with_pad, dwpose/dw_onnx/cv_ox_det.py,
dwpose/dw_onnx/cv_ox_pose.py, dwpose/animalpose.py), step for step, so the same frame gives the same picture:

  1. the RGB frame scaled so its SHORT side is `resolution` (512), INTER_CUBIC up / INTER_AREA down, padded at the
     right and bottom to a multiple of 64 with its edge pixels
  2. YOLOX-L (yolox_l.onnx) on that picture letterboxed into 640 x 640 (fill 114, top-left, INTER_LINEAR, raw 0..255
     floats, no channel swap), grid decode on strides 8/16/32, objectness x class score, multiclass NMS 0.45 at
     0.1, then boxes of the COCO animal classes 14..23 with a score above 0.3
  3. RTMPose-m AP-10K (rtmpose-m_ap10k_256.onnx) per box: centre and size x 1.25, widened to the input's aspect,
     affine warp to 256 x 256, (pixel - mean) / std, SimCC argmax / 2, back through the box
  4. 17 lines per animal with cv2.line, 5 px, its colours, EVERY line (no score threshold), on a black picture of the
     padded size; the padding cut off

The weights are not part of the pack: models/ControlNetPreprocessor/animal_pose (folder key "animal_pose"),
yolox_l.onnx (YOLOX by Megvii, Apache-2.0, via IDEA-Research DWPose) and rtmpose-m_ap10k_256.onnx (RTMPose by
OpenMMLab mmpose, Apache-2.0, trained on AP-10K, CC BY 4.0). They run in onnxruntime when it is installed, else in
OpenCV's dnn module (as the community's own fallback); without either the node says so.
numpy + cv2 only (cv2 imported where it is used). ASCII only.
"""
import os

import numpy as np

FOLDER = os.path.join("ControlNetPreprocessor", "animal_pose")
DET_FILE = "yolox_l.onnx"
POSE_FILE = "rtmpose-m_ap10k_256.onnx"
DET_SIZE = (640, 640)
POSE_SIZE = (256, 256)                       # (w, h) of rtmpose-m_ap10k_256
ANIMAL_CLASSES = list(range(14, 24))          # COCO: bird .. giraffe
MEAN = np.array([123.675, 116.28, 103.53])
STD = np.array([58.395, 57.12, 57.375])
# the community's lines (1-based point pairs as in dwpose/animalpose.py) and colours
PAIRS_1 = [(1, 2), (2, 3), (1, 3), (3, 4), (4, 9), (9, 10), (10, 11), (4, 6), (6, 7), (7, 8), (4, 5), (5, 15),
           (15, 16), (16, 17), (5, 12), (12, 13), (13, 14)]
COLORS = [(255, 255, 255), (100, 255, 100), (150, 255, 255), (100, 50, 255), (50, 150, 200), (0, 255, 255),
          (0, 150, 0), (0, 0, 255), (0, 0, 150), (255, 50, 255), (255, 0, 255), (255, 0, 0), (150, 0, 0),
          (255, 255, 100), (0, 150, 0), (255, 255, 0), (150, 150, 150)]
LINE = 5


# ------------------------------------------------------------------------------ 1. the detect picture
def pad64(x):
    return int(np.ceil(float(x) / 64.0) * 64 - x)


def detect_picture(rgb, resolution=512):
    """uint8 HxWx3 -> (padded picture, (H_target, W_target)) -- util.resize_image_with_pad, mode 'edge'."""
    import cv2
    h, w = rgb.shape[:2]
    if int(resolution) == 0:
        return np.ascontiguousarray(rgb.copy()), (h, w)
    k = float(resolution) / float(min(h, w))
    ht, wt = int(np.round(float(h) * k)), int(np.round(float(w) * k))
    img = cv2.resize(rgb, (wt, ht), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    img = np.pad(img, [[0, pad64(ht)], [0, pad64(wt)], [0, 0]], mode="edge")
    return np.ascontiguousarray(img), (ht, wt)


# ------------------------------------------------------------------------------ 2. YOLOX
def letterbox(img, size=DET_SIZE):
    """-> (CHW float32, ratio): cv_ox_det.preprocess."""
    import cv2
    pad = np.ones((size[0], size[1], 3), dtype=np.uint8) * 114
    r = min(size[0] / img.shape[0], size[1] / img.shape[1])
    nh, nw = int(img.shape[0] * r), int(img.shape[1] * r)
    pad[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
    return np.ascontiguousarray(pad.transpose(2, 0, 1), dtype=np.float32), r


def yolox_decode(out, size=DET_SIZE):
    """(1, N, 5 + C) raw head -> (N, 5 + C) with centre/size in pixels: cv_ox_det.demo_postprocess (strides 8/16/32)."""
    out = np.array(out, dtype=np.float64, copy=True)
    grids, strides = [], []
    for s in (8, 16, 32):
        hs, ws = size[0] // s, size[1] // s
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        g = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(g)
        strides.append(np.full((*g.shape[:2], 1), s))
    grids = np.concatenate(grids, 1)
    strides = np.concatenate(strides, 1)
    out[..., :2] = (out[..., :2] + grids) * strides
    out[..., 2:4] = np.exp(out[..., 2:4]) * strides
    return out[0]


def nms(boxes, scores, thr):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thr)[0] + 1]
    return keep


def animal_boxes(raw, ratio, size=DET_SIZE, classes=ANIMAL_CLASSES, nms_thr=0.45, score_thr=0.1, keep_thr=0.3):
    """raw head (1, N, 85) -> boxes xyxy (M, 4) in the detect picture: cv_ox_det.inference_detector after the net."""
    p = yolox_decode(raw, size)
    boxes, scores = p[:, :4], p[:, 4:5] * p[:, 5:]
    xyxy = np.ones_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.
    xyxy /= ratio
    dets = []
    for c in range(scores.shape[1]):
        cs = scores[:, c]
        m = cs > score_thr
        if m.sum() == 0:
            continue
        vb, vs = xyxy[m], cs[m]
        k = nms(vb, vs, nms_thr)
        if k:
            dets.append(np.concatenate([vb[k], vs[k, None], np.ones((len(k), 1)) * c], 1))
    if not dets:
        return np.zeros((0, 4))
    d = np.concatenate(dets, 0)
    ok = (d[:, 4] > keep_thr) & np.isin(d[:, 5], classes)
    return d[ok, :4]


# ------------------------------------------------------------------------------ 3. RTMPose
def box_cs(box, padding=1.25):
    x1, y1, x2, y2 = [float(v) for v in box]
    return np.array([x1 + x2, y1 + y2]) * 0.5, np.array([x2 - x1, y2 - y1]) * padding


def _third(a, b):
    d = a - b
    return b + np.r_[-d[1], d[0]]


def warp_matrix(center, scale, out_size):
    """src->dst affine (rotation 0, no shift): cv_ox_pose.get_warp_matrix."""
    import cv2
    w, h = out_size
    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + np.array([0., scale[0] * -0.5])
    src[2] = _third(src[0], src[1])
    dst[0] = [w * 0.5, h * 0.5]
    dst[1] = np.array([w * 0.5, h * 0.5]) + np.array([0., w * -0.5])
    dst[2] = _third(dst[0], dst[1])
    return cv2.getAffineTransform(np.float32(src), np.float32(dst))


def pose_input(img, box, size=POSE_SIZE):
    """-> (HWC float normalized, center, scale after the aspect fix): cv_ox_pose.preprocess + top_down_affine."""
    import cv2
    center, scale = box_cs(box)
    w, h = size
    aspect = w / h
    sw, sh = scale
    scale = np.array([sw, sw / aspect]) if sw > sh * aspect else np.array([sh * aspect, sh])
    crop = cv2.warpAffine(img, warp_matrix(center, scale, (w, h)), (int(w), int(h)), flags=cv2.INTER_LINEAR)
    return (crop - MEAN) / STD, center, scale


def simcc_decode(sx, sy, center, scale, size=POSE_SIZE, split=2.0):
    """(1, 17, Wx), (1, 17, Wy) -> keypoints (17, 2) in the picture, scores (17,): get_simcc_maximum + decode +
    postprocess."""
    sx = np.asarray(sx).reshape(-1, np.asarray(sx).shape[-1])
    sy = np.asarray(sy).reshape(-1, np.asarray(sy).shape[-1])
    locs = np.stack((np.argmax(sx, 1), np.argmax(sy, 1)), -1).astype(np.float32)
    vx, vy = np.amax(sx, 1), np.amax(sy, 1)
    vals = np.where(vx > vy, vy, vx)
    locs[vals <= 0.] = -1
    kp = locs / split
    kp = kp / np.array(size) * scale + center - scale / 2
    return kp, vals


# ------------------------------------------------------------------------------ 4. the picture
def draw_animals(shape_hw, animals):
    """animals: list of (17, 2) arrays -> uint8 HxWx3, the community's lines (animalpose.drawBetweenKeypoints)."""
    import cv2
    img = np.zeros((shape_hw[0], shape_hw[1], 3), dtype=np.uint8)
    for kp in animals:
        for (a, b), col in zip(PAIRS_1, COLORS):
            p1, p2 = kp[a - 1], kp[b - 1]
            cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), col, LINE)
    return img


# ------------------------------------------------------------------------------ engine
class Engine:
    """yolox_l + rtmpose in onnxruntime (if installed) or cv2.dnn. run(net, x) -> list of outputs."""

    def __init__(self, det_path, pose_path):
        self.backend = None
        try:
            import onnxruntime as ort
            prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
            self.det = ort.InferenceSession(det_path, providers=prov or None)
            self.pose = ort.InferenceSession(pose_path, providers=prov or None)
            self.backend = "onnxruntime (%s)" % ", ".join(s.replace("ExecutionProvider", "") for s in self.det.get_providers())
        except ImportError:
            pass
        if self.backend is None:
            try:
                import cv2
            except ImportError:
                raise RuntimeError("[PLS] Control Map: animal pose needs onnxruntime or OpenCV (opencv-python) -- "
                                   "neither is installed in this Python.")
            self.det = cv2.dnn.readNetFromONNX(det_path)
            self.pose = cv2.dnn.readNetFromONNX(pose_path)
            self.backend = "OpenCV dnn (CPU)"

    @staticmethod
    def run(net, x):
        if "InferenceSession" in type(net).__name__:
            return net.run(None, {net.get_inputs()[0].name: x})
        net.setInput(x)
        return list(net.forward(net.getUnconnectedOutLayersNames()))

    def frame(self, rgb, resolution=512):
        """uint8 HxWx3 RGB -> (picture at the detect size without padding (H_t x W_t), animals in that picture as
        list of (17, 3) [x, y, score])."""
        pic, (ht, wt) = detect_picture(rgb, resolution)
        x, r = letterbox(pic)
        boxes = animal_boxes(self.run(self.det, x[None])[0], r)
        animals = []
        for b in boxes:
            inp, c, s = pose_input(pic, b)
            sx, sy = self.run(self.pose, inp.transpose(2, 0, 1)[None].astype(np.float32))[:2]
            kp, sc = simcc_decode(sx, sy, c, s)
            animals.append(np.concatenate([kp, np.clip(sc, 0.0, 1.0)[:, None]], 1))
        img = draw_animals(pic.shape[:2], [a[:, :2] for a in animals])[:ht, :wt]
        return img, animals, (ht, wt)


def keypoint_frame(animals, scale_x, scale_y, W, H):
    """animals in the detect picture -> one POSE_KEYPOINT frame of the original size (AP-10K, 17 x [x, y, score])."""
    out = []
    for a in animals:
        flat = []
        for x, y, s in a:
            flat += [float(x) * scale_x, float(y) * scale_y, float(s)]
        out.append(flat)
    return {"version": "ap10k", "people": [], "animals": out, "canvas_width": int(W), "canvas_height": int(H)}


# ------------------------------------------------------------------------------ the folder
LINKS = {DET_FILE: "https://huggingface.co/yzd-v/DWPose/resolve/main/yolox_l.onnx",
         POSE_FILE: "https://huggingface.co/hr16/UnJIT-DWPose/resolve/main/rtmpose-m_ap10k_256.onnx"}
_registered = []


def register_folder():
    """models/ControlNetPreprocessor/animal_pose as ComfyUI folder key 'animal_pose' (extra_model_paths applies)."""
    if _registered:
        return
    try:
        import folder_paths
        folder_paths.add_model_folder_path("animal_pose", os.path.join(folder_paths.models_dir, FOLDER))
        _registered.append(True)
    except Exception:
        pass


def model_paths():
    """-> (det path, pose path). Raises naming the folder and the two sources when a file is missing."""
    register_folder()
    dirs = []
    try:
        import folder_paths
        dirs = list(folder_paths.get_folder_paths("animal_pose"))
    except Exception:
        pass
    env = os.environ.get("ULS_ANIMAL_POSE_HOME")
    if env:
        dirs.insert(0, env)
    found = {}
    for f in (DET_FILE, POSE_FILE):
        for d in dirs:
            p = os.path.join(d, f)
            if os.path.isfile(p):
                found[f] = p
                break
    miss = [f for f in (DET_FILE, POSE_FILE) if f not in found]
    if miss:
        raise ValueError("[PLS] Control Map: animal pose needs %s in %s -- %s" % (
            " and ".join(miss), dirs[-1] if dirs else "models/" + FOLDER.replace(os.sep, "/"),
            "; ".join("%s from %s" % (f, LINKS[f]) for f in miss)))
    return found[DET_FILE], found[POSE_FILE]
