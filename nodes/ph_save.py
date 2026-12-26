"""
⬡ Polyhedron Save (ULSSave) -- one unified OUTPUT node for the tail of the
Media Loader -> (Sampler -> VAEDecode) -> 3D/Relight/Upscale chain.

It takes our OWN native types -- IMAGE, the comfy_api VIDEO, native AUDIO, MASK --
and writes studio-quality output. It plays with the Media Loader directly because
it consumes the same contracts that node emits (get_components() on VIDEO, the
{waveform,sample_rate} AUDIO dict, the opaque->0 MASK convention) and it resolves
its output path the exact SaveImage way (folder_paths.get_save_image_path, so the
%date:...% / %Node.widget% filename tokens and the counter just work), the same as
our Sprite Sheet.

THREE write backends, chosen per preset (the routing table lives in the torch-free
ph_save_util so it is guard-tested):

  * native  -- H.264 MP4 delivery rides ComfyUI's OWN comfy_api VIDEO.save_to.
               Its code path is battle-tested and muxes the component audio for
               us: the everyday case uses the most robust path available.
  * pillow   -- animated GIF / WebP written by Pillow (no ffmpeg binary, no PyAV).
  * pyav     -- the pro masters native can't do (H.265 grain-tuned, ProRes 422 HQ,
               ProRes 4444 + alpha, FFV1 lossless, WebM VP9). ComfyUI bundles PyAV
               (`av`), so this adds NO external dependency -- the same library our
               Media Loader and Power Upscale already use. For 10-bit pix_fmts the
               frames are fed as a 16-bit intermediate (rgb48le) so the diffusion
               float precision reaches the encoder -> visibly less banding in
               skies / smoke / gradients. Intra presets set GOP=1 (every frame a
               keyframe) so WAN particle / grain content isn't smeared.

Design rule (Stabilität vor Funktionalität): every optional dependency is imported
lazily and every non-essential step (metadata embed, audio mux) is defensive -- a
failure there logs and degrades, it never loses the render.
"""

import json
import os
import re
from fractions import Fraction   # v1280: stdlib, always -- the PyAV path needs it even without comfy_api

import numpy as np

from . import ph_save_util as U

# v1010: the shared progress instrument (green bar + console + learned ETA).
# A harness that loads this file alone gets silent stand-ins -- the node's
# work never depends on its instruments.
try:
    from .ph_progress import NodeProgress as _NodeProgress, blocking as _blocking
except Exception:
    try:
        from ph_progress import NodeProgress as _NodeProgress, blocking as _blocking
    except Exception:
        class _blocking:
            est_total = est = None

            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def tick(self, n=1):
                pass

            def rate_left(self):
                return None, None

        _NodeProgress = _blocking

# The comfy_api VIDEO type + its save enums (optional, version-stable shims --
# the exact Media Loader / Power Upscale pattern). Absent -> the native backend
# and any wired VIDEO raise a clear error instead of crashing the pack.
try:
    from comfy_api.input_impl import VideoFromComponents
    from comfy_api.util import VideoComponents
    _HAS_VIDEO_API = True
except Exception:  # pragma: no cover
    VideoFromComponents = VideoComponents = None
    _HAS_VIDEO_API = False

try:
    from comfy_api.util import VideoContainer, VideoCodec
    _HAS_VIDEO_ENUMS = True
except Exception:  # pragma: no cover
    VideoContainer = VideoCodec = None
    _HAS_VIDEO_ENUMS = False


# ── small torch-free-at-import helpers ───────────────────────────────────────
def _mask_frames(m, n):
    """v1142: a MASK for an n-frame clip as exactly n frames -- [H,W] or a single mask holds for every
    frame, a shorter batch holds its last mask (before: frame 2 of an animated save with one mask sliced
    an empty array and raised). None stays None."""
    if m is None:
        return None
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 2:
        m = m[None]
    if m.shape[0] >= n:
        return m[:n]
    return np.concatenate([m, np.repeat(m[-1:], n - m.shape[0], axis=0)], axis=0)


def _to_np(x):
    """ComfyUI hands tensors; accept either a tensor (.cpu()) or a numpy array
    without importing torch at module load."""
    if x is None:
        return None
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x, dtype=np.float32)


def _metadata_allowed(save_metadata):
    """save_metadata AND the server's own metadata switch must both allow it."""
    if not save_metadata:
        return False
    try:
        from comfy.cli_args import args as _cli
        return not bool(getattr(_cli, "disable_metadata", False))
    except Exception:
        return True


def _file_metadata(save_metadata, prompt, extra_pnginfo):
    """What a video file carries: {"prompt": ..., "workflow": ...}, or None when metadata is off. v1718: one place for
    every video backend -- only the native H.264 one had it, the others dropped the workflow without a word."""
    if not _metadata_allowed(save_metadata):
        return None
    meta = {}
    if prompt is not None:
        meta["prompt"] = prompt
    if extra_pnginfo is not None:
        meta.update(extra_pnginfo)
    return meta


def _even_dims(width, height):
    """The largest EVEN canvas that fits inside (width, height).

    v591 - Frank's 2026-07-14 run died here, 18:36 in:

        av.error.ExternalError: [Errno 542398533] Generic error in an
        external library: 'avcodec_open2(libx264)'

    The canvas was 1075x1075 (768 * final_upscale_by 1.40 = 1075.2 -> 1075).
    H.264 subsamples chroma 2x2: an odd edge has no chroma sample to carry it,
    and libx264 refuses to even OPEN the codec - not on frame 500, on frame
    zero, after every second of the run was already spent. Reproduced in a
    sandbox: 1075x1075 raises, 1074x1074 writes, 1074x1075 raises. The encoder
    is not negotiable.

    CROP, never pad. One duplicated pixel row is a seam that moves with the
    image; one dropped row of 1075 is 0.09% of the frame and invisible. The
    user's dial is not touched - this is the encoder's floor, not a new canvas.
    """
    w, h = int(width), int(height)
    return (w - (w & 1), h - (h & 1))


def _needs_even(backend, pix_fmt):
    """Does this write path require even edges?

    native  -> comfy_api writes H.264/yuv420p. Always.
    pyav    -> only when the pixel format subsamples chroma (yuv420, yuv422,
               nv12...). yuv444 and the rgb/gbrp family carry a chroma sample
               per pixel and take odd edges without complaint.
    pillow  -> GIF/WebP have no chroma planes. Never.
    """
    b = str(backend or "").lower()
    if b == "pillow":
        return False
    if b == "native":
        return True
    f = str(pix_fmt or "").lower()
    return ("420" in f) or ("422" in f) or f.startswith("nv")


def _resolve_out(filename_prefix, width, height, save_output):
    """SaveImage-style resolution to (folder, stem, counter, subfolder, out_type).
    save_output False -> the temp dir + type 'temp' (preview-only, uncluttered)."""
    import folder_paths
    prefix = U.sanitize_prefix(filename_prefix, width, height)
    base = (folder_paths.get_output_directory() if save_output
            else folder_paths.get_temp_directory())
    full, stem, counter, subfolder, _ = folder_paths.get_save_image_path(
        prefix, base, width, height)
    os.makedirs(full, exist_ok=True)
    return full, stem, counter, subfolder, ("output" if save_output else "temp")


def _png_info(prompt, extra_pnginfo):
    """A PngInfo carrying the API prompt and every extra_pnginfo key (usually
    'workflow') -- the native SaveImage round-trip so the saved PNG can be
    dragged back into ComfyUI. Returns None on any trouble (never fatal)."""
    try:
        from PIL.PngImagePlugin import PngInfo
        import json
        meta = PngInfo()
        if prompt is not None:
            meta.add_text("prompt", json.dumps(prompt))
        if extra_pnginfo is not None:
            for k, v in extra_pnginfo.items():
                meta.add_text(k, json.dumps(v))
        return meta
    except Exception as e:  # pragma: no cover
        print(f"[PLS] Save: PNG metadata skipped ({e!r}).")
        return None


def _fps_of(video, frame_rate):
    """fps for the video: a wired VIDEO carries its own frame_rate; otherwise the
    frame_rate widget (>0), else a safe 24."""
    if video is not None and _HAS_VIDEO_API:
        try:
            fr = float(video.get_components().frame_rate)
            if fr > 0:
                return fr
        except Exception:
            pass
    fr = float(frame_rate or 0.0)
    return fr if fr > 0 else 24.0


# ── the node ─────────────────────────────────────────────────────────────────

# v1246: the two mask conventions of the pack, named as Pixelize names them
MASK_VISIBLE_WHITE = "white = visible (Cutout, Pixelize, Sprite Align)"
MASK_TRANSPARENT_WHITE = "white = transparent (Load Image -- default)"
MASK_POLARITIES = [MASK_TRANSPARENT_WHITE, MASK_VISIBLE_WHITE]


def mask_polarity_visible(choice):
    """True when a wired mask is to be read white = visible. None / unknown -> the old default."""
    return str(choice or "").startswith("white = visible")

class ULSSave:
    """⬡ Polyhedron Save -- unified image/video/audio writer (see module doc)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "filename_prefix": ("STRING", {
                    "default": "Polyhedron",
                    "tooltip": "Name under ComfyUI/output/. A '/' makes a subfolder. "
                               "Optional tokens are expanded here: %date:yyyy-MM-dd% / "
                               "%date:hhmmss%, %width%, %height% (illegal path characters "
                               "are stripped so a token can never break the path). A "
                               "counter keeps files unique.",
                }),
                "media_kind": (list(U.MEDIA_KINDS), {
                    "default": "auto",
                    "tooltip": "auto: infer from what's wired (VIDEO -> video; IMAGE+audio/"
                               "fps -> video; IMAGE alone -> image; AUDIO alone -> audio). "
                               "Or force 'image' / 'video'.",
                }),
                "image_format": (list(U.IMAGE_FORMATS), {
                    "default": "png",
                    "tooltip": "Still format. png = lossless + embedded workflow (drag back "
                               "to reload). webp = smaller / optional lossless. jpg = no alpha.",
                }),
                "image_quality": ("INT", {
                    "default": 100, "min": 1, "max": 100,
                    "tooltip": "webp / jpg quality (100 on webp = lossless). png ignores this "
                               "(it uses lossless compression).",
                }),
                "video_preset": (list(U.PRESET_NAMES), {
                    "default": U.DEFAULT_PRESET,
                    "tooltip": "Delivery (small, universal) vs Master (edit/archive). H.264 uses "
                               "ComfyUI's own tested writer; the masters use our bundled-PyAV "
                               "encoder (10-bit via a 16-bit intermediate, intra keyframes). FFV1 = "
                               "truly lossless: planar RGB at 16 bit, no colour subsampling.",
                }),
                "quality": ("INT", {
                    "default": 17, "min": 0, "max": 100,
                    "tooltip": "crf-style quality for the lossy presets (lower = better/larger; "
                               "~17-20 is visually lossless). ProRes/FFV1 ignore it.",
                }),
                "frame_rate": ("FLOAT", {
                    "default": 24.0, "min": 0.0, "max": 240.0, "step": 0.01,
                    "tooltip": "fps when a video is built from an IMAGE batch. A wired VIDEO keeps its own "
                               "rate (this is ignored then). Convertible to an input -- wire Interpolate's fps"
                               " output here so interpolated frames keep their true duration.",
                }),
                "autoplay": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "In-node video preview: off = show first frame with play "
                               "controls (a single-frame clip never jumps). On = play "
                               "automatically (muted); loops only when the clip has >1 frame.",
                }),
                "pingpong": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Append the reversed frames (forward then back) for a seamless "
                               "boomerang loop.",
                }),
                "loop_count": ("INT", {
                    "default": 0, "min": 0, "max": 1000,
                    "tooltip": "GIF / animated-WebP loop count (0 = loop forever).",
                }),
                "trim_to_audio": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Match the clip length to the wired audio (trim the longer of the "
                               "two) so video and sound end together.",
                }),
                "save_metadata": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Embed the workflow + prompt so the file can be dragged back into ComfyUI: "
                               "PNG, WebP, MP4, MOV and WebM, every video preset. A GIF cannot carry it, "
                               "and ComfyUI opens none from an MKV. Off: the file carries neither -- for a "
                               "clip you publish without its prompt.",
                }),
                "save_output": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "On: write to ComfyUI/output/. Off: temp dir (preview only, keeps "
                               "output/ uncluttered while iterating).",
                }),
                # v1246 (Frank 30.10., Ritter-Test): APPENDED -- older workflows keep every value in place
                "mask_polarity": (MASK_POLARITIES, {
                    "default": MASK_TRANSPARENT_WHITE,
                    "tooltip": "How a wired mask reads when it becomes the alpha. 'white = transparent' is "
                               "ComfyUI's Load Image convention (the default, unchanged). 'white = visible' "
                               "is the Cutout / Pixelize / Sprite Align convention -- pick it when such a mask "
                               "is wired, else the alpha comes out inverted. A mask saved alone is written as "
                               "it is either way.",
                }),
                # v1445 (Frank 30.11.: "transparent wird schwarz -- ich kann die Outline nicht sauber sehen"):
                # APPENDED -- older workflows keep every value in place
                "alpha_ground": ("STRING", {
                    "default": "",
                    "tooltip": "Empty = transparency is kept (as before). A colour -- white, black or a hex such "
                               "as #ffffff -- lays everything transparent onto that colour and writes the file "
                               "without alpha: a copy to LOOK at (a viewer shows transparency as black, and a dark "
                               "outline vanishes in it). Works for a wired mask and for an RGBA image, stills and "
                               "clips. For the asset itself leave it empty.",
                }),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Still(s) or video frames [N,H,W,3|4]."}),
                "video": ("VIDEO", {"tooltip": "Native VIDEO (frames + audio + fps ride through). "
                                              "Takes the Media Loader's `video` or `video_audio` "
                                              "output alike -- a `video_audio` wire carries its "
                                              "trimmed companion track along and it is muxed into "
                                              "the written clip."}),
                "audio": ("AUDIO", {"tooltip": "Optional audio to mux with image frames, or to "
                                               "replace a wired video's audio."}),
                "mask": ("MASK", {"tooltip": "Optional alpha [N,H,W] (opaque->0). Wired ALONE, "
                                  "the mask itself is saved as grayscale stills. Kept for png/webp "
                                             "stills and alpha-capable video presets (ProRes 4444)."}),
                # v1218 (Frank 23.10.: "alle Ausgaenge so umbauen, dass wir das alles in der Save-Node reinbringen
                # koennen"): pose keypoints (Control Map, Pose Animation, Mesh Ring Render) as OpenPose JSON
                "keypoints": ("POSE_KEYPOINT", {"tooltip": "Optional pose keypoints (OpenPose format, one entry per "
                                                           "frame) -- written as <name>_keypoints.json beside the "
                                                           "picture / clip, or alone when nothing else is wired. "
                                                           "Readable by the OpenPose tool family."}),
                # PUBLIC build: the optional `skeleton` input (BVH export) is left out -- no node of this pack makes a
                # PLS_SKELETON (that comes from the motion nodes, which are not public); the code behind it never runs.
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("path", "fps")
    FUNCTION = "save"
    CATEGORY = "Polyhedron/IO"
    DESCRIPTION = ("One output node for images, video and audio. It picks the writer from "
                   "the media actually wired to it, embeds the workflow so the file can be "
                   "dragged back into ComfyUI, and when it writes a clip it drops a still "
                   "frame beside it as a control image - an .mp4 cannot carry a workflow, a "
                   "PNG can.")
    OUTPUT_NODE = True

    @classmethod
    def VALIDATE_INPUTS(cls, mask_polarity=None):
        """v1246: mask_polarity was APPENDED. A workflow saved before v1246 carries one value
        fewer, and the frontend fills the new widget from the next slot (the preview's empty
        string). Any unknown value reads as the old default -- old workflows never fail at the
        door; ph_save.js also sets the widget back to the default on load."""
        return True

    # -- dispatch -------------------------------------------------------------
    def save(self, filename_prefix, media_kind, image_format, image_quality,
             video_preset, quality, frame_rate, autoplay, pingpong, loop_count,
             trim_to_audio, save_metadata, save_output, mask_polarity=None, alpha_ground="",
             image=None, video=None, audio=None, mask=None, keypoints=None,
             prompt=None, extra_pnginfo=None, skeleton=None):
        # v1298: the date tokens are resolved ONCE for the whole save -- every file of it carries the same time
        filename_prefix = U.freeze_date_tokens(U.expand_run(filename_prefix, prompt))      # v1551: %run%
        # v1218: keypoints ride beside the media -- or alone (then only the JSON is written). v1298: beside media
        # they are written AFTER it and take the media file's own name (<media name>_keypoints.json): the same stem
        # and the same counter (the JSON written first used to take a counter of its own).
        nothing_else = image is None and video is None and audio is None and mask is None
        if (keypoints is not None or skeleton is not None) and nothing_else:
            path_ = None
            if keypoints is not None:
                path_ = self._save_keypoints(keypoints, filename_prefix, save_output)
            if skeleton is not None:                    # v1397: beside the keypoints, or alone
                b = self._save_bvh(skeleton, filename_prefix, save_output, float(frame_rate), beside=path_)
                path_ = path_ or b
            return {"result": (path_, float(_fps_of(video, frame_rate)))}
        kind = U.resolve_media_kind(
            media_kind, image is not None, video is not None, audio is not None,
            n_frames=(int(image.shape[0]) if image is not None else 1),
            has_mask=(mask is not None))
        # v1246: every alpha path below reads a mask as white = transparent (alpha = 1 - mask).
        # A Cutout-style mask (white = visible) is turned ONCE here, so all of them stay right;
        # a mask saved alone is written as it came.
        if mask is not None and kind != "mask" and mask_polarity_visible(mask_polarity):
            mask = 1.0 - mask
            print("[PLS] Save: mask read as white = visible (Cutout convention) -> alpha = mask")
        ground = ground_rgb(alpha_ground)
        if ground is not None and image is not None and video is None and kind != "mask" and (
                mask is not None or int(image.shape[-1]) == 4):
            # v1445: everything transparent is laid onto the colour; the file is written without alpha
            vis = (1.0 - mask) if mask is not None else image[..., 3]
            if vis.dim() == 2:
                vis = vis[None]
            if vis.shape[0] != image.shape[0]:
                vis = vis[:1].expand(image.shape[0], *vis.shape[1:])
            if tuple(vis.shape[1:3]) == tuple(image.shape[1:3]):
                import torch as _t
                v = vis.clamp(0.0, 1.0)[..., None].to(image.dtype)
                g = _t.tensor(ground, dtype=image.dtype, device=image.device)
                image = image[..., :3] * v + g * (1.0 - v)
                mask = None
                print("[PLS] Save: alpha_ground %s -- transparent areas laid onto it, written without alpha"
                      % str(alpha_ground).strip())
            else:
                print("[PLS] Save: alpha_ground not used -- the mask (%s) is not the size of the image (%s)"
                      % (tuple(vis.shape[1:3]), tuple(image.shape[1:3])))
        elif (mask is None and image is not None and video is None and kind not in ("mask", "image")
              and int(image.shape[0]) > 1 and int(image.shape[-1]) == 4 and U.preset(video_preset).get("alpha")):
            # v1444 (Frank 30.11.: "ein transparentes GIF"): a clip whose IMAGE carries alpha (RGBA -- Pixelize,
            # Sprite Loop) and no MASK: its 4th channel is the alpha, as for stills since v648. Only for presets
            # that hold alpha (GIF, WebP, WebM, ProRes 4444); the others are written as before.
            mask = 1.0 - image[..., 3]
            print("[PLS] Save: the clip's own alpha (RGBA) is used -- no mask wired")

        # v621: the resolved fps is exposed as a second output (Slot 1, appended --
        # the append-only output rule; 'path' stays Slot 0). A wired VIDEO carries
        # its own rate, else the frame_rate widget (>0), else 24 -- the same
        # resolution the writer itself uses (_fps_of).
        fps = _fps_of(video, frame_rate)

        if kind == "image":
            out = self._save_image(image, mask, image_format, image_quality,
                                   filename_prefix, save_output, save_metadata,
                                   prompt, extra_pnginfo)
        elif kind == "audio":
            out = self._save_audio(audio, filename_prefix, save_output)
        elif kind == "mask":
            out = self._save_mask(mask, image_format, image_quality,
                                  filename_prefix, save_output, save_metadata,
                                  prompt, extra_pnginfo)
        else:
            # v580: media_kind + the still settings ride along, so a clip written
            # under 'auto' can drop its control frame beside itself.
            out = self._save_video(image, video, audio, mask, video_preset, quality,
                                   frame_rate, autoplay, pingpong, loop_count, trim_to_audio,
                                   filename_prefix, save_output, save_metadata,
                                   prompt, extra_pnginfo,
                                   media_kind=media_kind, image_format=image_format,
                                   image_quality=image_quality)

        if keypoints is not None:                       # v1298: beside the media, named after it
            res0 = tuple(out.get("result", ())) if isinstance(out, dict) else tuple(out or ())
            media = res0[0] if res0 and isinstance(res0[0], str) and os.path.isfile(res0[0]) else None
            self._save_keypoints(keypoints, filename_prefix, save_output, beside=media)
        if skeleton is not None:                        # v1397: beside the media, named after it
            res0 = tuple(out.get("result", ())) if isinstance(out, dict) else tuple(out or ())
            media = res0[0] if res0 and isinstance(res0[0], str) and os.path.isfile(res0[0]) else None
            self._save_bvh(skeleton, filename_prefix, save_output, float(fps), beside=media)

        # append fps as the second result slot without disturbing the ui payload
        res = tuple(out.get("result", ())) if isinstance(out, dict) else tuple(out or ())
        if isinstance(out, dict):
            out["result"] = res + (float(fps),)
            return out
        return {"result": res + (float(fps),)}

    # -- keypoints (v1218) ----------------------------------------------------
    def _save_keypoints(self, keypoints, filename_prefix, save_output, beside=None):
        """POSE_KEYPOINT (a list of OpenPose frames, or one frame dict) -> ONE JSON file
        {"format": "openpose", "frames": [...]} in the same folder / numbering as the media. v1298: `beside` = the
        media file just written -- the JSON takes its name (<media name>_keypoints.json)."""
        import json
        frames = keypoints if isinstance(keypoints, (list, tuple)) else [keypoints]
        if not frames or not all(isinstance(f, dict) for f in frames):
            raise ValueError("Save (keypoints): expects pose keypoints -- a list of OpenPose frames.")
        w = int(frames[0].get("canvas_width") or 0)
        h = int(frames[0].get("canvas_height") or 0)
        if beside:
            path = os.path.splitext(beside)[0].rstrip("_") + "_keypoints.json"
            subfolder = os.path.basename(os.path.dirname(path))
        else:
            full, stem, counter, subfolder, _t = _resolve_out(filename_prefix, w, h, save_output)
            path = os.path.join(full, f"{stem}_{counter:05d}_keypoints.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"format": "openpose", "frames": list(frames)}, fh,
                      default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))   # numpy values
        people = sum(len(f.get("people") or []) for f in frames)
        print(f"[PLS] Save: {len(frames)} keypoint frame(s), {people} person detection(s) -> {subfolder}/"
              f"{os.path.basename(path)}")
        return path

    # -- skeleton as BVH (v1397) ---------------------------------------------------
    def _save_bvh(self, skeleton, filename_prefix, save_output, fps, beside=None):
        """PLS_SKELETON {names, parent, frames} -> <name>.bvh (ph_motion_bvh.write: metres, the root's place in its
        position channels, ZXY rotations). `beside` = the media / keypoint file just written: the BVH takes its
        name (<media name>.bvh, a keypoint JSON's _keypoints left off)."""
        # PUBLIC build: the BVH writer belongs to the motion nodes, which are not part of this pack (no node here
        # makes a PLS_SKELETON, and the skeleton input is left out) -- this path cannot be reached; it says so.
        raise ValueError("Save (skeleton): BVH export is not part of the public pack.")

    # -- image ----------------------------------------------------------------
    def _save_image(self, image, mask, image_format, image_quality,
                    filename_prefix, save_output, save_metadata, prompt, extra_pnginfo):
        from PIL import Image
        img = _to_np(image)
        if img is None or img.ndim != 4:
            raise ValueError("Save (image): expects an IMAGE batch [N,H,W,3].")
        msk = _to_np(mask)
        fmt = U.image_ext(image_format)
        # v648: alpha also flows from a 4-channel IMAGE (wired MASK keeps priority)
        alpha = U.still_uses_alpha(mask is not None, img.shape[-1], fmt)
        include_meta = _metadata_allowed(save_metadata)

        h, w = int(img.shape[1]), int(img.shape[2])
        full, stem, counter, subfolder, out_type = _resolve_out(
            filename_prefix, w, h, save_output)

        ui, last_path = [], ""
        for i in range(int(img.shape[0])):
            arr, pil_mode = U.compose_still(img[i], None if msk is None else msk[i], fmt)
            pil = Image.fromarray(arr, pil_mode)

            name = f"{stem}_{counter:05d}_.{fmt}"
            path = os.path.join(full, name)
            if fmt == "png":
                pil.save(path, pnginfo=(_png_info(prompt, extra_pnginfo) if include_meta else None),
                         compress_level=4)
            elif fmt == "webp":
                lossless = int(image_quality) >= 100
                pil.save(path, "WEBP", quality=int(image_quality), lossless=lossless)
                if include_meta:
                    self._embed_webp_workflow(path, extra_pnginfo, prompt)
            else:  # jpg
                pil.convert("RGB").save(path, "JPEG", quality=int(image_quality))
            ui.append({"filename": name, "subfolder": subfolder, "type": out_type})
            last_path = path
            counter += 1

        print(f"[PLS] Save: {int(img.shape[0])} {fmt.upper()} still(s) "
              f"({'RGBA' if alpha else 'RGB'}, meta={'on' if include_meta else 'off'}) -> {subfolder}")
        # v532: the preview channel carries EVERY saved still (ph_save.js renders
        # a flipbook with a live "i / N" counter for a multi-still run). The old
        # single-entry form (ui[-1] only) made an 11-still batch look like "one
        # image written" in the node -- the full list puts the saved count into
        # the preview itself. The return path stays the LAST file (unchanged).
        return {"ui": {"ph_save": [{"filename": e["filename"], "subfolder": subfolder,
                                    "type": out_type, "kind": "image"} for e in ui]},
                "result": (last_path,)}

    def _save_mask(self, mask, image_format, image_quality, filename_prefix,
                   save_output, save_metadata, prompt, extra_pnginfo):
        """v653: ONLY a mask wired -> the mask itself as GRAYSCALE stills
        (mode L; white = mask on). One file per batch entry, the same naming,
        metadata and preview machinery as the image path."""
        from PIL import Image
        msk = _to_np(mask)
        if msk is None or msk.ndim not in (2, 3):
            raise ValueError("Save (mask): expects a MASK [N,H,W].")
        if msk.ndim == 2:
            msk = msk[None]
        fmt = U.image_ext(image_format)
        include_meta = _metadata_allowed(save_metadata)
        h, w = int(msk.shape[1]), int(msk.shape[2])
        full, stem, counter, subfolder, out_type = _resolve_out(
            filename_prefix, w, h, save_output)
        ui, last_path = [], ""
        for i in range(int(msk.shape[0])):
            arr = (msk[i].clip(0.0, 1.0) * 255.0).round().astype("uint8")
            pil = Image.fromarray(arr, "L")
            name = f"{stem}_{counter:05d}_.{fmt}"
            path = os.path.join(full, name)
            if fmt == "png":
                pil.save(path, pnginfo=(_png_info(prompt, extra_pnginfo)
                                        if include_meta else None),
                         compress_level=4)
            elif fmt == "webp":
                lossless = int(image_quality) >= 100
                pil.save(path, "WEBP", quality=int(image_quality),
                         lossless=lossless)
                if include_meta:
                    self._embed_webp_workflow(path, extra_pnginfo, prompt)
            else:  # jpg
                pil.save(path, "JPEG", quality=int(image_quality))
            ui.append({"filename": name, "subfolder": subfolder, "type": out_type})
            last_path = path
            counter += 1
        print(f"[PLS] Save: {int(msk.shape[0])} {fmt.upper()} mask still(s) "
              f"(grayscale L, meta={'on' if include_meta else 'off'}) -> {subfolder}")
        return {"ui": {"ph_save": [{"filename": e["filename"], "subfolder": subfolder,
                                    "type": out_type, "kind": "image"} for e in ui]},
                "result": (last_path,)}

    def _embed_webp_workflow(self, path, extra_pnginfo, prompt):
        """Best-effort: write the workflow into WebP EXIF (ImageDescription) so
        ComfyUI can load it back. Never fatal.

        v577: the old code held Image.open(path) - a LAZY read handle - open
        while writing to that SAME path. On Windows that is a sharing violation,
        so the metadata was skipped every single time (the console said so; it
        looked like noise). Load the pixels, take a full in-memory copy, LET THE
        HANDLE GO, and only then write. Still-image path only - the animated
        WebP is written elsewhere and never re-saved (a re-save without
        save_all=True would flatten it to one frame).
        """
        try:
            from PIL import Image
            import json
            with Image.open(path) as src:
                src.load()                       # force the decode NOW
                exif = src.getexif()
                quality = src.info.get("quality", 95)
                lossless = src.info.get("lossless", False)
                im = src.copy()                  # pixels in RAM, no file behind them
            if extra_pnginfo and "workflow" in extra_pnginfo:
                exif[0x010e] = "Workflow:" + json.dumps(extra_pnginfo["workflow"])
            if prompt is not None:
                exif[0x010f] = "Prompt:" + json.dumps(prompt)
            im.save(path, "WEBP", exif=exif.tobytes(),
                    quality=quality, lossless=lossless)
        except Exception as e:  # pragma: no cover
            print(f"[PLS] Save: WebP metadata skipped ({e!r}).")

    # -- video ----------------------------------------------------------------
    def _save_video(self, image, video, audio, mask, video_preset, quality,
                    frame_rate, autoplay, pingpong, loop_count, trim_to_audio,
                    filename_prefix, save_output, save_metadata, prompt, extra_pnginfo,
                    media_kind="video", image_format="png", image_quality=95):
        p = U.preset(video_preset)
        fps = _fps_of(video, frame_rate)

        # Resolve frames (numpy) + audio, from a wired VIDEO or an IMAGE batch.
        if video is not None:
            if not _HAS_VIDEO_API:
                raise RuntimeError("Save: a VIDEO is wired but this ComfyUI build has no "
                                   "comfy_api VIDEO support -- feed frames into 'image' instead.")
            comps = video.get_components()
            frames = _to_np(comps.images)
            src_audio = comps.audio
            if image is not None:
                # v887: a wired VIDEO wins over a wired IMAGE -- and until now
                # it won in SILENCE. That is the one shape of this node that
                # can throw a whole stage's work away without a word: feed the
                # Interpolate's frames into `image` and the ORIGINAL clip into
                # `video` (the natural way to bring the audio along) and the
                # interpolated frames are discarded, at the original rate,
                # while the file still looks plausible. Saying which one won
                # costs one line; not saying it cost a field session.
                print("[PLS] Save: BOTH a video and an image are wired. The "
                      "VIDEO wins -- %d frame(s) at %.2f fps from the video; "
                      "the %d image frame(s) are NOT written, and the "
                      "frame_rate input is ignored because the video carries "
                      "its own rate. If you meant the image frames, unwire "
                      "the video and use the `audio` input for the sound -- "
                      "or feed a video that already carries them."
                      % (int(frames.shape[0]), fps, int(image.shape[0])))
        elif image is not None:
            frames = _to_np(image)
            src_audio = None
        else:
            raise ValueError("Save (video): connect a VIDEO or an IMAGE batch.")
        if frames is None or frames.ndim != 4 or int(frames.shape[0]) == 0:
            raise ValueError("Save (video): no frames to write.")

        audio_dict = audio if audio is not None else src_audio   # explicit audio overrides
        if trim_to_audio and audio_dict is not None:
            frames, audio_dict = self._trim_to_audio(frames, audio_dict, fps)
        if mask is not None and video is None and pingpong:
            # v1154 (audit): the mask turns with the frames -- it was held on its last frame for the whole way back
            # (frames 0 1 2 3 4 3 2 1 had masks 0 1 2 3 4 4 4 4)
            mask = U.apply_pingpong(_mask_frames(_to_np(mask), int(frames.shape[0])), True)
        frames = U.apply_pingpong(frames, bool(pingpong))

        alpha = U.wants_alpha(video_preset, mask is not None) and (video is None)
        # (alpha is only meaningful when we build frames from IMAGE+MASK ourselves)

        # v591: ONE seam, before the fork - frames and mask are still together
        # here, and no backend can slip past it. The encoder's floor is applied
        # exactly where the encoder is chosen, and it is SAID.
        _ow, _oh = int(frames.shape[2]), int(frames.shape[1])
        if _needs_even(p["backend"], p.get("pix_fmt")):
            _ew, _eh = _even_dims(_ow, _oh)
            if _ew < 2 or _eh < 2:
                raise ValueError(
                    f"Save (video): {_ow}x{_oh} is too small to encode "
                    f"({p['vcodec'] if p.get('vcodec') else p['backend']} "
                    f"needs at least 2x2 with even edges).")
            if (_ew, _eh) != (_ow, _oh):
                frames = frames[:, :_eh, :_ew, ...]
                if mask is not None:
                    _m = _to_np(mask)
                    mask = _m[:, :_eh, :_ew, ...] if _m is not None else None
                print(f"[PLS] Save: {_ow}x{_oh} has an odd edge - "
                      f"{p['vcodec'] or 'H.264'} subsamples chroma 2x2 and the "
                      f"encoder refuses to open on odd dimensions. Cropped to "
                      f"{_ew}x{_eh} ({_ow - _ew}px wide, {_oh - _eh}px tall). "
                      f"Your dial is untouched; the codec is not negotiable. "
                      f"A canvas that lands even avoids this entirely - on a "
                      f"{_ow}px source, nudging the upscale dial one notch "
                      f"usually does it.")

        h, w = int(frames.shape[1]), int(frames.shape[2])
        full, stem, counter, subfolder, out_type = _resolve_out(
            filename_prefix, w, h, save_output)
        name = f"{stem}_{counter:05d}_.{p['ext']}"
        path = os.path.join(full, name)

        backend = p["backend"]
        meta = _file_metadata(save_metadata, prompt, extra_pnginfo)
        if backend == "native":
            with _blocking("Save", "save:native", size=float(w * h * int(frames.shape[0])) / 1e6,
                           what="encode %df %dx%d (native)" % (int(frames.shape[0]), w, h)):
                self._write_native(frames, audio_dict, fps, path, meta)
        elif backend == "pillow":
            self._write_pillow_anim(frames, mask if alpha else None, p, fps, int(loop_count), path, meta)
        else:
            self._write_pyav(frames, mask if alpha else None, audio_dict, p,
                             fps, int(quality), path, meta)

        print(f"[PLS] Save: video '{video_preset}' [{backend}] {int(frames.shape[0])}f "
              f"{w}x{h} @ {fps:.2f}fps audio={'yes' if audio_dict is not None and U.audio_pass_supported(video_preset) else 'no'} "
              f"-> {os.path.join(subfolder, name)}")
        self._write_control_frame(frames, mask, path, subfolder, media_kind,
                                  image_format, image_quality,
                                  _metadata_allowed(save_metadata), prompt, extra_pnginfo)
        entry = {"filename": name, "subfolder": subfolder, "type": out_type}
        if backend == "pillow":
            # GIF / animated WebP are images -> an <img> animates them.
            entry["kind"] = "image"
            entry["format"] = "image/" + p["ext"]
        else:
            entry["kind"] = "video"
            entry["format"] = "video/" + p["ext"]
            entry["frame_rate"] = float(fps)
            entry["autoplay"] = bool(autoplay)
            entry["frames"] = int(frames.shape[0])   # JS loops only when >1
        # ONE preview channel; ph_save.js swaps a single <img>/<video> in place.
        return {"ui": {"ph_save": [entry]}, "result": (path,)}

    def _write_control_frame(self, frames, mask, video_path, subfolder, media_kind,
                             image_format, image_quality, include_meta,
                             prompt, extra_pnginfo):
        """v580: under media_kind='auto', a real clip also drops ONE still beside it.

        The three media_kinds now read as a sentence:
            'video' -> the clip, nothing else.
            'image' -> stills, nothing else (never reaches here).
            'auto'  -> let the wiring decide -- and if that turns out to be a
                       clip, leave a control frame next to it.
        A single frame under 'auto' is not a clip; it stays one image, as before.

        WHY THE MIDDLE FRAME, not the first: this is a CONTROL frame, not a
        poster. In a video-diffusion run frame 1 is the cleanest one the model
        will produce -- drift has not started yet -- so it is precisely the frame
        that hides the failure you opened the file to look for. n//2 is just as
        deterministic and it actually reports.

        WHY IT EARNS ITS PLACE: an .mp4 cannot carry a workflow. A PNG can, and
        this one does -- the native SaveImage round-trip, so dragging the still
        back into ComfyUI restores the whole graph. The clip is the delivery;
        the still is the receipt.

        Never fatal, and never silent about it: the video is already on disk by
        the time we get here, so a failure costs the still and nothing more --
        but it SAYS so (the v576 audit's B3 lesson: a swallowed exception is how
        'sometimes the workflow just isn't in the file' becomes a ghost story).
        """
        if str(media_kind) != "auto":
            return
        n = int(frames.shape[0])
        if n < 2:
            return
        try:
            from PIL import Image
            fmt = U.image_ext(image_format)
            idx = n // 2
            msk = _mask_frames(_to_np(mask), n)
            arr, pil_mode = U.compose_still(
                frames[idx], None if msk is None else msk[idx], fmt)
            pil = Image.fromarray(arr, pil_mode)

            # Same stem as the clip, different extension: the pair stays together
            # in the folder, in the sort order, and in the eye.
            path = os.path.splitext(video_path)[0] + "." + fmt
            carries_workflow = bool(include_meta) and fmt != "jpg"
            if fmt == "png":
                pil.save(path, pnginfo=(_png_info(prompt, extra_pnginfo) if include_meta else None),
                         compress_level=4)
            elif fmt == "webp":
                pil.save(path, "WEBP", quality=int(image_quality),
                         lossless=int(image_quality) >= 100)
                if include_meta:
                    self._embed_webp_workflow(path, extra_pnginfo, prompt)
            else:
                pil.convert("RGB").save(path, "JPEG", quality=int(image_quality))

            print(f"[PLS] Save: + control frame {idx + 1}/{n} (middle) "
                  f"{'with workflow' if carries_workflow else 'no workflow (jpg)'} "
                  f"-> {os.path.join(subfolder, os.path.basename(path))}")
        except Exception as e:
            print(f"[PLS] Save: control frame FAILED ({type(e).__name__}: {e}). "
                  f"The video is written and intact -- only the still is missing.")

    def _trim_to_audio(self, frames, audio_dict, fps):
        """Trim the longer of {video, audio} so they end together."""
        try:
            import torch  # noqa: F401  (only to read shapes off an AUDIO tensor)
        except Exception:
            pass
        try:
            wav = audio_dict["waveform"]
            sr = int(audio_dict["sample_rate"])
            samples = int(wav.shape[-1])
            secs = samples / sr if sr else 0.0
            target = max(1, int(round(secs * fps)))
            n = int(frames.shape[0])
            if n > target:
                frames = frames[:target]
            elif target > n:
                keep = max(1, int(round(n / fps * sr)))
                audio_dict = {"waveform": wav[..., :keep], "sample_rate": sr}
        except Exception as e:  # pragma: no cover
            print(f"[PLS] Save: trim_to_audio skipped ({e!r}).")
        return frames, audio_dict

    def _write_native(self, frames, audio_dict, fps, path, meta=None):
        """H.264 MP4 via ComfyUI's own VideoFromComponents.save_to (audio muxed
        by the component)."""
        if not _HAS_VIDEO_API:
            raise RuntimeError("Save: H.264 preset needs comfy_api VIDEO support (update ComfyUI).")
        import torch
        img_t = torch.from_numpy(np.ascontiguousarray(np.clip(frames[..., :3], 0.0, 1.0)))
        vid = VideoFromComponents(VideoComponents(
            images=img_t, frame_rate=Fraction(fps).limit_denominator(100000), audio=audio_dict))
        try:
            if _HAS_VIDEO_ENUMS:
                vid.save_to(path, format=VideoContainer.MP4, codec=VideoCodec.H264, metadata=meta)
            else:
                vid.save_to(path, metadata=meta)     # defaults: auto -> mp4/h264
        except TypeError:  # older save_to without metadata kwarg
            vid.save_to(path)

    def _write_pillow_anim(self, frames, mask, p, fps, loop_count, path, meta=None):
        """Animated GIF / WebP via Pillow -- no ffmpeg, no PyAV."""
        from PIL import Image
        msk = _mask_frames(_to_np(mask), int(frames.shape[0]))
        pil_frames = []
        _n, _mp = int(frames.shape[0]), float(frames.shape[1] * frames.shape[2]) / 1e6
        _conv = _NodeProgress("Save", "save:pillow:frames", total=_n, unit="frame", size=_mp)
        _conv.__enter__()
        for i in range(int(frames.shape[0])):
            _conv.tick()
            if mask is not None:
                rgba = U.rgb_and_mask_to_rgba_uint8(frames[i:i + 1], None if msk is None else msk[i:i + 1])[0]
                pil_frames.append(Image.fromarray(rgba, "RGBA"))
            else:
                rgb = (np.clip(frames[i, ..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                pil_frames.append(Image.fromarray(rgb, "RGB"))
        duration_ms = max(1, int(round(1000.0 / max(fps, 0.01))))
        save_kwargs = dict(save_all=True, append_images=pil_frames[1:],
                           duration=duration_ms, loop=int(loop_count), disposal=2)
        _conv.__exit__(None, None, None)
        with _blocking("Save", "save:pillow:%s" % p["ext"], size=_n * _mp,
                       what="write %s (%d frames)" % (p["ext"], _n)):
            if p["ext"] == "webp":
                if meta:
                    # v1718: the same two EXIF tags as a still WebP; written with the frames, never by saving again
                    try:
                        exif = Image.Exif()
                        if "workflow" in meta:
                            exif[0x010e] = "Workflow:" + json.dumps(meta["workflow"])
                        if "prompt" in meta:
                            exif[0x010f] = "Prompt:" + json.dumps(meta["prompt"])
                        save_kwargs["exif"] = exif.tobytes()
                    except Exception as e:  # pragma: no cover -- never lose the clip
                        print(f"[PLS] Save: WebP metadata skipped ({e!r}).")
                pil_frames[0].save(path, "WEBP", lossless=True, **save_kwargs)
            else:  # gif
                if meta:
                    print("[PLS] Save: a GIF cannot carry the workflow (ComfyUI reads none from it) -- save_metadata "
                          "has no effect here. Keep the workflow with a second Save (PNG, WebP or MP4).")
                # v1426: one exact palette for the whole clip, no dithering. Pillow's own convert("P") put frame 1 on
                # the web palette with error diffusion (97 % of a pixel-art frame off) and gave every later frame
                # its own palette -- pixel art came out speckled.
                pf, note = gif_frames(pil_frames, mask is not None)
                if note:
                    print("[PLS] Save GIF: " + note)
                save_kwargs["append_images"] = pf[1:]
                # v1452 (Frank's PH_085439): GIF keeps frame times in 1/100 s -- 1000/24 = 41.7 ms was stored as
                # 40 ms, the clip ran at 25 fps (4 % fast). Per-frame times on the 10 ms grid whose running sum
                # follows the true clock (24 fps: 40,40,40,40,40,50 ...) keep the speed exact.
                save_kwargs["duration"] = gif_durations(len(pf), fps)
                if mask is not None:
                    save_kwargs["transparency"] = 0
                pf[0].save(path, "GIF", optimize=False, **save_kwargs)

    def _write_pyav(self, frames, mask, audio_dict, p, fps, quality, path, meta=None):
        """The pro-master encoder on ComfyUI's bundled PyAV. 10-bit pix_fmts get a
        16-bit intermediate; intra presets force GOP=1. Audio mux is defensive.
        v1584: the audio stream is created BEFORE the first packet (a container writes its header with the
        first mux -- a stream added later never made it in: every PyAV preset came out silent), its frames
        carry a time base, libopus gets a rate it accepts, HEVC in MP4/MOV is tagged hvc1 (the tag
        Windows Explorer and Apple players thumbnail and play) and the BT.709 colour tags are written."""
        import av
        msk = _mask_frames(_to_np(mask), int(frames.shape[0]))
        alpha = mask is not None and p.get("alpha")
        ten = bool(p.get("ten_bit"))
        src_fmt = ("rgba64le" if ten else "rgba") if alpha else ("rgb48le" if ten else "rgb24")

        # v1718: the workflow travels in every preset, not in the native one alone. MP4 / MOV need the two flags of
        # ComfyUI's own writer: without use_metadata_tags the muxer drops unknown keys, and faststart puts them at
        # the head of the file, where the frontend looks.
        isobmff = p.get("ext") in ("mp4", "mov")
        if meta and p.get("ext") == "mkv":
            print("[PLS] Save: the workflow is written into the MKV, but ComfyUI opens none from an MKV dropped on the "
                  "canvas. Keep it at hand with a second Save (PNG or MP4).")
        container = av.open(path, mode="w", options=(
            {"movflags": "use_metadata_tags+faststart"} if meta and isobmff else {}))
        try:
            for key, value in (meta or {}).items():         # before the first packet: it goes into the header
                container.metadata[key] = json.dumps(value)
            vstream = container.add_stream(p["vcodec"], rate=Fraction(fps).limit_denominator(100000))
            vstream.width, vstream.height = int(frames.shape[2]), int(frames.shape[1])
            vstream.pix_fmt = p["pix_fmt"]
            opts = dict(p.get("opts") or {})
            opts.update(U.crf_option(p["vcodec"], quality))
            if p.get("intra"):
                opts["g"] = "1"                         # every frame a keyframe
            vstream.options = opts
            tag = U.video_codec_tag(p)
            if tag:
                try:
                    vstream.codec_tag = tag
                except Exception as e:  # pragma: no cover -- an old PyAV: keep the default tag
                    print(f"[PLS] Save: codec tag {tag} not set ({e!r}).")
            if U.wants_bt709_tags(p):
                cc = vstream.codec_context
                for attr, val in (("color_primaries", 1), ("color_trc", 1), ("colorspace", 1), ("color_range", 1)):
                    try:
                        setattr(cc, attr, val)          # 1 = BT.709 / MPEG (limited) range
                    except Exception:  # pragma: no cover
                        pass
            astream = None
            if audio_dict is not None and p.get("acodec") and self._audio_encoder_ok(audio_dict, p["acodec"]):
                try:
                    astream = self._add_audio_stream(container, audio_dict, p["acodec"])
                except Exception as e:  # pragma: no cover -- never lose the video
                    print(f"[PLS] Save: audio stream not created ({e!r}); video written silent.")

            scale = 65535.0 if ten else 255.0
            dt = np.uint16 if ten else np.uint8
            _n = int(frames.shape[0])
            _mp = float(frames.shape[1] * frames.shape[2]) / 1e6
            _enc = _NodeProgress("Save", "save:%s:%s" % (p["vcodec"], p["pix_fmt"]),
                                 total=_n, unit="frame", size=_mp)
            _enc.__enter__()
            for i in range(int(frames.shape[0])):
                if alpha:
                    if ten:
                        rgb = np.clip(frames[i, ..., :3], 0.0, 1.0)
                        a = (1.0 - np.clip(msk[i], 0.0, 1.0)) if msk is not None else np.ones(rgb.shape[:2], np.float32)
                        arr = (np.concatenate([rgb, a[..., None]], -1) * scale + 0.5).astype(dt)
                    else:
                        arr = U.rgb_and_mask_to_rgba_uint8(frames[i:i + 1], None if msk is None else msk[i:i + 1])[0]
                else:
                    arr = (np.clip(frames[i, ..., :3], 0.0, 1.0) * scale + 0.5).astype(dt)
                vframe = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format=src_fmt)
                vframe = vframe.reformat(format=p["pix_fmt"])
                for pkt in vstream.encode(vframe):
                    container.mux(pkt)
                _enc.tick()
            _enc.__exit__(None, None, None)
            with _blocking("Save", "save:finalize:%s" % p["vcodec"], size=_n * _mp,
                           what="flush encoder" + (" + audio mux" if astream is not None else "")):
                for pkt in vstream.encode():                # flush video
                    container.mux(pkt)

                if astream is not None:
                    try:
                        self._encode_audio(container, astream, audio_dict)
                    except Exception as e:  # pragma: no cover -- never lose the video
                        print(f"[PLS] Save: audio mux skipped ({e!r}); video written silent.")
        finally:
            # v577: the container closes even when the encode raises. Without
            # this, a rejected pix_fmt / codec option / full disk left the
            # handle OPEN - and on Windows that means the half-written file
            # stays LOCKED (undeletable, unoverwritable) until ComfyUI
            # restarts. The READ path (ph_media_loader) always did this right;
            # only the WRITE path - the one whose corpses stay on disk - did not.
            container.close()

    @staticmethod
    def _audio_np(audio_dict):
        wav = audio_dict["waveform"]
        if hasattr(wav, "cpu"):
            wav = wav.cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim == 3:
            wav = wav[0]                            # [C,S]
        return np.ascontiguousarray(wav[:2] if wav.shape[0] > 2 else wav), int(audio_dict["sample_rate"])

    def _add_audio_stream(self, container, audio_dict, acodec):
        """v1584: the audio stream, created before the first packet is muxed."""
        wav, sr = self._audio_np(audio_dict)
        astream = container.add_stream(acodec, rate=U.audio_out_rate(acodec, sr))
        try:
            astream.layout = "stereo" if wav.shape[0] >= 2 else "mono"
        except Exception:  # pragma: no cover
            pass
        return astream

    def _audio_encoder_ok(self, audio_dict, acodec):
        """v1585: open the audio encoder once on its own before the stream joins the container. An encoder that
        refuses its settings (a sample rate, a layout) would otherwise make start_encoding raise on the first
        video packet -- and the WHOLE video was lost (v1584 mutation M3). Refused -> the video is written silent."""
        try:
            import av
            wav, sr = self._audio_np(audio_dict)
            cc = av.CodecContext.create(acodec, "w")
            cc.sample_rate = U.audio_out_rate(acodec, sr)
            cc.layout = "stereo" if wav.shape[0] >= 2 else "mono"
            fmts = list(getattr(cc.codec, "audio_formats", None) or [])
            if fmts:
                cc.format = fmts[0]
            cc.open()
            try:
                cc.close()
            except Exception:  # pragma: no cover -- older PyAV: no close on a codec context
                pass
            return True
        except Exception as e:
            print(f"[PLS] Save: audio encoder {acodec} refused ({e!r}); video written silent.")
            return False

    def _encode_audio(self, container, astream, audio_dict):
        """v1584: encode the AUDIO dict into an existing stream; the frame carries pts 0 and a time base."""
        import av
        wav, sr = self._audio_np(audio_dict)
        layout = "stereo" if wav.shape[0] >= 2 else "mono"
        frame = av.AudioFrame.from_ndarray(wav, format="fltp", layout=layout)
        frame.sample_rate = sr
        frame.pts = 0
        frame.time_base = Fraction(1, sr)
        resampler = av.AudioResampler(format=astream.format, layout=astream.layout, rate=astream.rate)
        for rframe in list(resampler.resample(frame)) + list(resampler.resample(None)):
            for pkt in astream.encode(rframe):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)

    def _mux_audio_pyav(self, container, audio_dict, acodec):
        """Encode the AUDIO dict {waveform:[1,C,S],sample_rate} as a track and mux (audio-only files: the
        stream is created before anything is muxed, so one call does both)."""
        self._encode_audio(container, self._add_audio_stream(container, audio_dict, acodec), audio_dict)

    # -- audio-only -----------------------------------------------------------
    def _save_audio(self, audio_dict, filename_prefix, save_output):
        """A lone AUDIO (Media Loader with no visual) -> lossless FLAC via PyAV,
        WAV via stdlib as a fallback."""
        full, stem, counter, subfolder, out_type = _resolve_out(
            filename_prefix, 0, 0, save_output)
        try:
            import av
            path = os.path.join(full, f"{stem}_{counter:05d}_.flac")
            container = av.open(path, mode="w")
            try:
                self._mux_audio_pyav(container, audio_dict, "flac")
            finally:
                container.close()          # v577: closes even when the mux raises
            fmt = "FLAC"
        except Exception as e:
            print(f"[PLS] Save: FLAC failed ({e!r}); writing WAV.")
            # v577: sweep the orphan. The old code left a half-written, still
            # LOCKED .flac next to the WAV - a file the user could not delete.
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except Exception as rm:
                print(f"[PLS] Save: could not remove the partial FLAC ({rm!r}).")
            path = os.path.join(full, f"{stem}_{counter:05d}_.wav")
            self._write_wav(path, audio_dict)
            fmt = "WAV"
        print(f"[PLS] Save: audio-only -> {fmt} {os.path.join(subfolder, os.path.basename(path))}")
        return {"ui": {}, "result": (path,)}

    def _write_wav(self, path, audio_dict):
        import wave
        wav = audio_dict["waveform"]
        if hasattr(wav, "cpu"):
            wav = wav.cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim == 3:
            wav = wav[0]
        ch = int(wav.shape[0])
        sr = int(audio_dict["sample_rate"])
        pcm = (np.clip(wav.T, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(path, "wb") as f:
            f.setnchannels(ch)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes(pcm.tobytes())


def ground_rgb(text):
    """v1445: alpha_ground -> (r, g, b) floats 0..1, or None for 'keep the transparency' (empty, junk)."""
    t = str(text or "").strip().lower()
    if not t or t in ("none", "off", "transparent", "keep"):
        return None
    t = {"white": "ffffff", "black": "000000"}.get(t, t.lstrip("#"))
    if len(t) == 3:
        t = "".join(c * 2 for c in t)
    try:
        if len(t) != 6:
            raise ValueError(t)
        return tuple(int(t[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        print("[PLS] Save: alpha_ground %r is not a colour (white, black, #rrggbb) -- transparency kept" % (text,))
        return None


def gif_durations(n, fps):
    """v1452: n per-frame GIF times in ms on GIF's 10 ms grid, the running sum kept on the true clock 1000/fps."""
    step_cs = 100.0 / max(float(fps), 0.01)
    out, prev = [], 0
    for i in range(1, int(n) + 1):
        cur = int(round(i * step_cs))
        out.append(max(1, cur - prev) * 10)
        prev = cur
    return out if out else [max(10, int(round(step_cs)) * 10)]


def gif_frames(pil_frames, with_alpha):
    """v1426: RGB / RGBA PIL frames -> ([P frames sharing one palette], note). Exact when the clip holds at most 256
    colours (255 with alpha -- index 0 is the transparent one); otherwise ONE palette for the whole clip (median cut
    over every frame, no dithering) and a note that says so. Alpha is cut at 50 %.
    v1446: above 256 colours every colour of the clip is mapped to its nearest palette colour ONCE and the frames
    look it up (the same result as the distance per pixel, in seconds instead of minutes)."""
    import numpy as np
    from PIL import Image
    arrs = [np.asarray(f.convert("RGBA" if with_alpha else "RGB")) for f in pil_frames]
    room = 255 if with_alpha else 256
    keys = []
    for a in arrs:
        rgb = a[..., :3].astype(np.int64)
        k = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        if with_alpha:
            k = k[a[..., 3] >= 128]
        keys.append(np.unique(k))
    allk = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    note = ""
    if len(allk) <= room:
        pal = np.stack([(allk >> 16) & 255, (allk >> 8) & 255, allk & 255], -1).astype(np.uint8)
        exact = True
    else:
        step = max(1, len(arrs) // 16)
        strip = np.concatenate([a[..., :3] for a in arrs[::step]], 0)
        q = Image.fromarray(np.ascontiguousarray(strip), "RGB").quantize(colors=room, method=Image.Quantize.MEDIANCUT,
                                                                         dither=Image.Dither.NONE)
        pal = np.asarray(q.getpalette()[:3 * room], np.uint8).reshape(-1, 3)
        exact = False
        note = ("%d colours in the clip -- reduced to %d for GIF (one palette for all frames, no dithering); "
                "for every colour exact use PNG, WebP or FFV1" % (len(allk), len(pal)))
    off = 1 if with_alpha else 0
    flat = np.zeros((256, 3), np.uint8)
    flat[off:off + len(pal)] = pal
    pal_bytes = flat.reshape(-1).tolist()
    pk = (pal[:, 0].astype(np.int64) << 16) | (pal[:, 1].astype(np.int64) << 8) | pal[:, 2]
    order = np.argsort(pk)
    near = None
    if not exact:
        ak = np.stack([(allk >> 16) & 255, (allk >> 8) & 255, allk & 255], -1).astype(np.int64)
        pf = pal.astype(np.int64)
        near = np.empty(len(ak), np.int64)
        for c0 in range(0, len(ak), 2048):
            near[c0:c0 + 2048] = ((ak[c0:c0 + 2048, None, :] - pf[None]) ** 2).sum(-1).argmin(-1)
    out = []
    for a in arrs:
        rgb = a[..., :3].astype(np.int64)
        if exact:
            k = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
            pos = np.searchsorted(pk[order], k)
            idx = order[np.clip(pos, 0, len(pk) - 1)]
        else:
            # v1446: the nearest palette colour is looked up per COLOUR of the clip (near, built once below), not
            # worked out per pixel -- per pixel a 1280 x 704 clip pushed 5 GB of distances through every frame
            # (Frank's run PH_152436: 352 colours, 107 frames, over five minutes and not done).
            k = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
            idx = near[np.clip(np.searchsorted(allk, k), 0, len(allk) - 1)]
        idx = (idx + off).astype(np.uint8)
        if with_alpha:
            idx[a[..., 3] < 128] = 0
        im = Image.fromarray(idx, "P")
        im.putpalette(pal_bytes)
        out.append(im)
    return out, note
