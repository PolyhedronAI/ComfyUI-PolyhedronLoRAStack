"""
ph_empty_latent.py -- ⬡ Polyhedron Empty Latent (ULSEmptyLatent).

A single empty-latent node that unifies three worlds:
  1. the FULL WanImageToVideo pin set (positive/negative/vae/clip_vision_output/
     start_image -> positive/negative/latent) -- a drop-in for that node,
  2. correct empty latents for ANY model, chosen by a categorized `latent_type`
     selector (Image for every image model; WAN/Hunyuan/Mochi/LTXV/Cosmos for the
     video architectures) with a torch-free shape recipe in uls_latent_math,
  3. reproducible, spectrally-typed init NOISE (uls_noise) with a live preview.

v517 -- latent TYPE, not a flat model list. A flat family list is always
incomplete (Flux2, Qwen-Edit, ...). For image models the family barely matters
(ComfyUI re-fits the channel count and every image VAE is /8), so they collapse
to ONE "Image" entry that absorbs every present and future image model. Only
VIDEO needs explicit entries (temporal packing is architectural, never guessed).

EXACTNESS FROM THE VAE: `vae` is now OPTIONAL and, when connected, is read for
latent_channels + spatial ratio -> the geometry is exact for any model (SD=4ch,
Flux=16ch, Mochi=12ch, even a /32 image VAE) and correct even with non-zero init
noise, where ComfyUI's zero-only channel re-fit does NOT fire. No VAE -> safe /8
16ch image defaults / the cited video recipes. VAE is also used on the WAN path
to encode start_image (I2V); WAN + start_image without a VAE is a clear error.

DROP-IN GUARANTEE: latent_type=WAN + noise=zeros delegates to the REAL registered
WanImageToVideo and returns its exact output. Noise and the other types are
strictly additive on top of that baseline.

REPRODUCIBILITY: every output-affecting value is a normal serialized widget, so
ComfyUI embeds them in the PNG workflow automatically; re-loading the PNG restores
them, and the seeded-CPU noise (uls_noise) regenerates bit-for-bit. Nothing that
affects the output lives in un-serialized frontend state.
"""

import torch

import comfy.model_management

try:  # package load (ComfyUI) vs direct module load (tools/tests)
    from . import uls_latent_math
    from . import uls_noise
except ImportError:  # pragma: no cover
    import os as _os
    import sys as _sys
    _here = _os.path.dirname(_os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    import uls_latent_math
    import uls_noise

# The widget ceiling: the same number the core's empty-latent nodes use
# (nodes.MAX_RESOLUTION = 16384 on both cores, checked by test_v1061). v1061:
# our own constant -- no import of the core's node module.
_MAX_RES = 16384


def _vae_geometry(vae):
    """Read (channels, spatial_div) off a connected VAE object, defensively.

    Returns (None, None) on any uncertainty so the caller falls back to the type
    default -- ComfyUI VAE internals vary across versions, so every access is
    getattr/try-guarded. channels comes from latent_channels; spatial from the
    downscale/upscale ratio (same magnitude spatially) or spacial_compression."""
    if vae is None:
        return (None, None)
    ch = None
    try:
        c = getattr(vae, "latent_channels", None)
        if c is not None and int(c) >= 1:
            ch = int(c)
    except Exception:
        ch = None
    sdiv = None
    for attr in ("downscale_ratio", "upscale_ratio"):
        try:
            v = getattr(vae, attr, None)
            if callable(v):
                v = v()
            if v and float(v) >= 1:
                sdiv = int(round(float(v)))
                break
        except Exception:
            pass
    if sdiv is None:
        try:
            f = getattr(vae, "spacial_compression_encode", None)
            if callable(f):
                r = f()
                if r and float(r) >= 1:
                    sdiv = int(round(float(r)))
        except Exception:
            sdiv = None
    return (ch, sdiv)


def _core_empty(name, width, height, batch_size):
    """The family's empty latent by the name of the core node it equals
    (uls_latent_math.CORE_DELEGATES). v1062: built here (ph_flux2) instead of
    borrowing the core's node class -- test_v1062 compares the two. Returns
    the latent dict, or None for a name this pack has no rule for."""
    try:
        try:
            from . import ph_flux2 as F
        except ImportError:
            import ph_flux2 as F
        builders = {"EmptyFlux2LatentImage": F.empty_latent}
        fn = builders.get(name)
        return None if fn is None else fn(width=width, height=height, batch_size=batch_size)[0]
    except Exception as e:
        print(f"[PLS] Empty Latent: '{name}' rule failed: {e!r}")
        return None


def _wan_fallback(positive, negative, vae, width, height, length, batch_size,
                  start_image, clip_vision_output):
    """The WAN I2V surgery, written here (the core's WanImageToVideo.encode as
    published): a zeros latent, and with a start image the 0.5-grey clip with
    the frames in front, VAE-encoded, plus a mask that frees every latent
    frame after the start frames; clip_vision_output passed on. v1062: the
    only WAN path (it was the fallback behind the core node)."""
    import comfy.utils
    import node_helpers
    shape = uls_latent_math.plan_latent_shape("wan", width, height, length, batch_size)
    latent = torch.zeros(shape, device=comfy.model_management.intermediate_device())
    if start_image is not None:
        start_image = comfy.utils.common_upscale(
            start_image[:length].movedim(-1, 1), width, height, "bilinear", "center"
        ).movedim(1, -1)
        image = torch.ones((length, height, width, start_image.shape[-1]),
                           device=start_image.device, dtype=start_image.dtype) * 0.5
        image[:start_image.shape[0]] = start_image
        concat_latent_image = vae.encode(image[:, :, :, :3])
        mask = torch.ones((1, 1, latent.shape[2], concat_latent_image.shape[-2],
                           concat_latent_image.shape[-1]),
                          device=start_image.device, dtype=start_image.dtype)
        mask[:, :, :((start_image.shape[0] - 1) // 4) + 1] = 0.0
        positive = node_helpers.conditioning_set_values(
            positive, {"concat_latent_image": concat_latent_image, "concat_mask": mask})
        negative = node_helpers.conditioning_set_values(
            negative, {"concat_latent_image": concat_latent_image, "concat_mask": mask})
    if clip_vision_output is not None:
        positive = node_helpers.conditioning_set_values(
            positive, {"clip_vision_output": clip_vision_output})
        negative = node_helpers.conditioning_set_values(
            negative, {"clip_vision_output": clip_vision_output})
    return (positive, negative, {"samples": latent})


def _legacy_noise_note(noise_type):
    """v685: the noise that reaches the model comes from the sampler, not from
    a latent's contents -- at a full schedule the latent is multiplied by
    (1 - sigma[0]) = 0. These widgets are hidden in the UI since v685 and kept
    only so saved graphs keep their widgets_values positions. A graph that
    still carries a non-zero value gets told, once per run, where noise lives
    now -- silent legacy behaviour is worse than a loud one."""
    if str(noise_type) != "zeros":
        print("[PLS] Empty Latent: noise_type=%s is LEGACY and only does "
              "anything below a full schedule (denoise < 1). The noise the "
              "model denoises comes from the sampler -- use the Polyhedron "
              "Seed node's `noise` output." % noise_type)


def _size_outputs(samples, width, height):
    """The four size outputs, taken from the TENSOR rather than from the
    widgets. The widgets are a request; the tensor is what was built after the
    VAE probe, a core delegate or the spec fallback has had its say -- and the
    difference between the two is exactly the bug this pack chased through
    v679/v680 (a delegate rounding 1448 down to the /16 grid). Report what
    exists, never what was asked for."""
    try:
        shp = tuple(samples.shape)
        lw, lh = int(shp[-1]), int(shp[-2])
    except Exception:
        lw = lh = 0
    return (lw, lh, int(width), int(height))


def fill_holes(frames, holes):
    """v1540: frames (N,H,W,3) 0..1, holes (N,H,W) bool -> the holes filled from the pixels around them (pull-push:
    the known pixels averaged down a pyramid until every cell has some, then pushed back up -- a soft guess, no
    model). A frame without known pixels stays as it is."""
    import torch.nn.functional as F
    x = frames.movedim(-1, 1).float()
    known = (~holes).float().unsqueeze(1)
    if bool(known.min() > 0.5):
        return frames
    levels = [(x * known, known)]
    while min(levels[-1][0].shape[-2:]) > 1 and bool((levels[-1][1] > 0).float().amin(dim=(1, 2, 3)).min() < 1):
        a, k = levels[-1]
        levels.append((F.avg_pool2d(a, 2, ceil_mode=True), F.avg_pool2d(k, 2, ceil_mode=True)))
    a, k = levels[-1]
    est = a / k.clamp_min(1e-6)
    for a, k in reversed(levels[:-1]):
        up = F.interpolate(est, size=a.shape[-2:], mode="bilinear", align_corners=False)
        est = torch.where(k > 1e-6, a / k.clamp_min(1e-6), up)
    out = x * known + est * (1.0 - known)
    return out.clamp(0.0, 1.0).movedim(1, -1).to(frames.dtype)


def init_frames(init_video, init_holes, w, h, frame_count):
    """v1540: init_video (N,H,W,C) -> exactly frame_count frames at w x h (centre crop, cut / last frame held), the
    holes filled; -> (frames, note)."""
    import comfy.utils
    v = init_video[..., :3]
    n = int(v.shape[0])
    idx = [min(i, n - 1) for i in range(int(frame_count))]
    v = v[idx]
    fr = comfy.utils.common_upscale(v.movedim(-1, 1), int(w), int(h), "lanczos", "center").movedim(1, -1).clamp(0, 1)
    note = " | init_video %d frame(s) %dx%d -> %d at %dx%d" % (n, int(init_video.shape[2]), int(init_video.shape[1]),
                                                              int(frame_count), int(w), int(h))
    if n < frame_count:
        note += " (last frame held %d x)" % (int(frame_count) - n)
    elif n > frame_count:
        note += " (cut after %d)" % int(frame_count)
    if init_holes is not None:
        m = init_holes
        if m.dim() == 2:
            m = m.unsqueeze(0)
        m = m[[min(i, int(m.shape[0]) - 1) for i in range(int(frame_count))]].float().unsqueeze(1)
        m = comfy.utils.common_upscale(m, int(w), int(h), "nearest-exact", "center")[:, 0] > 0.5
        fr = fill_holes(fr, m.to(fr.device))
        note += ", holes filled (%.1f %% of the pixels)" % (100.0 * float(m.float().mean()))
    return fr, note


class ULSEmptyLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # ── the categorized latent TYPE (drives shape + greying + WAN surgery) ──
                "latent_type": (uls_latent_math.LATENT_TYPE_LABELS,
                                {"default": "Image",
                                 "tooltip": "What kind of latent to emit.\n"
                                            "Image  -> 2D latent for ANY image model (SD, SDXL, SD3, "
                                            "Flux, Flux2, Qwen-Image/Edit, ...). Future image models "
                                            "need no new entry.\n"
                                            "WAN / Hunyuan / Mochi / LTXV / Cosmos -> 5D VIDEO latent "
                                            "with that architecture's frame packing; the 'length' "
                                            "control becomes active.\n"
                                            "MiniMax H3 Image -> one-frame 24ch latent at /16 on the "
                                            "32 grid (text to image with the CLIP Text Encode, edits "
                                            "with Image Reference); the model works at 4-20 MP, best "
                                            "around 16 MP (4096x4096, 5472x3072, 6272x2688).\n"
                                            "Wire the VAE for exact channels/scale; otherwise safe /8 "
                                            "16ch defaults are used (fine for zeros noise)."}),
                "width": ("INT", {"default": 1024, "min": 16, "max": _MAX_RES, "step": 8,
                                  "tooltip": "Pixel width. Snaps to the VAE spatial grid."}),
                "height": ("INT", {"default": 1024, "min": 16, "max": _MAX_RES, "step": 8,
                                   "tooltip": "Pixel height. Snaps to the VAE spatial grid."}),
                "length": ("INT", {"default": 81, "min": 1, "max": _MAX_RES, "step": 4,
                                   "tooltip": "VIDEO types only: pixel frame count (packed into latent "
                                              "frames per architecture; length=1 -> a single-frame "
                                              "still). Ignored / greyed for Image. MiniMax H3: "
                                              "length=1 builds a true single-frame IMAGE latent "
                                              "(one latent frame, the mode image datasets train in). "
                                              "Above 1 it is video and Core's grid applies: 2-4 come "
                                              "back as 5, then 22, 39, ... (17k+5). The pill under "
                                              "the fields shows what your value becomes, and "
                                              "duration_seconds above 0 overrides this field."}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096,
                                       "tooltip": "Number of latents in the batch."}),
                # ── reproducible init noise ──
                "noise_type": (uls_noise.NOISE_TYPES,
                               {"default": "zeros",
                                "tooltip": "Init noise written INTO the latent. zeros = the standard "
                                           "empty latent (the sampler makes all the noise; correct at "
                                           "denoise 1.0). gaussian = flat white. pink/brown/blue = "
                                           "colored (brown biases composition, blue biases detail). "
                                           "fractal = coherent multi-octave structure. Effect is "
                                           "strongest on flow models (Wan/Flux) and at denoise<1.0. "
                                           "For non-zero noise on a non-16ch model, wire the VAE so "
                                           "the channel count is exact."}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                                       "control_after_generate": True,
                                       "tooltip": "Seed for the init noise (CPU-deterministic -> "
                                                  "reproducible across machines and PNG re-loads). "
                                                  "Set control_after_generate to 'fixed' for a "
                                                  "reproducible image; drag the preview to scrub it."}),
                "noise_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.01,
                                             "round": 0.01,
                                             "tooltip": "Init-noise scale in units of standard latent "
                                                        "noise (1.0 == torch.randn scale). Greyed when "
                                                        "noise_type is zeros."}),
                # v872: APPENDED, never inserted. LiteGraph restores
                # widgets_values POSITIONALLY -- putting this next to 'length'
                # where it belongs semantically would shift every widget after
                # it in every saved workflow. The v585 law wins over tidiness.
                "duration_seconds": ("FLOAT",
                                     {"default": 0.0, "min": 0.0, "max": 3600.0,
                                      "step": 0.1,
                                      "tooltip":
                                      "MiniMax H3 AV only. 0 = off, 'length' "
                                      "decides. Above 0 this is the clip "
                                      "length in SECONDS at 24 fps, snapped up "
                                      "to the model's 17k+5 frame grid -- it "
                                      "replaces the Float + Math Expression "
                                      "pair from the stock template. The node "
                                      "prints which of the two won."}),
            },
            "optional": {
                # ── conditioning parity with WanImageToVideo (I2V returns these) ──
                "positive": ("CONDITIONING", {"tooltip": "Conditioning to include. On the WAN "
                                              "path this becomes the I2V positive; for every other "
                                              "type it passes through untouched to the output."}),
                "negative": ("CONDITIONING", {"tooltip": "Conditioning to exclude. Passes through "
                                              "untouched for non-WAN types."}),
                # v873: positive/negative moved required -> optional. In the
                # MiniMax H3 chain the conditioning is BORN downstream, in the
                # reference stage, which needs this latent as its input -- as
                # required sockets these two made the graph a RING that could
                # not be wired at all. They are link-typed sockets, so widget
                # order is untouched and both baselines still stand.
                # The one lane that genuinely needs them refuses by name below.
                # vae is OPTIONAL: used to read EXACT channels/scale when connected,
                # and on the WAN path to VAE-encode start_image into the I2V concat.
                "vae": ("VAE", {"tooltip": "Optional. When connected, its latent channel count and "
                                "spatial ratio make the emitted geometry exact for the loaded model "
                                "(and correct with non-zero noise). Also required on the WAN path if "
                                "a start_image is provided (to encode it into the I2V conditioning)."}),
                "clip_vision_output": ("CLIP_VISION_OUTPUT",
                                       {"tooltip": "WAN only: CLIP-vision features injected into both "
                                        "conditionings (I2V semantic guidance). Ignored for other types."}),
                "start_image": ("IMAGE",
                                {"tooltip": "WAN only: reference frame(s), VAE-encoded into the "
                                 "concat conditioning with a frame mask (I2V). Ignored for other types."}),
                # v1540: APPENDED sockets (no widget moves). MiniMax H3 AV: a clip to START from (video to
                # video) -- e.g. Stage Render's projected beauty, the camera move already in pixels.
                "init_video": ("IMAGE",
                               {"tooltip": "MiniMax H3 AV only: a clip to start FROM instead of an empty "
                                "latent (video to video) -- e.g. Stage Render's projected beauty. Fitted to "
                                "the canvas (centre crop), cut / held to the frame count, VAE-encoded into the "
                                "video part (wire `vae`); the audio part stays empty. Sample it with the "
                                "Sampler's start_step above 0 (2 of 8: the stage leads, H3 cleans up; 4 of 8: "
                                "nearly the stage as it is). noise_type must be zeros."}),
                "init_holes": ("MASK",
                               {"tooltip": "MiniMax H3 AV with init_video: white = no picture there (Stage "
                                "Render's holes). Filled from the surrounding pixels before encoding, so the "
                                "sampler starts from a soft guess instead of the hole colour."}),
            },
        }

    # v688: four APPENDED outputs. Outputs may grow at the END -- existing links
    # keep their slot indices -- but never be re-ordered, so this order is now
    # canon: the two LATENT sizes first (they sit directly under `latent`, which
    # is what they describe), the two PIXEL sizes after.
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT",
                    "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("positive", "negative", "latent",
                    "latent_width", "latent_height", "width", "height")
    OUTPUT_TOOLTIPS = (
        "Conditioning to include (I2V positive on the WAN path).",
        "Conditioning to exclude.",
        "The empty latent.",
        "LATENT grid width -- the tensor's own last dimension, AFTER the VAE "
        "probe / core delegate / spec fallback has had its say. This is the "
        "number the Polyhedron Seed node's preview_width wants: it is already "
        "divided by the model's spatial factor (1024px at /8 = 128, 1440px "
        "Flux2 at /16 = 90).",
        "LATENT grid height -- see latent_width.",
        "PIXEL width actually used, after grid snapping. Not the same number "
        "as latent_width: this one is what the image comes out as.",
        "PIXEL height actually used, after grid snapping.",
    )
    FUNCTION = "generate"
    CATEGORY = "Polyhedron/Latent"   # v578: was "PolyhedronLoRAStack/latent" - a
    # SECOND top-level menu tree, so the node hid outside the Polyhedron branch.
    # Category is cosmetic: it moves the node in the menu, and touches no saved
    # workflow (those store the node_id, never the category).
    DESCRIPTION = ("Unified empty latent: one Image type for every image model, explicit video "
                   "architectures, exact geometry from a connected VAE, full WanImageToVideo pin "
                   "parity, and reproducible spectrally-typed init noise with a live preview.")

    def _minimax_av(self, positive, negative, width, height, length,
                    batch_size, noise_type, noise_seed, noise_strength,
                    duration_seconds, vae=None, init_video=None, init_holes=None):
        """A JOINT audio/video latent for MiniMax H3.

        MIRRORS Core's _empty_av_latent (comfy_extras/nodes_minimax_h3.py):
        video [B, 24, latent_t, H//16, W//16] and audio [B, 32, 2, audio_t]
        inside a NestedTensor. Core ships EmptyMiniMaxH3LatentAV as a standalone
        node, so building this OUTSIDE the reference stage is Core's own design,
        not a detour around it -- and it puts the size, the length and the noise
        back on wires you can see instead of under a hood.
        """
        M = uls_latent_math
        # v899: read the REQUEST first, snap second. The old form snapped inside
        # the seconds branch, so by the time anything could ask "is this one
        # frame?" the answer had already been rounded up to five.
        if duration_seconds and duration_seconds > 0:
            frames_in = int(round(float(duration_seconds) * M.MINIMAX_FPS))
            src = "duration_seconds=%.2f s" % float(duration_seconds)
        else:
            frames_in = int(length)
            src = "length=%d" % int(length)

        # v899: ONE frame is a still, and the model supports it -- see
        # uls_latent_math.minimax_image_shape for the two sources. Everything
        # else goes through Core's video arithmetic unchanged, floor included:
        # 2..4 really do become 5, because there Core's grid is what governs.
        image_mode = (frames_in == 1)
        if image_mode:
            frame_count, latent_t, audio_t = M.minimax_image_shape()
        else:
            frame_count, latent_t, audio_t = M.minimax_temporal_shape(frames_in)

        div = M.MINIMAX_CANVAS_MULTIPLE
        w = max(div, int(round(width / float(div))) * div)
        h = max(div, int(round(height / float(div))) * div)

        try:
            import comfy.model_management
            dev = comfy.model_management.intermediate_device()
        except Exception:
            dev = None
        video = torch.zeros([batch_size, M.MINIMAX_VIDEO_CH, latent_t,
                             h // M.MINIMAX_SPATIAL_DIV,
                             w // M.MINIMAX_SPATIAL_DIV], device=dev)
        audio = torch.zeros([batch_size, M.MINIMAX_AUDIO_CH, 2, audio_t],
                            device=dev)

        init_note = ""
        if init_video is not None:
            if noise_type != "zeros":
                raise ValueError(
                    "Empty Latent: init_video starts from a clip -- set noise_type to zeros (the Sampler adds "
                    "the noise for its start_step; init noise here would bury the clip).")
            if vae is None:
                raise ValueError("Empty Latent: init_video is VAE-encoded -- wire the model's video `vae`.")
            frames, init_note = init_frames(init_video, init_holes, w, h, frame_count)
            z = vae.encode(frames)
            if tuple(z.shape[1:]) != tuple(video.shape[1:]):
                raise ValueError("Empty Latent: the encoded init_video is %s, the latent wants %s -- is `vae` the "
                                 "MiniMax H3 video VAE?" % (tuple(z.shape), tuple(video.shape)))
            video = z[:1].to(video.device, dtype=video.dtype).repeat(batch_size, 1, 1, 1, 1)

        import comfy.nested_tensor
        samples = comfy.nested_tensor.NestedTensor((video, audio))
        if noise_type != "zeros":
            samples = uls_noise.shaped_noise_joint(
                samples, noise_type, noise_seed, noise_strength)
            samples = comfy.nested_tensor.NestedTensor(
                [t.to(video.device, dtype=video.dtype) for t in samples.unbind()])

        note = ""
        if (w, h) != (int(width), int(height)):
            note += " (size snapped from %dx%d to the model's 32 grid)" % (
                int(width), int(height))
        if image_mode:
            note += " (image mode: one latent frame, no video grid)"
        elif frame_count != frames_in:
            # v899 corrects v898's wording as well. Below five it is the FLOOR
            # of Core's AV node (align_frame_count(max(5, length))) -- not the
            # model's, which is what v898 claimed; above it, the 17k+5 grid.
            note += (" (frames %d -> %d: Core's video node has a floor of 5; "
                     "use length=1 for a still)"
                     if frames_in < 5 else
                     " (frames snapped %d -> %d onto the 17k+5 grid)") % (
                frames_in, frame_count)
        print("[PLS] Empty Latent: type=minimax_h3 %s -> %d frame%s = %.2f s "
              "@ %d fps | video %s + audio %s | %s%s"
              % (src, frame_count, "" if frame_count == 1 else "s",
                 frame_count / float(M.MINIMAX_FPS),
                 M.MINIMAX_FPS, tuple(video.shape), tuple(audio.shape),
                 uls_noise.noise_log_tag(noise_type, noise_seed), note + init_note))
        lat = {"samples": samples}
        return (positive, negative, lat,
                video.shape[4], video.shape[3], w, h)

    def _minimax_image(self, positive, negative, width, height, batch_size,
                       noise_type, noise_seed, noise_strength):
        """v1325: the MiniMax H3 IMAGE latent -- Core's MiniMaxH3ImageConditioning
        builds torch.zeros([1, 24, 1, H // 16, W // 16]) on the 32 canvas grid
        (Core 0.45.0). One stream, one frame, no audio part: the joint AV latent
        of the video model would be read as video + audio and break the run."""
        M = uls_latent_math
        div = M.MINIMAX_CANVAS_MULTIPLE
        w = max(div, int(round(width / float(div))) * div)
        h = max(div, int(round(height / float(div))) * div)
        shape = (int(batch_size), 24, 1, h // 16, w // 16)
        samples = uls_noise.make_noise(noise_type, shape, noise_seed, noise_strength)
        samples = samples.to(comfy.model_management.intermediate_device())
        note = ""
        if (w, h) != (int(width), int(height)):
            note = " (size snapped from %dx%d to the model's 32 grid)" % (int(width), int(height))
        print("[PLS] Empty Latent: type=minimax_h3_image shape=%s %s%s"
              % (tuple(samples.shape), uls_noise.noise_log_tag(noise_type, noise_seed), note))
        return (positive, negative, {"samples": samples}, w // 16, h // 16, w, h)

    def generate(self, positive=None, negative=None, latent_type="Image",
                 width=1024, height=1024, length=1,
                 batch_size=1, noise_type="zeros", noise_seed=0,
                 noise_strength=1.0, duration_seconds=0.0,
                 vae=None, clip_vision_output=None, start_image=None,
                 _core=None, init_video=None, init_holes=None):
        # v873: the PARAMETER ORDER is unchanged on purpose. positive/negative
        # became optional SOCKETS, but callers in this tree pass them
        # POSITIONALLY (test_v679 does). Moving them to the end would have been
        # tidier and would have broken every one of them, so everything from
        # here on simply carries a default instead.
        _legacy_noise_note(noise_type)
        key = uls_latent_math.canonical_type(latent_type)
        vae_ch, vae_sdiv = _vae_geometry(vae)

        if key == "minimax_h3_image":
            return self._minimax_image(positive, negative, width, height,
                                       batch_size, noise_type, noise_seed,
                                       noise_strength)

        if key == "minimax_h3":
            return self._minimax_av(positive, negative, width, height, length,
                                    batch_size, noise_type, noise_seed,
                                    noise_strength, duration_seconds,
                                    vae=vae, init_video=init_video, init_holes=init_holes)

        if key == "wan":
            # v873: WAN is the one lane that consumes the conditioning instead
            # of passing it through -- core's I2V surgery writes into it. Say so
            # by name; a None reaching the WAN surgery would break somewhere far
            # from here.
            if positive is None or negative is None:
                raise ValueError(
                    "Empty Latent: latent_type=WAN needs positive AND negative "
                    "conditioning -- the WAN lane performs core's I2V surgery "
                    "on them, it does not just pass them through. Wire both, "
                    "or pick a latent_type that only builds a latent.")
            # WAN path: the I2V surgery (ours, == the core's), then overlay noise on the base latent.
            if start_image is not None and vae is None:
                raise ValueError(
                    "Empty Latent: latent_type=WAN with a start_image requires a VAE "
                    "(it encodes the reference frame into the I2V conditioning). "
                    "Connect the VAE, or remove the start_image for a plain WAN latent.")
            # v1062: always the pack's own transcription of the WAN I2V surgery
            # (the core's WanImageToVideo node class is no longer called;
            # test_v1062 compares the two, with and without a start image).
            out = _wan_fallback(positive, negative, vae, width, height, length, batch_size,
                                start_image, clip_vision_output)
            pos, neg, lat = out
            if noise_type != "zeros":
                base = lat["samples"]
                noise = uls_noise.make_noise(noise_type, tuple(base.shape),
                                             noise_seed, noise_strength)
                lat = dict(lat)
                lat["samples"] = noise.to(base.device, dtype=base.dtype)
            print(f"[PLS] Empty Latent: type=wan shape={tuple(lat['samples'].shape)} "
                  f"{uls_noise.noise_log_tag(noise_type, noise_seed)} "
                  f"i2v={'yes' if start_image is not None else 'no'} "
                  f"vae={'exact' if vae_ch else 'default'}")
            return (pos, neg, lat) + _size_outputs(lat["samples"], width, height)

        # All other types (Image + non-WAN video): pure latent factory; conditioning
        # passes through untouched. TRUTH ORDER: wired VAE probe > family rule
        # (the pack's own copy of the core's empty node, v1062) > spec fallback.
        delegate = uls_latent_math.CORE_DELEGATES.get(key)
        if delegate and vae_ch is None and vae_sdiv is None:
            lat = (_core if _core is not None
                   else _core_empty)(delegate, width, height, batch_size)
            if lat is not None:
                base = lat["samples"]
                if noise_type != "zeros":
                    noise = uls_noise.make_noise(noise_type, tuple(base.shape),
                                                 noise_seed, noise_strength)
                    lat = dict(lat)
                    lat["samples"] = noise.to(base.device, dtype=base.dtype)
                print(f"[PLS] Empty Latent: type={key} "
                      f"shape={tuple(lat['samples'].shape)} "
                      f"{uls_noise.noise_log_tag(noise_type, noise_seed)} source=rule ({delegate})")
                return ((positive, negative, lat)
                        + _size_outputs(lat["samples"], width, height))
            print(f"[PLS] Empty Latent: type={key} -- no '{delegate}' rule, "
                  f"falling back to the spec row (wire the VAE for exact geometry)")
        shape = uls_latent_math.plan_latent_shape(key, width, height, length, batch_size,
                                                  channels=vae_ch, spatial_div=vae_sdiv)
        samples = uls_noise.make_noise(noise_type, shape, noise_seed, noise_strength)
        samples = samples.to(comfy.model_management.intermediate_device())
        print(f"[PLS] Empty Latent: type={key} shape={tuple(samples.shape)} "
              f"{uls_noise.noise_log_tag(noise_type, noise_seed)} "
              f"source={'vae' if (vae_ch or vae_sdiv) else 'spec'}")
        return ((positive, negative, {"samples": samples})
                + _size_outputs(samples, width, height))
