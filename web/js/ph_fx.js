// Polyhedron FX -- the browser half of the FX family (v1230 FX Dither; v1231 FX Temporal, FX Animate; v1232 FX Look; v1233 FX Glitch; v1234 FX Audio Tracks + the preview worker; v1235 FX Screen, FX Film; v1236 the sample clip in the pane; v1237 five clips to switch; v1238 the run's mask mixed into the preview).
//  - presets: a preset carries a whole recipe, so the widgets JUMP to it and grey out (Frank's rule);
//    "custom" frees every value. PRESETS / T_PRESETS below are copies of nodes/ph_fx_core.py (the guard
//    holds them equal); your own presets ("my: ...") come from /pls/fx/presets?kind=...
//  - live preview (Dither, Temporal): after one run the node holds the first frame (a 768 px proxy);
//    every setting recomputes the effect at once with ph_fx_core.js (the python core, op for op). The
//    divider compares the source (left) with the result (right); hold A/B for the source. The frame
//    slider in the pane scrubs the time (loop_frames, time_mode, the tracks of the last run).
//  - Animate: the pane plots the tracks (no picture).
//  - the palette (Dither): duotone and the machine sets are resolved here; "from image" and a wired
//    palette come from the last run (the pane says so).
//  - geometry: the pane reserves height through computeSize only; width-preserving setSize
//    (ph_filter's v629 lesson); no document listeners, no observers.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import * as C from "./ph_fx_core.js";

export const P_CUSTOM = "custom (your settings)";
export const PRESETS = {"newspaper halftone": {"algorithm": "halftone: dot", "pixel_scale": 1, "depth": 2, "strength": 1.0, "colour_mode": "luma -> palette", "palette_source": "paper and ink", "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 0, "time_mode": "still"}, "mac classic (atkinson)": {"algorithm": "diffusion: atkinson", "pixel_scale": 1, "depth": 2, "strength": 1.0, "colour_mode": "luma -> palette", "palette_source": "mono (black / white)", "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 0, "time_mode": "still"}, "game boy (bayer 4x4)": {"algorithm": "ordered: bayer 4x4", "pixel_scale": 3, "depth": 4, "strength": 1.0, "colour_mode": "luma -> palette", "palette_source": "Game Boy (green)", "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 0, "time_mode": "still"}, "c64 (blue noise, 16)": {"algorithm": "ordered: blue noise 64", "pixel_scale": 2, "depth": 2, "strength": 0.8, "colour_mode": "colour (palette)", "palette_source": "C64 (Pepto)", "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 0, "time_mode": "still"}, "pico-8 (floyd-steinberg)": {"algorithm": "diffusion: floyd-steinberg", "pixel_scale": 2, "depth": 2, "strength": 1.0, "colour_mode": "colour (palette)", "palette_source": "PICO-8", "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 0, "time_mode": "still"}, "amber terminal (lines)": {"algorithm": "ordered: lines horizontal", "pixel_scale": 2, "depth": 4, "strength": 1.0, "colour_mode": "luma -> palette", "palette_source": "amber terminal", "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 0, "time_mode": "still"}, "duotone poster (stucki)": {"algorithm": "diffusion: stucki", "pixel_scale": 1, "depth": 2, "strength": 1.0, "colour_mode": "luma -> palette", "palette_source": "duotone (colour_a -> colour_b)", "colour_a": "#0B1D3A", "colour_b": "#F2C14E", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 0, "time_mode": "still"}, "rgb crunch (2 levels)": {"algorithm": "diffusion: jarvis-judice-ninke", "pixel_scale": 1, "depth": 2, "strength": 1.0, "colour_mode": "rgb channels", "palette_source": "mono (black / white)", "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 0, "time_mode": "still"}, "crt flicker (white noise, loop 12)": {"algorithm": "ordered: white noise", "pixel_scale": 1, "depth": 4, "strength": 1.0, "colour_mode": "luma -> palette", "palette_source": "green phosphor", "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 12, "time_mode": "reseed noise"}, "dancing bayer (loop 8)": {"algorithm": "ordered: bayer 8x8", "pixel_scale": 1, "depth": 2, "strength": 1.0, "colour_mode": "luma -> palette", "palette_source": "mono (black / white)", "colour_a": "#1A1A1A", "colour_b": "#F4ECD8", "colors": 8, "palette_shift": 0, "brightness": 0.0, "contrast": 1.0, "gamma": 1.0, "cell_size": 6.0, "angle": 45.0, "pattern_seed": 0, "loop_frames": 8, "time_mode": "shift pattern"}};
export const T_PRESETS = {"film grain": {"pattern": "grain", "amount": 0.08, "scale": 24.0, "speed": 2.0, "density": 0.05, "loop_frames": 0, "pattern_seed": 0, "mode": "add"}, "tv static": {"pattern": "static", "amount": 0.35, "scale": 16.0, "speed": 2.0, "density": 0.05, "loop_frames": 0, "pattern_seed": 0, "mode": "add"}, "crt scanroll (loop 24)": {"pattern": "scanroll", "amount": 0.35, "scale": 90.0, "speed": 2.0, "density": 0.05, "loop_frames": 24, "pattern_seed": 0, "mode": "add"}, "candle flicker (loop 16)": {"pattern": "flicker", "amount": 0.12, "scale": 24.0, "speed": 2.0, "density": 0.05, "loop_frames": 16, "pattern_seed": 0, "mode": "multiply"}, "breathe (loop 48)": {"pattern": "breathe", "amount": 0.15, "scale": 24.0, "speed": 2.0, "density": 0.05, "loop_frames": 48, "pattern_seed": 0, "mode": "multiply"}, "dancing dither (loop 12)": {"pattern": "turbulence", "amount": 0.3, "scale": 28.0, "speed": 2.5, "density": 0.05, "loop_frames": 12, "pattern_seed": 0, "mode": "add"}, "slow drift (loop 36)": {"pattern": "drift", "amount": 0.2, "scale": 64.0, "speed": 1.0, "density": 0.05, "loop_frames": 36, "pattern_seed": 0, "mode": "add"}, "sparkle (loop 8)": {"pattern": "sparkle", "amount": 0.6, "scale": 24.0, "speed": 2.0, "density": 0.02, "loop_frames": 8, "pattern_seed": 0, "mode": "add"}};
export const L_PRESETS = {"crt monitor": {"gradient_amount": 0.0, "colour_a": "#1A0E2A", "colour_b": "#F7E7C6", "glow_threshold": 0.7, "glow_radius": 10.0, "glow_amount": 0.35, "halation": 0.0, "aberration": 1.0, "aberration_mode": "radial", "aberration_angle": 0.0, "bleed": 0.0, "tracking": 0.0, "scanlines": 0.7, "scanline_period": 3.0, "mask": 0.5, "grain": 0.0, "grain_size": 1.0, "vignette": 0.35, "loop_frames": 0, "pattern_seed": 0}, "vhs tape (loop 48)": {"gradient_amount": 0.0, "colour_a": "#1A0E2A", "colour_b": "#F7E7C6", "glow_threshold": 0.6, "glow_radius": 12.0, "glow_amount": 0.0, "halation": 0.0, "aberration": 1.5, "aberration_mode": "linear", "aberration_angle": 0.0, "bleed": 0.5, "tracking": 0.5, "scanlines": 0.0, "scanline_period": 3.0, "mask": 0.0, "grain": 0.25, "grain_size": 2.0, "vignette": 0.2, "loop_frames": 48, "pattern_seed": 0}, "dreamy halation": {"gradient_amount": 0.0, "colour_a": "#1A0E2A", "colour_b": "#F7E7C6", "glow_threshold": 0.5, "glow_radius": 40.0, "glow_amount": 0.6, "halation": 0.7, "aberration": 0.0, "aberration_mode": "radial", "aberration_angle": 0.0, "bleed": 0.0, "tracking": 0.0, "scanlines": 0.0, "scanline_period": 3.0, "mask": 0.0, "grain": 0.0, "grain_size": 1.0, "vignette": 0.25, "loop_frames": 0, "pattern_seed": 0}, "anaglyph split": {"gradient_amount": 0.0, "colour_a": "#1A0E2A", "colour_b": "#F7E7C6", "glow_threshold": 0.6, "glow_radius": 12.0, "glow_amount": 0.0, "halation": 0.0, "aberration": 6.0, "aberration_mode": "linear", "aberration_angle": 0.0, "bleed": 0.0, "tracking": 0.0, "scanlines": 0.0, "scanline_period": 3.0, "mask": 0.0, "grain": 0.0, "grain_size": 1.0, "vignette": 0.0, "loop_frames": 0, "pattern_seed": 0}, "old print (sepia map)": {"gradient_amount": 0.85, "colour_a": "#2B1D0E", "colour_b": "#F2E6C9", "glow_threshold": 0.6, "glow_radius": 12.0, "glow_amount": 0.0, "halation": 0.0, "aberration": 0.0, "aberration_mode": "radial", "aberration_angle": 0.0, "bleed": 0.0, "tracking": 0.0, "scanlines": 0.0, "scanline_period": 3.0, "mask": 0.0, "grain": 0.2, "grain_size": 1.0, "vignette": 0.4, "loop_frames": 0, "pattern_seed": 0}, "neon glow": {"gradient_amount": 0.0, "colour_a": "#1A0E2A", "colour_b": "#F7E7C6", "glow_threshold": 0.75, "glow_radius": 24.0, "glow_amount": 0.9, "halation": 0.0, "aberration": 2.0, "aberration_mode": "radial", "aberration_angle": 0.0, "bleed": 0.0, "tracking": 0.0, "scanlines": 0.0, "scanline_period": 3.0, "mask": 0.0, "grain": 0.0, "grain_size": 1.0, "vignette": 0.0, "loop_frames": 0, "pattern_seed": 0}, "film grain (loop 24)": {"gradient_amount": 0.0, "colour_a": "#1A0E2A", "colour_b": "#F7E7C6", "glow_threshold": 0.6, "glow_radius": 12.0, "glow_amount": 0.0, "halation": 0.0, "aberration": 0.0, "aberration_mode": "radial", "aberration_angle": 0.0, "bleed": 0.0, "tracking": 0.0, "scanlines": 0.0, "scanline_period": 3.0, "mask": 0.0, "grain": 0.3, "grain_size": 1.0, "vignette": 0.15, "loop_frames": 24, "pattern_seed": 0}};
export const G_PRESETS = {"corrupted jpeg": {"warp_amount": 0.0, "warp_mode": "wave", "warp_scale": 64.0, "jpeg_amount": 0.08, "jpeg_quality": 8.0, "block_amount": 0.0, "block_size": 16, "sort_amount": 0.0, "sort_threshold": 0.5, "sort_direction": "horizontal", "wave_amount": 0.0, "wave_period": 48.0, "slice_amount": 0.0, "slice_height": 12, "band_amount": 0.0, "ascii_amount": 0.0, "ascii_cell": 8, "loop_frames": 0, "pattern_seed": 0}, "pixel sort (bright)": {"warp_amount": 0.0, "warp_mode": "wave", "warp_scale": 64.0, "jpeg_amount": 0.0, "jpeg_quality": 20.0, "block_amount": 0.0, "block_size": 16, "sort_amount": 1.0, "sort_threshold": 0.55, "sort_direction": "horizontal", "wave_amount": 0.0, "wave_period": 48.0, "slice_amount": 0.0, "slice_height": 12, "band_amount": 0.0, "ascii_amount": 0.0, "ascii_cell": 8, "loop_frames": 0, "pattern_seed": 0}, "datamosh blocks (loop 12)": {"warp_amount": 0.0, "warp_mode": "wave", "warp_scale": 64.0, "jpeg_amount": 0.02, "jpeg_quality": 15.0, "block_amount": 0.12, "block_size": 24, "sort_amount": 0.0, "sort_threshold": 0.5, "sort_direction": "horizontal", "wave_amount": 0.0, "wave_period": 48.0, "slice_amount": 0.0, "slice_height": 12, "band_amount": 0.0, "ascii_amount": 0.0, "ascii_cell": 8, "loop_frames": 12, "pattern_seed": 0}, "vhs tear (loop 24)": {"warp_amount": 0.0, "warp_mode": "wave", "warp_scale": 64.0, "jpeg_amount": 0.0, "jpeg_quality": 20.0, "block_amount": 0.0, "block_size": 16, "sort_amount": 0.0, "sort_threshold": 0.5, "sort_direction": "horizontal", "wave_amount": 0.15, "wave_period": 160.0, "slice_amount": 0.25, "slice_height": 8, "band_amount": 0.0, "ascii_amount": 0.0, "ascii_cell": 8, "loop_frames": 24, "pattern_seed": 0}, "wave melt (loop 36)": {"warp_amount": 0.6, "warp_mode": "wave", "warp_scale": 96.0, "jpeg_amount": 0.0, "jpeg_quality": 20.0, "block_amount": 0.0, "block_size": 16, "sort_amount": 0.0, "sort_threshold": 0.5, "sort_direction": "horizontal", "wave_amount": 0.0, "wave_period": 48.0, "slice_amount": 0.0, "slice_height": 12, "band_amount": 0.0, "ascii_amount": 0.0, "ascii_cell": 8, "loop_frames": 36, "pattern_seed": 0}, "twirl (loop 48)": {"warp_amount": 0.5, "warp_mode": "twirl", "warp_scale": 64.0, "jpeg_amount": 0.0, "jpeg_quality": 20.0, "block_amount": 0.0, "block_size": 16, "sort_amount": 0.0, "sort_threshold": 0.5, "sort_direction": "horizontal", "wave_amount": 0.0, "wave_period": 48.0, "slice_amount": 0.0, "slice_height": 12, "band_amount": 0.0, "ascii_amount": 0.0, "ascii_cell": 8, "loop_frames": 48, "pattern_seed": 0}, "ascii mosaic": {"warp_amount": 0.0, "warp_mode": "wave", "warp_scale": 64.0, "jpeg_amount": 0.0, "jpeg_quality": 20.0, "block_amount": 0.0, "block_size": 16, "sort_amount": 0.0, "sort_threshold": 0.5, "sort_direction": "horizontal", "wave_amount": 0.0, "wave_period": 48.0, "slice_amount": 0.0, "slice_height": 12, "band_amount": 0.0, "ascii_amount": 1.0, "ascii_cell": 10, "loop_frames": 0, "pattern_seed": 0}, "glitch storm (loop 24)": {"warp_amount": 0.0, "warp_mode": "wave", "warp_scale": 64.0, "jpeg_amount": 0.05, "jpeg_quality": 12.0, "block_amount": 0.06, "block_size": 16, "sort_amount": 0.15, "sort_threshold": 0.6, "sort_direction": "horizontal", "wave_amount": 0.0, "wave_period": 48.0, "slice_amount": 0.2, "slice_height": 6, "band_amount": 0.08, "ascii_amount": 0.0, "ascii_cell": 8, "loop_frames": 24, "pattern_seed": 0}};
export const S_PRESETS = {"hologram (loop 24)": {"posterize": 0, "solarize": 0.0, "false_colour": "hologram cyan", "false_amount": 0.9, "edge_glow": 0.0, "edge_radius": 6.0, "edge_colour": "#40E0FF", "interlace": 2.0, "interlace_dim": 0.35, "vroll": 0.0, "vroll_bar": 24, "ghost": 0.35, "ghost_offset": 6.0, "ghost_angle": 0.0, "mirror": "none", "barrel": 0.0, "loop_frames": 24, "pattern_seed": 0}, "night vision": {"posterize": 0, "solarize": 0.0, "false_colour": "night green", "false_amount": 1.0, "edge_glow": 0.2, "edge_radius": 4.0, "edge_colour": "#80FF80", "interlace": 0.0, "interlace_dim": 0.3, "vroll": 0.0, "vroll_bar": 24, "ghost": 0.0, "ghost_offset": 12.0, "ghost_angle": 0.0, "mirror": "none", "barrel": 0.25, "loop_frames": 0, "pattern_seed": 0}, "thermal camera": {"posterize": 12, "solarize": 0.0, "false_colour": "thermal iron", "false_amount": 1.0, "edge_glow": 0.0, "edge_radius": 6.0, "edge_colour": "#40E0FF", "interlace": 0.0, "interlace_dim": 0.3, "vroll": 0.0, "vroll_bar": 24, "ghost": 0.0, "ghost_offset": 12.0, "ghost_angle": 0.0, "mirror": "none", "barrel": 0.0, "loop_frames": 0, "pattern_seed": 0}, "tron edges": {"posterize": 4, "solarize": 0.0, "false_colour": "x-ray", "false_amount": 0.0, "edge_glow": 1.0, "edge_radius": 8.0, "edge_colour": "#40E0FF", "interlace": 0.0, "interlace_dim": 0.3, "vroll": 0.0, "vroll_bar": 24, "ghost": 0.0, "ghost_offset": 12.0, "ghost_angle": 0.0, "mirror": "none", "barrel": 0.0, "loop_frames": 0, "pattern_seed": 0}, "broken broadcast (loop 36)": {"posterize": 0, "solarize": 0.0, "false_colour": "none", "false_amount": 0.0, "edge_glow": 0.0, "edge_radius": 6.0, "edge_colour": "#40E0FF", "interlace": 6.0, "interlace_dim": 0.4, "vroll": 0.8, "vroll_bar": 40, "ghost": 0.0, "ghost_offset": 12.0, "ghost_angle": 0.0, "mirror": "none", "barrel": 0.0, "loop_frames": 36, "pattern_seed": 0}, "double exposure (loop 48)": {"posterize": 0, "solarize": 0.0, "false_colour": "none", "false_amount": 0.0, "edge_glow": 0.0, "edge_radius": 6.0, "edge_colour": "#40E0FF", "interlace": 0.0, "interlace_dim": 0.3, "vroll": 0.0, "vroll_bar": 24, "ghost": 0.5, "ghost_offset": 24.0, "ghost_angle": 0.0, "mirror": "none", "barrel": 0.0, "loop_frames": 48, "pattern_seed": 0}, "kaleidoscope": {"posterize": 0, "solarize": 0.0, "false_colour": "none", "false_amount": 0.0, "edge_glow": 0.0, "edge_radius": 6.0, "edge_colour": "#40E0FF", "interlace": 0.0, "interlace_dim": 0.3, "vroll": 0.0, "vroll_bar": 24, "ghost": 0.0, "ghost_offset": 12.0, "ghost_angle": 0.0, "mirror": "kaleido", "barrel": -0.3, "loop_frames": 0, "pattern_seed": 0}, "solarized poster": {"posterize": 6, "solarize": 1.0, "false_colour": "none", "false_amount": 0.0, "edge_glow": 0.0, "edge_radius": 6.0, "edge_colour": "#40E0FF", "interlace": 0.0, "interlace_dim": 0.3, "vroll": 0.0, "vroll_bar": 24, "ghost": 0.0, "ghost_offset": 12.0, "ghost_angle": 0.0, "mirror": "none", "barrel": 0.0, "loop_frames": 0, "pattern_seed": 0}};
export const F_PRESETS = {"aged film (loop 48)": {"fade": 0.6, "flicker": 0.3, "weave": 0.3, "dust": 0.4, "dust_size": 2, "scratches": 0.5, "leak": 0.0, "burn": 0.3, "loop_frames": 48, "pattern_seed": 0}, "silent horror (loop 24)": {"fade": 0.9, "flicker": 0.6, "weave": 0.6, "dust": 0.7, "dust_size": 3, "scratches": 0.8, "leak": 0.0, "burn": 0.5, "loop_frames": 24, "pattern_seed": 0}, "found footage (loop 36)": {"fade": 0.2, "flicker": 0.15, "weave": 0.15, "dust": 0.15, "dust_size": 2, "scratches": 0.2, "leak": 0.0, "burn": 0.0, "loop_frames": 36, "pattern_seed": 0}, "light leaks (loop 36)": {"fade": 0.2, "flicker": 0.0, "weave": 0.0, "dust": 0.0, "dust_size": 2, "scratches": 0.0, "leak": 0.8, "burn": 0.0, "loop_frames": 36, "pattern_seed": 0}, "burnt reel": {"fade": 0.4, "flicker": 0.0, "weave": 0.0, "dust": 0.3, "dust_size": 2, "scratches": 0.0, "leak": 0.0, "burn": 1.0, "loop_frames": 0, "pattern_seed": 0}};
export const FIELDS = C.FIELDS;
export const USER = { dither: {}, temporal: {}, look: {}, glitch: {}, screen: {}, film: {} };
const MARK = "  - ";
const UI_KEY = "ph_fx";
const PROP_KEY = "ph_fx_preview";

const PREVIEW_MIN_H = 140;
const PREVIEW_MAX_H = 900;
const PREVIEW_DEF_H = 220;
const PLOT_H = 170;
const HEADER_H = 70;
const PANE_PAD = 8;

export const KINDS = {   // keys quoted: tools/renderer_scan.py binds this file to the classes by name
    "ULSFXDither": { kind: "dither", fields: C.FIELDS, defaults: C.DEFAULTS, presets: PRESETS, preview: true },
    "ULSFXTemporal": { kind: "temporal", fields: C.T_FIELDS, defaults: C.T_DEFAULTS, presets: T_PRESETS, preview: true },
    "ULSFXLook": { kind: "look", fields: C.L_FIELDS, defaults: C.L_DEFAULTS, presets: L_PRESETS, preview: true },
    "ULSFXGlitch": { kind: "glitch", fields: C.G_FIELDS, defaults: C.G_DEFAULTS, presets: G_PRESETS, preview: true },
    "ULSFXScreen": { kind: "screen", fields: C.S_FIELDS, defaults: C.S_DEFAULTS, presets: S_PRESETS, preview: true },
    "ULSFXFilm": { kind: "film", fields: C.F_FIELDS, extra: ["scratch_light", "intermittency", "gate_hair"], defaults: C.F_DEFAULTS, presets: F_PRESETS, preview: true },
    "ULSFXAudioTracks": { kind: "audio", fields: ["fps", "frames", "smooth", "gain", "floor"].concat([1, 2, 3, 4].flatMap((i) => ["track" + i + "_param", "track" + i + "_feature", "track" + i + "_from", "track" + i + "_to"])), defaults: null, presets: null, preview: false },
    "ULSFXAnimate": { kind: "animate", fields: ["frames"].concat([1, 2, 3, 4].flatMap((i) => ["track" + i + "_param", "track" + i + "_from", "track" + i + "_to", "track" + i + "_ease"])), defaults: null, presets: null, preview: false },
};
const kindOf = (node) => KINDS[node.type] || KINDS[node._fxType] || null;

const W = (node, name) => (node.widgets || []).find((w) => w.name === name);
export const recipeFor = (node, p) => { const K = kindOf(node); return (K && K.presets && K.presets[p]) || (K && USER[K.kind] && USER[K.kind][p]) || null; };

// ---------------------------------------------------------------- presets

// v1279: the frontend (1.53) draws a disabled widget WITHOUT its value (BaseWidget._displayValue
// returns "" when computedDisabled -- read in its bundle 04.11.). A preset-locked field must show the
// preset's value (Frank's rule): the locked widget gets its own _displayValue -- greyed, no arrows, no
// input, the value readable. Unlocking removes the override. The same function in every preset node;
// guard test_v1279 holds the copies byte-equal.
function plsShowLockedValue(w, locked) {
    if (locked) {
        Object.defineProperty(w, "_displayValue", { configurable: true, get() {
            const v = this.value;
            if (v == null) return "";
            if (typeof v !== "number") return String(v);
            let p = this.options && this.options.precision;
            if (p == null) { const st = String((this.options && (this.options.round ?? this.options.step2 ?? this.options.step)) ?? ""); p = st.includes(".") ? st.split(".")[1].length : (Number.isInteger(v) ? 0 : 2); }
            return Number(v).toFixed(Math.max(0, Math.min(6, p | 0)));
        } });
    } else if (Object.prototype.hasOwnProperty.call(w, "_displayValue")) delete w._displayValue;
}

export function lockFields(node, locked, why) {
    const K = kindOf(node);
    if (!K) return;
    for (const f of K.fields) {
        const w = W(node, f);
        if (!w) continue;
        if (w._plsBase === undefined) w._plsBase = w.label != null ? w.label : w.name;
        w.disabled = !!locked;
        w.label = locked ? w._plsBase + MARK + why : w._plsBase;
        plsShowLockedValue(w, !!locked);
    }
    node.setDirtyCanvas?.(true, true);
}

// v1614: ONE source of dirt in FX Film. defect_bank decides: none = the synthetic stages (dust, scratches);
// a bank = the scans on top, as before; a profile = the profile alone -- dust and scratches are off (the run
// zeroes them too) and the fields that do not act with the chosen source grey out.
const SRC_BANK_ALL = ["defects", "gate", "defect_size", "clip_lines", "clip_scuffs", "clip_dust", "wear_frequency",
    "wear_strength", "wear_blend", "clip_line_width"];
const SRC_PROFILE_ONLY = ["profile_lines", "profile_scratches", "profile_specks_light", "profile_specks_dark", "profile_mix"];
const SRC_OFF_WITH_PROFILE = ["dust", "dust_size", "scratches", "scratch_light", "gate", "defect_size", "wear_blend"];
// v1629: picked defects as a recipe -- saved by name ("recipe: ..." in defect_bank) or straight from a Defect Bank whose
// browser hangs on the bank socket: then its selection is read live. -> {name} | {picks} | null
const RECIPE_PREFIX = "recipe: ";
// v1649: gate stays live with a recipe -- a film made fresh brings its frame window, made from numbers
const SRC_OFF_WITH_RECIPE = ["dust", "dust_size", "scratches", "scratch_light", "defects", "clip_lines", "clip_scuffs", "clip_dust",
    "wear_frequency", "wear_strength"].concat(SRC_PROFILE_ONLY);   // v1639: wear_blend says how the recipe's marks lie
export function recipeSource(node) {
    const i = (node.inputs || []).find((s) => s.name === "bank");
    if (i && i.link != null) {
        let from = null;
        try { from = node.getInputNode ? node.getInputNode(node.inputs.indexOf(i)) : null; } catch (e) { /* none */ }
        // v1691: a Defect Bank, a Defect Generator, or a Film Composer with both (app.phFilmSource: ph_film_compose.js)
        const kind = from && W(from, "kind"), picks = from && W(from, "picks");
        const hook = typeof app !== "undefined" && app.phFilmSource;
        const s = !from ? null : hook ? hook(from) : (kind && picks && String(kind.value).startsWith("library") ? { text: String(picks.value || ""), damage: 1 } : null);
        if (!s || s.text === null || s.text === undefined) return null;
        const o = { picks: String(s.text || "") };
        if (Number.isFinite(s.damage) && s.damage !== 1) o.dmg = s.damage;   // the composer's damage, its own variation
        if (s.vary) o.cvary = s.vary;
        return o;
    }
    const v = String((W(node, "defect_bank") || {}).value || "");
    return v.startsWith(RECIPE_PREFIX) ? { name: v.slice(RECIPE_PREFIX.length) } : null;
}
export function damageSource(node) {
    if (recipeSource(node)) return "recipe";
    const v = String((W(node, "defect_bank") || {}).value || "none");
    return v === "none" ? "synthetic" : (v.startsWith("profile: ") ? "profile" : "bank");
}
function lockOne(w, locked, why) {
    if (!w) return;
    if (w._plsBase === undefined) w._plsBase = w.label != null ? w.label : w.name;
    w.disabled = !!locked;
    w.label = locked ? w._plsBase + MARK + why : w._plsBase;
    plsShowLockedValue(w, !!locked);
}
export function syncSource(node) {
    const K = kindOf(node);
    if (!K || K.kind !== "film") return;
    const src = damageSource(node);
    for (const f of SRC_BANK_ALL.concat(SRC_PROFILE_ONLY, ["scratch_light", "damage"])) lockOne(W(node, f), false, "");
    if (src === "synthetic") for (const f of SRC_BANK_ALL.concat(SRC_PROFILE_ONLY)) lockOne(W(node, f), true, "needs a bank or profile");
    if (src === "bank") for (const f of SRC_PROFILE_ONLY) lockOne(W(node, f), true, "profiles only");
    node._fxPaintProf?.();
    if (src === "recipe") for (const f of SRC_OFF_WITH_RECIPE) lockOne(W(node, f), true, "off with a recipe");
    else lockOne(W(node, "damage"), true, "recipes only");
    const vb = W(node, "vary_by_seed");                       // v1691
    if (vb) for (const f of ["vary_seed", "vary_amount"]) lockOne(W(node, f), !vb.value, "off");
    if (src === "profile") for (const f of SRC_OFF_WITH_PROFILE) lockOne(W(node, f), true, "off with a profile");
    node.setDirtyCanvas?.(true, true);
}

export function applyPreset(node) {
    const K = kindOf(node);
    if (!K || !K.presets) return;
    const p = (W(node, "preset") || {}).value;
    const rec = recipeFor(node, p);
    if (p === P_CUSTOM || p === undefined || !rec) { lockFields(node, false, ""); return; }
    for (const f of K.fields) {
        const w = W(node, f);
        if (w && Object.prototype.hasOwnProperty.call(rec, f)) w.value = rec[f];
    }
    lockFields(node, true, K.presets[p] ? "preset" : "your preset");
}

export function settingsOf(node) {
    const K = kindOf(node), st = {};
    if (!K) return st;
    for (const f of K.fields) { const w = W(node, f); if (w) st[f] = w.value; }
    for (const f of (K.extra || [])) { const w = W(node, f); if (w) st[f] = w.value; }   // v1585: live, outside presets
    return st;
}

async function fetchJSON(path, body) {
    const r = await api.fetchApi(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    return await r.json();
}
const allFxNodes = () => (app.graph?._nodes || []).filter((n) => KINDS[n.type]);
function setUser(kind, presets) {
    const U = USER[kind] || (USER[kind] = {});
    for (const k of Object.keys(U)) delete U[k];
    for (const [k, v] of Object.entries(presets || {})) U[k] = v;
}
export function syncPresetOptions(node) {
    const K = kindOf(node), w = W(node, "preset");
    if (!K || !K.presets || !w || !w.options) return;
    const base = [P_CUSTOM].concat(Object.keys(K.presets));
    w.options.values = base.concat(Object.keys(USER[K.kind] || {}).sort());
    if (!w.options.values.includes(w.value)) w.value = P_CUSTOM;
}
async function loadUser() {
    for (const kind of ["dither", "temporal", "look", "glitch", "screen", "film"]) {
        try { const j = await fetchJSON("/pls/fx/presets?kind=" + kind); if (j.ok) setUser(kind, j.presets); } catch (e) { /* offline: built-ins only */ }
    }
    allFxNodes().forEach(syncPresetOptions);
}
async function savePreset(node, name) {
    const K = kindOf(node);
    const j = await fetchJSON("/pls/fx/presets", { kind: K.kind, action: "save", name, settings: settingsOf(node) });
    if (!j.ok) { node._fxNote = "preset not saved: " + (j.error || "?"); draw(node); return; }
    setUser(K.kind, j.presets);
    allFxNodes().forEach(syncPresetOptions);
    const w = W(node, "preset");
    if (w) { w.value = j.name; applyPreset(node); }
    node._fxNote = null;
    schedule(node);
}
async function deletePreset(node) {
    const K = kindOf(node), w = W(node, "preset");
    if (!w || !(USER[K.kind] || {})[w.value]) { node._fxNote = "pick one of your 'my: ...' presets to delete it"; draw(node); return; }
    if (!window.confirm("Delete your preset '" + w.value + "'?")) return;
    const j = await fetchJSON("/pls/fx/presets", { kind: K.kind, action: "delete", name: w.value });
    setUser(K.kind, j.presets);
    allFxNodes().forEach(syncPresetOptions);
    w.value = P_CUSTOM;
    applyPreset(node);
    schedule(node);
}

// ---------------------------------------------------------------- geometry (pure, guard-driven)

export function fitRect(iw, ih, cw, ch) {
    if (iw <= 0 || ih <= 0 || cw <= 0 || ch <= 0) return { x: 0, y: 0, w: 0, h: 0 };
    const s = Math.min(cw / iw, ch / ih);
    const w = Math.max(1, Math.floor(iw * s)), h = Math.max(1, Math.floor(ih * s));
    return { x: Math.floor((cw - w) / 2), y: Math.floor((ch - h) / 2), w, h };
}

export function paneHeight(iw, ih, nodeW) {
    const ar = (iw > 0 && ih > 0) ? iw / ih : 1;
    const innerW = Math.max(50, nodeW - 2 * PANE_PAD);
    let hh = Math.round(innerW / ar) + HEADER_H + 2 * PANE_PAD;
    if (hh < PREVIEW_MIN_H) hh = PREVIEW_MIN_H;
    if (hh > PREVIEW_MAX_H) hh = PREVIEW_MAX_H;
    return hh;
}

const imgW = (img) => img.naturalWidth || img.width || 0;
const imgH = (img) => img.naturalHeight || img.height || 0;
const clampFrac = (f) => (Number.isFinite(f) ? Math.min(0.98, Math.max(0.02, f)) : 0.5);

function viewURL(item) {
    const p = new URLSearchParams({ filename: item.filename || "", subfolder: item.subfolder || "", type: item.type || "temp" });
    return `/view?${p.toString()}&r=${Date.now()}`;
}

// ---------------------------------------------------------------- the preview

/** The palette the preview uses: resolved here when it can be, else the last run's. -> [rows, note] */
export function previewPalette(node, st) {
    const local = C.localPalette(st);
    if (local) return [local[0], null];
    const item = node._fxItem;
    if (item && item.palette) return [C.parseHex(item.palette), "palette from the last run (" + (item.palette_label || "run") + ")"];
    return [C.parseHex(C.HARDWARE["mono (black / white)"]), "palette: run once"];
}

// v1612: FX Film with a measured profile ("profile: ..." in defect_bank): the server draws the first 121 frames
// of the profile (the run's seed and settings, the pane's size) as one sheet; the pane lays the light marks on
// by screen and the dark ones by multiply, defects x wear_strength strong -- what the run lays on its picture.
const PROFILE_PREFIX = "profile: ";
const PROFILE_WIDGETS = ["defect_bank", "defects", "wear_strength", "clip_lines", "clip_scuffs", "clip_dust",
    "wear_frequency", "clip_line_width", "profile_lines", "profile_scratches", "profile_specks_light",
    "profile_specks_dark", "profile_mix", "damage", "defect_size", "wear_blend"];
const PROFILE_PROP = "ph_fx_profile_preview";   // the pane's on/off for the profile preview (on by default)
const profilePreviewOn = (node) => !(node.properties && node.properties[PROFILE_PROP] === false);
export function profileOf(node) {
    const K = kindOf(node);
    if (!K || K.kind !== "film") return null;
    const v = (n, d) => { const w = W(node, n); return w ? w.value : d; };
    const bank = String(v("defect_bank", ""));
    if (!profilePreviewOn(node)) return null;
    const R = recipeSource(node);
    if (R) {                                                  // v1629
        const damage = Number(v("damage", 1)) * (R.dmg === undefined ? 1 : R.dmg);
        if (!(damage > 0) || (!R.name && R.picks == null)) return null;   // v1637: empty picks = the starter mix
        return Object.assign({ recipe: true, amount: 1, seed: Number(v("pattern_seed", 0)) | 0, damage, loop: Number(v("loop_frames", 0)) | 0, gate: Number(v("gate", 0)) || 0,
                               size: Number(v("defect_size", 1)), lw: Number(v("clip_line_width", 1)), blend: String(v("wear_blend", "")), vary: R.cvary || C.varyOf(node) || undefined, vary_base: R.cvary ? 0 : Number(v("pattern_seed", 0)) | 0 }, R);
    }
    if (!bank.startsWith(PROFILE_PREFIX)) return null;
    const amount = (Number(v("defects", 0)) || 0) * (Number(v("wear_strength", 1)) || 0);
    if (amount <= 0) return null;
    return { name: bank.slice(PROFILE_PREFIX.length), amount, seed: Number(v("pattern_seed", 0)) | 0,
             lines: v("profile_lines", "auto"), scratches: v("profile_scratches", "auto"),
             specks_light: v("profile_specks_light", "auto"), specks_dark: v("profile_specks_dark", "auto"),
             mix: Number(v("profile_mix", 0.5)), wl: Number(v("clip_lines", 1)), ws: Number(v("clip_scuffs", 1)),
             wd: Number(v("clip_dust", 1)), freq: Number(v("wear_frequency", 1)), lw: Number(v("clip_line_width", 1)) };
}
function profileSheet(node, P, Wd, H) {
    if (P.recipe) {
        const body = JSON.stringify({ picks: P.picks, name: P.name, w: Wd, h: H, seed: P.seed, damage: P.damage, size: P.size, lw: P.lw, loop: P.loop, blend: P.blend, vary: P.vary, vary_base: P.vary_base });
        return sheetOf(node, body, () => api.fetchApi("/pls/fx/recipe_preview", { method: "POST", headers: { "Content-Type": "application/json" }, body }));
    }
    const q = new URLSearchParams({ name: P.name, w: Wd, h: H, seed: P.seed, lines: P.lines, scratches: P.scratches,
        specks_light: P.specks_light, specks_dark: P.specks_dark, mix: P.mix, wl: P.wl, ws: P.ws, wd: P.wd,
        freq: P.freq, lw: P.lw });
    const key = q.toString();
    return sheetOf(node, key, () => api.fetchApi("/pls/fx/profile_preview?" + key));
}
// v1677: a sheet drawn for another picture size must not be read (its cells lie elsewhere)
export const sheetFits = (sh, Wd, H) => !!(sh && sh.data && sh.sw === sh.cols * Wd && sh.data.length === sh.sw * Math.ceil(sh.frames / sh.cols) * H * 4 * (sh.extra ? 3 : 1));
// v1677: the recipe's pictures in 24 frames (v1663) -- the pane holds a picture and its marks as the run does
// (= ph_film_recipe.hold); the shutter's beat of a film shown on a wall stays the camera's frame (v1674)
export const cadenceOf = (E) => (E && typeof E.cadence === "number" && E.cadence > 0 && E.cadence < 24 ? E.cadence : 0);
export function heldFrame(frame, E) {
    const c = cadenceOf(E);
    return c ? Math.floor(Math.floor((frame | 0) * c / 24 + 1e-9) * 24 / c + 1e-9) : frame | 0;
}
function sheetOf(node, key, get) {
    const cur = node._fxProf;
    if (cur && cur.key === key) return cur;
    node._fxProf = { key, loading: true, old: cur && (cur.data ? cur : cur.old) || null };   // v1677: the sheet before stays on the pane until the new one is there
    get().then(async (r) => {
        if (!r.ok) { let e = "HTTP " + r.status; try { e = (await r.json()).error || e; } catch (x) { /* keep */ } throw new Error(e); }
        const cols = Number(r.headers.get("X-PLS-Columns")) || 11, frames = Number(r.headers.get("X-PLS-Frames")) || 121;
        let extra = null;                                     // v1655: light leaks, the frame window, slips of a film made fresh
        try { extra = JSON.parse(r.headers.get("X-PLS-Extra") || "null"); } catch (x) { extra = null; }
        const bmp = await createImageBitmap(await r.blob());
        const cv = document.createElement("canvas");
        cv.width = bmp.width; cv.height = bmp.height;
        const g = cv.getContext("2d");
        g.drawImage(bmp, 0, 0);
        if (node._fxProf && node._fxProf.key === key)
            node._fxProf = { key, data: g.getImageData(0, 0, cv.width, cv.height).data, sw: cv.width, cols, frames, extra };
    }).catch((e) => { if (node._fxProf && node._fxProf.key === key) node._fxProf = { key, error: String(e.message || e) }; })
      .finally(() => { syncFrameSlider(node); schedule(node); });
    return node._fxProf;
}
// v1655: after the marks, as the run lays them -- the light leaks, the picture slipping in the window, the window
// (nodes/ph_film_recipe.py preview_png extra; the colour "auto" decided on the frame as ph_film_leak.tone_of does)
export function layAfter(px, sh, P, f, Wd, H, shot = f) {
    const E = sh.extra;
    if (!E) return [];
    const said = [], rows = Math.ceil(sh.frames / sh.cols);
    const ox = (f % sh.cols) * Wd, oy = (Math.floor(f / sh.cols) + rows) * H;
    if (E.leak) {
        let tone = E.tone, col = E.film === "colour";      // v1662: the recipe's film, or by the picture
        if (E.film !== "colour" && E.film !== "black and white") {
            let sum = 0, cnt = 0;
            for (let y = 0; y < H; y += 4) for (let x = 0; x < Wd; x += 4) {
                const i = (y * Wd + x) * 4, a = px[i], b = px[i + 1], c = px[i + 2];
                sum += (Math.max(a, b, c) - Math.min(a, b, c)) / 255; cnt++;
            }
            col = sum / Math.max(cnt, 1) >= E.grey;
        }
        if (!E.tones[tone] && !(E.ramps && E.ramps[tone])) tone = col ? (E.on_colour || "warm") : "white";
        const oyl = oy + (col && E.ramps ? rows * H : 0);    // colour film: the third sheet (flashes, glow)
        const one = E.one_colour && E.stand && E.stand[tone];   // v1667: a standing glow has one colour (the tone's at its peak)
        const t = one || E.tones[tone] || [1, 1, 1], R = one ? null : E.ramps && E.ramps[tone];   // v1662: a run of colours against the strength
        let on = false;
        for (let y = 0; y < H; y++) {
            let j = ((oyl + y) * sh.sw + ox) * 4, i = y * Wd * 4;
            for (let x = 0; x < Wd; x++, i += 4, j += 4) {
                const a = sh.data[j] / 255;
                if (a === 0) continue;
                on = true;
                let u = t;
                if (R) { const p = a * (R.length - 1), k = Math.min(R.length - 2, Math.floor(p)), w = p - k; u = [0, 1, 2].map((c) => R[k][c] * (1 - w) + R[k + 1][c] * w); }
                for (let c = 0; c < 3; c++) px[i + c] = Math.floor((1 - (1 - px[i + c] / 255) * (1 - Math.min(1, a * u[c]))) * 255 + 0.5);
            }
        }
        if (on) said.push("light leak (" + tone + ")");
    }
    const s = E.slip && E.slip.length ? E.slip[f] : null;
    if (s !== null && s !== undefined) {
        const src = px.slice(), P2 = H * (1 + E.line), lt = E.line_tone * 255;
        for (let y = 0; y < H; y++) {
            const q = (((y + 0.5 + s * P2) % P2) + P2) % P2;
            let a = Math.min(Math.max(Math.min(H - q, q) + 0.5, 0), 1);
            if (q >= H) a = Math.min(Math.max(-Math.min(q - H, P2 - q) + 0.5, 0), 1);
            const r = Math.min(Math.max(Math.floor(q), 0), H - 1);
            for (let x = 0; x < Wd; x++) {
                const i = (y * Wd + x) * 4, k = (r * Wd + x) * 4;
                for (let c = 0; c < 3; c++) px[i + c] = Math.floor(src[k + c] * a + lt * (1 - a) + 0.5);
            }
        }
        said.push("the picture slips");
    }
    const SC = E.screen;                                    // v1673: shown on a wall (nodes/ph_film_screen.py): veil, beat, then the wall's light
    let scMean = 0;
    if (SC) {
        const bt = SC.beat[shot] === undefined ? 1 : SC.beat[shot], mu = SC.much;
        let sum = 0;
        const S = SC.spot;                                 // v1682: the lamp's light, brightest near its middle (ph_film_screen.spot)
        const lamp = (n) => { if (!S) return 1; const u = (n % Wd + 0.5) / Wd - S.cx, w = ((Math.floor(n / Wd) + 0.5) / H - S.cy) * S.a, q = 1 + S.k * (u * u + w * w); return 1 + mu * (S.norm / (q * q) - 1); };
        for (let i = 0; i < Wd * H * 4; i += 4) for (let c = 0, lp = lamp(i / 4); c < 3; c++) {
            const v = px[i + c] / 255 * lp, o = Math.min(Math.max((v + mu * ((SC.black[c] + v * (SC.white[c] - SC.black[c])) - v)) * bt, 0), 1);
            px[i + c] = Math.floor(o * 255 + 0.5); sum += o;
        }
        scMean = sum / (Wd * H * 3);
        said.push("shown on a wall");
    }
    const g = Math.min(Math.max(Number(P.gate) || 0, 0), 1);
    if (E.window && g >= 1 && E.fit && E.fit[f]) {            // v1696: a projected window -- the whole picture is laid into it (ph_film_gate.into)
        const [x0, y0, x1, y1] = [E.fit[f][0] * Wd, E.fit[f][1] * H, E.fit[f][2] * Wd, E.fit[f][3] * H], src = px.slice();
        const ix0 = Math.max(0, Math.floor(x0)), iy0 = Math.max(0, Math.floor(y0)), ix1 = Math.min(Wd, Math.ceil(x1)), iy1 = Math.min(H, Math.ceil(y1));
        for (let i = 0; i < px.length; i += 4) { px[i] = 0; px[i + 1] = 0; px[i + 2] = 0; }
        for (let y = iy0; y < iy1; y++) {
            const v = Math.min(Math.max((y + 0.5 - y0) * H / (y1 - y0) - 0.5, 0), H - 1), v0 = Math.floor(v), v1 = Math.min(v0 + 1, H - 1), fv = v - v0;
            for (let x = ix0; x < ix1; x++) {
                const u = Math.min(Math.max((x + 0.5 - x0) * Wd / (x1 - x0) - 0.5, 0), Wd - 1), u0 = Math.floor(u), u1 = Math.min(u0 + 1, Wd - 1), fu = u - u0;
                const a = (v0 * Wd + u0) * 4, b = (v0 * Wd + u1) * 4, c = (v1 * Wd + u0) * 4, d = (v1 * Wd + u1) * 4, o = (y * Wd + x) * 4;
                for (let k = 0; k < 3; k++) px[o + k] = Math.floor((src[a + k] * (1 - fu) + src[b + k] * fu) * (1 - fv) + (src[c + k] * (1 - fu) + src[d + k] * fu) * fv + 0.5);
            }
        }
    }
    if (E.window && g > 0) {
        for (let y = 0; y < H; y++) {
            let j = ((oy + y) * sh.sw + ox) * 4 + 1, i = y * Wd * 4;
            for (let x = 0; x < Wd; x++, i += 4, j += 4) {
                const m = 1 - g + g * sh.data[j] / 255, h = E.perf ? g * sh.data[j + 1] / 255 : 0;   // v1657: blue = the perforation
                if (SC && !E.perf) {                         // v1673: the wall around the picture takes the picture's light
                    const al = Math.min(Math.max((sh.data[j] / 255 - SC.tone) / Math.max(1 - SC.tone, 1e-4), 0), 1), st = g * (1 - al) * (SC.stray * scMean + SC.floor);
                    for (let c = 0; c < 3; c++) px[i + c] = Math.min(255, Math.floor((px[i + c] / 255 * m + st * SC.tint[c]) * 255 + 0.5));
                    continue;
                }
                if (m >= 1 && h === 0) continue;
                if (E.perf_add) { for (let c = 0; c < 3; c++) px[i + c] = Math.min(255, Math.floor(px[i + c] * m + h * 255 + 0.5)); continue; }   // v1669: green keeps, blue adds
                for (let c = 0; c < 3; c++) px[i + c] = Math.floor(px[i + c] * m * (1 - h) + h * E.perf * 255 + 0.5);
            }
        }
        said.push("frame window");
    } else if (E.window) said.push("frame window: gate 0");
    return said;
}
// v1663: is the picture colour film? -- the recipe's "film", or by the picture (as ph_film_leak.is_colour)
export function filmIsColour(px, E, Wd, H) {
    if (E.film === "colour") return true;
    if (E.film === "black and white") return false;
    let sum = 0, cnt = 0;
    for (let y = 0; y < H; y += 4) for (let x = 0; x < Wd; x += 4) {
        const i = (y * Wd + x) * 4;
        sum += (Math.max(px[i], px[i + 1], px[i + 2]) - Math.min(px[i], px[i + 1], px[i + 2])) / 255; cnt++;
    }
    return sum / Math.max(cnt, 1) >= E.grey;
}

function layProfile(px, sh, P, frame, Wd, H, shot) {
    const f = ((frame | 0) % sh.frames + sh.frames) % sh.frames;
    const ox = (f % sh.cols) * Wd, oy = Math.floor(f / sh.cols) * H, a = P.amount / 255;
    const E = sh.extra, T = E && E.light_tint ? (filmIsColour(px, E, Wd, H) ? E.light_tint : 0) : 0;   // v1663: light marks on colour film
    for (let y = 0; y < H; y++) {
        let j = ((oy + y) * sh.sw + ox) * 4, i = y * Wd * 4;
        for (let x = 0; x < Wd; x++, i += 4, j += 4) {
            const lt = Math.min(1, sh.data[j] * a), dk = Math.min(1, sh.data[j + 1] * a);
            if (lt === 0 && dk === 0) continue;
            const m = T ? Math.max(px[i], px[i + 1], px[i + 2]) : 0;
            for (let c = 0; c < 3; c++) {
                const v = px[i + c] / 255, u = m > 0 ? 1 - T * (1 - px[i + c] / m) : 1;
                px[i + c] = Math.floor((1 - (1 - v) * (1 - lt * u)) * (1 - dk) * 255 + 0.5);
            }
        }
    }
    return layAfter(px, sh, P, f, Wd, H, shot === undefined ? f : ((shot | 0) % sh.frames + sh.frames) % sh.frames);
}

/** How many frames the frame slider spans: the loop, else the tracks of the last run, else 24 (121 with a profile). */
export function frameSpan(node) {
    const st = settingsOf(node), item = node._fxItem || {};
    const n = st.loop_frames | 0;
    if (n > 0) return n;
    if (profileOf(node)) return 121;
    if (item.tracks && item.tracks.frames) return item.tracks.frames | 0;
    return 24;
}

// v1234: the preview renders in a module worker (web/js/ph_fx_worker.js) so a scrub never blocks the
// canvas; one job in flight per node, a scrub during the job is coalesced into the next one. If the
// worker cannot be created (an old frontend, a file: origin) the pane computes inline as before.
let _worker = null, _workerDead = false, _jobId = 0;
const _jobs = new Map();
function getWorker() {
    if (_worker || _workerDead) return _worker;
    try {
        _worker = new Worker(new URL("./ph_fx_worker.js", import.meta.url), { type: "module" });
        _worker.onmessage = (ev) => { const j = _jobs.get(ev.data.id); if (!j) return; _jobs.delete(ev.data.id); j(ev.data); };
        _worker.onerror = () => { _workerDead = true; _worker = null; for (const [, j] of _jobs) j({ error: "worker failed" }); _jobs.clear(); };
    } catch (e) { _workerDead = true; _worker = null; }
    return _worker;
}

function renderInline(K, rgb, H, Wd, st, rows, frame, item) {
    if (K.kind === "temporal") return C.temporalRender(rgb, H, Wd, st, frame);
    if (K.kind === "look") return C.lookRender(rgb, H, Wd, st, frame);
    if (K.kind === "glitch") return C.glitchRender(rgb, H, Wd, st, frame);
    if (K.kind === "screen") return C.screenRender(rgb, H, Wd, st, frame);
    if (K.kind === "film") return C.filmRender(rgb, H, Wd, st, frame);
    return C.render(rgb, H, Wd, st, rows, frame, item.tile ? Float64Array.from(item.tile) : null, item.tile_size | 0);
}

// v1238: the run shipped its mask (frame 0, preview size): the pane mixes the effect inside and the source
// outside, as the node does -- so the live preview and the run agree.
function mixMask(node, px, Wd, H) {
    const m = node._fxMaskData, src = node._fxSrcData;
    if (!m || !src || inSample(node) || m.width !== Wd || m.height !== H || src.width !== Wd || src.height !== H) return false;
    const md = m.data, sd = src.data;
    for (let i = 0; i < Wd * H; i++) { const a = md[i * 4] / 255; for (let c = 0; c < 3; c++) px[i * 4 + c] = Math.floor(sd[i * 4 + c] * (1 - a) + px[i * 4 + c] * a + 0.5); }
    return true;
}

function finish(node, px, ms, Wd, H, notes) {
    node._fxMs = ms;
    const P = profileOf(node);
    if (P) {
        const sh = profileSheet(node, P, Wd, H);
        const what = P.recipe ? "recipe" + (P.name ? " '" + P.name + "'" : "") : "profile '" + P.name + "'";
        const shot = node._fxFrame | 0;
        if (sh.data) { const more = layProfile(px, sh, P, heldFrame(shot, sh.extra), Wd, H, shot) || []; notes = notes.concat([what + " (" + sh.frames + " frames, as the run)"], more, cadenceOf(sh.extra) ? [cadenceOf(sh.extra) + " pictures in 24 frames"] : []); }
        else if (!sh.error && sh.old && sh.old.data && sheetFits(sh.old, Wd, H)) { layProfile(px, sh.old, P, heldFrame(shot, sh.old.extra), Wd, H, shot); notes = notes.concat([what + ": drawing the new frames ... (the ones before are shown)"]); }
        else notes = notes.concat([sh.error ? what.split(" ")[0] + " preview: " + sh.error : what + ": drawing the frames ..."]);
    }
    if (mixMask(node, px, Wd, H)) notes = notes.concat(["mask of the run (frame 0" + (node._fxItem && node._fxItem.mask_frames > 1 ? " of " + node._fxItem.mask_frames : "") + ")"]);
    const cv = node._fxOut || (node._fxOut = document.createElement("canvas"));
    cv.width = Wd; cv.height = H;
    cv.getContext("2d").putImageData(new ImageData(px, Wd, H), 0, 0);
    node._fxBadge = notes.join(" \u00B7 ");
    draw(node);
    if (node._fxAgain) { node._fxAgain = false; schedule(node); }
}

// v1236: before a run (or when toggled) the pane shows the built-in sample clip -- the same pixels
// ULSFXSampleClip renders -- so every field can be set and scrubbed before any picture is wired.
export const inSample = (node) => !!node._fxSample || !node._fxItem || !node._fxItem.filename;
const SAMPLE_PROP = "ph_fx_sample_clip";
// v1613: FX Film starts on a film picture, the rest on synthwave. v1685: on the quiet one that goes with its film --
// as the Film Monitor chooses: black and white film the grey one, any other recipe the coloured one; no recipe: grey
export const sampleKindOf = (node) => { const k = node.properties && node.properties[SAMPLE_PROP]; if (C.SAMPLE_KINDS.includes(k)) return k;
    if (!(kindOf(node) && kindOf(node).kind === "film")) return "synthwave";
    const f = filmNow(node); return f && f !== "black and white" ? C.WEAR_COLOUR : C.WEAR_BW; };
// v1686: the film is read from the wired Defect Bank's own recipe, not from the frames the server draws: the coloured
// picture stood grey until they came. v1687: a look carries its film (app.phFilmLooks: ph_defect_browser.js). A named recipe: from those frames, while new ones are drawn from the ones before.
function filmNow(node) {
    const R = recipeSource(node), p = node._fxProf, E = (p && p.extra) || (p && p.loading && p.old && p.old.extra);
    if (R && R.picks) { try { const r = JSON.parse(R.picks); if (r && !Array.isArray(r)) return String((((app && app.phFilmLooks) || {})[r.look] || r).film || "auto"); } catch (e) { /* the server's word below */ } }
    return E ? E.film || "auto" : "";
}
export function setSampleKind(node, kind) {
    if (!C.SAMPLE_KINDS.includes(kind)) return;
    node.properties = node.properties || {};
    node.properties[SAMPLE_PROP] = kind;
    if (node._fxClipSel && node._fxClipSel.value !== kind) node._fxClipSel.value = kind;
    if (inSample(node)) schedule(node);
}
function sampleSource(node, frame) {
    const n = frameSpan(node), H = C.SAMPLE_H, Wd = C.SAMPLE_W;
    const rgb = C.sampleFrameOf(frame, n, H, Wd, sampleKindOf(node));
    const cv = node._fxSampleCv || (node._fxSampleCv = document.createElement("canvas"));
    cv.width = Wd; cv.height = H;
    const px = new Uint8ClampedArray(H * Wd * 4);
    for (let i = 0; i < H * Wd; i++) { px[i * 4] = Math.floor(rgb[i * 3] * 255 + 0.5); px[i * 4 + 1] = Math.floor(rgb[i * 3 + 1] * 255 + 0.5); px[i * 4 + 2] = Math.floor(rgb[i * 3 + 2] * 255 + 0.5); px[i * 4 + 3] = 255; }
    cv.getContext("2d").putImageData(new ImageData(px, Wd, H), 0, 0);
    node._fxImg = cv;
    return { rgb, H, Wd };
}
function enterSample(node) {
    const K = kindOf(node);
    if (!K || !K.preview) { draw(node); return; }
    node._fxSample = true;
    node._fxNote = null;
    node._fxOut = null;
    syncFrameSlider(node);
    node._fxPrevH = paneHeight(C.SAMPLE_W, C.SAMPLE_H, node.size ? node.size[0] : 300);
    if (node.setSize && node.computeSize) node.setSize([node.size[0], node.computeSize()[1]]);
    syncCanvasSize(node);
    if (node._fxClipSel) node._fxClipSel.value = sampleKindOf(node);
    sampleSource(node, node._fxFrame | 0);
    draw(node);
    schedule(node);
    node.setDirtyCanvas?.(true, true);
}
export function toggleSample(node) {
    const item = node._fxItem;
    if (!item || !item.filename) { enterSample(node); return; }
    if (inSample(node)) { node._fxSample = false; load(node, item); } else enterSample(node);
}

function recompute(node) {
    const K = kindOf(node);
    if (!K || !K.preview) return;
    const sample = inSample(node);
    const src = sample ? null : node._fxSrcData;
    if (!sample && !src) return;
    if (node._fxBusy) { node._fxAgain = true; return; }
    const item = sample ? {} : (node._fxItem || {});
    let st = Object.assign({}, K.defaults, settingsOf(node));
    if (K.kind === "film" && (damageSource(node) === "profile" || damageSource(node) === "recipe")) { st.dust = 0; st.scratches = 0; }   // v1614: as the run
    const frame = heldFrame(node._fxFrame | 0, profileOf(node) && node._fxProf && (node._fxProf.extra || (node._fxProf.old && node._fxProf.old.extra)));   // v1677
    const notes = [];
    const vary = K.kind === "film" ? C.varyOf(node) : null;
    if (vary) notes.push("varied by seed " + vary[0]);
    if (item.tracks && item.tracks.tracks) { st = C.applyTracks(st, item.tracks, frame); notes.push("tracks of the last run: " + Object.keys(item.tracks.tracks).join(", ")); }
    if (vary) {                                              // v1691: as the run -- the node's own numbers at this seed
        const f = C.varyFactors(vary[0], Number(st.pattern_seed) || 0, vary[1]);
        for (const k in f) st[k] = Math.min(1, (Number(st[k]) || 0) * f[k]);
        st.vary = vary;
    }
    let H, Wd, rgb;
    if (sample) {
        const s = sampleSource(node, frame);
        H = s.H; Wd = s.Wd; rgb = s.rgb;
        notes.push("sample clip '" + sampleKindOf(node) + "'" + (node._fxItem && node._fxItem.filename ? " (Sample toggles back to the run)" : " -- a run swaps in your picture"));
    } else {
        H = src.height; Wd = src.width;
        rgb = new Float64Array(H * Wd * 3);
        const d = src.data;
        for (let i = 0; i < H * Wd; i++) { rgb[i * 3] = d[i * 4] / 255; rgb[i * 3 + 1] = d[i * 4 + 1] / 255; rgb[i * 3 + 2] = d[i * 4 + 2] / 255; }
    }
    let rows = null;
    if (K.kind === "dither") {
        const [pal, note] = previewPalette(node, st);
        const hasWired = !!(item.palette_label && String(item.palette_label).startsWith("wired"));
        rows = hasWired ? C.parseHex(item.palette) : pal;
        if (hasWired) notes.push("wired palette from the last run");
        else if (note) notes.push(note);
        if (C.algoKind(st.algorithm)[0] === "diffusion") notes.push("diffusion: the preview is an 8-bit proxy, the run is the truth");
    }
    const w = getWorker();
    if (w) {
        const id = ++_jobId;
        node._fxBusy = true;
        _jobs.set(id, (r) => {
            node._fxBusy = false;
            if (r.error) {
                if (_workerDead) { recompute(node); return; }   // the buffer went to the worker: rebuild and go inline
                node._fxNote = "preview failed: " + r.error; draw(node);
                return;
            }
            finish(node, r.px, r.ms, Wd, H, notes.concat(["worker"]));
        });
        w.postMessage({ id, kind: K.kind, rgb, H, W: Wd, st, pal: rows, frame, tile: item.tile || null, tileK: item.tile_size | 0 }, [rgb.buffer]);
        return;
    }
    const t0 = performance.now();
    let px;
    try { px = renderInline(K, rgb, H, Wd, st, rows, frame, item); } catch (e) { node._fxNote = "preview failed: " + e; draw(node); return; }
    finish(node, px, Math.round(performance.now() - t0), Wd, H, notes);
}

function schedule(node) {
    if (node._fxPending) return;
    node._fxPending = true;
    requestAnimationFrame(() => { node._fxPending = false; const k = kindOf(node)?.kind; if (k === "animate" || k === "audio") drawPlot(node); else recompute(node); });
}

function badge(ctx, x, y, text) {
    ctx.font = "10px sans-serif";
    ctx.textAlign = "left";
    const w = ctx.measureText(text).width + 8;
    ctx.fillStyle = "rgba(0,0,0,0.6)";
    ctx.fillRect(x, y, w, 14);
    ctx.fillStyle = "#ffb000";
    ctx.fillText(text, x + 4, y + 11);
}

function draw(node) {
    const cv = node._fxCanvas;
    if (!cv) return;
    syncCanvasSize(node);   // v1231: the pane sizes itself here too -- Nodes 2.0 never calls onDrawForeground
    const k = kindOf(node)?.kind;
    if (k === "animate" || k === "audio") { drawPlot(node); return; }
    const ctx = cv.getContext("2d");
    const cw = cv.width, ch = cv.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "#181818";
    ctx.fillRect(0, 0, cw, ch);
    const img = node._fxImg;
    if (!img) {
        ctx.fillStyle = "#888"; ctx.font = "12px sans-serif"; ctx.textAlign = "center";
        ctx.fillText(node._fxNote || "loading the sample clip", cw / 2, ch / 2);
        return;
    }
    const r = fitRect(imgW(img), imgH(img), cw, ch);
    ctx.imageSmoothingEnabled = false;
    if (node._fxShowOrig) { ctx.drawImage(img, r.x, r.y, r.w, r.h); badge(ctx, r.x + 6, r.y + 6, "source"); return; }
    const out = (node._fxOut && node._fxOut.width > 0) ? node._fxOut : img;
    ctx.drawImage(out, r.x, r.y, r.w, r.h);
    const frac = clampFrac(node._fxFrac);
    const splitX = r.x + Math.round(r.w * frac);
    ctx.save(); ctx.beginPath(); ctx.rect(r.x, r.y, splitX - r.x, r.h); ctx.clip();
    ctx.drawImage(img, r.x, r.y, r.w, r.h);
    ctx.restore();
    ctx.fillStyle = "#ff8c00"; ctx.fillRect(splitX - 1, r.y, 2, r.h);
    if (node._fxBadge) badge(ctx, r.x + 6, r.y + r.h - 20, node._fxBadge);
    if (node._fxMs != null) badge(ctx, r.x + r.w - 110, r.y + 6, "frame " + (node._fxFrame | 0) + " \u00b7 " + node._fxMs + " ms");
    if (node._fxNote) badge(ctx, r.x + 6, r.y + 6, node._fxNote);
}

/** Animate: the tracks as curves from the widgets; Audio Tracks: the curves the last run shipped. */
export function plotTracks(node) {
    if (kindOf(node)?.kind === "audio") {
        const item = node._fxItem || {};
        return { frames: (item.frames | 0) || 1, tracks: item.tracks || {} };
    }
    const st = settingsOf(node);
    const n = Math.max((st.frames | 0) || ((node._fxItem || {}).frames | 0) || 1, 1);
    const slots = [1, 2, 3, 4].map((i) => [st["track" + i + "_param"], st["track" + i + "_from"], st["track" + i + "_to"], st["track" + i + "_ease"]]);
    const tr = C.makeTracks(n, slots);
    return { frames: n, tracks: tr.tracks };
}

const PLOT_COLOURS = ["#ff8c00", "#4fc3f7", "#aed581", "#f06292"];
function drawPlot(node) {
    const cv = node._fxCanvas;
    if (!cv) return;
    syncCanvasSize(node);
    const ctx = cv.getContext("2d"), cw = cv.width, ch = cv.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "#181818"; ctx.fillRect(0, 0, cw, ch);
    const p = plotTracks(node), names = Object.keys(p.tracks);
    ctx.strokeStyle = "#333"; ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) { const y = 10 + (ch - 20) * k / 4; ctx.beginPath(); ctx.moveTo(8, y); ctx.lineTo(cw - 8, y); ctx.stroke(); }
    if (!names.length) { ctx.fillStyle = "#888"; ctx.font = "12px sans-serif"; ctx.textAlign = "center"; ctx.fillText(kindOf(node)?.kind === "audio" ? "run once -- the sound's tracks show here" : "pick a field in track1_param -- the curves show here", cw / 2, ch / 2); return; }
    names.forEach((name, i) => {
        const v = p.tracks[name], lo = Math.min(...v), hi = Math.max(...v), span = hi - lo || 1;
        ctx.strokeStyle = PLOT_COLOURS[i % 4]; ctx.lineWidth = 2; ctx.beginPath();
        v.forEach((val, t) => { const x = 8 + (cw - 16) * (p.frames > 1 ? t / (p.frames - 1) : 0), y = ch - 10 - (ch - 20) * (val - lo) / span; if (t) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
        ctx.stroke();
        ctx.fillStyle = PLOT_COLOURS[i % 4]; ctx.font = "10px sans-serif"; ctx.textAlign = "left";
        ctx.fillText(name + "  " + v[0].toFixed(2) + " \u2192 " + v[v.length - 1].toFixed(2), 10, 14 + i * 12);
    });
    ctx.fillStyle = "#888"; ctx.font = "10px sans-serif"; ctx.textAlign = "right"; ctx.fillText(p.frames + " frames", cw - 10, ch - 4);
}

function syncCanvasSize(node) {
    const cv = node._fxCanvas;
    if (!cv) return;
    const bw = Math.max(50, Math.floor(cv.clientWidth || 0)), bh = Math.max(50, Math.floor(cv.clientHeight || 0));
    if (bw && bh && (cv.width !== bw || cv.height !== bh)) { cv.width = bw; cv.height = bh; }
}

function syncFrameSlider(node) {
    const s = node._fxSlider;
    if (!s) return;
    const span = frameSpan(node);
    s.max = String(Math.max(span - 1, 0));
    if ((node._fxFrame | 0) > span - 1) { node._fxFrame = 0; s.value = "0"; }
    if (node._fxFrameLabel) node._fxFrameLabel.textContent = "frame " + (node._fxFrame | 0) + " / " + span;
}

// v1677: the picture FX Film's pane works on -- at most SHEET_EDGE px (the server draws a recipe's sheet up to that
// size; a larger picture read the sheet's cells at the wrong place). Other FX nodes keep the run's preview size.
export const SHEET_EDGE = 640;
export function paneSize(K, w, h) {
    const m = Math.max(w, h);
    if (!K || K.kind !== "film" || m <= SHEET_EDGE) return [w, h];
    return [Math.max(1, Math.round(w * SHEET_EDGE / m)), Math.max(1, Math.round(h * SHEET_EDGE / m))];
}
function load(node, item) {
    const K = kindOf(node);
    if (K && (K.kind === "animate" || K.kind === "audio")) { node._fxItem = item; drawPlot(node); return; }
    if (!item || !item.filename) {
        node._fxNote = item && item.error ? "preview unavailable: " + item.error : null;
        enterSample(node);
        return;
    }
    node._fxItem = item;
    node._fxSample = false;
    node._fxMaskData = null;
    if (item.mask && item.mask.filename) {
        const mi = new Image();
        mi.onload = () => {
            try {
                const mc = document.createElement("canvas");
                const fit = paneSize(K, mi.naturalWidth, mi.naturalHeight);
                mc.width = fit[0]; mc.height = fit[1];
                const mctx = mc.getContext("2d");
                mctx.drawImage(mi, 0, 0, mc.width, mc.height);
                node._fxMaskData = mctx.getImageData(0, 0, mc.width, mc.height);
                schedule(node);
            } catch (e) { node._fxMaskData = null; }
        };
        mi.src = viewURL(item.mask);
    }
    syncFrameSlider(node);
    const img = new Image();
    img.onload = () => {
        node._fxImg = img;
        node._fxNote = null;
        try {
            const sc = document.createElement("canvas");
            const fit = paneSize(K, img.naturalWidth, img.naturalHeight);
            sc.width = fit[0]; sc.height = fit[1];
            const sctx = sc.getContext("2d");
            sctx.drawImage(img, 0, 0, sc.width, sc.height);
            node._fxSrcData = sctx.getImageData(0, 0, sc.width, sc.height);
        } catch (e) { node._fxSrcData = null; }
        node._fxOut = null;
        node._fxPrevH = paneHeight(img.naturalWidth, img.naturalHeight, node.size ? node.size[0] : 300);
        node.setSize([node.size[0], node.computeSize()[1]]);   // width preserved (v629 lesson)
        syncCanvasSize(node);
        draw(node);
        schedule(node);
        node.setDirtyCanvas(true, true);
    };
    img.onerror = () => { node._fxNote = "preview expired -- run once to refresh"; enterSample(node); };
    img.src = viewURL(item);
}

function restore(node) {
    const item = node.properties && node.properties[PROP_KEY];
    if (item) load(node, item); else enterSample(node);
}

// ---------------------------------------------------------------- the nodes

function buildPane(node, K) {
    const box = document.createElement("div");
    box.style.cssText = "display:flex;flex-direction:column;width:100%;height:100%;" + `padding:${PANE_PAD}px;box-sizing:border-box;gap:4px;`;
    const header = document.createElement("div");
    header.style.cssText = "display:flex;align-items:center;gap:8px;flex:0 0 auto;flex-wrap:wrap;";
    const mk = (text, title) => {
        const b = document.createElement("button");
        b.textContent = text; b.title = title;
        b.style.cssText = "font-size:11px;padding:1px 10px;background:linear-gradient(#34476a,#2a3a57);color:#ff8c00;" +
            "border:1px solid #4d6898;border-radius:4px;cursor:pointer;white-space:nowrap;flex:0 0 auto;";
        return b;
    };
    const tips = document.createElement("div");
    tips.style.cssText = "width:100%;font-size:10px;color:#888;line-height:1.35;flex:0 0 auto;";
    const t1 = document.createElement("div");
    t1.textContent = "\u{1F6C8} Click-drag a value: scrubs it live. Click once: type it.";
    tips.appendChild(t1);
    const cv = document.createElement("canvas");
    cv.style.cssText = "flex:1 1 auto;width:100%;min-height:60px;border-radius:4px;touch-action:none;cursor:ew-resize;";

    if (K.preview) {
        const abBtn = mk("A/B", "hold to show the source");
        const saveBtn = mk("Save preset", "store the current settings as your own preset (my: ...), kept in ComfyUI's user folder");
        const delBtn = mk("Delete", "delete the selected 'my: ...' preset");
        const smpBtn = mk("Sample", "toggle between the built-in sample clip and the last run's picture");
        const clipSel = document.createElement("select");
        clipSel.title = "which sample clip the pane shows before a run (the same ones FX Sample Clip renders). FX Film starts on the quiet film test picture, black and white or colour as the recipe says";
        clipSel.style.cssText = "font-size:11px;padding:1px 4px;background:#1e2636;color:#ff8c00;border:1px solid #4d6898;border-radius:4px;flex:0 0 auto;";
        for (const k of C.SAMPLE_KINDS) { const o = document.createElement("option"); o.value = k; o.textContent = k; clipSel.appendChild(o); }
        clipSel.addEventListener("change", (ev) => { setSampleKind(node, clipSel.value); ev.stopPropagation(); });
        clipSel.addEventListener("pointerdown", (ev) => ev.stopPropagation());
        node._fxClipSel = clipSel;
        header.appendChild(abBtn); header.appendChild(smpBtn); header.appendChild(clipSel); header.appendChild(saveBtn); header.appendChild(delBtn);
        smpBtn.addEventListener("click", (ev) => { toggleSample(node); ev.preventDefault(); ev.stopPropagation(); });
        const frameWrap = document.createElement("div");
        frameWrap.style.cssText = "display:flex;align-items:center;gap:6px;flex:1 1 120px;min-width:120px;";
        const slider = document.createElement("input");
        slider.type = "range"; slider.min = "0"; slider.max = "23"; slider.value = "0"; slider.step = "1";
        slider.title = "scrub the time: loop_frames, time_mode and the tracks of the last run";
        slider.style.cssText = "flex:1 1 auto;min-width:60px;accent-color:#ff8c00;";
        const label = document.createElement("span");
        label.style.cssText = "font-size:10px;color:#aaa;white-space:nowrap;";
        label.textContent = "frame 0 / 24";
        frameWrap.appendChild(slider); frameWrap.appendChild(label);
        header.appendChild(frameWrap);
        node._fxSlider = slider; node._fxFrameLabel = label;
        if (K.kind === "film") {                         // v1612: plays the frames (the profile's 121 at 24 fps)
            const playBtn = mk("\u25B6", "play the frames at 24 fps / stop");
            frameWrap.insertBefore(playBtn, slider);
            const profBtn = mk("Profile", "with a 'profile: ...' or a 'recipe: ...' in defect_bank, or a Defect Bank's browser on bank: show its damage in the pane (121 frames, " +
                "drawn by the server as the run draws them) -- off: the pane shows the synthetic stages only");
            const paint = () => { const on = profilePreviewOn(node); profBtn.style.opacity = on ? "1" : "0.45"; profBtn.textContent = damageSource(node) === "recipe" ? (on ? "Recipe: on" : "Recipe: off") : (on ? "Profile: on" : "Profile: off"); };
            node._fxPaintProf = paint;
            paint();
            header.insertBefore(profBtn, frameWrap);
            profBtn.addEventListener("click", (ev) => {
                node.properties = node.properties || {};
                node.properties[PROFILE_PROP] = !profilePreviewOn(node);
                paint(); syncFrameSlider(node); schedule(node);
                ev.preventDefault(); ev.stopPropagation();
            });
            playBtn.addEventListener("click", (ev) => {
                if (node._fxPlay) { clearInterval(node._fxPlay); node._fxPlay = null; playBtn.textContent = "\u25B6"; }
                else {
                    playBtn.textContent = "\u25A0";
                    node._fxPlay = setInterval(() => {
                        if (!node.graph) { clearInterval(node._fxPlay); node._fxPlay = null; return; }
                        if (node._fxBusy) return;
                        node._fxFrame = ((node._fxFrame | 0) + 1) % Math.max(1, frameSpan(node));
                        slider.value = String(node._fxFrame); syncFrameSlider(node); schedule(node);
                    }, 1000 / 24);
                }
                ev.preventDefault(); ev.stopPropagation();
            });
        }
        slider.addEventListener("input", (ev) => { node._fxFrame = Number(slider.value) | 0; syncFrameSlider(node); schedule(node); ev.stopPropagation(); });
        slider.addEventListener("pointerdown", (ev) => ev.stopPropagation());
        const t2 = document.createElement("div");
        t2.textContent = "Before a run the pane shows the sample clip; a run swaps in your picture (Sample toggles back). Drag the divider \u00b7 hold A/B for the source \u00b7 the slider scrubs the frame \u00b7 a preset greys the fields, 'custom' frees them.";
        tips.appendChild(t2);

        saveBtn.addEventListener("click", (ev) => {
            const done = (v) => { if (v && String(v).trim()) savePreset(node, String(v).trim()).catch((x) => { node._fxNote = "preset not saved: " + x; draw(node); }); };
            if (app.canvas && typeof app.canvas.prompt === "function") app.canvas.prompt("Name for your preset (it appears as 'my: name')", "", done, ev);
            else done(window.prompt("Name for your preset (it appears as 'my: name')", ""));
            ev.preventDefault(); ev.stopPropagation();
        });
        delBtn.addEventListener("click", (ev) => { deletePreset(node).catch((x) => { node._fxNote = "not deleted: " + x; draw(node); }); ev.preventDefault(); ev.stopPropagation(); });

        let dragging = false;
        const fracFromEvent = (ev) => {
            const rect = cv.getBoundingClientRect();
            const img = node._fxImg;
            if (!img) return node._fxFrac;
            const r = fitRect(imgW(img), imgH(img), cv.width, cv.height);
            if (r.w <= 0) return node._fxFrac;
            const x = (ev.clientX - rect.left) * (cv.width / rect.width);
            return clampFrac((x - r.x) / r.w);
        };
        cv.addEventListener("pointerdown", (ev) => { dragging = true; node._fxFrac = fracFromEvent(ev); try { cv.setPointerCapture(ev.pointerId); } catch (e) { /* no capture */ } draw(node); ev.preventDefault(); ev.stopPropagation(); });
        cv.addEventListener("pointermove", (ev) => { if (!dragging) return; node._fxFrac = fracFromEvent(ev); draw(node); });
        const up = (ev) => { if (!dragging) return; dragging = false; try { cv.releasePointerCapture(ev.pointerId); } catch (e) { /* released */ } };
        cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
        abBtn.addEventListener("pointerdown", (ev) => { node._fxShowOrig = true; try { abBtn.setPointerCapture(ev.pointerId); } catch (e) { /* no capture */ } draw(node); ev.preventDefault(); ev.stopPropagation(); });
        const abUp = (ev) => { if (!node._fxShowOrig) return; node._fxShowOrig = false; try { abBtn.releasePointerCapture(ev.pointerId); } catch (e) { /* released */ } draw(node); };
        abBtn.addEventListener("pointerup", abUp); abBtn.addEventListener("pointercancel", abUp);
    } else {
        const t2 = document.createElement("div");
        t2.textContent = K.kind === "audio" ? "After a run the curves show what the sound drives, frame by frame; wire 'tracks' into any FX node." : "The curves show each track from its 'from' to its 'to' over the frames; wire 'tracks' into FX Dither or FX Temporal.";
        tips.appendChild(t2);
        cv.style.cursor = "default";
    }
    box.appendChild(header); box.appendChild(tips); box.appendChild(cv);
    node._fxCanvas = cv;
    return box;
}

app.registerExtension({
    name: "polyhedron.fx",
    async setup() {
        await loadUser();
        // v1629: the Defect Bank's browser says when its selection or its numbers change
        window.addEventListener("pls-defect-recipe", () => {
            for (const n of app.graph?._nodes || []) if (n._fxType === "ULSFXFilm") { try { syncSource(n); syncFrameSlider(n); schedule(n); } catch (e) { /* view only */ } }
        });
        // v1691: the seed that varies the film may sit in another node -- look whether it moved
        setInterval(() => {
            for (const n of app.graph?._nodes || []) if (n._fxType === "ULSFXFilm") {
                try {
                    const now = String(C.varyOf(n) || "") + "|" + JSON.stringify(recipeSource(n) || "");
                    if (now === n._fxVary) continue;
                    const first = n._fxVary === undefined;
                    n._fxVary = now;
                    syncSource(n);
                    if (!first) { syncFrameSlider(n); schedule(n); }
                } catch (e) { /* view only */ }
            }
        }, 400);
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        const K = KINDS[nodeData?.name];
        if (!K) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            const node = this;
            node._fxType = nodeData.name;
            node._fxImg = null; node._fxNote = null; node._fxFrac = 0.5; node._fxShowOrig = false;
            node._fxPrevH = K.preview ? PREVIEW_DEF_H : PLOT_H; node._fxSrcData = null; node._fxOut = null; node._fxPending = false;
            node._fxItem = null; node._fxBadge = null; node._fxMs = null; node._fxFrame = 0; node._fxSample = false; node._fxSampleCv = null; node._fxMaskData = null;
            const box = buildPane(node, K);

            for (const f of K.fields.concat(K.extra || [], K.presets ? ["preset"] : [], K.kind === "film" ? PROFILE_WIDGETS : [])) {
                const w = W(node, f);
                if (!w) continue;
                const prev = w.callback;
                w.callback = function () {
                    const ret = prev ? prev.apply(this, arguments) : undefined;
                    try { if (f === "preset" || f === "defect_bank") { applyPreset(node); syncSource(node); } node._fxNote = null; syncFrameSlider(node); schedule(node); } catch (e) { /* view only */ }
                    return ret;
                };
            }
            const pw = node.addDOMWidget("ph_fx_preview", "div", box, { serialize: false, hideOnZoom: false });
            if (pw) { pw.serialize = false; pw.computeSize = (width) => [width, node._fxPrevH]; }
            setTimeout(() => { syncPresetOptions(node); applyPreset(node); syncSource(node); syncCanvasSize(node); syncFrameSlider(node); restore(node); }, 0);
        };

        if (K.kind === "film") {                             // v1629: a recipe plugged in or out
            const onConnectionsChange = nodeType.prototype.onConnectionsChange;
            nodeType.prototype.onConnectionsChange = function () {
                const ret = onConnectionsChange?.apply(this, arguments);
                setTimeout(() => { try { syncSource(this); syncFrameSlider(this); schedule(this); } catch (e) { /* view only */ } }, 0);
                return ret;
            };
        }

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const item = message?.[UI_KEY]?.[0];
            if (!item) return;
            if (item.filename || item.kind === "animate" || item.kind === "audio") { this.properties = this.properties || {}; this.properties[PROP_KEY] = item; }
            load(this, item);
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            onConfigure?.apply(this, arguments);
            const node = this;
            setTimeout(() => { syncPresetOptions(node); applyPreset(node); syncSource(node); syncCanvasSize(node); syncFrameSlider(node); restore(node); }, 0);
        };

        const onDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            onDrawForeground?.apply(this, arguments);
            if (this.flags?.collapsed) return;
            const cv = this._fxCanvas;
            if (cv && (cv.width !== Math.floor(cv.clientWidth || 0) || cv.height !== Math.floor(cv.clientHeight || 0))) { syncCanvasSize(this); draw(this); }
        };
    },
});
