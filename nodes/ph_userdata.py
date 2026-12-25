# -*- coding: utf-8 -*-
"""Where the user's own files live (v1569).

The pack folder is replaced by every update, so nothing a user makes or adds may live there.
The pack only ships its defaults; the user's files live in ComfyUI's own folders:

  * LUTs (.cube)          -> ComfyUI/models/luts  (a model folder of its own: extra_model_paths.yaml may add
                             more, e.g. a depot on another drive; key "luts")
  * Filter presets (.json) -> ComfyUI/user/polyhedron/filter_presets
  * Grain profiles (.json) -> ComfyUI/user/polyhedron/grain_profiles (v1575, written by Grain Extract)
  * Grain plates (scans)   -> ComfyUI/models/film_grain (v1575; key "film_grain" in extra_model_paths.yaml)

Lists merge both sources, the user's file wins on the same name. Every name is reduced to a plain file name,
so nothing outside these folders can be reached. rescue_pack_files() copies files a user had put into the pack
folder (before v1569) out into the user folders once -- it never overwrites and never writes into the pack.
"""
import os
import shutil

PACK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK_LUT_DIR = os.path.join(PACK_ROOT, "luts")
PACK_PRESET_DIR = os.path.join(PACK_ROOT, "presets")
PACK_GRAIN_DIR = os.path.join(PACK_ROOT, "grain_profiles")   # v1621: measured film stocks shipped with the pack
SHIPPED = {"luts": {"README.txt", "identity_16.cube", "PH_HomeMovie_70s.cube"}, "presets": {"README.txt"}}   # v1675: the home movie LUT ships
LUT_FOLDER = "luts"
LUT_EXT = ".cube"
PRESET_EXT = ".json"


def _fp():
    try:
        import folder_paths
        return folder_paths
    except Exception:
        return None


def comfy_user_dir():
    """ComfyUI's user directory (survives pack updates); <ComfyUI>/user as the fallback."""
    fp = _fp()
    if fp is not None:
        fn = getattr(fp, "get_user_directory", None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
        return os.path.join(getattr(fp, "base_path", os.path.dirname(os.path.dirname(PACK_ROOT))), "user")
    return os.path.join(os.path.dirname(os.path.dirname(PACK_ROOT)), "user")


def user_root():
    return os.path.join(comfy_user_dir(), "polyhedron")


def models_lut_dir():
    fp = _fp()
    base = getattr(fp, "models_dir", None) if fp is not None else None
    if not base:
        base = os.path.join(os.path.dirname(os.path.dirname(PACK_ROOT)), "models")
    return os.path.join(base, LUT_FOLDER)


def register_lut_folder():
    """Make 'luts' a model folder of ComfyUI (models/luts first, extra_model_paths entries kept)."""
    fp = _fp()
    if fp is None:
        return
    try:
        fnp = fp.folder_names_and_paths
        own = models_lut_dir()
        if LUT_FOLDER not in fnp:
            fnp[LUT_FOLDER] = ([own], {LUT_EXT})
            return
        paths, exts = fnp[LUT_FOLDER]
        if own not in paths:
            paths.insert(0, own)
        try:
            exts.add(LUT_EXT)
        except AttributeError:
            fnp[LUT_FOLDER] = (paths, set(exts) | {LUT_EXT})
    except Exception as e:
        print("[PLS] LUT folder: could not register models/luts (%s) -- the pack's luts/ is still read" % e)


def lut_dirs():
    """The LUT folders in search order: models/luts (+ extra_model_paths), the pack's shipped luts/ last."""
    register_lut_folder()
    out = []
    fp = _fp()
    if fp is not None:
        try:
            out.extend(fp.get_folder_paths(LUT_FOLDER))
        except Exception:
            pass
    own = models_lut_dir()
    if own not in out:
        out.insert(0, own)
    out.append(PACK_LUT_DIR)
    return out


def filter_preset_dirs():
    return [os.path.join(user_root(), "filter_presets"), PACK_PRESET_DIR]


def filter_preset_save_dir():
    return filter_preset_dirs()[0]


def _names(dirs, ext):
    seen = {}
    for d in dirs:
        try:
            for n in os.listdir(d):
                if n.lower().endswith(ext) and os.path.isfile(os.path.join(d, n)) and n.lower() not in seen:
                    seen[n.lower()] = n
        except OSError:
            continue
    return sorted(seen.values(), key=lambda s: s.lower())


def _find(dirs, name, ext):
    name = os.path.basename(str(name or ""))
    if not name or not name.lower().endswith(ext):
        return None
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def lut_names():
    return _names(lut_dirs(), LUT_EXT)


def lut_path(name):
    """Full path of a LUT by its plain name (the user's copy first), None if there is none."""
    return _find(lut_dirs(), name, LUT_EXT)


def filter_preset_names():
    return _names(filter_preset_dirs(), PRESET_EXT)


def filter_preset_path(name):
    return _find(filter_preset_dirs(), name, PRESET_EXT)


def rescue_pack_files():
    """Copy files a user put into the pack's luts/ or presets/ (before v1569) into the user folders.
    Never overwrites, never deletes, never writes into the pack. Returns the copied names."""
    moved = []
    for src_dir, dst_dir, kind, ext in ((PACK_LUT_DIR, models_lut_dir(), "luts", LUT_EXT),
                                        (PACK_PRESET_DIR, filter_preset_save_dir(), "presets", PRESET_EXT)):
        try:
            names = [n for n in os.listdir(src_dir) if n.lower().endswith(ext) and n not in SHIPPED[kind]]
        except OSError:
            continue
        for n in names:
            dst = os.path.join(dst_dir, n)
            if os.path.exists(dst):
                continue
            try:
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(os.path.join(src_dir, n), dst)
                moved.append(n)
            except OSError as e:
                print("[PLS] could not copy %s out of the pack folder (%s)" % (n, e))
    if moved:
        print("[PLS] copied out of the pack folder (they would be lost with the next update): %s" % ", ".join(moved))
    return moved


# ------------------------------------------------------------------------------------------------ v1575 grain
GRAIN_FOLDER = "film_grain"
GRAIN_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def grain_profile_dirs():
    """The user's own profiles first (a same-named one wins), the pack's measured stocks after them (v1621)."""
    return [os.path.join(user_root(), "grain_profiles"), PACK_GRAIN_DIR]


def grain_profile_save_dir():
    return grain_profile_dirs()[0]


def grain_profile_names():
    """Profile names without .json (the dropdown entries)."""
    return [n[:-len(PRESET_EXT)] for n in _names(grain_profile_dirs(), PRESET_EXT)]


def grain_profile_path(name):
    n = os.path.basename(str(name or ""))
    if n and not n.lower().endswith(PRESET_EXT):
        n = n + PRESET_EXT
    return _find(grain_profile_dirs(), n, PRESET_EXT)


def models_grain_dir():
    return os.path.join(os.path.dirname(models_lut_dir()), GRAIN_FOLDER)


def register_grain_folder():
    """Make 'film_grain' a model folder of ComfyUI (models/film_grain first, extra_model_paths entries kept)."""
    fp = _fp()
    if fp is None:
        return
    try:
        fnp = fp.folder_names_and_paths
        own = models_grain_dir()
        if GRAIN_FOLDER not in fnp:
            fnp[GRAIN_FOLDER] = ([own], set(GRAIN_EXTS))
            return
        paths, exts = fnp[GRAIN_FOLDER]
        if own not in paths:
            paths.insert(0, own)
    except Exception as e:
        print("[PLS] grain folder: could not register models/film_grain (%s)" % e)


def film_grain_dirs():
    register_grain_folder()
    out = []
    fp = _fp()
    if fp is not None:
        try:
            out.extend(fp.get_folder_paths(GRAIN_FOLDER))
        except Exception:
            pass
    own = models_grain_dir()
    if own not in out:
        out.insert(0, own)
    return out


def film_grain_names():
    seen = {}
    for d in film_grain_dirs():
        try:
            for n in os.listdir(d):
                if os.path.splitext(n)[1].lower() in GRAIN_EXTS and os.path.isfile(os.path.join(d, n)):
                    seen.setdefault(n.lower(), n)
        except OSError:
            continue
    return sorted(seen.values(), key=lambda s: s.lower())


def film_grain_path(name):
    n = os.path.basename(str(name or ""))
    if not n or os.path.splitext(n)[1].lower() not in GRAIN_EXTS:
        return None
    for d in film_grain_dirs():
        p = os.path.join(d, n)
        if os.path.isfile(p):
            return p
    return None


# ------------------------------------------------------------------------------------------------ v1578 defect banks
def defect_bank_dir():
    return os.path.join(user_root(), "defect_banks")


def defect_profile_dir():
    """v1606: measured film-damage profiles (profile.json + report) -- numbers, not pictures."""
    return os.path.join(user_root(), "defect_profiles")


def defect_library_dir():
    """v1626: single film defects, one folder per set, one small JSON per defect (ph_film_pieces)."""
    return os.path.join(user_root(), "defects")


def defect_bank_names():
    d = defect_bank_dir()
    try:
        return sorted((n for n in os.listdir(d) if os.path.isfile(os.path.join(d, n, "bank.json"))), key=str.lower)
    except OSError:
        return []


def defect_profile_names():
    """v1611: measured profiles FX Film can play (folders with a profile.json)."""
    d = defect_profile_dir()
    try:
        return sorted((n for n in os.listdir(d) if os.path.isfile(os.path.join(d, n, "profile.json"))), key=str.lower)
    except OSError:
        return []


def defect_profile_path(name):
    n = os.path.basename(str(name or ""))
    p = os.path.join(defect_profile_dir(), n, "profile.json")
    return p if n and os.path.isfile(p) else None


def defect_bank_path(name):
    n = os.path.basename(str(name or ""))
    p = os.path.join(defect_bank_dir(), n)
    return p if n and os.path.isfile(os.path.join(p, "bank.json")) else None
