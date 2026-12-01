# v410 -- Media Loader upload fix; every public node on the current internal state

## Fix: an upload never destroys the file it copies (Media Loader)
A file dragged from ComfyUI's input folder and copied INTO the same folder gave an endless "Uploading..." ring and
came out cut off: the upload opened the target for writing, which emptied the very file the browser was still
reading. The failure paths could also delete an original of the same name.
- `nodes/ph_media_routes.py`: an upload streams into a private temp file next to the target and replaces it in one
  `os.replace` only when complete; byte-identical content already in place is left untouched; any failure removes
  only the temp file; failure cleanup removes only names the request newly created.
- `web/js/ph_media_loader.js`: the "Upload File" button shows the busy ring like a drop and always clears it; a
  failure is named in the note line; a drop names a real server error.
- New guard `tests/test_v1449_upload_same_file.py` (red against v409: the same-path case read 0 of 3158073 bytes).

## Media Loader
- A pick whose file vanished from disk is kept and named at run time ("the selected file vanished from disk: <path>
  -- put it back there or pick another picture") instead of "nothing selected"; a new pick clears it.

## Save
- `alpha_ground` (appended): transparent areas laid onto a colour -- a copy to look at, e.g. on white.
- GIF with more than 255 colours maps per colour, not per pixel (a 107-frame 1280 x 704 GIF hung in "write gif").
- GIF frame times keep the true clock: 24 fps is written 40, 40, 40, 50 ... ms (before: 40 ms flat = 25 fps).

## Control
- Control Fit: `at_the_end` "loop one walk cycle" -- the clip is searched for ONE walk cycle (contact to contact of
  the same leg) and only that is looped; a known contact can be given; cycle and contact are named in the info.
- Apply Control (appended): `control_lora`, `control_lora_strength` -- a control LoRA on the control model's layers.
- Control Map (appended): `animal_sticks`, `animal_resolution`; mode "animal pose": the 17 AP-10K points of real
  animals in real frames, the community's chain re-written in the pack (`nodes/ph_animal_pose.py`, see
  COMPATIBILITY.md; weights not shipped, models/ControlNetPreprocessor/animal_pose).
- The control core hands its patcher to ComfyUI's loader.

## MiniMax Reference
- The wired-field view follows the inputs that are really wired.

## Example workflows
- The seven H3 example workflows: layout only (room for the live previews), no setting changed.

## Public-own in this cut
- `nodes/ph_control.py`: the two readers Control Fit needs from the pixel family live inline (not public).
- `nodes/ph_save.py`: the optional `skeleton` input (BVH export) is left out -- nothing in this pack makes one.
- Guards taken from the internal tree with the public stamp scheme (vNNN = Major x 100 + Minor): v1398 (Media
  Loader part), v1418, v1420, v1421, v1445, v1446, v1449; amended: v1217 (no Semantic Bridge), v1246 / v1384
  (widgets appended after them), v1218, v1279, v881, v906 as internal.
- Baselines v410: WIDGET_ORDER gains only appended widgets (Apply Control 2, Control Map 2, Save 1); NODE_IDS
  unchanged (53).
