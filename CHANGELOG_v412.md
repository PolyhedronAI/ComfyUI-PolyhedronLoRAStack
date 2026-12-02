# v412 (2026-12-02) - Media Loader keeps a pick named in media_ref alone

## Fixed
- **Media Loader**: a workflow that names its picture only in the hidden `media_ref` value (written by a script,
  the API or another tool -- not saved from the node itself) loaded with nothing picked: the loader keeps its pick
  in the node's properties, wrote that empty pick back into `media_ref` and showed ComfyUI's input folder
  ("Workflow folder missing here"). Now an empty pick takes `media_ref`'s folder, file, kind (from the file name
  when missing) and a video's trim, and the grid opens in that folder. A node with its own pick, an empty, broken or
  'vanished' `media_ref` are left as they were.

## Guards
- tests/test_v1462_loader_adopt_ref.py (the method run in node; restore() adopts before it writes the mirror).

## Baselines
- NODE_IDS / WIDGET_ORDER unchanged, renamed to v412.
