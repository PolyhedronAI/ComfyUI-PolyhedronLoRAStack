# v415 (2026-12-26) - Save: every video preset carries the workflow

## Fixed
- **Save, `save_metadata`**: only "H.264 MP4 (delivery)" wrote the workflow and the prompt into the clip. The other
  presets (H.264 / H.265 "delivery, grain", both ProRes, FFV1, WebM, animated WebP) dropped them without a word, although
  the switch was on. They all carry them now, and the clip dropped on the canvas opens its workflow (MP4, MOV, WebM,
  WebP). A GIF cannot carry one, and ComfyUI opens none from an MKV: the console says so.
- `save_metadata` off: the file carries neither, in every preset. Picture and sound are the same with and without.

## Good to know
- A grain clip saved with the switch on now holds your prompt. Switch `save_metadata` off for a clip you publish
  without it.

## Guards
- tests/test_v1718_every_preset_carries_workflow.py

## Baselines
- NODE_IDS / WIDGET_ORDER unchanged, renamed to v415.
