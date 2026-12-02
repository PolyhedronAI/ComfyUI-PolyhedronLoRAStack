# v411 -- trigger words under Nodes 2.0 (GitHub #7); trigger_words without filename guesses (GitHub #6)

## LoRA Stack under Nodes 2.0: the trigger editor (issue #7)
- With Nodes 2.0 on, no trigger word could be typed: the row's preview badge (the R / K initial) opened the bare
  preview ("No preview ... Click to close"). The painted badge opens the card with the editable trigger field
  and "Save triggers". `web/js/uls_stack_dom.js` now opens the same card (shared from uls_node.js, not rebuilt)
  and repaints the panel when the card closes (the card can also change the row's group).
- How: click the badge left of the LoRA name, type the trigger, press "Save triggers". The trigger is stored in
  `<lora>.uls-meta.json` next to the file and is used by both renderers.

## trigger_words output (issue #6)
- With no trigger set, the output carried a guess from the file name ("refcontrol_v2_poses" gave "v2", other
  names a phrase or the whole title). Now the output takes a typed (.uls-meta.json), shipped (.txt) or header
  trigger, and from a name only a coined token -- letters, digits inside, letters (e.g. bla8me, cat8s, fo8g):
  such a spelling is deliberate and is the trigger. Other guesses stay visible in the Inspector (tagged name?),
  and the console names the file once and says where to type the trigger.

## Guards
- New test_v1453_trigger_editor_v2; amended test_v928 (the badge opens the shared card with the trigger editor).
- Baselines v411: WIDGET_ORDER unchanged, NODE_IDS unchanged (53).
