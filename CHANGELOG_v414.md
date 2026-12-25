# v414 (2026-12-25) - Templates: one copy of every setting

## Fixed
- **Templates**: four templates (`fox_film_bw`, `fox_film_home_movie`, `flf_sitdown`, `image_fox`) and the workflows inside
  the two fox film clips carried a second, partly outdated copy of their settings (`widgets_values_named`). ComfyUI reads
  that copy when *Comfy.Workflow.NamedValuesRestore* is switched on (off by default): the film group then loaded with other
  grain and wear than intended. The second copy is gone; every template loads the same settings either way.

## Guards
- tests/test_v414_template_values.py

## Baselines
- NODE_IDS / WIDGET_ORDER unchanged, renamed to v414.
