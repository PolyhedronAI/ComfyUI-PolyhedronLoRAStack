# v413 (2026-12-25) - The film line: grain, dust, scratches and a projector

## New
- **Film Emulsion** and **Grain Extract**: the picture rebuilt from film grain; fourteen measured stocks, developments,
  halation, profiles from your own scans.
- **Defect Generator**, **Defect Bank**, **Film Composer**, **FX Film**: film damage made from numbers. Wear levels, nine
  looks, nine frame windows, light leaks, slips, a film thrown on a wall, a hair in the projector's gate.
- **A timeline** in the Film Composer: every mark on its track; move, remove, add, blocks, timing presets.
- **FX Sample Clip**: built-in test clips to set the line on before a run.
- **Models**: the model files of the workflow, what is missing, and where it comes from.
- **Snapshot**: the whole workflow as one sharp picture, the workflow inside.
- Two templates: `polyhedron_minimax_h3_fox_film_bw`, `polyhedron_minimax_h3_fox_film_home_movie`.
- LUT `PH_HomeMovie_70s`.

## Changed
- **Group Switch**: rows in the order of the group numbers; *Show* and *Hide* for hidden rows; tooltips.
- **Group Switch and Align** show their content under Nodes 2.0 (they were empty boxes).
- **Filter**: LUTs are also read from `models/luts`; your own looks are saved to `ComfyUI/user/polyhedron/filter_presets`,
  no longer into the pack folder. Looks saved in the pack folder are still listed.
- **Filter**: one field more at the end, `harmonize_reference` (what the harmonised part is matched to); saved workflows
  load as before.
- The shared modules are on the current internal state (Media Loader, Save, Sampler, Empty Latent, Filter).

## Documentation
- Handbook v413: Part XI *The film line*, Part XII *Canvas tools, H3 Image & the H3 helpers*.

## Baselines
- NODE_IDS: 61 (+ ULSFilmEmulsion, ULSGrainExtract, ULSDefectGenerator, ULSDefectBank, ULSFilmMonitor, ULSFXFilm,
  ULSFXSampleClip, ULSModels). None renamed, none removed. WIDGET_ORDER regenerated: the
  new nodes, and `harmonize_reference` appended to the Filter.
