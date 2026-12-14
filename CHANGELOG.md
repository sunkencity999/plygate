# Changelog

## 0.2.0 (unreleased)

### Added
- **Design screen** (`plygate screen`): classical laminate theory in real
  units. Layup design rules cited to MIL-HDBK-17-3F and the NASA guideline
  review, first-ply failure by five criteria with a separate fiber margin,
  optional design strain cutoffs and strength knockdown, and Rayleigh-Ritz
  panel buckling under combined compression and shear with simply supported
  or clamped edges.
- **Validation suite** (`plygate validate`): 17 benchmarks, 169 published
  values from textbooks, NAFEMS and vendor verification cases, NASA reports
  and the NCAMP database. Fails if a checked value is outside tolerance.
- **Material library** (`plygate materials`): seven materials with source and
  statistical basis. Mean or typical values, not design allowables.
- **Batch and retrospective study** (`plygate batch`): screens a folder,
  writes HTML, CSV and JSON summaries, and tallies agreement with
  `known_outcome` entries (caught, missed, false alarm, correct pass, flagged).
- **HTML report**: every run writes a self-contained `report.html` beside the
  JSON.
- **Stability probe** for the drape preview: after the hold, the settled state
  is perturbed and must return. Recorded in the report.
- **Thin-plate range check**: buckling results are marked MARGINAL between
  span-to-thickness 20 and 50 and withheld below 20.
- Exit codes `4` (ERROR) and `5` (INVALID_CONFIG), separate from the verdicts.
- Documentation site generator (`scripts/build_site.py`): overview, tutorial,
  evidence and reference pages with charts drawn from the validation results.
- **Interactive playground** (`docs/playground.html`): the design screen
  recomputed in the browser as the layup, panel, edges and load change, with
  the verdict, margins, a stack diagram, the rule table, the equivalent YAML
  config and a shareable address. `scripts/site/plymath.js` is a JavaScript
  port of the notation parser, laminate theory, Tsai-Wu first-ply failure,
  the default rules and the Rayleigh-Ritz buckling solution. It screens one
  material and one limit load case with the default settings; the
  command-line tool remains the reference.
- **3D views**, drawn by a dependency-free WebGL viewer
  (`scripts/site/view3d.js`): the buckling mode shape in the playground, and
  the final mesh of each shipped drape run on the overview page, coloured by
  interlayer gap with an adjustable exaggeration of the ply separation.
- `scripts/pack_mesh.py` packs a drape run's final mesh into `mesh.json`
  (about 130 KB) for the 3D viewer; `scripts/run_demos.sh` calls it.
- A layup-notation box in the tutorial, and links from the tutorial and the
  README into the playground for each worked example.
- `install.ps1`, a Windows PowerShell installer that does what `install.sh`
  does, and a hand-started `platform-examples` workflow that installs with it
  and runs all eight examples on one platform, comparing each verdict with the
  committed run.
- Tests (302) and a CI workflow for Linux, macOS and Windows. The site tests
  run the JavaScript under Node.js against the Python tool on 22 screens and
  25 layup strings, load every config the page writes, and are skipped when
  Node.js is not installed.

### Fixed
- **macOS and native Windows**: `import plygate` crashed because the vendored
  solver imports `triton`, which exists only for Linux with CUDA. A stand-in
  module is now registered when it is missing (`plygate/_compat.py`).
- **Windows**: reports and summaries were written in the system code page, so
  the HTML report failed on the first non-Latin character (found by the first
  CI run). Every file is now read and written as UTF-8, and the command line
  switches a redirected output stream to UTF-8.
- **Machines with no OpenGL** (a Windows or Linux server with no display):
  the before/after pictures are drawn by VTK, which ends the whole process
  there instead of raising an error, so a drape run wrote its report and then
  died with a crash code in place of its verdict's exit code (found by the
  first full example run on Windows). The pictures are now drawn in a child
  process; when it fails the run says so, writes the report without pictures
  and exits normally. CI checks this on all three platforms.
- A drape hold in which the polish never iterated passed the energy and
  gap-growth checks by construction. The report now records that the hold was
  static, and the stability probe supplies the evidence.
- A FAIL from a learned-only run (`polish: none`) was reported as a property
  of the laminate. It now carries `attribution: solver_artifact_possible` and
  says to re-run with the polish.
- The drape envelope checked only the anisotropy ratio. It now also checks the
  absolute material scale against the one scale the experiments ran.
- Misspelled config keys were silently ignored and defaults used. Unknown keys
  are now errors with a suggestion.
- `metrics.jsonl` was appended to on a re-run into the same folder.
- Polish wall-clock time in the summary was computed incorrectly.
- Reports recorded an absolute checkpoint path from the machine that ran them.
  They now record the file name and its SHA-256.
- `install.sh` reported success after checking only `--help`. It now runs the
  benchmarks, a design screen and a small drape solve.
- `scripts/run_demos.sh` contained a home directory path and a GPU UUID.

### Changed
- The report file is `screening_report.json` (schema 2.0), not
  `certificate.json`, and `plygate/certificate.py` is `plygate/drape_report.py`.
  The word "certificate" is no longer used for PlyGate output anywhere.
- Reports carry a provenance block: tool version, source commit, config
  SHA-256, package versions, platform, timestamp and run id. The commit is
  marked `-dirty` only when tracked files under `plygate/` or `pyproject.toml`
  differ from it, so regenerating examples or the site does not mark a report.
- The drape preview is described as a research preview: normalized units, one
  validated scene, no physical validation.

### Not verified in this release
- The drape preview on an NVIDIA GPU (last run for 0.1).
- The drape preview on an NVIDIA GPU under Windows, and its before/after
  pictures on Windows: the Windows CI machine has no OpenGL. On CPU, all eight
  examples were run there (`platform-examples` workflow) and every verdict
  matches the reference runs; CI also runs the tests, the validation suite and
  a small drape solve on Windows, macOS and Linux.
- The interactive pages in Safari and Firefox. They were checked in Chrome,
  in light and dark themes and at a narrow width.
- Agreement with Joby validated FEA or test results. No such comparison has
  been made.
- The mechanics defaults (factor of safety, failure criterion, matrix-cracking
  severity, rule severities, thickness thresholds) have not been reviewed by a
  stress group.

## 0.1.0
- Drape preview on the NeDO learned solver with a quasi-static L-BFGS polish,
  an operating-envelope guard, and four demo configurations.
