# Changelog

## 0.3.0 (unreleased)

Eight additions that take the design screen from one flat panel with typed-in
loads to the panels of a part. Each one adds method choices taken from public
handbooks and reports; they are settings or documented assumptions, listed
under "Not verified" below and in the guides
(`docs/guide.html#review`).

### Added
- **Loads from the finite element model.** `loads_file:` reads a loads table
  (CSV, one row per panel and load case, in N/mm, lbf/in or N/m); `--loads`
  on `screen`, `batch` and `suggest` does the same from the command line, and
  `batch --all-panels` screens every config against every panel.
  `plygate f06-loads` reduces the shell element forces of a Nastran printed
  output file (CQUAD4/8/R, CTRIA3/6/R) to that table. The report ranks the
  load cases and names the one that governs each check.
- **Environmental conditions and basis values.** A material can carry one
  property set per condition (`conditions:`), each with its temperature and
  optional design strain cutoffs, and each load case names its condition. The
  built-in IM7/8552 has RTD, CTD and ETW sets from NCAMP NCP-RP-2009-028, and
  `IM7/8552-B-basis` has the published B-basis strengths.
- **Cure and thermal residual stress.** With expansion coefficients on the
  material and a `thermal:` section, the residual stress of cooling is added
  to every load case, and the laminate's expansion coefficients, the share of
  strength the residual stress uses and the warp of an unsymmetric stack are
  reported.
- **Sandwich panels** (`sandwich:`): faces at their true separation, panel
  buckling with the core's transverse shear flexibility, face wrinkling,
  intracell buckling, shear crimping and core shear (`qx`, `qy` on a load
  case). A core library of six honeycombs (`plygate cores`).
- **Stiffened panels** (`stiffened:`): blade, tee and hat stiffeners. Load
  share at uniform strain, panel buckling by a Rayleigh-Ritz model with
  discrete stiffeners, stiffener strength, wall buckling, crippling by the
  MIL-HDBK-17-3F preliminary-design curves, and Euler-Johnson column buckling
  of a stiffener with its skin.
- **`plygate suggest`**: searches for the lightest change to a failing layup
  that passes every check and rule (reorder, add, then remove plies), writes
  it as a config and screens it.
- **Layup exchange.** `plygate import-layup` writes configs from Nastran
  PCOMP, PCOMPG, MAT8 and MAT1 cards (small, large and free field,
  continuations, INCLUDE, `LAM = SYM`) or from a ply table saved as CSV;
  `plygate export-layup` writes a laminate as PCOMP and MAT8 cards or a ply
  table.
- **Zone-to-zone rules** (`plygate zones`, `kind: zones`): which plies end
  between neighbouring zones, checked against seven drop-off rules cited to
  MIL-HDBK-17-3F and the NASA guideline review (continuity, surface plies,
  adjacent drops, angle pairs, symmetry, Poisson mismatch, transition length),
  with a ply map in the report. Zones come from a config, a ply table with
  zone columns, or the PCOMP properties of a Nastran deck, where the mesh says
  which zones touch.
- **Validation**: 24 benchmarks, 313 values (was 17 and 169). New: cure
  residual stress (NASA RP-1351, Tsai and Hahn, a cross-ply worked example),
  cold-dry and hot-wet laminates and open-hole strength (NCAMP), buckling
  with transverse shear (Phan/Reddy), the Hexcel sandwich worked example, and
  stiffened-panel buckling under compression and shear against the finite
  element results of NASA TP-2215 (18 cases, −0.8% to +6.0%).
- Four more design-screen examples and two zone examples under `configs/`,
  with their reports under `examples/`.
- A "Guides" page on the site, one section per addition.
- Loads tables, ply tables, panel maps and configs are read in whatever
  encoding the file was saved in: UTF-8 with or without a byte order mark,
  UTF-16, or the Windows code page that Excel's plain "CSV" uses. Found by the
  Windows CI run, where a degree sign in an angle column was misread.
- Tests: 524 (was 302).

### Changed
- `plygate check` and `plygate batch` also run zones configs.
- The "not covered" list in a report now depends on what was screened:
  sandwich and stiffened panels add their own items.

### Not verified in this release
- **The new mechanics defaults have not been reviewed by a stress group**:
  the sandwich wrinkling coefficient (0.33 honeycomb, 0.5 foam) and
  intracell coefficient, the core shear interaction, the stiffened-panel model
  (no postbuckling, uniform-strain load share, simply supported stiffener
  walls, crippling on an estimated compression strength), the linear elastic
  residual stress with the cure temperature as stress-free, and the severities
  of the seven zone rules, including reading ply continuity as a rule.
- The stiffened-panel buckling model runs up to 6% above the NASA TP-2215
  finite element results for a thick blade. Sandwich and stiffened-panel
  checks are compared with published analyses, not with measured panel
  failures.
- The ply-table reader has not been run on files exported by CATIA or
  Fibersim (none were available). The Nastran readers have been run on
  excerpts of public pyNastran sample decks and output files, not on a
  production model.
- The built-in environmental and B-basis values are public NCAMP data for one
  material; fiber compression and shear B-basis values are estimates the
  report flags. The core values are typical handbook values. None are
  program allowables.
- Agreement with Joby validated FEA or test results. No such comparison has
  been made.
- Windows and Linux: the tests, the validation suite and a small drape solve
  pass in CI on both. The fourteen examples were run on macOS only; the eight
  0.2 examples are the ones that were run in full on Windows.
- The drape preview is unchanged from 0.2 and still has not been re-run on an
  NVIDIA GPU. The new site page was checked in Chrome only.

## 0.2.0 (2026-12-13)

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
