# PlyGate

**Website: [sunkencity999.github.io/plygate](https://sunkencity999.github.io/plygate/)**, with a live demo, the tutorial, the evidence and the reference.

PlyGate is a go/no-go pre-screen for composite laminate layups. You describe a
laminate in a short YAML file; PlyGate checks it against handbook design rules,
first-ply-failure margins and panel buckling, and returns **PASS**, **MARGINAL**
or **FAIL** with the numbers behind the verdict, before the design reaches the
validated-FEA analysts.

> **PlyGate output is never FAA certification evidence.** It is a triage step in
> front of the validated FEA tools and analyst workflows that produce that
> evidence. Every report it writes says so.

**[Try it in your browser](https://sunkencity999.github.io/plygate/playground.html)** ·
[Tutorial](https://sunkencity999.github.io/plygate/tutorial.html) ·
[Evidence](https://sunkencity999.github.io/plygate/evidence.html) ·
[Reference](https://sunkencity999.github.io/plygate/reference.html)

[![The playground: a live design screen with a 3D buckling mode](docs/assets/screenshots/playground.png)](https://sunkencity999.github.io/plygate/playground.html)

The playground runs the same screen in the browser: change the layup, the panel
or the load and the verdict, the margins and the 3D buckling shape follow.
The site is also in this repository; open `docs/index.html` locally.

## Three terms that get confused

- **FAA certification**: the aircraft being approved to fly. Owned by the
  regulator and the certification program. No software tool does it.
- **Validated FEA**: the qualified analysis tools and analyst workflows whose
  results count as evidence toward certification. Slow, expensive, scarce.
- **PlyGate screening report**: this tool's output. A triage result that
  decides what is worth sending to validated FEA. Nothing regulatory about it.

## Features

| Feature | What you get | Learn it |
|---|---|---|
| Design screen | `plygate screen`: layup rules, first-ply failure and panel buckling in real units, in about 0.2 s, no GPU | [Tutorial step 2](#2-run-the-shipped-example) |
| Self-explaining report | Every margin, the governing ply and mode, the handbook paragraph behind each rule, what was not covered, and provenance. JSON for machines, one HTML file for people | [Step 3](#3-read-the-report) |
| Layup notation, strict configs | `[45/-45/0_2/90]s` as it appears on a drawing. A misspelled key is an error with a suggestion, never a silent default | [Step 4](#4-write-your-own-config) |
| Five failure criteria and a fiber margin | Tsai-Wu, maximum stress, maximum strain, Tsai-Hill, Hashin, plus a separate margin for the first fiber failure, so matrix cracking can be told apart from rupture | [Step 5](#5-act-on-the-verdict) |
| Buckling with edge conditions | Combined compression and shear, bend-twist coupling kept, simply supported or clamped edges, and a refusal when the panel is too thick for the theory | [Playground](https://sunkencity999.github.io/plygate/playground.html) |
| Program settings | Your material data, factor of safety, knockdown, design strain cutoffs and rule severities | [Step 6](#6-set-it-up-for-your-program) |
| Batch, CI gate, retrospective study | Screen a folder, gate a pipeline on the exit code, and score the screen against layups whose outcome you already know | [Step 7](#7-screen-a-folder-and-gate-a-pipeline) |
| Evidence you can rerun | `plygate validate` recomputes 169 published values and comparisons with NASA and NCAMP tests | [Step 8](#8-check-the-tool-itself), [Evidence](#evidence) |
| Interactive site | Live playground with a 3D buckling mode, a layup-notation box, a 3D viewer for the drape results, and charts of the validation data | [Interactive site](#interactive-site) |
| Drape preview | `plygate drape`: a learned solver plus a classical polish checks that a one- or two-ply stack settles and stays bonded. Research preview | [Drape preview](#drape-preview-research-preview) |

## Two screens, one report format

| | Design screen (`plygate screen`) | Drape preview (`plygate drape`) |
|---|---|---|
| Question | Does this layup break a design rule, fail a ply, or buckle under these loads? | Does this stack settle under gravity and stay bonded? |
| Method | Classical laminate theory in real units (GPa, MPa, mm, N/mm) | Learned physics solver (NeDO) plus a quasi-static L-BFGS polish |
| Speed | About 0.2 s, no GPU | About 2 minutes on an Apple-silicon CPU; about 10 s on an NVIDIA GPU (v0.1 measurement) |
| Maturity | Checked against 169 published values (see [Evidence](#evidence)) | Research preview: normalized units, one validated scene, no physical validation yet |

Both write `screening_report.json` (schema 2.0: verdict, every check and
threshold, reasons in plain language, provenance) and a self-contained
`report.html`.

## Tutorial: your first screen in ten minutes

The same tutorial, with live examples, is on the
[site](https://sunkencity999.github.io/plygate/tutorial.html).

### 1. Install

PlyGate is a local command-line tool. Design data stays on your machines;
nothing is uploaded and nothing needs a network after install. Python 3.10 or
newer.

```bash
git clone https://github.com/sunkencity999/plygate
cd plygate
./install.sh                # creates .venv, installs, runs three smoke tests
source .venv/bin/activate
```

On Windows, in PowerShell:

```powershell
git clone https://github.com/sunkencity999/plygate
cd plygate
powershell -ExecutionPolicy Bypass -File install.ps1
.venv\Scripts\Activate.ps1
```

Both installers prove the install by running the published benchmarks, one
design screen and one small drape solve. The default torch wheel on Windows is
CPU-only; `install.ps1 -TorchIndex <url>` installs from the CUDA index that
[pytorch.org](https://pytorch.org/get-started/locally/) gives for your GPU. By
hand, on any platform:

```bash
python -m venv .venv
.venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -e .
plygate validate --summary  # should end with VALIDATION: PASS
```

| Platform | Design screen | Drape preview |
|---|---|---|
| macOS, Apple silicon | Works, tested for v0.2 | Works on CPU. Measured for v0.2 on an M4 Max: about 130 s for the full PASS demos |
| Linux + NVIDIA GPU | Works | Reference platform for v0.1 (about 10 s per demo on an RTX 5090). The v0.2 changes have not been re-run on GPU |
| Linux, CPU only | Works | 17 minutes for the full demo on a 24-core x86 machine (v0.1 measurement) |
| Windows | Works: the tests and the validation suite pass in CI on Windows Server | Works on CPU. All eight examples were run on a Windows Server x64 CI machine after installing with `install.ps1`: every verdict matches the reference runs, and the two PASS demos agree with them to 0.0003 mm in worst interlayer gap (8 to 9 minutes each on that machine). It has no OpenGL, so it draws no before/after pictures, and the report is written without them. Not run on an NVIDIA GPU under Windows. WSL2 behaves like Linux |

Version 0.1 crashed on import on macOS and native Windows because the vendored
solver imports `triton`, which only exists for Linux with CUDA. Version 0.2
installs a small stand-in for that module on machines without it
(`plygate/_compat.py`), so the reference PyTorch path runs on CPU.

### 2. Run the shipped example

```bash
plygate screen configs/screen/skin-panel-pass.yaml --out results/
```

```
design screen: skin-panel-pass  (16 plies, IM7/8552, 2 load case(s))
readable report:  results/skin-panel-pass/report.html

==== VERDICT: PASS ====
  - all checks passed: layup design rules, first-ply failure (tsai-wu) for 2 load case(s), panel buckling
screening report: results/skin-panel-pass/screening_report.json
```

Now the failing sibling, the same panel with more compression:

```
$ plygate screen configs/screen/skin-panel-buckling-fail.yaml --out results/
==== VERDICT: FAIL ====
  - buckling: load case 'LC1 compression + shear' buckles: the panel buckles at 0.91x the
    applied load against a factor of 1.5 (margin of safety -0.39)
$ echo $?
1
```

[Open this failing panel in the playground](https://sunkencity999.github.io/plygate/playground.html#m=IM7%2F8552&l=%5B45%2F-45%2F0%2F90%5D2s&a=600&b=200&e=simply_supported&nx=-160&ny=0&nxy=20&fs=1.5&kd=1)
to see the shape it buckles into and drag the load back until it passes.

### 3. Read the report

Open `results/skin-panel-pass/report.html`. From top to bottom:

- **Verdict and reasons.** For anything other than PASS, each reason names the
  check, the load case, the number and the limit it was compared with.
- **Laminate.** The expanded stacking sequence, thickness, share of plies in
  each direction and the effective moduli. Check this first.
- **Layup design rules.** One row per rule, with what is wrong, why it
  matters, and the handbook paragraph the rule comes from.
- **First-ply failure.** `strength_ratio` is the factor by which the load can
  grow before the first ply fails. `margin_of_safety` is that ratio divided by
  the factor of safety, minus one: negative is FAIL, below 0.10 is MARGINAL.
  The **fiber margin** is the same number for the first fiber-direction
  failure. A negative margin with a positive fiber margin means the screen is
  predicting matrix cracking, not rupture.
- **Panel buckling.** `load_factor` is the multiple of the applied load at
  which the panel buckles, with the edge support that was assumed.
- **Envelope findings.** What limits how far the result can be trusted: a
  thick panel, an unsymmetric laminate, clamped edges, compression with no
  knockdown.
- **Not covered.** The same list on every report (see
  [below](#what-plygate-does-not-cover)).
- **Provenance** (JSON). Tool version, source commit, SHA-256 of the config,
  package versions, platform, timestamp, run id.

### 4. Write your own config

```yaml
name: wing-skin-bay-7
material:                       # inline: from your datasheet or allowables
  name: my-tape-RTD
  e1_gpa: 150.0                 # fiber-direction modulus
  e2_gpa: 9.0                   # transverse modulus
  g12_gpa: 4.8                  # in-plane shear modulus
  nu12: 0.32
  ply_thickness_mm: 0.19
  xt_mpa: 2300                  # fiber tension strength
  xc_mpa: 1400                  # fiber compression strength (positive)
  yt_mpa: 60
  yc_mpa: 250
  s12_mpa: 85
layup: "[45/-45/0_2/90]s"       # first ply listed is the bottom surface
panel:
  a_mm: 500                     # side along x, the 0-degree direction
  b_mm: 180
loads:                          # running loads in N/mm, tension positive
  - {name: LC1 up-bending, type: limit, nx: -120, nxy: 35}
  - {name: LC2 down-bending, type: limit, nx: 210}
criteria:
  failure: tsai_wu
  factor_of_safety: 1.5         # applied to limit cases; ultimate cases use 1.0
```

Or name a built-in material: `material: IM7/8552` (see [Materials](#materials)).

| You write | PlyGate builds, bottom to top |
|---|---|
| `[45/-45/0/90]s` | 45 / −45 / 0 / 90 / 90 / 0 / −45 / 45 |
| `[0/90]2s` | 0 / 90 / 0 / 90 / 90 / 0 / 90 / 0 |
| `[0_2/±45/90]s` | 0 / 0 / 45 / −45 / 90 / 90 / −45 / 45 / 0 / 0 |
| `[0/45/90b]s` | 0 / 45 / 90 / 45 / 0 (the 90 is a single mid-ply) |
| `[(0/90)3/45]T` | 0 / 90 / 0 / 90 / 0 / 90 / 45 (T = total, no mirror) |

The [tutorial page](https://sunkencity999.github.io/plygate/tutorial.html#notation)
has a box where you type a layup and see the stack it expands to.

`nx` and `ny` negative mean compression. Leave out `loads` and only the rules
are checked; leave out `panel` and buckling is skipped. Both are stated in the
report. The loader is strict: `config: unknown key 'panle'. Did you mean
'panel'?` is an error, not a silent default.

### 5. Act on the verdict

| Verdict | Exit | Meaning | What to do |
|---|---|---|---|
| PASS | 0 | Every check that ran has margin and no rule is broken | Send it to validated analysis. A PASS is permission to spend analyst time, not a result |
| MARGINAL | 2 | A margin under 0.10, a rule deviation, or a configuration near the edge of what the screen can judge | Read the reasons. Fix it if that is cheap. Otherwise send it on with the report attached |
| FAIL | 1 | A negative margin in strength, design strain or buckling, or a rule your program set to fail | Change the design. Look twice at a buckling failure with the default simply supported edges, and at a matrix-mode failure with a positive fiber margin |
| OUT_OF_ENVELOPE | 3 | The input is outside what the screen can evaluate | Check the input. If it is right, the candidate goes to analysis without a screen result |
| ERROR | 4 | The tool failed. Says nothing about the laminate | Re-run with `PLYGATE_DEBUG=1` and report it |
| INVALID_CONFIG | 5 | The config could not be read. No screen was run | Fix the line the message points to |

### 6. Set it up for your program

The defaults come from public handbooks (factor of safety 1.5 on limit loads,
Tsai-Wu, matrix cracking counted as FAIL, the rule severities, the
span-to-thickness thresholds). **They have not been reviewed by a stress
group.** Before PlyGate gates anything, the group that owns the structural
substantiation should set them, along with the material data:

```yaml
material: IM7-8552-ETW-B
material_file: ../materials/program.yaml   # your library; same format as the built-in one
panel: {a_mm: 500, b_mm: 180, edges: clamped_x_ends}
criteria:
  failure: max_strain            # tsai_wu | max_stress | max_strain | tsai_hill | hashin
  factor_of_safety: 1.5
  buckling_factor_of_safety: 1.5
  strength_knockdown: 0.8        # multiplies every strength (environment, basis)
  marginal_margin: 0.10
  matrix_failure: fail           # or marginal: matrix cracking with fiber margin is flagged, not failed
  design_strain: {tension: 5500, compression: 4500, shear: 9000}   # microstrain
rules:
  ten_percent: fail              # each rule: fail | marginal | info | off
  max_contiguous_plies: 3
  outer_plies_45: marginal
```

### 7. Screen a folder and gate a pipeline

```bash
plygate batch candidates/ --out results/     # batch_summary.html, .csv and .json
```

The batch exits with the code of its worst result. To block a hand-off in CI,
fail on FAIL, errors and bad configs, and let MARGINAL through with its report:

```bash
plygate batch candidates/ --out screening/
code=$?
if [ "$code" -eq 1 ] || [ "$code" -ge 4 ]; then exit 1; fi
```

**Retrospective study.** Add what validated analysis or test concluded to each
historical config:

```yaml
known_outcome:
  verdict: FAIL                    # PASS or FAIL
  source: "stress note or test report reference"
```

`plygate batch` then tallies whether the screen **caught** a known failure,
**missed** one, raised a **false alarm**, agreed on a pass, or flagged it for
review. That tally is the direct measure of how much analyst time the screen
would have saved and how often it would have been wrong.

### 8. Check the tool itself

```
$ plygate validate --summary
[PASS] kaw-abd: Stiffness matrices of an unsymmetric [0/30/-45] laminate  (18/18 within tolerance)
[PASS] nafems-strength: NAFEMS laminated-shell strength benchmark (reserve factors)  (10/10 within tolerance)
[PASS] nasa-tp3007-analysis: NASA buckling analysis of six AS4/3502 laminates  (6/6 within tolerance)
...
169 values compared across 17 benchmarks; 134 of 134 checked values within tolerance, 35 reported for information.
VALIDATION: PASS
```

Run it after installing and after any upgrade.

## Interactive site

The site in `docs/` is static and self-contained: no CDN, no network calls, so
it works from a file share or an internal static host.

| Page | What is interactive |
|---|---|
| `playground.html` | A live design screen. Material, layup, panel, edges and load are inputs; the verdict, margins, stack diagram and a rotatable 3D buckling mode update as you change them. It writes the equivalent YAML for the command line, and the page address captures the case so it can be shared |
| `tutorial.html` | A layup-notation box that expands what you type into the stack, and links that open each example in the playground |
| `index.html` | A 3D viewer for the four shipped drape results: rotate the final mesh, coloured by interlayer gap, and set how far the ply separation is exaggerated |
| `evidence.html` | Charts of the validation data with hover and keyboard tooltips, and every benchmark value in expandable tables |

[![3D viewer for the drape results](docs/assets/screenshots/drape3d.png)](https://sunkencity999.github.io/plygate/index.html#drape-examples)

The playground recomputes the screen in JavaScript (`scripts/site/plymath.js`).
`tests/test_site_demo.py` runs that file under Node against the Python tool and
requires the same ply sequence, verdict, margins and buckling load factor on 22
screens and 25 layup strings. It also loads every config the page writes and
requires the same verdict from the tool. The playground screens one material
and one limit load case at a time with the default settings; the command-line tool is the reference and
its report is the record. The 3D drape viewer shows stored results from
`examples/`; nothing is simulated in the browser.

Rebuild the site with `python scripts/build_site.py`. Every number on it is
generated from the tool: the evidence page from `plygate validate`, the
galleries and the 3D meshes from `examples/`, the tables from the material
library and the rules module.

## Commands

| Command | What it does |
|---|---|
| `plygate screen <config>` | Design screen: layup rules, first-ply-failure margins, panel buckling |
| `plygate drape <config>` | Drape preview: learned solver plus quasi-static polish |
| `plygate check <config>` | Runs whichever of the two the config describes |
| `plygate batch <folder or files>` | Screens every config, writes `batch_summary.html`, `.csv` and `.json` |
| `plygate validate [--summary] [--out DIR]` | Recomputes every published benchmark |
| `plygate materials [name] [--file F]` | Lists the material library, or shows one material with its source |

Exit codes: `0` PASS, `1` FAIL, `2` MARGINAL, `3` OUT_OF_ENVELOPE (about the
laminate); `4` ERROR, `5` INVALID_CONFIG (about the run).

## What the design screen checks

**Layup design rules**, each cited in the report to MIL-HDBK-17-3F §5.6.5.2 or
the NASA guideline review (Bailie, Ley, Pasricha, NAS1-19347 Task 22):
symmetric, balanced, at least 10% of plies in each of 0/±45/90, and no more
than four contiguous plies at one angle (MARGINAL by default); no more than 60%
in one direction and ±45 outer plies (information by default). Severities and
limits are configurable per rule.

**First-ply failure** for every load case, by Tsai-Wu, maximum stress, maximum
strain, Tsai-Hill or Hashin. The report gives the margin by the chosen
criterion, the strength ratio by all five, the governing ply and mode, and the
fiber margin. Optional laminate design strain cutoffs and a strength knockdown
factor.

**Panel buckling** of a rectangular panel under combined Nx, Ny and Nxy, by a
Rayleigh-Ritz solution that keeps the bend-twist terms (D16, D26). Edges can be
simply supported (the default) or clamped on either pair or on all four.

**The screen's own range.** Thin-plate theory over-predicts buckling for thick
panels. At a span-to-thickness ratio of 50 or more the margin is reported
normally, between 20 and 50 the result is marked MARGINAL, and below 20 no
buckling margin is given.

## Evidence

`plygate validate` recomputes 17 benchmarks (169 values) from textbooks,
NAFEMS and vendor verification cases, NASA reports and the NCAMP qualification
database, and fails if any checked value is outside its stated tolerance.
Current result: **134 of 134 checked values within tolerance**; the other 35
are reported for information.

| What | Result |
|---|---|
| Stiffness matrices, ply stresses, failure indices (Kaw; NAFEMS strength case) | Reproduced to the published figures |
| Plate bending (Reddy/Phan; Ansys VM82; NAFEMS R0031/1 stress) | Within 0.5% |
| Buckling, NASA's own analysis of six laminates (TP-3007) | Within 0.5% |
| Buckling, measured loads of those plates | −5.8% to +13.0% with the tested edge conditions |
| Shear buckling (NASA TN D-7996) | Within 3.5% |
| Laminate stiffness against coupon tests (NASA CR-3592, NCAMP IM7/8552) | −2.6% to +4.9% |

Three results that limit what a PASS means are part of the same suite:

- **Compression strength is not conservative with mean strengths.** For two of
  three NCAMP IM7/8552 laminates, predicted first-ply failure in compression
  was 6.5% and 7.8% above the measured laminate strength. Use design strain
  cutoffs or an approved `strength_knockdown`. PlyGate prints a caution on any
  fiber-compression case with a thin margin and no knockdown.
- **Edge conditions dominate buckling.** The default simply supported edges
  under-predicted the NASA clamped-fixture tests by 11% to 69%. That is the
  conservative direction, and it is a large effect; set `panel.edges` to what
  the structure provides.
- **In tension, first-ply failure is early.** It fell at 39% to 65% of measured
  ultimate strength in eight laminates, because it is usually matrix cracking
  in off-axis plies. The fiber margin is reported beside it for that reason.

Not yet done: no comparison against a program's own validated FEA or test
results. The retrospective study in step 7 is the way to produce one.

## Materials

The built-in library has seven materials from public sources (NCAMP, AGATE,
NASA reports, textbooks), each with its source and statistical basis:

```bash
plygate materials            # list
plygate materials IM7/8552   # one material in full
```

**These are published mean or typical values, not design allowables.** They
suit a screening study. For program use, give your own data inline in the
config or in a library file (`material_file:`); the format is the same.

## Drape preview (research preview)

`plygate drape` builds one or two orthotropic membrane plies joined by a
cohesive bond, drapes the sheet under gravity with the pretrained NeDO learned
optimizer, then switches to a quasi-static L-BFGS polish that drives the same
problem to a static fixed point. It judges the result by static force residual,
interlayer gap and energy constancy, never by velocity. After a PASS-looking
solve it perturbs the settled state and checks that it returns (the stability
probe). Configurations outside the solver's measured operating range are
refused with OUT_OF_ENVELOPE instead of solved.

```yaml
name: my-layup
laminate:
  plies: 2                # 1 or 2
  angles_deg: [0, 90]
  ply: {e1: 200.0, e2: 40.0, nu12: 0.3, g12: 20.0}   # normalized, thickness-integrated
  bond_stiffness: 1000.0  # validated range 10 to 1000
  bending_stiffness: 0.5
drape: {mesh_n: 65, side_m: 1.0, pin_height_m: 0.8, duration_s: 10.0}
solver: {polish: qs-lbfgs, switch_time_s: 2.0}
```

Its limits are real: normalized units rather than a physical material, one
validated scene (a 1 m, 65×65 sheet pinned at its corners), one or two plies,
single precision, and no comparison against a physical drape test. A FAIL from
a learned-only run (`polish: none`) is labelled as a possible solver artifact.
CPU runs are deterministic; GPU runs of the learned solver are not
bit-reproducible.

## What PlyGate does not cover

Holes, cut-outs and joints; impact damage and damage tolerance; temperature and
moisture, except through the material values and knockdown you supply; ply
drops and tapers; curved panels and stiffener interaction; through-thickness
stress and delamination onset; fatigue; post-buckling. Every report carries
this list. A PASS says nothing about any of them.

## Development

```bash
pip install -e ".[test]"
python -m pytest -q tests        # unit, CLI and site-demo tests (the last need Node.js)
plygate validate                 # published benchmarks
bash scripts/run_demos.sh        # regenerate examples/ (about 15 minutes on CPU)
python scripts/build_site.py     # regenerate docs/ from scripts/site/ and examples/
```

`.github/workflows/tests.yml` runs the tests, the benchmarks and a small drape
solve on Linux, macOS and Windows.

## Provenance and license

- Drape engine: [NeDO, Neural Deformable Optimizer](https://zhoujingyu.com/nedo/)
  (Zhou, Zhou, Cao, Macklin, Chen), vendored under `plygate/_vendor/nedo/` with
  its pretrained checkpoint, Apache License 2.0. Two CPU-fallback guards are
  the only changes to the vendored code; see `NOTICE`.
- Drape thresholds: the nedo-experiments series 000 to 005. Each threshold in
  `plygate/envelope.py` and `plygate/drape_report.py` cites its experiment.
- Design screen sources: cited per benchmark in `plygate/validation/benchmarks.py`
  and per material in `plygate/data/materials.yaml`.
- PlyGate: Apache License 2.0. See `CHANGELOG.md` for what changed in 0.2.
