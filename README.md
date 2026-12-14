# PlyGate

**Website: [sunkencity999.github.io/plygate](https://sunkencity999.github.io/plygate/)**, with a live demo, the tutorial, the evidence and the reference.

PlyGate is a go/no-go pre-screen for composite laminate layups. You describe a
laminate in a short YAML file, or import it from Nastran or a ply table; PlyGate
checks it against handbook design rules, first-ply-failure margins and buckling,
as a plain, sandwich or stiffened panel, for every load case from the finite
element model, and returns **PASS**, **MARGINAL** or **FAIL** with the numbers
behind the verdict, before the design reaches the validated-FEA analysts.

> **PlyGate output is never FAA certification evidence.** It is a triage step in
> front of the validated FEA tools and analyst workflows that produce that
> evidence. Every report it writes says so.

**[Try it in your browser](https://sunkencity999.github.io/plygate/playground.html)** ·
[Tutorial](https://sunkencity999.github.io/plygate/tutorial.html) ·
[Guides](https://sunkencity999.github.io/plygate/guide.html) ·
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
| Loads from the model | A loads table with one row per panel and load case, or the element forces of a Nastran F06 file. The report ranks the cases and names the one that governs each check | [Guide 1](#1-loads-from-the-finite-element-model) |
| Environments and basis values | One property set per condition (RTD, CTD, ETW), mean or B-basis, and a condition per load case | [Guide 2](#2-hot-wet-cold-and-basis-values) |
| Cure and temperature | Residual stress from the cure temperature added to every load case, and the warp of an unsymmetric stack | [Guide 3](#3-cure-and-temperature) |
| Sandwich panels | Faces on a honeycomb or foam core: face strength, buckling with core shear, wrinkling, intracell buckling, shear crimping, core shear | [Guide 4](#4-sandwich-panels) |
| Stiffened panels | Blade, tee and hat stiffeners: load share, panel buckling with discrete stiffeners, wall buckling, crippling, column | [Guide 5](#5-stiffened-panels) |
| Make it pass | `plygate suggest` searches for the lightest change to a failing layup that passes every check, and screens it | [Guide 6](#6-make-a-failing-layup-pass) |
| Nastran and ply tables | `plygate import-layup` and `export-layup`: PCOMP, PCOMPG and MAT8 cards, and ply tables as CSV | [Guide 7](#7-layups-in-and-out-nastran-and-ply-tables) |
| Zone-to-zone rules | `plygate zones`: which plies end between neighbouring zones, held against the handbook drop-off rules, with a ply map | [Guide 8](#8-zone-to-zone-rules) |
| Evidence you can rerun | `plygate validate` recomputes 313 published values and comparisons with NASA and NCAMP tests | [Step 8](#8-check-the-tool-itself), [Evidence](#evidence) |
| Interactive site | Live playground with a 3D buckling mode, a layup-notation box, a 3D viewer for the drape results, and charts of the validation data | [Interactive site](#interactive-site) |
| Drape preview | `plygate drape`: a learned solver plus a classical polish checks that a one- or two-ply stack settles and stays bonded. Research preview | [Drape preview](#drape-preview-research-preview) |

## Two screens, one report format

| | Design screen (`plygate screen`) | Drape preview (`plygate drape`) |
|---|---|---|
| Question | Does this layup break a design rule, fail a ply, or buckle under these loads? | Does this stack settle under gravity and stay bonded? |
| Method | Classical laminate theory in real units (GPa, MPa, mm, N/mm) | Learned physics solver (NeDO) plus a quasi-static L-BFGS polish |
| Speed | About 0.2 s, no GPU | About 2 minutes on an Apple-silicon CPU; about 10 s on an NVIDIA GPU (v0.1 measurement) |
| Maturity | Checked against 313 published values (see [Evidence](#evidence)) | Research preview: normalized units, one validated scene, no physical validation yet |

Both write `screening_report.json` (schema 2.0: verdict, every check and
threshold, reasons in plain language, provenance) and a self-contained
`report.html`. So does the zone check (`plygate zones`), which applies the
ply drop-off rules between the zones of a part.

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
| macOS, Apple silicon | Works, tested for v0.3 | Works on CPU. Measured on an M4 Max: about 130 s for the full PASS demos |
| Linux + NVIDIA GPU | Works | Reference platform for v0.1 (about 10 s per demo on an RTX 5090). The drape preview has not been re-run on a GPU since |
| Linux, CPU only | Works | 17 minutes for the full demo on a 24-core x86 machine (v0.1 measurement) |
| Windows | Works: the tests and the validation suite pass in CI on Windows Server | Works on CPU. The eight v0.2 examples were run on a Windows Server x64 CI machine after installing with `install.ps1`: every verdict matches the reference runs, and the two PASS demos agree with them to 0.0003 mm in worst interlayer gap (8 to 9 minutes each on that machine). It has no OpenGL, so it draws no before/after pictures, and the report is written without them. Not run on an NVIDIA GPU under Windows. WSL2 behaves like Linux |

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
- **Not covered.** What this screen did not look at (see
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
313 values compared across 24 benchmarks; 233 of 233 checked values within tolerance, 80 reported for information.
VALIDATION: PASS
```

Run it after installing and after any upgrade.

## Guides: from one panel to a part

The same guides, with links to the example reports, are on the
[site](https://sunkencity999.github.io/plygate/guide.html). Each one adds
method choices taken from public handbooks; the
[list your stress group should review](#what-your-stress-group-should-review)
follows them.

### 1. Loads from the finite element model

Put the load cases in a table, one row per panel and load case, and point the
config at it. The report ranks the cases and names the one that governs.

```
panel,load_case,type,condition,nx,ny,nxy,mx
wing-skin-loads-table,LC101 pull-up 2.5 g,limit,RTD,-52,-4,14,
wing-skin-loads-table,LC201 pull-up 2.5 g hot wet,limit,ETW,-52,-4,14,
```

```yaml
name: wing-skin-loads-table       # uses the rows whose panel is this name
material: IM7/8552
layup: "[45/-45/0/90]2s"
panel: {a_mm: 600, b_mm: 200}
loads_file: wing-skin-loads.csv   # or {path: ..., panel: P101, units: lbf_in}
```

```bash
plygate screen configs/screen/wing-skin-loads-table.yaml --out results/
plygate batch candidates/ --loads all-panels.csv --all-panels   # every config against every panel
plygate f06-loads run.f06 --panels panels.csv --out loads.csv   # from a Nastran printed output file
```

`f06-loads` reads the shell element force tables (`FORCE(PRINT)`), averages
them over the elements you assign to each panel and writes the table, one load
case per subcase. Nastran prints forces in the element or material axes, so x
must be the layup's 0° direction; its bending moments have the opposite sign to
laminate theory and the converter flips them. It reads the printed text only,
not OP2 or HDF5.

### 2. Hot-wet, cold and basis values

A material can carry one property set per environmental condition, and each
load case names the condition it is checked in. The built-in IM7/8552 entries
have RTD, CTD and ETW sets from the public NCAMP report, as mean values
(`IM7/8552`) and with B-basis strengths (`IM7/8552-B-basis`).

```yaml
material: IM7/8552-B-basis
condition: ETW                    # default for every load case
loads:
  - {name: pull-up hot wet, nx: -52, nxy: 14}
  - {name: pull-up cold, nx: -52, nxy: 14, condition: CTD}
```

In your own library a condition overrides only what changes, and can carry
laminate design strain cutoffs:

```yaml
materials:
  my-tape:
    condition: RTD
    e1_gpa: 150.0                 # ... the rest of the room-temperature set
    conditions:
      ETW:
        temperature_c: 82
        e2_gpa: 7.1
        xc_mpa: 1050
        design_strain: {tension: 5000, compression: 3600, shear: 7500}
```

The built-in sets are public data, not your allowables. The NCAMP B-basis
values for fiber compression and shear are estimates that the report itself
flags.

### 3. Cure and temperature

Give the material its expansion coefficients and say what the temperatures
are. The screen adds the residual stress of cooling to every load case and,
for an unsymmetric stack, estimates the warp.

```yaml
material:
  name: my-tape                   # ... moduli and strengths
  alpha1_per_c: 0.02e-6
  alpha2_per_c: 22.5e-6
thermal:
  cure_temperature_c: 177         # taken as the stress-free temperature
  service_temperature_c: 21       # or delta_t_c, here or per load case
```

This is the linear elastic estimate. It ignores the stress that relaxes during
cooling and with moisture, so it over-states residual stress. The buckling
check treats the panel as free to expand. The built-in aerospace materials
carry no expansion coefficients because their public reports give none.

### 4. Sandwich panels

Add a `sandwich:` section and `layup` becomes one face, written from its outer
surface toward the core.

```yaml
material: IM7/8552
layup: "[45/-45/0/90]"            # one face, outer ply first
sandwich:
  core: HRH10-3.0-1/8             # from `plygate cores`, an inline mapping, or core_file:
  core_thickness_mm: 12.7
  ribbon_direction: x
panel: {a_mm: 600, b_mm: 400}
loads:
  - {name: edge compression, nx: -120}
  - {name: pressure, panel edge, qx: 6, qy: 4}   # transverse shear, N/mm
```

Checked per load case: face strength, panel buckling with the core's shear
flexibility, face wrinkling, intracell buckling, shear crimping, and core
shear. The wrinkling coefficient is a decision: PlyGate uses the lower bound
0.33 of NASA CR-1457 for honeycomb, far below the formula in the core maker's
handbook, and `sandwich.wrinkling_factor` sets it. The six built-in cores are
typical handbook values. Not covered: core crushing, the face-to-core bond,
inserts, ramps and closeouts.

### 5. Stiffened panels

Add a `stiffened:` section and `layup` becomes the skin. `nx` is then the
running load of the whole panel, skin and stiffeners together.

```yaml
material: IM7/8552
layup: "[45/-45/0/90/45/-45/0/90]s"
stiffened:
  pitch_mm: 150
  length_mm: 600                  # between ribs
  stiffener_count: 4
  stiffener:
    type: blade                   # blade | tee | hat
    height_mm: 38
    layup: "[45/-45/0_3/90/0_3/-45/45]s"
loads:
  - {name: compression, nx: -300}
  - {name: compression + shear, nx: -220, nxy: 70}
```

Checked: load share at uniform strain, skin strength, panel buckling with each
stiffener modelled as a discrete line of stiffness (skin, overall and mixed
modes in one model), stiffener strength, buckling of each stiffener wall,
crippling by the MIL-HDBK-17 preliminary-design curves, and the stiffener with
its skin strip as a column. The panel model is within −0.8% to +6.0% of the
finite element results of NASA TP-2215 for 18 cases of compression and shear.
There is no postbuckling: a skin that buckles is a failure here. Bending and
pressure on a stiffened panel, skin-stiffener separation and run-outs are not
covered.

### 6. Make a failing layup pass

```
$ plygate suggest configs/screen/skin-panel-buckling-fail.yaml --out results/
original:  [45/-45/0/90/45/-45/0/90]s  (16 plies)  FAIL
suggested: [-45/45/-45/45/-45/45/90/0_2/90]s  (20 plies, 4 plies more)  PASS
    lowest margin of safety +0.37
the lightest passing layup this greedy search found; it is not proven to be the lightest there is.
```

The search reorders plies first, adds plies only if it must, then removes any
it can, and writes the suggestion as a config with its own full report. It
satisfies the checks as configured and knows nothing about stiffness targets,
neighbouring zones or manufacture.

### 7. Layups in and out: Nastran and ply tables

```bash
plygate import-layup model.bdf --list                    # what the file holds
plygate import-layup model.bdf --units si --pid 2 --out imported/
plygate import-layup plies.csv --out imported/           # a ply table; zone columns become laminates
plygate export-layup configs/screen/skin-panel-pass.yaml --units mm --pid 12 --out skin.bdf
plygate export-layup configs/screen/skin-panel-pass.yaml --to csv --out skin-plies.csv
```

The Nastran reader takes PCOMP and PCOMPG with their MAT8 and MAT1 materials,
in small, large or free field, with continuations, INCLUDE files and
`LAM = SYM`. A deck carries no units, so you name the system, and a modulus
that makes no sense in it is refused. A material card without allowables
imports without strengths, and the screen will not take load cases until you
add them or pass `--material`. The reader is tested on public sample decks
written by Femap, NX and Patran. The ply-table reader has **not** been tested
on files exported by CATIA or Fibersim: check the first import against the
drawing.

### 8. Zone-to-zone rules

```yaml
kind: zones
name: wing-skin-zones
material: IM7/8552
zones:
  root: "[45/-45/0_2/90/45/-45/90/0/90]s"
  mid:  "[45/-45/0/90/45/-45/0/90]s"
  tip:  "[45/-45/0/90/45/-45]s"
transitions:
  - {between: [root, mid], length_mm: 40, direction: primary}
  - {between: [mid, tip], length_mm: 20, direction: primary}
```

```bash
plygate zones configs/zones/wing-skin-zones.yaml --out results/   # a zones config
plygate zones configs/zones/skin-ply-table.csv --out results/     # a ply table with zone columns
plygate zones model.bdf --units mm --out results/                 # PCOMP zones; the mesh says which touch
```

| Rule | Default | Source |
|---|---|---|
| Every ply of the thinner zone continues into the thicker one | fail | Common reading of MIL-HDBK-17-3F A-15; not stated as a rule in either handbook |
| Surface plies are continuous | fail | MIL-HDBK-17-3F A-15; Bailie Guideline 35 |
| Dropped plies are not neighbours in the stack | marginal | MIL-HDBK-17-3F A-25 |
| +θ and −θ plies are dropped together | marginal | Bailie Guideline 34 |
| A symmetric laminate stays symmetric | marginal | MIL-HDBK-17-3F A-15, A-26 |
| Poisson's ratios differ by less than 0.1 | marginal | MIL-HDBK-17-3F 5.6.5.2.2 item 8; Bailie Guideline 14 |
| Transition long enough: 20:1 primary, 10:1 secondary, drops 5.1 mm apart | marginal | Bailie Guideline 33; MIL-HDBK-17-3F A-25, A-26 |

The report lists the dropped plies at each boundary, each rule with its
source, and a ply map of every zone side by side. A ply table and PCOMPG cards
name each ply; bare stacking sequences do not, so there the plies are matched
in order and the reading that best satisfies the rules is taken, which the
report states. This is a rules check: it does not compute interlaminar stress
at the drops.

### What your stress group should review

| Area | The choice PlyGate made | Where to change it |
|---|---|---|
| Environment | Public NCAMP mean and B-basis sets for one material; no moisture swelling | Your own `material_file` with `conditions` |
| Temperature | Linear elastic residual stress from the cure temperature, no relaxation | `thermal.delta_t_c` for an effective stress-free temperature |
| Sandwich | Wrinkling coefficient 0.33 (honeycomb) or 0.5 (foam); intracell coefficient 2.0; instabilities held to the buckling factor of safety | `sandwich.wrinkling_factor`, `dimpling_factor`; your `core_file` |
| Stiffened panels | No postbuckling; uniform-strain load share; preliminary-design crippling curves on an estimated compression strength | `stiffener.fcu_mpa`, `end_fixity`, the factors of safety |
| Suggestions | The lightest layup a greedy search found that passes the checks as configured | The checks and rules themselves |
| Zone rules | Severities of the seven rules; continuity read as a rule; the most favourable match where plies are unnamed | `rules:` in the zones config |

## Interactive site

The site in `docs/` is static and self-contained: no CDN, no network calls, so
it works from a file share or an internal static host.

| Page | What is interactive |
|---|---|
| `playground.html` | A live design screen. Material, layup, panel, edges and load are inputs; the verdict, margins, stack diagram and a rotatable 3D buckling mode update as you change them. It writes the equivalent YAML for the command line, and the page address captures the case so it can be shared |
| `tutorial.html` | A layup-notation box that expands what you type into the stack, and links that open each example in the playground |
| `guide.html` | Guides for loads, environments, temperature, sandwich and stiffened panels, suggestions, layup exchange and zones, each linked to an example report |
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
| `plygate screen <config>` | Design screen: layup rules, first-ply-failure margins, buckling, and the sandwich or stiffened-panel checks. `--loads CSV` takes the load cases from a loads table |
| `plygate zones <file>` | Zone check: ply continuity and drop-off rules between zones, from a zones config, a ply table or a Nastran deck |
| `plygate drape <config>` | Drape preview: learned solver plus quasi-static polish |
| `plygate check <config>` | Runs whichever of the three the config describes |
| `plygate batch <folder or files>` | Screens every config, writes `batch_summary.html`, `.csv` and `.json`. `--loads CSV [--all-panels]` screens against a loads table |
| `plygate suggest <config>` | Searches for the lightest change to a failing layup that passes, and screens it |
| `plygate f06-loads <f06> --panels CSV` | Reduces the shell element forces of a Nastran printed output file to a loads table |
| `plygate import-layup <file>` | Writes configs from Nastran PCOMP/PCOMPG cards or a ply table |
| `plygate export-layup <config>` | Writes a laminate as Nastran PCOMP and MAT8 cards or a ply table |
| `plygate validate [--summary] [--out DIR]` | Recomputes every published benchmark |
| `plygate materials [name] [--file F]` | Lists the material library, or shows one material with its conditions and source |
| `plygate cores [name] [--file F]` | Lists the sandwich core library, or shows one core with its source |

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

**Load cases and environments.** Each load case is checked with the property
set of its condition, with the thermal residual stress added when the config
has a `thermal:` section. The report ranks the cases by margin.

**Sandwich panels**: face wrinkling, intracell buckling, shear crimping and
core shear, and panel buckling with the core's shear flexibility.
**Stiffened panels**: panel buckling with discrete stiffeners, stiffener
strength, wall buckling, crippling and column buckling.

**The screen's own range.** Thin-plate theory over-predicts buckling for thick
panels. At a span-to-thickness ratio of 50 or more the margin is reported
normally, between 20 and 50 the result is marked MARGINAL, and below 20 no
buckling margin is given.

## Evidence

`plygate validate` recomputes 24 benchmarks (313 values) from textbooks,
NAFEMS and vendor verification cases, NASA reports and the NCAMP qualification
database, and fails if any checked value is outside its stated tolerance.
Current result: **233 of 233 checked values within tolerance**; the other 80
are reported for information.

| What | Result |
|---|---|
| Stiffness matrices, ply stresses, failure indices (Kaw; NAFEMS strength case) | Reproduced to the published figures |
| Plate bending (Reddy/Phan; Ansys VM82; NAFEMS R0031/1 stress) | Within 0.5% |
| Buckling, NASA's own analysis of six laminates (TP-3007) | Within 0.5% |
| Buckling, measured loads of those plates | −5.8% to +13.0% with the tested edge conditions |
| Shear buckling (NASA TN D-7996) | Within 3.5% |
| Laminate stiffness against coupon tests (NASA CR-3592, NCAMP IM7/8552) | −2.6% to +4.9% |
| Cold-dry and hot-wet laminate stiffness against coupon tests (NCAMP IM7/8552) | −1.6% to +6.6% |
| Cure residual stress and curing strains (NASA RP-1351; Tsai and Hahn; a cross-ply worked example) | Within 1.2% |
| Buckling with transverse shear (Phan/Reddy thick cross-ply plate) | Reproduced to the published figures down to span/thickness 10 |
| Sandwich beam and panel (Hexcel handbook worked example) | Within 4.2% |
| Stiffened-panel buckling under compression and shear, 18 cases (NASA TP-2215 finite element results) | −0.8% to +6.0% |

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

Two more, from the newer checks:

- **Smearing stiffeners into a plate is not safe in shear.** For the TP-2215
  panels that shortcut is up to 48% above the finite element result. PlyGate
  models each stiffener as a discrete line instead, and that model still runs
  up to 6% high where a thick blade deforms.
- **The honeycomb wrinkling default is a lower bound.** It gives a wrinkling
  stress 69% below the core maker's formula for the handbook example. Which
  one your program designs to is a setting.

Not yet done: no comparison against a program's own validated FEA or test
results. The retrospective study in step 7 is the way to produce one. The
sandwich and stiffened-panel checks are compared with published analyses, not
with measured panel failures.

## Materials

The built-in library has eight materials from public sources (NCAMP, AGATE,
NASA reports, textbooks), each with its source and statistical basis, and six
honeycomb cores with typical values from the maker's handbook:

```bash
plygate materials            # list
plygate materials IM7/8552   # one material in full, with its conditions
plygate cores                # sandwich cores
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

Holes, cut-outs, bolted and bonded joints; impact damage and damage tolerance;
moisture swelling, and any environment your material data has no condition
for; interlaminar stress at ply drops and free edges (the zone check applies
rules, not an analysis); curved panels; through-thickness stress and
delamination onset; fatigue; postbuckling. For sandwich panels: core crushing,
the face-to-core bond, inserts, ramps and closeouts. For stiffened panels:
skin-stiffener separation, run-outs, bending and pressure. Every report
carries the list that applies to it. A PASS says nothing about any of them.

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
- Nastran sample decks and output files under `tests/data/nastran/`: excerpts
  from the pyNastran test models (BSD 3-clause); see the README in that folder.
- PlyGate: Apache License 2.0. See `CHANGELOG.md` for what changed in 0.3.
