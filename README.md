# PlyGate

**PlyGate is a go/no-go pre-screen for composite laminate layup configurations: describe your laminate in a small YAML file, and in seconds it tells you PASS, MARGINAL, or FAIL — with evidence — before the design ever reaches your validated-FEA analysts.**

> ⚠️ **PlyGate is preview-grade simulation that protects the validated FEA tools and analyst workflows that produce FAA certification evidence. Its output is never FAA certification evidence.** Every screening report it writes says so.

🌐 **[Demo site & gallery](https://sunkencity999.github.io/plygate/)** · 🔬 Built on the [NeDO](https://zhoujingyu.com/nedo/) learned physics optimizer and the findings of a six-experiment research series characterizing exactly where that optimizer can and cannot be trusted.

---

## Three words that sound alike

These get conflated constantly, so here is the glossary up front:

- **FAA certification** — the aircraft being approved to fly. The real goal, owned by regulators and the certification program; no software tool "does" it.
- **Validated FEA** — the trusted, carefully qualified analysis tools and analyst workflows whose results count as evidence toward FAA certification. Slow, expensive, scarce.
- **PlyGate screening report** — just this tool's output. Nothing regulatory about it.

The chain: FAA certification needs analysis evidence → validated FEA produces that evidence slowly and expensively → PlyGate screens out doomed designs first, so that scarce capacity isn't wasted on them.

## Why this helps a certification program (the non-technical version)

Certifying a composite aircraft part — a fairing, a control-surface skin, a panel — requires analysis evidence from the validated FEA tools and analyst workflows that produce FAA certification evidence. Those analysts and their software are a scarce, costly resource. (The same economics apply outside aerospace — wind-turbine skins, race-car panels — wherever validated analysis is the bottleneck.)

Most bad laminate designs are *obviously* bad: the plies peel apart, the material combination is unstable, the fabric won't drape the way the designer hopes. But "obviously" today still means an analyst spends hours finding out.

PlyGate is the cheap gate in front of the expensive gate. It runs a fast, GPU-accelerated preview of the laminate draping under gravity and checks three physical signatures of a bad configuration:

1. **Do the layers stay bonded,** or is there a measurable gap opening between plies (delamination)?
2. **Does the laminate actually come to rest,** or does the simulated force imbalance stay large?
3. **Is energy conserved at rest,** or does elastic energy appear from nowhere (a numerical red flag)?

A design that fails here does not deserve analyst time. A design that passes still needs real validated-FEA analysis — PlyGate just makes sure the queue in front of your analysts contains candidates, not corpses.

**The honest twist that makes PlyGate different:** fast preview solvers have regimes where they produce answers that *look* plausible and are *wrong*. PlyGate knows its own limits — they were mapped empirically, number by number, in the underlying experiment series — and when your configuration falls outside the validated envelope it says **"outside validated envelope"** instead of handing you a confident wrong answer.

## What it does (one paragraph of engineering detail)

PlyGate builds your laminate as one or two orthotropic membrane plies (per-ply fiber angles, plane-stress stiffness E1/E2/ν12/G12) bonded by a dense cohesive interface, drapes it under gravity using a pretrained learned optimizer (NeDO) for the fast transient, then switches to a **quasi-static L-BFGS polish** that drives the same incremental potential to an fp32 static fixed point — the hybrid scheme validated in experiment 005 (static residual at the fp32 floor, 0.19 mm interlayer gap, exactly constant energy, at 0.25× the cost of the learned solver alone). The screening report gives the static residual against the measured fp32 residual floor (the tightest residual any fp32 method in this pipeline can reach), max/mean interlayer gap against measured delamination thresholds, and elastic-energy constancy over the hold.

## Install (local tool — your design data never leaves your machine)

PlyGate is deliberately a **local CLI install**, not a hosted web app: laminate
design data at an aerospace company belongs on company machines. Nothing in
PlyGate phones home, uploads, or depends on a network after install.

Recommended: Python ≥ 3.10 and an NVIDIA GPU (that's the validated path).
CPU-only works — same physics, same thresholds — just much slower (see the
matrix below for measured numbers).

**One-liner (Linux / macOS):**

```bash
git clone https://github.com/sunkencity999/plygate
cd plygate
./install.sh              # creates .venv, picks the right torch wheel, smoke-tests
source .venv/bin/activate
plygate check configs/sane-laminate.yaml --out results/
```

`install.sh` auto-detects an NVIDIA GPU and installs the CUDA torch wheel;
without one it falls back to the CPU wheel with a loud warning. Force CPU
with `./install.sh --cpu`.

**Manual (any platform, including Windows):**

```bash
git clone https://github.com/sunkencity999/plygate
cd plygate
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install .             # installs torch, warp-lang, pyvista, etc.

plygate check configs/sane-laminate.yaml --out results/
```

### Platform support (measured, not guessed)

| Platform | Status | Evidence |
|---|---|---|
| **Linux + NVIDIA GPU** | ✅ Fully tested | All four demo screening reports were produced here (RTX 5090, CUDA 12): the PASS demos solve in ~9–10 s. |
| **Linux, CPU only** | ✅ Works, slow | Actually tested on this codebase: the full `sane-laminate` demo (65×65 mesh, 10 s hold) completes with the **same verdict and evidence** on CPU — wall-clock **17 min 14 s** vs 9.4 s on GPU (~110× slower; measured on a 24-core x86 box). The small smoke config took 88 s vs ~1.5 s. Fine for occasional checks; painful for interactive use. |
| **Windows + NVIDIA GPU** | ⚠️ Expected to work, untested | torch and warp-lang both ship Windows CUDA wheels; use the manual pip install inside a venv. **WSL2 is the easiest path** — inside WSL2 the Linux instructions apply verbatim. If you try it, an issue report either way is welcome. |
| **macOS** | ⚠️ CPU-only, untested on Mac hardware | No CUDA on macOS, so the CPU path above is what you get (PlyGate does not use MPS). The CPU timings were measured on a Linux x86 box; Apple-silicon times will differ but expect the same order of magnitude. |

### Windows notes

Supported via the same `pip install .` inside a venv — PyTorch publishes
Windows CUDA wheels and warp-lang ships Windows binaries. The easiest path by
far is **WSL2 with the NVIDIA driver**, which behaves exactly like the tested
Linux setup. Native Windows should work but is untested; `install.sh` is
bash-only, so follow the manual steps.

## Deployment models

Today PlyGate is a local CLI: each engineer installs it on their own
workstation (or a shared Linux box) and their laminate configs and results
stay on that machine. The natural next step for teams with non-technical
users is an **internal web front-end on a company GPU server** — same engine,
same screening reports, but reachable from a browser on the company network
only. Either way the rule is the same: design data never leaves company
infrastructure. There is no hosted/SaaS version and none is planned.

## Quickstart output

Output lands in `results/<config-name>/`:

```
certificate.json   # the screening report: verdict, every check, threshold, reason
before.png         # the laminate at rest, pre-drape
after.png          # the draped laminate, top ply colored by interlayer gap
metrics.jsonl      # the full measurement timeline
summary.json       # run summary (residuals, gaps, energies, wall-clock)
```

Exit codes: `0` PASS · `1` FAIL · `2` MARGINAL · `3` OUT_OF_ENVELOPE · `4` ERROR — so you can gate CI or a design-automation loop on it directly.

### The four demo configs (run for real on an RTX 5090; committed under `examples/`)

| config | expectation | what it demonstrates |
|---|---|---|
| `sane-laminate.yaml` | **PASS** | a well-engineered [0/90] layup: stiff bond + robust bending |
| `extreme-anisotropy.yaml` | **OUT_OF_ENVELOPE** | 100:1 fiber anisotropy — past the measured cliff; PlyGate refuses rather than guesses |
| `stiff-bond-transient.yaml` | **FAIL** | the measured delaminating case: gap growth + energy injection caught with evidence |
| `hybrid-rescue.yaml` | **PASS** | the *same* laminate as the FAIL case, screened with the hybrid solver: static fixed point, ~0.2 mm gap |

## Writing a config

```yaml
name: my-layup
laminate:
  plies: 2                # 1 or 2
  angles_deg: [0, 90]     # fiber angle per ply
  ply:
    e1: 200.0             # fiber-direction stiffness (N/m, thickness-integrated)
    e2: 40.0              # transverse stiffness
    nu12: 0.3
    g12: 20.0
  bond_stiffness: 1000.0  # inter-ply cohesive stiffness (validated: 10–1000)
  bending_stiffness: 0.5  # hinge bending (stock: 5.0e-4; robust: >= 0.16)
drape:
  mesh_n: 65              # 65x65 is the validated scene
  side_m: 1.0
  pin_height_m: 0.8
  duration_s: 10.0
solver:
  polish: qs-lbfgs        # qs-lbfgs (default) | none (transient-only screen)
  switch_time_s: 2.0
```

YAML gotcha inherited from the experiment series: write scientific notation **with a decimal point** (`5.0e-4`, not `5e-4`) — YAML 1.1 parses the latter as a string. PlyGate coerces either, but your other tools may not.

## The three lessons, in plain English

The experiment series (000–005) that PlyGate is built on produced three transferable lessons, and PlyGate encodes all three:

**1. Velocity is a liar.** The obvious way to ask "has the simulation settled?" is "has it stopped moving?" It's wrong. The experiments repeatedly measured states that were nearly motionless (millimeters per second) while the actual force imbalance was *thousands of times* too large and the plies were quietly separating. Worse, a broken solver can *masquerade* as settled — it stops moving because it's stuck, not because it's done. **PlyGate never uses velocity as a pass criterion.** It judges with the static force residual, the interlayer gap, and energy constancy; velocity appears on the screening report as information only.

**2. Fast solvers have cliffs, and you must map them before you trust them.** The learned optimizer is excellent inside its comfort zone and degrades *invisibly* outside it — at high fiber anisotropy it produces drapes that look plausible but are far too soft (the experiments measured a sheet sagging past what its own geometry permits). The envelope was mapped empirically: settling degrades above ~20:1 anisotropy, the method's advantage dies by ~50–100:1, and genuine divergence sits beyond 100:1. **PlyGate checks your config against the mapped envelope before solving** and returns "outside validated envelope" instead of a confident wrong answer. That refusal is a feature — arguably *the* feature.

**3. A learned solver can inject energy where physics says none should appear — and a classical polish fixes it cheaply.** During long static holds, the learned optimizer slowly pumped elastic energy into a stiff laminate's bond interface, inflating millimeter-scale blisters between plies (measured: gap growing ~2.2 mm/s while gravity did no work — energy from nowhere). A classical descent method on the same problem *healed* those blisters. The production answer is the hybrid: learned solver for the fast transient, then a quasi-static L-BFGS polish that reaches a true fixed point — better *and* 4× cheaper than the learned solver alone. That hybrid is PlyGate's engine.

## Honest limitations

- **Never FAA certification evidence.** Preview-grade only. Every number is fp32; the measured fp32 residual floor means no residual below ~20% of the per-vertex gravity load can be trusted from *any* method in this pipeline. True engineering statics (≪1% load) needs fp64/Newton — out of scope.
- **One validated scenario.** Gravity drape of a 1 m, 65×65-mesh sheet pinned at its corners. Other mesh resolutions/scales run but are capped at MARGINAL (the envelope cliffs may shift with discretization). Other load cases (forming tools, pressure, impact) are not modeled.
- **1–2 plies.** Three-plus stacks are untested and rejected by the envelope guard.
- **Membrane + isotropic hinge bending.** No ply-stack bending–extension coupling (B-matrix), no real cured-laminate flexural model, no contact in the bonded region, no friction at the interface, no material failure criteria.
- **Numbers carry run-to-run spread.** Learned rollouts are host-path nondeterministic (~2× spread on gap peaks measured across identical runs). Thresholds were chosen on order-of-magnitude contrasts, not fine digits.
- **The envelope is the envelope.** The thresholds in `plygate/envelope.py` are measured facts about *this* solver, mesh family, and checkpoint — not universal composite-engineering constants.

## Provenance & license

- Research series: **nedo-experiments 000–005** (anisotropy cliff map, stitched-laminate bond, blister-mode proof, hybrid solver) — every threshold in `plygate/envelope.py` and `plygate/certificate.py` cites its experiment.
- Engine: **[NeDO — Neural Deformable Optimizer](https://zhoujingyu.com/nedo/)** (Zhou, Zhou, Cao, Macklin, Chen), vendored unmodified under `plygate/_vendor/nedo/` with its pretrained checkpoint, under the **Apache License 2.0** (see `plygate/_vendor/NEDO-LICENSE` and `NOTICE`).
- PlyGate itself: **Apache License 2.0**.
