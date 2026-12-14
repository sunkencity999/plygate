# Committed example runs

Unedited outputs of the fourteen shipped examples, produced by
`bash scripts/run_demos.sh` with PlyGate 0.3.0. Each folder holds
`screening_report.json` (the record) and `report.html` (the same content for
people). The drape folders that ran a solve also hold `summary.json`, the
measurement timeline `metrics.jsonl`, `before.png` / `after.png`, and
`mesh.json`, the final mesh packed for the 3D viewer on the site
(`scripts/pack_mesh.py`; positions quantized to 16 bits).

## Design screen (`configs/screen/`)

| example | verdict | exit | what it shows |
|---|---|---|---|
| `skin-panel-pass/` | PASS | 0 | 16-ply quasi-isotropic IM7/8552 panel; minimum strength margin +1.68, buckling margin +0.52 |
| `skin-panel-buckling-fail/` | FAIL | 1 | same panel, 2.7 times the compression; buckles at 0.91 of the applied load (margin −0.39) |
| `spar-cap-rule-violations/` | MARGINAL | 2 | 0°-heavy layup with margin to spare that breaks the 10% rule and the contiguous-ply rule |
| `thick-fitting-out-of-range/` | MARGINAL | 2 | span-to-thickness 12: strength is checked, buckling is withheld |
| `wing-skin-loads-table/` | PASS | 0 | nine load cases from a loads table in three environmental conditions, ranked by margin |
| `patch-thermal-warp/` | FAIL | 1 | unsymmetric [0₂/90₂] patch: cooling from cure uses 68% of the transverse strength, a small load fails it, and it warps |
| `floor-panel-sandwich/` | PASS | 0 | four-ply faces on a 12.7 mm aramid honeycomb: wrinkling, intracell buckling, crimping, core shear, buckling with core shear |
| `stiffened-skin-blade/` | PASS | 0 | 16-ply skin with four blade stiffeners under compression and shear: panel buckling, wall buckling, crippling, column |

These take about a second or less each and give the same numbers on any machine.

## Zone check (`configs/zones/`)

| example | verdict | exit | what it shows |
|---|---|---|---|
| `wing-skin-zones/` | MARGINAL | 2 | three zones of 20, 16 and 12 plies; the second boundary drops neighbouring plies, steps Poisson's ratio by 0.13 and is 0.4 mm short |
| `skin-ply-table/` | PASS | 0 | three zones from a ply table with named plies; both boundaries follow every rule |

## Drape preview (`configs/`)

The drape code is unchanged since 0.2; these are re-run so every report carries
the same version and commit.

| example | verdict | exit | key numbers |
|---|---|---|---|
| `sane-laminate/` | PASS | 0 | gap 0.18 mm, elastic energy constant, recovered from the stability probe (gap 3.17 mm back to 0.18 mm); 130 s |
| `extreme-anisotropy/` | OUT_OF_ENVELOPE | 3 | 100:1 anisotropy against a validated limit of 50:1; no solve attempted |
| `stiff-bond-transient/` | FAIL | 1 | learned solver only: gap growing at +2.5 mm/s to 17.4 mm, +4.3 J of elastic energy; labelled `solver_artifact_possible`; 637 s |
| `hybrid-rescue/` | PASS | 0 | the same laminate with the default polish: gap 0.19 mm, recovered from the probe; 132 s |

How these were run, and what that means:

- **On CPU, on an Apple M4 Max.** CPU runs are deterministic: the same config
  gives the same numbers again. The 0.1 examples were run on an NVIDIA RTX 5090
  (about 10 s each). The code has not been re-run on a GPU since; when it is,
  regenerate this folder there and expect the learned-solver numbers to differ
  in detail, because GPU rollouts are not bit-reproducible.
- **From commit `3271318`.** The provenance block in each report records the
  source commit, the config hash and the package versions the run used.
- `stiff-bond-transient` and `hybrid-rescue` are one laminate screened two
  ways. The FAIL is the learned optimizer injecting energy during a long hold
  (experiments 003 and 004), not a finding about the laminate, and the report
  says so.

The documentation site copies these reports into `docs/examples/`
(`python scripts/build_site.py`).
