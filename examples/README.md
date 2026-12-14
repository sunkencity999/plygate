# Committed example runs

Unedited outputs of the eight shipped configs, produced by
`bash scripts/run_demos.sh` with PlyGate 0.2.0. Each folder holds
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

These take well under a second each and give the same numbers on any machine.

## Drape preview (`configs/`)

| example | verdict | exit | key numbers |
|---|---|---|---|
| `sane-laminate/` | PASS | 0 | gap 0.18 mm, elastic energy constant, recovered from the stability probe (gap 3.17 mm back to 0.18 mm); 127 s |
| `extreme-anisotropy/` | OUT_OF_ENVELOPE | 3 | 100:1 anisotropy against a validated limit of 50:1; no solve attempted |
| `stiff-bond-transient/` | FAIL | 1 | learned solver only: gap growing at +2.5 mm/s to 17.4 mm, +4.3 J of elastic energy; labelled `solver_artifact_possible`; 615 s |
| `hybrid-rescue/` | PASS | 0 | the same laminate with the default polish: gap 0.19 mm, recovered from the probe; 127 s |

How these were run, and what that means:

- **On CPU, on an Apple M4 Max.** CPU runs are deterministic: the same config
  gives the same numbers again. The 0.1 examples were run on an NVIDIA RTX 5090
  (about 10 s each). The 0.2 code has not been re-run on a GPU; when it is,
  regenerate this folder there and expect the learned-solver numbers to differ
  in detail, because GPU rollouts are not bit-reproducible.
- **From an uncommitted working tree.** The provenance block in each report
  shows `git_commit: ...-dirty`. Re-run `scripts/run_demos.sh` after the 0.2
  commit if the committed examples should carry a clean commit id.
- `stiff-bond-transient` and `hybrid-rescue` are one laminate screened two
  ways. The FAIL is the learned optimizer injecting energy during a long hold
  (experiments 003 and 004), not a finding about the laminate, and the report
  says so.

The documentation site copies these reports into `docs/examples/`
(`python scripts/build_site.py`).
