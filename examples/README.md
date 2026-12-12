# Committed example runs

These are real, unedited outputs of the four demo configs, run on an NVIDIA
RTX 5090 (shared GPU, host code path) with the vendored checkpoint:

```bash
plygate check configs/<name>.yaml --out results/
```

| example | verdict | exit | key evidence |
|---|---|---|---|
| `sane-laminate/` | PASS | 0 | gap 0.182 mm, elastic drift 0.000 J, residual 9.7e-5 N RMS (tolerance 1.16e-4) |
| `extreme-anisotropy/` | OUT_OF_ENVELOPE | 3 | envelope reject at 100:1 (validated limit 50:1); no solve attempted |
| `stiff-bond-transient/` | FAIL | 1 | gap +2.68 mm/s → 18.3 mm, elastic +7.33 J injected, residual 14,767× tolerance |
| `hybrid-rescue/` | PASS | 0 | exact fixed point: gap 0.190 mm, drift 0.000 J, residual at the fp32 floor; 9.5 s wall-clock |

Each directory contains the screening report (`certificate.json`),
`summary.json`, the measurement timeline `metrics.jsonl`, and
`before.png`/`after.png` (the envelope-reject case has only its screening
report — no solve was run, by design).

**On run-to-run variability (honest note):** the learned solver is host-path
nondeterministic. In an earlier run of `stiff-bond-transient`, the blister
instability fired mid-hold (gap excursion to ~3 mm, elastic +2.8 J), then
*popped* and the rollout ended quiet — the on/off switching documented in
experiment 004. That run also FAILed, caught by the hold-window checks rather
than the final frame. The committed run shows the sustained delamination
(+2.68 mm/s, matching experiment 004's measured +2.68 mm/s). Both behaviors
are real; the screening report is designed to catch either.
