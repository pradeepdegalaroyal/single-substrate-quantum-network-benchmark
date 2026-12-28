# R14: dense storage-window measurement on ibm_fez (reviewer R1.4)

Status: measured, 2 runs on one calibration. Draft for the authors. The manuscript .tex was not edited.
Internal working file. Job IDs are in `_private_job_ids_R3.txt` only.

## Short answer for R1.4

- The N = 3 windows at n = 4096 are now measured: bare 0.18 us (95% interval 0.08 to 0.36), XY4 0.11 us
  (0.00 to 0.22). Both lie between the measured 0 and 0.256 us points and are below 1 us. The R2 values
  (0.51 and 0.30 us) came from linear interpolation over 0 to 2 us. The reviewer's point is correct for N = 3.
- The N = 4 windows at n = 4096 and 1e4 do not reproduce. The key fraction at zero delay is negative in all
  three runs (runs 1 and 2, and the run 3 repeat), so the window is closed at 0 us on this calibration. The
  first-campaign N = 4 values (0.44 and 0.65 us at n = 4096, 1.23 and 1.88 us at 1e4) cannot be confirmed.
  Run 3 repeated N = 4 on the same calibration as runs 1 and 2 (the first campaign's calibration is not
  available), so the repeat confirms the closure but does not test the first campaign's values. The N = 4
  values must be removed from the text, or be re-measured on a recalibrated device and reported next to these runs.

## What was run

- Backend `ibm_fez` (156 qubits). Two separate submissions (runs 1 and 2), submitted 2.7 min apart. Both used
  the same calibration (backend properties last updated 2026-12-27 17:27 IST). Calibration snapshots at each
  submission: `calibration_snapshot_job1.json`, `calibration_snapshot_job2.json`.
- Circuits built as in the first-campaign storage scan (`step3_t5_dense.py`): GHZ_N preparation (H, CX chain),
  idle delay T on every qubit (bare, or XY4 with tau = T/4 as tau X tau Y tau X tau Y and barriers), basis
  change to X or none, measurement. Delays are multiples of 64 ns.
- Chains as in the paper: N = 3 on qubits 127, 137, 147; N = 4 on qubits 21, 22, 23, 16. Circuit qubit 0 is
  Alice (qubit 127 or 21).
- Nominal delays (us): 0, 0.256, 0.512, 0.768, 1.024, 1.28, 1.536, 1.792, 2.048 (requested window), and 2.56
  (bracket only, outside the window).
- Each run: 2 copies x 2048 shots per circuit and basis. That gives n = 4096 Z rounds and k = 4096 X rounds
  per run and point, as in the paper. Both runs together give 8192 per point; the pooled column below uses all
  8192 rounds but evaluates the finite-key bound at block size n = 4096 (rates from 8192 rounds).
- Transpilation: `optimization_level=1`, the first-campaign initial layouts. Depth and two-qubit counts at 0 us
  match the first campaign (N = 3: 12 and 2; N = 4: 16 and 3).
- XY4: tau = 64 ns at 0.256 us. The X pulse is 24 ns, so each XY4 idle adds four pulses (96 ns), elapsed
  T + 96 ns. XY4 at 0 us has no pulses (the circuit is the same as bare).
- Versions: qiskit 2.4.2, qiskit-ibm-runtime 0.47.0, numpy 2.2.6, Python 3.11.9.

## QPU time

- Run 1: 88 s. Run 2: 88 s. Run 3 (N = 4 repeat, 80 circuits): 45 s. Total 221 s.
- Account (`service.usage()`): before run 1, 130 s consumed of 600 s. After run 2, 306 s consumed (294 s
  remaining). After run 3, 351 s consumed, 249 s remaining.

## Method

- `code/r14_analyze.py` reuses the R2 Table 6 pipeline. Formula: `C4_finite_key.ell_G18_practical` with
  f = 1.16, eps_tot = 1e-10, eps_EC = 1e-15, one-way projection (Grasselli et al.). The epsilon split is pinned to
  the first-campaign delay-0 bare N = 3 values: (eps_PE, eps_PA) = (4.35e-11, 1.29e-11) at n = 4096 and
  (4.67e-11, 6.69e-12) at n = 1e4 and 1e6. These equal the paper's values.
- Verification: `code/r14_verify_c5.py` is a copy of `reanalysis/C5_windows_final.py` with paths redirected. Run on
  the first-campaign data it reproduces `C5_windows_final_out.json` exactly (16 of 16 windows; max absolute
  difference 0 over point, median and both 95% limits).
- Q_AB,i: Z-basis disagreement of recipient i with Alice. Q_X = (1 - <X^N>)/2. Key fraction uses max_i Q_AB,i.
- Zero crossing (primary): C5 rule, linear interpolation at the first sign change from positive to non-positive
  on the sampled delays. "closed at 0 us" means the key fraction is already non-positive at 0 us.
  "> 2.560" means no sign change up to the last sampled delay.
- Interval: hierarchical bootstrap (runs, then copies within the chosen runs, then shots, multinomial), 2000
  resamples. Resamples without a sign change are counted as +inf, so the upper limit is shown as "> 2.560"
  rather than cut off. Percentiles use the nearest order statistic.
- Per-run intervals: 500 resamples within each run (2 copies).
- The endpoint-only column interpolates between the 0 and 2.048 us points only, the R2 method.

## Result 1: rates and key fraction vs delay (both runs, 4 copies)

Q columns are per-recipient Z-basis errors. Key fraction columns are per round.

## Key fraction vs delay (both runs, 4 copies)

| Condition | delay (us) | Q_AB,1 / Q_AB,2 / Q_AB,3 | max Q_AB | Q_X | key frac asymptotic | key frac n=4096 | key frac n=10^4 | key frac n=10^6 |
|---|---|---|---|---|---|---|---|---|
| N=3 bare | 0.000 | 0.0264 / 0.0432 | 0.0432 | 0.0497 | 0.458 | 0.044 | 0.164 | 0.388 |
| N=3 bare | 0.256 | 0.0291 / 0.0491 | 0.0491 | 0.0634 | 0.377 | -0.018 | 0.096 | 0.305 |
| N=3 bare | 0.512 | 0.0317 / 0.0511 | 0.0511 | 0.0638 | 0.366 | -0.029 | 0.085 | 0.293 |
| N=3 bare | 0.768 | 0.0326 / 0.0568 | 0.0568 | 0.0673 | 0.330 | -0.064 | 0.049 | 0.254 |
| N=3 bare | 1.024 | 0.0388 / 0.0664 | 0.0664 | 0.0822 | 0.238 | -0.140 | -0.034 | 0.158 |
| N=3 bare | 1.280 | 0.0416 / 0.0637 | 0.0637 | 0.0804 | 0.254 | -0.125 | -0.018 | 0.176 |
| N=3 bare | 1.536 | 0.0420 / 0.0649 | 0.0649 | 0.0879 | 0.224 | -0.146 | -0.041 | 0.145 |
| N=3 bare | 1.792 | 0.0474 / 0.0739 | 0.0739 | 0.1027 | 0.142 | -0.213 | -0.115 | 0.060 |
| N=3 bare | 2.048 | 0.0499 / 0.0729 | 0.0729 | 0.0967 | 0.165 | -0.198 | -0.097 | 0.083 |
| N=3 bare | 2.560 | 0.0564 / 0.0811 | 0.0811 | 0.1194 | 0.067 | -0.274 | -0.181 | -0.018 |
| N=3 XY4 | 0.000 | 0.0265 / 0.0449 | 0.0449 | 0.0504 | 0.447 | 0.033 | 0.153 | 0.376 |
| N=3 XY4 | 0.256 | 0.0375 / 0.0558 | 0.0558 | 0.0603 | 0.361 | -0.044 | 0.072 | 0.284 |
| N=3 XY4 | 0.512 | 0.0360 / 0.0615 | 0.0615 | 0.0660 | 0.316 | -0.083 | 0.030 | 0.236 |
| N=3 XY4 | 0.768 | 0.0389 / 0.0731 | 0.0731 | 0.0800 | 0.221 | -0.165 | -0.057 | 0.136 |
| N=3 XY4 | 1.024 | 0.0519 / 0.0790 | 0.0790 | 0.0824 | 0.191 | -0.194 | -0.088 | 0.103 |
| N=3 XY4 | 1.280 | 0.0621 / 0.0817 | 0.0817 | 0.0864 | 0.168 | -0.214 | -0.109 | 0.079 |
| N=3 XY4 | 1.536 | 0.0626 / 0.0800 | 0.0800 | 0.0931 | 0.151 | -0.220 | -0.118 | 0.064 |
| N=3 XY4 | 1.792 | 0.0599 / 0.0752 | 0.0752 | 0.0902 | 0.178 | -0.195 | -0.091 | 0.093 |
| N=3 XY4 | 2.048 | 0.0571 / 0.0822 | 0.0822 | 0.0886 | 0.158 | -0.220 | -0.116 | 0.070 |
| N=3 XY4 | 2.560 | 0.0604 / 0.0969 | 0.0969 | 0.0967 | 0.082 | -0.294 | -0.193 | -0.013 |
| N=4 bare | 0.000 | 0.0468 / 0.0576 / 0.0640 | 0.0640 | 0.1093 | 0.159 | -0.183 | -0.087 | 0.084 |
| N=4 bare | 0.256 | 0.0537 / 0.0641 / 0.0708 | 0.0708 | 0.1423 | 0.041 | -0.270 | -0.184 | -0.036 |
| N=4 bare | 0.512 | 0.0529 / 0.0637 / 0.0708 | 0.0708 | 0.1223 | 0.095 | -0.236 | -0.145 | 0.017 |
| N=4 bare | 0.768 | 0.0603 / 0.0701 / 0.0776 | 0.0776 | 0.1282 | 0.054 | -0.275 | -0.185 | -0.028 |
| N=4 bare | 1.024 | 0.0592 / 0.0697 / 0.0759 | 0.0759 | 0.1453 | 0.014 | -0.296 | -0.212 | -0.065 |
| N=4 bare | 1.280 | 0.0654 / 0.0713 / 0.0812 | 0.0812 | 0.1317 | 0.032 | -0.296 | -0.207 | -0.052 |
| N=4 bare | 1.536 | 0.0665 / 0.0776 / 0.0864 | 0.0864 | 0.1428 | -0.016 | -0.335 | -0.250 | -0.102 |
| N=4 bare | 1.792 | 0.0669 / 0.0765 / 0.0803 | 0.0803 | 0.1700 | -0.061 | -0.351 | -0.274 | -0.141 |
| N=4 bare | 2.048 | 0.0703 / 0.0831 / 0.0880 | 0.0880 | 0.1572 | -0.057 | -0.363 | -0.282 | -0.143 |
| N=4 bare | 2.560 | 0.0770 / 0.0870 / 0.0872 | 0.0872 | 0.1749 | -0.096 | -0.385 | -0.309 | -0.179 |
| N=4 XY4 | 0.000 | 0.0509 / 0.0583 / 0.0659 | 0.0659 | 0.1107 | 0.147 | -0.194 | -0.098 | 0.071 |
| N=4 XY4 | 0.256 | 0.0579 / 0.0665 / 0.0739 | 0.0739 | 0.1283 | 0.067 | -0.260 | -0.170 | -0.013 |
| N=4 XY4 | 0.512 | 0.0580 / 0.0686 / 0.0790 | 0.0790 | 0.1407 | 0.015 | -0.302 | -0.216 | -0.066 |
| N=4 XY4 | 0.768 | 0.0646 / 0.0734 / 0.0809 | 0.0809 | 0.1310 | 0.034 | -0.294 | -0.205 | -0.049 |
| N=4 XY4 | 1.024 | 0.0643 / 0.0735 / 0.0835 | 0.0835 | 0.1321 | 0.023 | -0.306 | -0.217 | -0.062 |
| N=4 XY4 | 1.280 | 0.0680 / 0.0808 / 0.0846 | 0.0846 | 0.1477 | -0.022 | -0.335 | -0.252 | -0.106 |
| N=4 XY4 | 1.536 | 0.0676 / 0.0817 / 0.0868 | 0.0868 | 0.1515 | -0.039 | -0.350 | -0.267 | -0.124 |
| N=4 XY4 | 1.792 | 0.0701 / 0.0819 / 0.0916 | 0.0916 | 0.1505 | -0.053 | -0.367 | -0.284 | -0.140 |
| N=4 XY4 | 2.048 | 0.0779 / 0.0883 / 0.0969 | 0.0969 | 0.1488 | -0.066 | -0.384 | -0.301 | -0.157 |
| N=4 XY4 | 2.560 | 0.0856 / 0.0970 / 0.1008 | 0.1008 | 0.1582 | -0.102 | -0.413 | -0.333 | -0.194 |

## Zero crossings (both runs; bootstrap over runs, copies and shots, 2000 resamples)

| Storage | N | Asymptotic | n=4096 (collected) | n=10^4 | n=10^6 | n=4096, endpoints only (0 and 2.048 us) |
|---|---|---|---|---|---|---|
| Bare | 3 | > 2.560 (not resolved) | 0.181 (median 0.181, 95% [0.076, 0.360]) | 0.919 (median 0.919, 95% [0.825, 1.223]) | 2.468 (median 2.468, 95% [2.314, > 2.560]) | 0.370 |
| Bare | 4 | 1.450 (median 1.401, 95% [0.872, 1.587]) | closed at 0 us (no positive key at 0 us) | closed at 0 us (no positive key at 0 us) | 0.179 (median 0.180, 95% [0.116, 0.588]) | 0.000 |
| XY4 | 3 | > 2.560 (not resolved) | 0.110 (median 0.108, 95% [0.000, 0.218]) | 0.599 (median 0.599, 95% [0.472, 0.792]) | 2.480 (median 2.481, 95% [2.277, > 2.560]) | 0.268 |
| XY4 | 4 | 1.153 (median 0.904, 95% [0.360, 1.322]) | closed at 0 us (no positive key at 0 us) | closed at 0 us (no positive key at 0 us) | 0.217 (median 0.222, 95% [0.106, 0.525]) | 0.000 |

## Comparison with the first campaign (same formula, same epsilon split; nominal delays)

| Condition | R14 delay used | first campaign delay used | first campaign key frac n=4096 | R14 key frac n=4096 (both runs) | run 1 | run 2 |
|---|---|---|---|---|---|---|
| N=3 bare | 0.000 | 0.000 (nominal) | 0.061 | 0.044 | 0.057 | 0.031 |
| N=3 bare | 2.048 | 2.000 (nominal) | -0.178 | -0.198 | -0.203 | -0.192 |
| N=3 XY4 | 0.000 | 0.000 (nominal) | 0.038 | 0.033 | 0.059 | 0.008 |
| N=3 XY4 | 2.048 | 2.000 (nominal) | -0.222 | -0.220 | -0.227 | -0.213 |
| N=4 bare | 0.000 | 0.000 (nominal) | 0.054 | -0.183 | -0.169 | -0.196 |
| N=4 bare | 2.048 | 2.000 (nominal) | -0.188 | -0.363 | -0.349 | -0.377 |
| N=4 XY4 | 0.000 | 0.000 (nominal) | 0.054 | -0.194 | -0.196 | -0.193 |
| N=4 XY4 | 2.048 | 2.000 (nominal) | -0.115 | -0.384 | -0.351 | -0.417 |

## Run-to-run (each run alone, 500 resamples; pooled column from both runs)

| Condition | run 1 crossing, n=4096 (point; median [95%]) | run 2 crossing, n=4096 (point; median [95%]) | pooled, n=4096 (point; median [95%]) |
|---|---|---|---|
| N=3 bare | 0.213 (0.210 [0.111, 0.416]) | 0.142 (0.139 [0.000, 0.506]) | 0.181 (0.181 [0.076, 0.360]) |
| N=3 XY4 | 0.122 (0.124 [0.000, 0.196]) | 0.068 (0.072 [0.000, 0.314]) | 0.110 (0.108 [0.000, 0.218]) |
| N=4 bare | 0.000 (0.000 [0.000, 0.000]) | 0.000 (0.000 [0.000, 0.000]) | 0.000 (0.000 [0.000, 0.000]) |
| N=4 XY4 | 0.000 (0.000 [0.000, 0.000]) | 0.000 (0.000 [0.000, 0.000]) | 0.000 (0.000 [0.000, 0.000]) |


## Result 2: comparison with the first campaign (same formula, same epsilon split)

- N = 3 agrees with the first campaign at 0 us (bare 0.044 vs 0.061; XY4 0.033 vs 0.038) and at 2 us
  (bare -0.198 vs -0.178; XY4 -0.220 vs -0.222), within block noise.
- N = 4 does not agree. At 0 us the key fraction at n = 4096 is -0.183 (bare) and -0.194 (XY4) in the pooled
  data, and negative in both runs, against +0.054 in the first campaign.
- The N = 4 change is in the rates, not in the code. The circuits and transpiled depths are identical, and both
  runs agree. At 0 us the Q_AB values rise from 0.020 / 0.028 / 0.033 to 0.047 / 0.058 / 0.064 (bare), and
  Q_X from 0.069 to 0.109. The Z-basis all-ones fraction falls from 0.46 to 0.41.
- Attribution (single-party test, bare, 0 us): the probability that only Alice (q21) differs from the other three
  rises from 0.014 to 0.039. For parties 1, 2 and 3 the probability is unchanged (0.005 to 0.006, 0.006 to 0.005,
  0.011 to 0.011). The rise in every Q_AB therefore comes from Alice. Her readout error rose from 0.013 to 0.021
  (q21), which explains part of it; the rest is not separated from gate or coherence changes on q21.
  The q22 readout (0.005 to 0.022) does not show up in the party-1 pattern, so it is not the main cause.
- The first-campaign N = 4 values (0.44, 0.65, 1.23, 1.88, 2.33, 3.70 us) cannot be reproduced on this calibration.

## Result 3: what the dense grid changes for N = 3 (endpoint-only vs dense)

- At n = 4096, bare: endpoints-only interpolation gives 0.37 us, the dense grid 0.18 us, the first campaign
  0.51 us. The key fraction falls fastest at short delay, so the 0 to 2 us interpolation overstated the window.
- At n = 4096, XY4: 0.27 us (endpoints), 0.11 us (dense), 0.30 us (first campaign).
- At n = 1e4, bare: 1.29 us (endpoints), 0.92 us (dense), 1.34 us (first campaign). XY4: 1.17 us, 0.60 us,
  1.20 us. The dense grid moves the 1e4 crossings earlier by about 0.4 to 0.6 us. The first-campaign values
  match the endpoint-only interpolation, so the dense grid, not device drift, explains the shift for N = 3.
- At n = 1e6, bare: 2.47 us (interval 2.31 to beyond 2.56), XY4: 2.48 us (2.28 to beyond 2.56). Both lie
  between the measured 2.048 and 2.56 us points. The first-campaign XY4 value of 4.68 us was interpolated
  between the first campaign's 4 and 6 us points, so it is not supported by the measured 2 to 2.56 us data.

## Result 4: run-to-run

- N = 3 bare, n = 4096: run 1 0.21 us, run 2 0.14 us, pooled 0.18 us. The runs overlap.
- N = 3 XY4: run 1 0.12 us, run 2 0.07 us, pooled 0.11 us. The runs overlap.
- N = 4: closed at 0 us in both runs.
- Both runs used the same calibration. The spread covers shot and copy noise on one day only.

## Result 5: limitations

1. One calibration day. Both runs share a calibration, so the run-to-run spread covers shot and copy noise only,
   not day-to-day drift.
2. N = 4 chain drift. The N = 4 chain was degraded relative to the first campaign at submission. The scans ran on
   the current calibration; I did not wait for recalibration. Run 3 repeated N = 4 on that calibration and
   reproduced the closure at 0 us. Whether the first campaign's N = 4 values can return needs a recalibrated
   device, which is not available in this session.
3. Crossings are measured brackets with linear interpolation inside a 0.256 us step. The bracket is the honest
   statement. Intervals reflect shot and copy noise only.
4. The finite-key bound is the one-way projection (f = 1.16, leakage charged to all recipients), not the strict
   bound. The epsilon split is the first-campaign split. Error correction and privacy amplification were not run.
5. Nominal delays: XY4 elapsed time includes four 24 ns pulses (T + 96 ns). Bare elapsed time is the nominal delay
   plus the same circuit overhead.
6. The 2.56 us points lie outside the requested 0 to 2 us window; they only bracket the 1e4 and 1e6 crossings.
7. The first campaign's delays are nominal: its bare 2 us point is 1.984 us, its XY4 2 us point is 2.048 us. The
   comparison uses 2.048 us for R14.
8. The N = 3 XY4 crossing at n = 4096 (0.11 us) interpolates across the zero-delay circuit, which has no pulses.
   The shortest XY4 point (0.256 us) is already negative, so the window closes before the first XY4 point. Its
   interval reaches 0.00 us.
9. The N = 3 bare n = 4096 interval (0.08 to 0.36 us) extends past the 0.256 us point. The 0 to 0.256 us bracket
   is therefore not statistically firm. The limit is shot noise, not grid spacing.

## Run 3 (N = 4 repeat)

Chain 21, 22, 23, 16 only. Same nominal delays, circuits and shots as runs 1 and 2 (2 copies x 2048 shots).
Calibration of run 3: properties last updated 2026-12-27 17:27 IST (unchanged from runs 1 and 2).

### Zero crossings, N = 4 (bootstrap over runs, copies and shots; 2000 resamples)

| Arm | Data | Asymptotic | n=4096 | n=10^4 | n=10^6 |
|---|---|---|---|---|---|
| Bare | run 3 alone | 1.643 (median 1.417, 95% [0.691, 1.952]) | closed at 0 us | closed at 0 us | 0.255 (median 0.219, 95% [0.000, 0.592]) |
| Bare | runs 1+2 (pooled) | 1.450 (median 1.406, 95% [0.860, 1.583]) | closed at 0 us | closed at 0 us | 0.179 (median 0.180, 95% [0.112, 0.289]) |
| Bare | runs 1+2+3 (pooled) | 1.497 (median 1.453, 95% [0.910, 1.646]) | closed at 0 us | closed at 0 us | 0.186 (median 0.187, 95% [0.105, 0.562]) |
| XY4 | run 3 alone | 0.599 (median 0.596, 95% [0.391, 0.857]) | closed at 0 us | closed at 0 us | 0.172 (median 0.116, 95% [0.000, 0.403]) |
| XY4 | runs 1+2 (pooled) | 1.153 (median 0.959, 95% [0.344, 1.333]) | closed at 0 us | closed at 0 us | 0.217 (median 0.217, 95% [0.103, 0.495]) |
| XY4 | runs 1+2+3 (pooled) | 1.038 (median 0.734, 95% [0.407, 1.190]) | closed at 0 us | closed at 0 us | 0.213 (median 0.213, 95% [0.070, 0.392]) |

### Key fraction vs delay, N = 4 (run 3 alone and pooled runs 1+2+3)

| Arm | delay (us) | run 3: max Q_AB | run 3: Q_X | run 3: key asym | run 3: key n=4096 | run 3: key n=10^4 | run 3: key n=10^6 | 1+2+3: key n=4096 | 1+2+3: key n=10^6 |
|---|---|---|---|---|---|---|---|---|---|
| bare | 0.000 | 0.0715 | 0.1187 | 0.103 | -0.233 | -0.140 | 0.024 | -0.200 | 0.063 |
| bare | 0.256 | 0.0654 | 0.1375 | 0.074 | -0.238 | -0.151 | -0.000 | -0.259 | -0.024 |
| bare | 0.512 | 0.0808 | 0.1221 | 0.060 | -0.278 | -0.186 | -0.025 | -0.250 | 0.003 |
| bare | 0.768 | 0.0801 | 0.1340 | 0.029 | -0.295 | -0.207 | -0.054 | -0.282 | -0.037 |
| bare | 1.024 | 0.0732 | 0.1494 | 0.014 | -0.291 | -0.208 | -0.064 | -0.294 | -0.065 |
| bare | 1.280 | 0.0757 | 0.1396 | 0.030 | -0.286 | -0.200 | -0.050 | -0.293 | -0.051 |
| bare | 1.536 | 0.0757 | 0.1450 | 0.016 | -0.295 | -0.210 | -0.063 | -0.322 | -0.089 |
| bare | 1.792 | 0.0835 | 0.1492 | -0.022 | -0.333 | -0.250 | -0.106 | -0.345 | -0.130 |
| bare | 2.048 | 0.0779 | 0.1543 | -0.015 | -0.318 | -0.236 | -0.095 | -0.348 | -0.127 |
| bare | 2.560 | 0.0776 | 0.1614 | -0.031 | -0.327 | -0.248 | -0.111 | -0.366 | -0.157 |
| XY4 | 0.000 | 0.0735 | 0.1206 | 0.090 | -0.245 | -0.152 | 0.010 | -0.211 | 0.050 |
| XY4 | 0.256 | 0.0723 | 0.1279 | 0.074 | -0.252 | -0.162 | -0.005 | -0.257 | -0.010 |
| XY4 | 0.512 | 0.0745 | 0.1470 | 0.015 | -0.292 | -0.209 | -0.063 | -0.299 | -0.065 |
| XY4 | 0.768 | 0.0874 | 0.1470 | -0.030 | -0.345 | -0.261 | -0.116 | -0.311 | -0.072 |
| XY4 | 1.024 | 0.0938 | 0.1416 | -0.037 | -0.361 | -0.276 | -0.127 | -0.325 | -0.084 |
| XY4 | 1.280 | 0.0957 | 0.1511 | -0.068 | -0.383 | -0.301 | -0.158 | -0.352 | -0.124 |
| XY4 | 1.536 | 0.0903 | 0.1558 | -0.062 | -0.370 | -0.289 | -0.148 | -0.355 | -0.131 |
| XY4 | 1.792 | 0.0916 | 0.1455 | -0.040 | -0.359 | -0.275 | -0.128 | -0.364 | -0.136 |
| XY4 | 2.048 | 0.0896 | 0.1543 | -0.056 | -0.365 | -0.283 | -0.142 | -0.378 | -0.152 |
| XY4 | 2.560 | 0.1091 | 0.1528 | -0.114 | -0.435 | -0.353 | -0.211 | -0.420 | -0.199 |

### Comparison at 0 us and nominal 2 us (key fraction at n = 4096)

| Arm | first campaign 0 us | runs 1+2 0 us | run 3 0 us | first campaign 2 us | runs 1+2 2.048 us | run 3 2.048 us |
|---|---|---|---|---|---|---|
| bare | 0.054 | -0.183 | -0.233 | -0.188 | -0.363 | -0.318 |
| XY4 | 0.054 | -0.194 | -0.245 | -0.115 | -0.384 | -0.365 |

### Single-party test, Alice (q21) at 0 us, bare and XY4 (probability that only party j differs)

| Data | arm | party 0 (Alice, q21) | party 1 (q22) | party 2 (q23) | party 3 (q16) |
|---|---|---|---|---|---|
| first campaign | bare | 0.0139 | 0.0051 | 0.0056 | 0.0110 |
| runs 1+2 | bare | 0.0393 | 0.0062 | 0.0045 | 0.0114 |
| run 3 | bare | 0.0469 | 0.0073 | 0.0054 | 0.0117 |
| first campaign | XY4 | 0.0144 | 0.0051 | 0.0044 | 0.0103 |
| runs 1+2 | XY4 | 0.0419 | 0.0070 | 0.0039 | 0.0128 |
| run 3 | XY4 | 0.0483 | 0.0051 | 0.0037 | 0.0112 |

### Calibration at submission (N = 4 chain)

| Item | first campaign | run 1 (snapshot) | run 3 (snapshot) |
|---|---|---|---|
| q21 T1 / T2 (us) | 218.3 / 165.6 | 145.3 / 171.4 | 145.3 / 171.4 |
| q21 readout error | 0.0127 | 0.0206 | 0.0206 |
| q22 T1 / T2 (us) | 231.3 / 162.4 | 193.9 / 134.3 | 193.9 / 134.3 |
| q22 readout error | 0.0046 | 0.0215 | 0.0215 |
| q23 T1 / T2 (us) | 197.8 / 188.8 | 210.9 / 188.2 | 210.9 / 188.2 |
| q23 readout error | 0.0066 | 0.0042 | 0.0042 |
| q16 T1 / T2 (us) | 166.9 / 144.0 | 156.9 / 132.0 | 156.9 / 132.0 |
| q16 readout error | 0.0103 | 0.0092 | 0.0092 |
| CZ 21_22 error | 0.00266 | 0.00183 | 0.00183 |
| CZ 22_23 error | 0.00191 | 0.00158 | 0.00158 |
| CZ 23_16 error | 0.00268 | 0.00228 | 0.00228 |

properties_last_update: run 1 and run 3: 2026-12-27 17:27:08+05:30; run 3 captured 2026-12-28T16:00:14.240307+00:00.

Run 3 reading (added after the run):
- Run 3 reproduces the N = 4 closure at 0 us: bare -0.233 and XY4 -0.245 at n = 4096 (runs 1 and 2: -0.183 and
  -0.194). The three runs agree that the key is closed at 0 us on this calibration.
- The single-party test again places the rise in Alice (q21): P(only q21 differs) is 0.014 (first campaign),
  0.039 (runs 1+2) and 0.047 (run 3). Parties 1 to 3 do not change (0.004 to 0.013 in all data sets).
- The calibration of run 3 is the same as run 1 (properties last updated 2026-12-27 17:27 IST, the timestamp
  was not newer). q21 readout remains 0.021 and q22 readout 0.022. The run-3 snapshot was captured at
  2026-12-28 16:00 UTC. The drift is therefore not from a recalibration within the session.
- Asymptotic and 1e6 crossings of N = 4 vary between runs (bare asymptotic 1.64 [0.69, 1.95] in run 3, 1.45
  pooled; XY4 asymptotic 0.60 in run 3, 1.15 pooled). The asymptotic intervals are wide. The 1e6 crossings
  (0.17 to 0.26 us, intervals reaching 0.6 us) are poorly determined. Neither changes the N = 4 closure at n = 4096 and 1e4.
- Figure: `fig6_R3.pdf` / `fig6_R3.png` is the paper-style Figure 6 replacement. It overlays the first campaign
  (faded) with the new dense points (runs 1 and 2) and the run 3 N = 4 repeat (crosses). The paper's own figs
  folder is untouched.

## Deliverables in this folder

- `counts_job1.json`, `counts_job2.json`: raw counts (160 circuits per run, 2048 shots each), with delays,
  layouts, versions and QPU usage. No job IDs.
- `counts_job3_N4.json`: run 3, N = 4 only (80 circuits, 2 x 2048 shots each). No job IDs.
- `calibration_snapshot_job3_N4.json`, `transpiled_job3_N4.qasm3`: run 3 calibration and transpiled circuits.
- `results_run3.json`: run 3 crossings and rates. `fig6_R3.pdf` and `fig6_R3.png`: Figure 6 replacement (draft).
- `code/r14_run3.py` (run 3 analysis), `code/r14_fig6_R3.py` (Figure 6 replacement).
- `calibration_snapshot_job1.json`, `calibration_snapshot_job2.json`: backend calibration at submission.
- `transpiled_job1.qasm3`, `transpiled_job2.qasm3`: transpiled circuits as submitted.
- `results_R14.json`: key fraction and crossings per condition and block size.
- `tables_R14_generated.md`: tables generated by the analysis script.
- `draft_fig_R14_window.pdf`, `draft_fig_R14_window.png`: draft figure (the paper's Figure 6 is untouched).
- `code/r14_submit.py` (dry run and submission), `code/r14_analyze.py` (analysis), `code/r14_verify_c5.py`
  (verification copy of C5), `code/r14_figure.py` (draft figure).
- `_private_job_ids_R3.txt`: job IDs. Keep private.
