# XY4 dynamical-decoupling schedules

This file gives the XY4 sequence, the pulse spacing and the pulse durations used in both campaigns on `ibm_fez`.
The second-campaign values come from the `xy4_schedule` entry that each MEM and GHZ job file stores
(`data/second_campaign/MEM_job*.json`, `GHZ_job*.json`). The campaign wrote that entry at submission with
`archive_utils.xy4_schedule_report()`, from the ALAP-scheduled transpiled circuit and the backend target of that day.
`python code/hw/xy4_tables.py` prints the full per-job, per-qubit table again from the job files.
The first-campaign values come from the acquisition scripts (`code/first_campaign/step2_coherence.py`,
`step3_t5_dense.py`) and the circuit rebuild (`code/reanalysis/c8_export_sept_circuits.py`).

## Sequence (both campaigns)

Every idle qubit gets the same left-aligned XY4 block:

```
| barrier | delay tau | barrier | X | barrier | delay tau | barrier | Y | barrier |
            delay tau | barrier | X | barrier | delay tau | barrier | Y | barrier |  (then basis change, measure)
X = one x pulse;  Y = rz(pi) (virtual frame change) + one x pulse
```

- The pulses act on all idle qubits at the same time, because of the barriers.
- A static Z error changes sign over the four tau segments (+, -, +, -) in the toggling frame, so static detuning cancels.
- This block is a cyclic shift of the symmetric form tau/2-X-tau-Y-tau-X-tau-Y-tau/2. It is not that symmetric form, and it is not the runtime's built-in XY4.
- Runtime dynamical decoupling was off in both campaigns. The scripts set no sampler options, and `dynamical_decoupling.enable` defaults to False in qiskit-ibm-runtime 0.47.0.

## second-campaign (MEM and GHZ groups)

Device constants of the day, stored in each job file under `timing`: dt = 4 ns, x pulse t_pi = 24 ns (24 ns on both q127 and q137), CZ = 68 ns on 21-22, 22-23 and 23-16, measurement 1.66 us.

### MEM, X4: Bell pair on (127, 137), XY4 arm

Nominal idle T = 7936, 16128, 28160, 44032 and 59904 ns (multiples of 256 ns); tau = T/4.
The bare arm idles T + 4 t_pi, so both arms last the same total time.
All three MEM jobs (`MEM_job1..3`) have identical schedules. Times are relative to the start of the circuit.

| T (ns) | tau (ns) | Qubit | Pulses | t_pi (ns) | Idle window (ns) | Free delay in window (ns) | First pulse after window start (ns) | Gap between pulses (ns) | Centre spacing (ns) | Pulse start times (ns) |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 7936 | 1984 | 127 | X Y X Y | 24 | 8080 | 7960 | 2008 | 1984 | 2008 | 2100, 4108, 6116, 8124 |
| 7936 | 1984 | 137 | X Y X Y | 24 | 8080 | 7936 | 2008 | 1984 | 2008 | 2100, 4108, 6116, 8124 |
| 16128 | 4032 | 127 | X Y X Y | 24 | 16272 | 16152 | 4056 | 4032 | 4056 | 4148, 8204, 12260, 16316 |
| 16128 | 4032 | 137 | X Y X Y | 24 | 16272 | 16128 | 4056 | 4032 | 4056 | 4148, 8204, 12260, 16316 |
| 28160 | 7040 | 127 | X Y X Y | 24 | 28304 | 28184 | 7064 | 7040 | 7064 | 7156, 14220, 21284, 28348 |
| 28160 | 7040 | 137 | X Y X Y | 24 | 28304 | 28160 | 7064 | 7040 | 7064 | 7156, 14220, 21284, 28348 |
| 44032 | 11008 | 127 | X Y X Y | 24 | 44176 | 44056 | 11032 | 11008 | 11032 | 11124, 22156, 33188, 44220 |
| 44032 | 11008 | 137 | X Y X Y | 24 | 44176 | 44032 | 11032 | 11008 | 11032 | 11124, 22156, 33188, 44220 |
| 59904 | 14976 | 127 | X Y X Y | 24 | 60048 | 59928 | 15000 | 14976 | 15000 | 15092, 30092, 45092, 60092 |
| 59904 | 14976 | 137 | X Y X Y | 24 | 60048 | 59904 | 15000 | 14976 | 15000 | 15092, 30092, 45092, 60092 |

The pulses on q127 and q137 start at the same times. In the scheduled circuit q127 carries 24 ns more delay inside the same window than q137 (for example 7960 vs 7936 ns at T = 7936 ns); the pulse times are unchanged.

### GHZ, X6: matched test on GHZ_4 (21, 22, 23, 16), XY4 arm

The XY4 arm fills the same time T_k as k pairs of added CZ gates: T_k = 544 ns (k = 4) and 1088 ns (k = 8).
tau = (T_k - 4 t_pi)/4, rounded to 4 ns: 112 ns and 248 ns. Both GHZ jobs (`GHZ_job1`, `GHZ_job2`) have identical schedules.

| Config | tau (ns) | Qubit | Pulses | t_pi (ns) | Idle window (ns) | Free delay in window (ns) | First pulse after window start (ns) | Gap between pulses (ns) | Centre spacing (ns) | Pulse start times (ns) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| xy4, k = 4 | 112 | 16 | X Y X Y | 24 | 592 | 448 | 136 | 112 | 136 | 412, 548, 684, 820 |
| xy4, k = 4 | 112 | 21 | X Y X Y | 24 | 776 | 656 | 320 | 112 | 136 | 412, 548, 684, 820 |
| xy4, k = 4 | 112 | 22 | X Y X Y | 24 | 684 | 564 | 228 | 112 | 136 | 412, 548, 684, 820 |
| xy4, k = 4 | 112 | 23 | X Y X Y | 24 | 592 | 472 | 136 | 112 | 136 | 412, 548, 684, 820 |
| xy4, k = 8 | 248 | 16 | X Y X Y | 24 | 1136 | 992 | 272 | 248 | 272 | 548, 820, 1092, 1364 |
| xy4, k = 8 | 248 | 21 | X Y X Y | 24 | 1320 | 1200 | 456 | 248 | 272 | 548, 820, 1092, 1364 |
| xy4, k = 8 | 248 | 22 | X Y X Y | 24 | 1228 | 1108 | 364 | 248 | 272 | 548, 820, 1092, 1364 |
| xy4, k = 8 | 248 | 23 | X Y X Y | 24 | 1136 | 1016 | 272 | 248 | 272 | 548, 820, 1092, 1364 |

The idle windows differ per qubit because the GHZ preparation frees q21 first (window opens at 92 ns) and q23 and q16 last (276 ns). The four qubits receive their pulses at the same times.

## first-campaign (batches A and B)

Construction per idle qubit as above, with

```
T   = bare idle = nominal delay rounded to a multiple of 64 ns
tau = T/4 rounded to a multiple of 64 ns
```

Python's `round` rounds half to even, so 4 us becomes 3968 ns. The bare arm uses one delay T per qubit.

| Batch | Nominal (us) | Bare delay T (ns) | tau (ns) | Pulses | XY4 free evolution 4 tau (ns) | XY4 total if t_pi = 24 ns (ns) |
|---|---:|---:|---:|---:|---:|---:|
| A, Bell (127, 137) | 10 | 9984 | 2496 | 4 | 9984 | 10080 |
| | 20 | 19968 | 4992 | 4 | 19968 | 20064 |
| | 40 | 40000 | 9984 | 4 | 39936 | 40032 |
| | 80 | 80000 | 19968 | 4 | 79872 | 79968 |
| | 140 | 140032 | 35008 | 4 | 140032 | 140128 |
| | 200 | 200000 | 49984 | 4 | 199936 | 200032 |
| B, GHZ N = 3 (127, 137, 147) and N = 4 (21, 22, 23, 16) | 2 | 1984 | 512 | 4 | 2048 | 2144 |
| | 4 | 3968 | 1024 | 4 | 4096 | 4192 |
| | 6 | 6016 | 1536 | 4 | 6144 | 6240 |
| | 8 | 8000 | 1984 | 4 | 7936 | 8032 |
| | 10 | 9984 | 2496 | 4 | 9984 | 10080 |
| | 14 | 14016 | 3520 | 4 | 14080 | 14176 |
| | 20 | 19968 | 4992 | 4 | 19968 | 20064 |

Pulse spacing: the free gap between pulses is tau, and the centre-to-centre spacing is tau + t_pi. The first pulse starts tau after the idle window opens. The last Y pulse sits directly before the measurement-basis change.

What is not known for first-campaign:

1. **The x pulse duration on 3 first-campaign is UNVERIFIED.** The first-campaign calibration snapshot does not record single-qubit gate durations. The table assumes 24 ns, the FakeFez value and the value measured on 30 second-campaign.
2. The first-campaign transpiled circuits were not saved, so the scheduled pulse times were not recorded. Rebuilding the logical circuits and scheduling them against FakeFez (N = 3, 4 us) gives X, Y, X, Y on q127, q137 and q147 with a centre spacing of 1048 ns (= 1024 + 24 ns); q127 idles about 108 ns longer than the other two because it waits for the second CZ (`output/reanalysis/c8_export_sept_circuits_out.json`). This is a reconstruction, not the record.
3. At the same nominal delay, the first-campaign bare and XY4 circuits do not idle for the same time. At 4 us: bare 3968 ns, XY4 4096 ns free evolution plus four pulses (4192 ns if t_pi = 24 ns), which is 5.6 % longer. The second-campaign MEM design removes this difference (bare arm idles T + 4 t_pi).
