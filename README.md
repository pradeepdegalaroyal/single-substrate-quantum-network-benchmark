# A Single-Substrate Benchmark for Quantum Network Primitives: replication archive

Data and code for the article "A Single-Substrate Benchmark for Quantum Network Primitives".

The archive holds the raw counts of every run, the calibration data, the circuits, and the acquisition
and analysis code. One command rebuilds the analyses and figures from the counts and checks the key
numbers of the article. It runs offline and needs no quantum computing account.

## Contents

```
README.md                  this file
CITATION.cff               citation details (used by the GitHub "Cite this repository" button)
reproduce_all.py           one command: analyses, figures, check table
requirements.txt           package versions used to build and test the archive
xy4_schedules.md           XY4 sequence, pulse durations and spacing
data/
  first_campaign/          raw counts of the four first-campaign runs, summaries, calibration snapshot,
                           qubit chains, and the 519 logical circuits (QPY, OpenQASM 3, manifest)
  second_campaign/           raw counts of the 15 second-campaign runs (<GROUP>_job<k>.json: counts per circuit,
                           per-shot bitstrings for KEY, timestamps, usage, versions, XY4 schedules),
                           KEY post-processing results, the second-campaign results summary (all numbers),
                           calibration data before each run, and the transpiled and logical circuits
  third_campaign/          storage-window runs at dense delays from 0 to 2.56 us (counts_job<k>.json, two copies
                           of 2048 shots per circuit), calibration snapshot and transpiled circuits of each run,
                           results (results_R14.json, results_run3.json, results_R14.md, tables_R14_generated.md)
code/
  paths.py                 archive-relative paths used by every script
  first_campaign/          first-campaign analysis (analyze_batch*.py, reproduce.py) and its acquisition code
  reanalysis/              reanalyses of the first-campaign data (composability, noise model, GHZ phase,
                           finite key, storage windows, error attribution, bootstrap, circuit rebuild)
  third_campaign/          third-campaign analysis (r14_analyze.py, r14_run3.py), the check that the window
                           pipeline reproduces the first-campaign Table 6 values (r14_verify_c5.py), Figure 6
                           (r14_fig6_R3.py) and the acquisition code (r14_submit.py)
  hw/                      second-campaign analysis (analyze_<GROUP>.py, postprocess_key.py, compile_results.py)
                           and the campaign code (builders, transpilation, submission)
  circuits_c2.py           teleportation and swap circuits (deferred and feed-forward)
  archive_utils.py         archiving helpers
  make_figures.py          data figures 2, 4, 5 and 6
  build_fig3.py            numbers of figure 3
figures/
  fig1.pdf ... fig6.pdf    figures of the article
  fig1_system_standalone.tex, fig3_swap_key.tex   LaTeX sources of figures 1 and 3
output/                    created by reproduce_all.py: logs, rebuilt summaries, analysis results
```

## Reproduce

```
python -m venv .venv
.venv\Scripts\activate            (Windows)   or   source .venv/bin/activate   (Linux, macOS)
pip install -r requirements.txt
python reproduce_all.py
```

`reproduce_all.py` rebuilds every summary and figure into `output/` and ends with a check table (quantity,
source, published value, reproduced value, OK or MISMATCH). It exits with code 0 only when every step runs
and every check is OK. Set `AQT_OUT` to write `output/` elsewhere. Pass `--keep` to keep an existing `output/`.

The third-campaign analysis runs separately and writes into `output/third_campaign/`:

```bash
python code/third_campaign/r14_analyze.py
python code/third_campaign/r14_run3.py
python code/third_campaign/r14_fig6_R3.py
```

`r14_fig6_R3.py` needs `output/reanalysis/C5_windows_final_out.json`, so run `reproduce_all.py` first.
The regenerated `results_R14.json` and `results_run3.json` match the files in `data/third_campaign/`.
The acquisition script reads the path of your own IBM key file from `QISKIT_KEY_FILE`. No key is part of this archive.

Figures 1 and 3 are LaTeX (pgfplots and TikZ). When `pdflatex` is installed, `reproduce_all.py` compiles
them into `output/latex/`. When it is not installed, the script reports the skip and keeps the archived
PDFs in `figures/`. LaTeX is optional.

## Requirements

- Python 3.11
- numpy, scipy, matplotlib, qiskit, qiskit-ibm-runtime, qiskit-aer (versions in `requirements.txt`)
- Optional: `pdflatex` with the pgfplots and TikZ packages, for figures 1 and 3

The runs use the fake backend of `qiskit-ibm-runtime` and the local simulator of `qiskit-aer`. No step
contacts a remote service.

## Licence

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.
Applies to the data, figures and code.

## Citation

If you use this code or data, please cite:

Degala Chenchupradeep, "A Single-Substrate Benchmark for Quantum Network Primitives: replication archive,"
GitHub, 2027. https://github.com/pradeepdegalaroyal/single-substrate-quantum-network-benchmark

```bibtex
@software{chenchupradeep2027benchmark,
  author = {Chenchupradeep, Degala},
  title  = {A Single-Substrate Benchmark for Quantum Network Primitives: replication archive},
  year   = {2027},
  url    = {https://github.com/pradeepdegalaroyal/single-substrate-quantum-network-benchmark}
}
```
