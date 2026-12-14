# A Single-Substrate Benchmark for Quantum Network Primitives: replication archive

Data and code for the article "A Single-Substrate Benchmark for Quantum Network Primitives".

The archive holds the raw counts of every run, the calibration data, the circuits, and the acquisition
and analysis code. One command rebuilds the analyses and figures from the counts and checks the key
numbers of the article. It runs offline and needs no quantum computing account.

## Contents

```
README.md                  this file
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
code/
  paths.py                 archive-relative paths used by every script
  first_campaign/          first-campaign analysis (analyze_batch*.py, reproduce.py) and its acquisition code
  reanalysis/              reanalyses of the first-campaign data (composability, noise model, GHZ phase,
                           finite key, storage windows, error attribution, bootstrap, circuit rebuild)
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
