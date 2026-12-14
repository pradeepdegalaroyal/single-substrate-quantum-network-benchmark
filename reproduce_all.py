"""Rebuild every analysis and figure of "A Single-Substrate Benchmark for Quantum Network Primitives"
from the archived counts, and check the key
published numbers.

    python reproduce_all.py            (from the archive root or anywhere; offline, no IBM account)
    python reproduce_all.py --keep     (do not delete output/ before running)

Steps
  1. first-campaign data: analyze_batch{A,B,C,D}.py rebuild the four summary files from the raw counts
     (compared with the archived summaries), reproduce.py checks the original article numbers, and the
     revision reanalyses C1-C7 (plus the C2 noise model and the C8 audit and circuit rebuild) run.
  2. second-campaign data: postprocess_key.py (fixed seed 20261130) executes error correction,
     verification and privacy amplification on the per-shot raw keys, and compile_results.py runs every
     analyze_<GROUP>.py and rewrites RESULTS.md (compared with the archived file).
  3. Figures: make_figures.py writes figures 2, 4, 5 and 6 into figures/ (PDF). build_fig3.py collects the
     numbers of figure 3 into output/latex/. Figures 1 and 3 are LaTeX (pgfplots/TikZ). If pdflatex is installed
     they are compiled into output/latex/; otherwise the skip is reported and the archived figures/fig1.pdf and
     figures/fig3.pdf are kept. A missing LaTeX installation never makes the run fail.
  4. A check table compares the key published numbers with the reproduced ones (OK / MISMATCH).
Every log goes to output/logs/. The exit code is 0 only if every Python step runs and every check is OK.
Needs Python 3.11 with numpy, scipy, matplotlib, qiskit, qiskit-ibm-runtime (fake backends only) and
qiskit-aer (C2 noise model). See requirements.txt. pdflatex is optional.
"""
import glob, json, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "code")
FIRST = os.path.join(ROOT, "data", "first_campaign")
SECOND = os.path.join(ROOT, "data", "second_campaign")
OUT = os.path.join(ROOT, "output")
LOGS = os.path.join(OUT, "logs")
FIGS = os.path.join(ROOT, "figures")
LATEX_OUT = os.path.join(OUT, "latex")

STEPS = [
    # (label, script relative to code/)
    ("first-campaign batch A summary (Bell, Ramsey, echo)", "first_campaign/analyze_batchA.py"),
    ("first-campaign batch B summary (CKA storage windows)", "first_campaign/analyze_batchB.py"),
    ("first-campaign batch C summary (teleport, GHZ)", "first_campaign/analyze_batchC.py"),
    ("first-campaign batch D summary (swap tomography, BBM92)", "first_campaign/analyze_batchD.py"),
    ("first-campaign original article checks", "first_campaign/reproduce.py"),
    ("C1 composability prediction", "reanalysis/C1_composability_predict.py"),
    ("C2 noise model (Aer)", "reanalysis/c2_noise_model.py"),
    ("C2 noise sensitivity", "reanalysis/c2_noise_sensitivity.py"),
    ("C2 transpile check (FakeFez)", "reanalysis/c2_transpile_check.py"),
    ("C2 ensemble bootstrap", "reanalysis/c2_ensemble_bootstrap.py"),
    ("C3 Bell quadratures", "reanalysis/C3_bell_quadratures.py"),
    ("C3 GHZ phase", "reanalysis/C3_ghz_phase.py"),
    ("C4 finite key (first-campaign)", "reanalysis/C4_finite_key.py"),
    ("C4 X9 projection", "reanalysis/C4_x9_projection.py"),
    ("C5 throughput", "reanalysis/C5_throughput.py"),
    ("C5 windows (first pass)", "reanalysis/C5_windows.py"),
    ("C5 windows, C4 bound", "reanalysis/C5_windows_C4bound.py"),
    ("C5 windows, final (Table 4)", "reanalysis/C5_windows_final.py"),
    ("C6 error attribution", "reanalysis/C6_attribution.py"),
    ("C7 bootstrap", "reanalysis/C7_bootstrap.py"),
    ("C8 audit numbers", "reanalysis/c8_audit_numbers.py"),
    ("C8 first-campaign logical circuit rebuild", "reanalysis/c8_export_sept_circuits.py"),
    ("Nov KEY executed post-processing", "hw/postprocess_key.py"),
    ("Nov compile_results (RESULTS.md)", "hw/compile_results.py"),
    ("Figures 2, 4, 5, 6", "make_figures.py"),
    ("Figure 3 numbers (build_fig3)", "build_fig3.py"),
]

FIG_EXPECTED = ["fig2.pdf", "fig4.pdf", "fig5.pdf", "fig6.pdf"]
LATEX_FIGS = [("fig1", "fig1_system_standalone.tex"), ("fig3", "fig3_swap_key.tex")]


def run_steps():
    env = dict(os.environ, AQT_OUT=OUT, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
               PYTHONIOENCODING="utf-8")
    ok = True
    for label, rel in STEPS:
        t0 = time.time()
        log = os.path.join(LOGS, os.path.splitext(os.path.basename(rel))[0] + ".txt")
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run([sys.executable, "-B", os.path.join(CODE, rel)], cwd=ROOT, env=env,
                               stdout=fh, stderr=subprocess.STDOUT)
        status = "ok" if r.returncode == 0 else "FAILED (rc %d, see %s)" % (r.returncode, os.path.relpath(log, ROOT))
        ok &= r.returncode == 0
        print("  %-46s %6.1f s  %s" % (label, time.time() - t0, status), flush=True)
    return ok


def run_latex():
    """Compile figures 1 and 3 when pdflatex exists. Never raises; returns the names compiled."""
    if shutil.which("pdflatex") is None:
        print("  LaTeX figures 1 and 3: pdflatex not found, skipped (archived figures/fig1.pdf and "
              "figures/fig3.pdf are kept)", flush=True)
        return []
    done = []
    for stem, src in LATEX_FIGS:
        t0 = time.time()
        work = os.path.join(LATEX_OUT, stem)
        os.makedirs(work, exist_ok=True)
        shutil.copy2(os.path.join(FIGS, src), os.path.join(work, src))
        if stem == "fig3":                       # fig3 reads the numbers written by build_fig3.py
            shutil.copy2(os.path.join(LATEX_OUT, "fig3_values.tex"), os.path.join(work, "fig3_values.tex"))
        log = os.path.join(LOGS, "latex_%s.txt" % stem)
        rc = None
        try:
            with open(log, "w", encoding="utf-8") as fh:
                r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", src], cwd=work,
                                   stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, timeout=600)
            rc = r.returncode
        except (OSError, subprocess.SubprocessError) as e:
            rc = repr(e)
        pdf = os.path.join(work, os.path.splitext(src)[0] + ".pdf")
        if rc == 0 and os.path.exists(pdf):
            done.append(stem)
            status = "ok, written to output/latex/%s/" % stem
        else:
            status = "WARNING: not compiled (rc %s, see %s); archived figure kept" % (rc, os.path.relpath(log, ROOT))
        print("  %-46s %6.1f s  %s" % ("LaTeX %s (pdflatex)" % stem, time.time() - t0, status), flush=True)
    return done


# ---------------------------------------------------------------- helpers for the checks
def log(name):
    with open(os.path.join(LOGS, name + ".txt"), encoding="utf-8") as f:
        return f.read()


def jload(*p):
    with open(os.path.join(*p), encoding="utf-8") as f:
        return json.load(f)


def grab(text, pattern, cast=float, group=1):
    m = re.search(pattern, text)
    return cast(m.group(group)) if m else None


def text_equal(a, b):
    with open(a, encoding="utf-8") as fa, open(b, encoding="utf-8") as fb:
        return fa.read().replace("\r\n", "\n") == fb.read().replace("\r\n", "\n")


ROWS = []


def check(name, got, want, tol, source):
    if isinstance(want, bool) or want is None or isinstance(want, str):
        ok = got == want
    else:
        ok = got is not None and abs(got - want) <= tol
    ROWS.append((name, source, want, got, "OK" if ok else "MISMATCH"))


def fmt(v):
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return str(v)
    if float(v).is_integer() and abs(v) >= 100:
        return "%d" % v
    return "%.4g" % v


def checks():
    S = "RESULTS.md"
    D = "02_results_decisions"
    # ---------------- first-campaign
    same = all(jload(FIRST, "batch%s_summary.json" % b) == jload(OUT, "first_campaign", "batch%s_summary.json" % b)
               for b in "ABCD")
    check("first-campaign summaries A-D rebuilt from counts = archived", same, True, 0, "data/first_campaign")
    rp = log("reproduce")
    check("first-campaign reproduce.py: number of OK checks", rp.count("OK "), 35, 0, "reproduce.py")
    check("first-campaign reproduce.py: number of MISMATCH", rp.count("MISMATCH"), 0, 0, "reproduce.py")
    C = jload(OUT, "first_campaign", "batchC_summary.json")
    Dd = jload(OUT, "first_campaign", "batchD_summary.json")
    check("first-campaign teleport six-state mean", C["teleport"]["mean"], 0.9515, 5e-5, D + " #1")
    check("first-campaign teleport sd across reps", C["teleport"]["mean_sd"], 0.0013, 5e-5, "C8 audit")
    check("first-campaign swap F (tomography)", Dd["swap"]["tomography"]["mean"], 0.8702, 5e-5, "task / C2")
    check("first-campaign GHZ_4 fidelity", C["ghz"]["4"]["mean"], 0.902, 5e-4, D + " #1")
    check("first-campaign GHZ_8 fidelity", C["ghz"]["8"]["mean"], 0.797, 5e-4, D + " #1")
    c4 = log("C4_finite_key")
    l5319 = grab(c4, r"Supp\. Thm 2\s*:.*?l = (\d+) bits", int)
    check("first-campaign BBM92 finite key, T12 Supp. Thm 2 (bits)", l5319, 5319, 0, "Section 8")
    rateD = grab(log("C5_throughput"), r"rate D ([\d.]+)/s")
    check("first-campaign key rate, 5319 bits / (24576 rounds / rate D) (bit/s)",
          (l5319 / (24576 / rateD)) if (l5319 and rateD) else None, 786, 0.5, "Section 8 throughput")
    win = log("C5_windows_final")
    table4 = [("N=3 bare n=inf", 2.66), ("N=3 XY4  n=inf", 6.15), ("N=4 bare n=inf", 2.78), ("N=4 XY4  n=inf", 4.67),
              ("N=3 bare n=4096", 0.51), ("N=3 XY4  n=4096", 0.30), ("N=4 bare n=4096", 0.44), ("N=4 XY4  n=4096", 0.65),
              ("N=3 bare n=1000000", 2.33), ("N=3 XY4  n=1000000", 4.68), ("N=4 bare n=1000000", 2.33),
              ("N=4 XY4  n=1000000", 3.70)]
    for tag, want in table4:
        got = grab(win, re.escape(tag) + r"\s+([\d.]+) \|")
        check("Table 4 crossing %s (us)" % " ".join(tag.split()), got, want, 0.005, D + " #9")
    for tag, lo, hi in (("N=3 bare n=inf", 2.47, 2.81), ("N=4 bare n=inf", 2.54, 3.04),
                        ("N=3 XY4  n=inf", 5.64, 7.99), ("N=4 XY4  n=inf", 3.99, 5.09)):
        m = re.search(re.escape(tag) + r"\s+[\d.]+ \|\s+[\d.]+ \[\s*([\d.]+),\s*([\d.]+)\]", win)
        got = (float(m.group(1)), float(m.group(2))) if m else None
        check("Table 4 95%% CI %s (us)" % " ".join(tag.split()), str(got), str((lo, hi)), 0, D + " #9")
    same = True
    for b in sorted(os.listdir(os.path.join(FIRST, "circuits_logical"))):
        a = jload(FIRST, "circuits_logical", b, "manifest.json")
        r = jload(OUT, "first_campaign", "circuits_logical_rebuilt", b, "manifest.json")
        a.pop("written_utc", None); r.pop("written_utc", None)
        same &= a == r
    check("first-campaign 519 logical circuits rebuilt = archived manifests", same, True, 0, "C8e")
    bt = jload(OUT, "reanalysis", "c8_export_sept_circuits_out.json")["batches"].values()
    check("first-campaign circuits: rebuilt specs matching records", sum(b["records"] - b["spec_mismatches"] for b in bt), 519, 0, "C8e")
    check("first-campaign circuits: FakeFez depth matches", sum(b["depth_match"] for b in bt), 519, 0, "C8e")
    check("first-campaign circuits: FakeFez 2q-gate count matches", sum(b["n2q_match"] for b in bt), 519, 0, "C8e")

    # ---------------- second-campaign
    check("Nov RESULTS.md regenerated = archived", text_equal(os.path.join(SECOND, S), os.path.join(OUT, "second_campaign", S)),
          True, 0, S)
    check("Nov KEY_postprocessing.json regenerated = archived",
          jload(SECOND, "KEY_postprocessing.json") == jload(OUT, "second_campaign", "KEY_postprocessing.json"), True, 0,
          "KEY_postprocessing.json")
    R = open(os.path.join(OUT, "second_campaign", S), encoding="utf-8").read()
    check("Total billed QPU time, 16 jobs (s)", grab(R, r"Total billed QPU time: (\d+) s", int), 365, 0, S)
    # 15 jobs: KEY 2, LINK 3, GHZ 2, MEM 3, DIAG 2, X3B 3.
    check("Number of second-campaign jobs (job table)", len(re.findall(r"^\| (KEY|LINK|GHZ|MEM|DIAG|X3B) \| \d", R, re.M)),
          15, 0, S)
    check("Number of second-campaign job files", len(glob.glob(os.path.join(SECOND, "*_job[0-9].json"))), 15, 0, "data/second_campaign")
    for key, want, tol in (("F_def", 0.9524, 5e-5), ("F_ff", 0.9444, 5e-5), ("dF_tel", -0.0080, 5e-5),
                           ("Fswap_def", 0.8774, 5e-5), ("Fswap_ff", 0.7978, 5e-5), ("dF_swap", -0.0797, 5e-5),
                           ("x3_meas", 0.6993, 5e-5), ("x3_pred_ideal_ops", 0.8652, 5e-5)):
        check("LINK %s mean (3 jobs)" % key, grab(R, r"\n  %s\s+(-?[\d.]+)\s+sd" % key), want, tol, S)
    check("LINK F_def between-job sd", grab(R, r"\n  F_def\s+-?[\d.]+\s+sd ([\d.]+)"), 0.0021, 5e-5, S)
    check("LINK Fswap_def between-job sd", grab(R, r"\n  Fswap_def\s+-?[\d.]+\s+sd ([\d.]+)"), 0.0089, 5e-5, S)
    check("Swap deferred, as quoted (0.877)", grab(R, r"\n  Fswap_def\s+(-?[\d.]+)"), 0.877, 5e-4, D + " #1")
    check("ff teleport margin over 2/3", grab(R, r"margin: ([\d.]+)"), 0.2778, 5e-5, S)
    for key, want in (("F_pred", 0.8653), ("F_meas", 0.7858), ("delta", -0.0796), ("F_pc", 0.8174),
                      ("delta_pc", -0.0480)):
        check("X3B %s mean (3 jobs)" % key, grab(R, r"\n  %s\s+mean ([+-][\d.]+)" % key), want, 5e-5, S)
    for key, want in (("x7_N4_F_max", 0.8910), ("x7_N8_F_max", 0.7641), ("x7_N8_F_max_corr", 0.8535),
                      ("x7_N2_F_max", 0.9219), ("x7_N6_F_max", 0.8235)):
        check("GHZ %s mean (2 jobs)" % key, grab(R, r"\n  %s\s+([\d.]+)\s+sd" % key), want, 5e-5, S)
    check("X6 in-context CZ error eps_ctx", grab(R, r"\n  eps_ctx\s+([\d.]+)\s+sd"), 0.0010, 5e-5, S)
    m = re.search(r"'ratio_exp': \(([\d.]+), ([\d.]+)\)", R)
    check("XY4/bare coherence-time ratio (exp)", float(m.group(1)) if m else None, 1.26, 0.005, D + " #6")
    check("XY4/bare ratio sd", float(m.group(2)) if m else None, 0.08, 0.005, D + " #6")
    check("tau_bare exp (us)", grab(R, r"'tau_bare_exp': \(([\d.]+),"), 57.1, 0.05, D + " #6")
    check("tau_XY4 exp (us)", grab(R, r"'tau_xy4_exp': \(([\d.]+),"), 72.4, 0.05, D + " #6")
    check("XY4/bare ratio, stretched", grab(R, r"'ratio_stretch': \(([\d.]+),"), 1.32, 0.005, D + " #6")
    check("Ramsey T2* mean of 3 jobs (us)", grab(R, r"ramsey_T2s_us\s+([\d.]+)"), 89.795, 5e-4, S)
    check("Echo tau mean of 3 jobs (us)", grab(R, r"echo_tau_us\s+([\d.]+)"), 119.413, 5e-4, S)
    check("KEY BBM92 Q_Z", grab(R, r"Q_Z ([\d.]+)  Q_X"), 0.0221, 5e-5, S)
    check("KEY BBM92 Q_X", grab(R, r"Q_Z [\d.]+  Q_X ([\d.]+)"), 0.0231, 5e-5, S)
    check("KEY BBM92 T12 projection (bits)", grab(R, r"T12 Supp\. Thm 2 key length: (\d+) bits", int), 12530, 0, S)
    strict = [int(x) for x in re.findall(r"G18 Thm 3 strict (\d+) bits", R)]
    check("KEY CKA3 G18 Thm 3 strict (bits)", strict[0] if strict else None, 3060, 0, S)
    check("KEY CKA4 G18 Thm 3 strict (bits)", strict[1] if len(strict) > 1 else None, 2575, 0, S)
    P = {r["circuit"]: r for r in jload(OUT, "second_campaign", "KEY_postprocessing.json")["results"]}
    for cid, want in (("KEY_bbm92", 12121), ("KEY_cka3", 7072), ("KEY_cka4", 4538)):
        check("Executed final key %s (bits)" % cid, P[cid]["ell"], want, 0, "KEY_postprocessing.json")
        check("Executed keys identical, %s" % cid, P[cid]["final_keys_identical"], True, 0, "KEY_postprocessing.json")
    check("BBM92 executed bits per round (12121/65536)", P["KEY_bbm92"]["ell"] / 65536.0, 0.185, 5e-4, D + " #8")

    # ---------------- figures
    for f in FIG_EXPECTED:
        p = os.path.join(FIGS, f)
        check("figure %s regenerated" % f, os.path.exists(p) and os.path.getmtime(p) >= T_START - 1, True, 0, "figures/")
    for stem, _ in LATEX_FIGS:
        check("figure %s present" % stem, os.path.exists(os.path.join(FIGS, stem + ".pdf")), True, 0, "figures/")


def main():
    global T_START
    T_START = time.time()
    keep = "--keep" in sys.argv
    if not keep and os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(LATEX_OUT, exist_ok=True)
    print("Reproducing the article from the archived data (offline)\n")
    ok_steps = run_steps()
    run_latex()
    print()
    try:
        checks()
    except Exception as e:                       # a missing output is a failure, not a crash
        ROWS.append(("check table aborted: %r" % (e,), "-", "-", "-", "MISMATCH"))
    w = max(len(r[0]) for r in ROWS)
    print("%-*s  %-26s %12s %12s  %s" % (w, "Quantity", "Source", "Published", "Reproduced", "Status"))
    print("-" * (w + 70))
    for name, src, want, got, st in ROWS:
        print("%-*s  %-26s %12s %12s  %s" % (w, name, src[:26], fmt(want), fmt(got), st))
    n_bad = sum(r[4] != "OK" for r in ROWS)
    print("-" * (w + 70))
    print("%d checks: %d OK, %d MISMATCH; steps %s; runtime %.0f s"
          % (len(ROWS), len(ROWS) - n_bad, n_bad, "all ran" if ok_steps else "SOME FAILED", time.time() - T_START))
    sys.exit(0 if (ok_steps and n_bad == 0) else 1)


if __name__ == "__main__":
    main()
