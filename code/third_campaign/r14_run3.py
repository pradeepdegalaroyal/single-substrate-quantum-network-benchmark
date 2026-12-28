"""Run 3 analysis: N = 4 repeat on chain 21, 22, 23, 16 (same delays, same shots as runs 1 and 2).

Uses the validated functions of r14_analyze.py unchanged (formula, pinned epsilon split, bit tables,
hierarchical bootstrap). Copies 4 and 5 are run 3 (group 2 in the hierarchical bootstrap).

Run:  python -I r14_run3.py
Writes: results_run3.json, and appends the section 'Run 3 (N = 4 repeat)' to tables_R14_generated.md.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r14_analyze as ra  # noqa: E402

NEW = ra.NEW
D2, COP2, DEL2, _ = ra.load_new()
ra.DEL2 = DEL2

d3 = json.load(open(os.path.join(NEW, "counts_job3_N4.json")))
D = dict(D2)
for r in d3["records"]:
    N = r["N"]; outs = ra.TAB[N][0]
    v = np.zeros(2 ** N)
    for k_, c in r["counts"].items():
        v[outs.index(k_.replace(" ", "")[-N:])] += c
    D[(N, bool(r["dd"]), float(r["delay_us"]), r["basis"], 4 + r["rep"])] = v
assert sorted({float(r["delay_us"]) for r in d3["records"]}) == DEL2

ra.CONDS = [(4, False), (4, True)]          # N = 4 only
R3 = ra.run_analysis(D, [4, 5], DEL2, "run 3 alone", nboot=2000)
P12 = ra.run_analysis(D, [0, 1, 2, 3], DEL2, "runs 1+2", nboot=2000)
P123 = ra.run_analysis(D, [0, 1, 2, 3, 4, 5], DEL2, "runs 1+2+3", nboot=2000)
FIRST = ra.run_analysis(ra.D1, ra.COP1, ra.DEL1, "first campaign", nboot=200)


def fmt(v):
    return "-" if (v is None or (isinstance(v, float) and math.isnan(v))) else "%.3f" % v


def fc(v):
    return "> %.3f" % DEL2[-1] if (math.isnan(v) or math.isinf(v)) else "%.3f" % v


def cell(d):
    if d["point"] == 0.0 and d["rates"][0] <= 0:
        return "closed at 0 us"
    if (math.isnan(d["point"]) or math.isinf(d["hi"])) and math.isinf(d["lo"]):
        return "> %.3f (not resolved)" % DEL2[-1]
    return "%s (median %s, 95%% [%s, %s])" % (fc(d["point"]), fc(d["med"]), fc(d["lo"]), fc(d["hi"]))


def single_party(vz, N=4):
    outs = ra.TAB[N][0]; out = []
    for j in range(N):
        p = 0.0
        for b, prob in zip(outs, vz):
            bits = [int(b[-1 - q]) for q in range(N)]
            others = [bits[q] for q in range(N) if q != j]
            if len(set(others)) == 1 and bits[j] != others[0]:
                p += prob
        out.append(p)
    return out


def zvec(Dd, copies, dd, u):
    vz = sum(Dd[(4, dd, u, "Z", c)] for c in copies)
    return vz / vz.sum()


L = []
L.append("## Run 3 (N = 4 repeat)")
L.append("")
L.append("Chain 21, 22, 23, 16 only. Same nominal delays, circuits and shots as runs 1 and 2 (2 copies x 2048 shots).")
L.append("Calibration of run 3: properties last updated 2026-12-27 17:27 IST (unchanged from runs 1 and 2).")
L.append("")
L.append("### Zero crossings, N = 4 (bootstrap over runs, copies and shots; 2000 resamples)")
L.append("")
L.append("| Arm | Data | Asymptotic | n=4096 | n=10^4 | n=10^6 |")
L.append("|---|---|---|---|---|---|")
for dd in (False, True):
    for tag, R in (("run 3 alone", R3), ("runs 1+2 (pooled)", P12), ("runs 1+2+3 (pooled)", P123)):
        r = R["res"]
        L.append("| %s | %s | %s | %s | %s | %s |" % (
            "XY4" if dd else "Bare", tag, cell(r[(4, dd, float("inf"))]), cell(r[(4, dd, 4096)]),
            cell(r[(4, dd, 10_000)]), cell(r[(4, dd, 1_000_000)])))
L.append("")
L.append("### Key fraction vs delay, N = 4 (run 3 alone and pooled runs 1+2+3)")
L.append("")
L.append("| Arm | delay (us) | run 3: max Q_AB | run 3: Q_X | run 3: key asym | run 3: key n=4096 | run 3: key n=10^4 | run 3: key n=10^6 | 1+2+3: key n=4096 | 1+2+3: key n=10^6 |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for dd in (False, True):
    for i, u in enumerate(DEL2):
        _, qab, qx = R3["rates"][(4, dd)][i]
        ys = [R3["res"][(4, dd, n)]["rates"][i] for n in ra.SIZES]
        yp = [P123["res"][(4, dd, n)]["rates"][i] for n in (4096, 1_000_000)]
        L.append("| %s | %.3f | %.4f | %.4f | %s | %s | %s | %s | %s | %s |" % (
            "XY4" if dd else "bare", u, max(qab), qx, fmt(ys[0]), fmt(ys[1]), fmt(ys[2]), fmt(ys[3]),
            fmt(yp[0]), fmt(yp[1])))
L.append("")
L.append("### Comparison at 0 us and nominal 2 us (key fraction at n = 4096)")
L.append("")
L.append("| Arm | first campaign 0 us | runs 1+2 0 us | run 3 0 us | first campaign 2 us | runs 1+2 2.048 us | run 3 2.048 us |")
L.append("|---|---|---|---|---|---|---|")
i0, i2 = DEL2.index(0.0), DEL2.index(2.048)
j0, j2 = ra.DEL1.index(0.0), ra.DEL1.index(2.0)
for dd in (False, True):
    L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
        "XY4" if dd else "bare",
        fmt(FIRST["res"][(4, dd, 4096)]["rates"][j0]), fmt(P12["res"][(4, dd, 4096)]["rates"][i0]),
        fmt(R3["res"][(4, dd, 4096)]["rates"][i0]),
        fmt(FIRST["res"][(4, dd, 4096)]["rates"][j2]), fmt(P12["res"][(4, dd, 4096)]["rates"][i2]),
        fmt(R3["res"][(4, dd, 4096)]["rates"][i2])))
L.append("")
L.append("### Single-party test, Alice (q21) at 0 us, bare and XY4 (probability that only party j differs)")
L.append("")
L.append("| Data | arm | party 0 (Alice, q21) | party 1 (q22) | party 2 (q23) | party 3 (q16) |")
L.append("|---|---|---|---|---|---|")
for dd in (False, True):
    vz_first = sum(ra.D1[(4, dd, 0.0, "Z", c)] for c in ra.COP1); vz_first = vz_first / vz_first.sum()
    rows = [("first campaign", vz_first),
            ("runs 1+2", zvec(D, [0, 1, 2, 3], dd, 0.0)),
            ("run 3", zvec(D, [4, 5], dd, 0.0))]
    for tag, vz in rows:
        sp = single_party(vz)
        L.append("| %s | %s | %s |" % (tag, "XY4" if dd else "bare", " | ".join("%.4f" % v for v in sp)))
L.append("")
L.append("### Calibration at submission (N = 4 chain)")
L.append("")
snap = {k: json.load(open(os.path.join(NEW, f))) for k, f in
        (("run1", "calibration_snapshot_job1.json"), ("run3", "calibration_snapshot_job3_N4.json"))}
first_cal = json.load(open(os.path.join(paths.FIRST, "calibration_snapshot.json")))
L.append("| Item | first campaign | run 1 (snapshot) | run 3 (snapshot) |")
L.append("|---|---|---|---|")
for q in ("21", "22", "23", "16"):
    f = first_cal["qubits"].get(q, {})
    a = snap["run1"]["qubits"][q]; b = snap["run3"]["qubits"][q]
    L.append("| q%s T1 / T2 (us) | %.1f / %.1f | %.1f / %.1f | %.1f / %.1f |" % (
        q, f.get("T1_us") or 0, f.get("T2_us") or 0, a["T1_us"] or 0, a["T2_us"] or 0, b["T1_us"] or 0, b["T2_us"] or 0))
    L.append("| q%s readout error | %.4f | %.4f | %.4f |" % (
        q, f.get("readout_error") or 0, a["readout_error"] or 0, b["readout_error"] or 0))
for pair in ("21_22", "22_23", "23_16"):
    fa = first_cal["two_qubit"].get(pair, {}).get("error")
    L.append("| CZ %s error | %s | %s | %s |" % (
        pair, "%.5f" % fa if fa else "-", "%.5f" % snap["run1"]["two_qubit"][pair]["error"],
        "%.5f" % snap["run3"]["two_qubit"][pair]["error"]))
L.append("")
L.append("properties_last_update: run 1 and run 3: %s; run 3 captured %s." % (
    snap["run3"]["properties_last_update"], snap["run3"]["captured_utc"]))
L.append("")

text = "\n".join(L) + "\n"
path = os.path.join(paths.out("third_campaign"), "tables_R14_generated.md")
base = open(path, encoding="utf-8").read()
base = base.split("## Run 3 (N = 4 repeat)")[0].rstrip() + "\n\n"
open(path, "w", encoding="utf-8").write(base + text)
print(text)

out = {}
for dd in (False, True):
    for n in ra.SIZES:
        k = "N4_%s_%s" % ("xy4" if dd else "bare", ra.SLAB[n])
        out[k] = {"run3": {kk: R3["res"][(4, dd, n)][kk] for kk in ("point", "med", "lo", "hi", "nan_frac")},
                  "runs12": {kk: P12["res"][(4, dd, n)][kk] for kk in ("point", "med", "lo", "hi", "nan_frac")},
                  "runs123": {kk: P123["res"][(4, dd, n)][kk] for kk in ("point", "med", "lo", "hi", "nan_frac")},
                  "run3_rates": R3["res"][(4, dd, n)]["rates"], "delays_us": DEL2}
json.dump(out, open(os.path.join(paths.out("third_campaign"), "results_run3.json"), "w", encoding="utf-8"), indent=1, default=float)
print("wrote results_run3.json")
