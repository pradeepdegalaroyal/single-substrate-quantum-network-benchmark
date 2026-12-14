"""C8 audit: recompute manuscript numbers that artifact/reproduce.py does NOT check.

Reads only data/first_campaign/*.json. Writes nothing except stdout.
Usage:  python -I c8_audit_numbers.py
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, math, os
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = paths.FIRST
L = lambda f: json.load(open(os.path.join(RES, f)))
CAL, SEL = L("calibration_snapshot.json"), L("selected_qubits.json")
Araw, Braw, Craw, Draw = L("batchA_coherence.json"), L("batchB_t5_dense.json"), \
    L("batchC_fidelities.json"), L("batchD_swap_tomo.json")
A, B, C, D = L("batchA_summary.json"), L("batchB_summary.json"), L("batchC_summary.json"), \
    L("batchD_summary.json")
Q = CAL["qubits"]


def h(x):
    return 0.0 if x <= 0 or x >= 1 else -x * math.log2(x) - (1 - x) * math.log2(1 - x)


print("== Device: calibrated pairs")
und = {tuple(sorted(map(int, k.split("_")))) for k in CAL["two_qubit"]}
print("  directed entries %d, unique couplers %d   (paper: '352 calibrated pairs')"
      % (len(CAL["two_qubit"]), len(und)))
print("  snapshot captured_utc", CAL["captured_utc"], " dt", CAL["dt_s"])
print("  single-qubit gate durations in snapshot: NONE (only 2q 'duration_s');",
      "2q durations present:", sorted({v["duration_s"] for v in CAL["two_qubit"].values()}))

print("\n== Table 2 (chains): ranges from snapshot")
for use, key in (("Bell, key", "2"), ("Teleport", "3"), ("GHZ4 / swap", "4"), ("GHZ5", "5"),
                 ("GHZ6", "6"), ("GHZ8", "8")):
    qs = SEL[key]["qubits"]
    t1 = [Q[str(q)]["T1_us"] for q in qs]; t2 = [Q[str(q)]["T2_us"] for q in qs]
    ro = [Q[str(q)]["readout_error"] for q in qs]
    print("  %-11s %-26s T1 %.0f-%.0f  T2 %.0f-%.0f  ro %.3f-%.3f"
          % (use, qs, min(t1), max(t1), min(t2), max(t2), min(ro), max(ro)))

print("\n== Transpiled resources (recorded in raw files)")
tr = C["teleport_resources"]
print("  teleportation depth %d, 2q gates %d, layout %s   (paper: 7 gates, depth 29)"
      % (tr["depth"], tr["two_qubit_gates"], tr["layout"]))
for n in (2, 3, 4, 5, 6, 8):
    r = C["ghz_resources"][str(n)]
    print("  GHZ N=%d depth %d 2q %d" % (n, r["depth"], r["two_qubit_gates"]))
sw = {(r["depth"], r["n2q"]) for r in Draw["records"] if r["kind"] == "swap_tomo"}
print("  swap circuits (depth, 2q) set:", sorted(sw), " layout", Draw["records"][0]["layout"])
kinds = {}
for r in Draw["records"]:
    kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
print("  batch D composition:", kinds, " (paper: '27 Pauli + 12 single-qubit marginal and baseline')")

print("\n== Table 3 model columns, e_ro = 0.0094")
for n in (2, 3, 4, 5, 6, 8):
    print("  N=%d (1-e)^N %.4f  (1-2e)^N %.4f" % (n, (1 - 0.0094) ** n, (1 - 2 * 0.0094) ** n))

print("\n== Per-chain model F at N=8")
TQ = CAL["two_qubit"]
lay = C["ghz_resources"]["8"]["layout"]
ro = [Q[str(q)]["readout_error"] for q in lay]
pr = [TQ["%d_%d" % (lay[i], lay[i + 1])]["error"] for i in range(7)]
g = float(np.prod([1 - e for e in pr]))
Fm = 0.5 * (np.prod([1 - e for e in ro]) * g + np.prod([1 - 2 * e for e in ro]) * g)
print("  F_model(N=8) = %.4f   (paper 0.8894);  F_model - F_meas = %.4f (paper 0.092)"
      % (Fm, Fm - C["ghz"]["8"]["mean"]))

print("\n== Teleportation predicted infidelity (Sec. 9)")
print("  7*0.00286 + 0.0094 = %.4f   (paper 'near 0.03');  measured 1-F = %.4f (paper 0.0485)"
      % (7 * 0.00286 + 0.0094, 1 - C["teleport"]["mean"]))

print("\n== CKA at zero delay (batch B summary)")
for tag in ("N3_bare", "N3_dd", "N4_bare", "N4_dd"):
    c = B["curves"][tag]
    print("  %-8s Qz %.4f Qx %.4f r %.4f +- %.4f ; at 4us Qz %.4f Qx %.4f"
          % (tag, c["Qz"][0], c["Qx"][0], c["rate"][0], c["rate_err"][0], c["Qz"][2], c["Qx"][2]))
print("  shots per (N, delay, basis, dd) setting: %d x %d reps = %d"
      % (Braw["shots"], Braw["reps"], Braw["shots"] * Braw["reps"]))

print("\n== Finite-key inputs from raw counts (reproduce.py hard-codes them)")
def dis(counts):
    t = sum(counts.values())
    return sum(v for k, v in counts.items() if k.replace(" ", "")[-2:][0] != k.replace(" ", "")[-2:][1]), t
for b in ("ZZ", "XX"):
    d_, t_ = 0, 0
    for r in Draw["records"]:
        if r["kind"] == "bbm92" and r["b0"] + r["b1"] == b:
            x, y = dis(r["counts"]); d_ += x; t_ += y
    print("  BBM92 %s pooled: %d / %d = %.4f" % (b, d_, t_, d_ / t_))
for n_ in (3, 4):
    zs = [r for r in Braw["records"] if r["N"] == n_ and r["delay_us"] == 0 and r["basis"] == "Z" and not r["dd"]]
    tot = sum(sum(r["counts"].values()) for r in zs)
    print("  CKA N=%d zero-delay Z block (bare only): %d rounds" % (n_, tot))

def ell(n, k, eb, ep, gam, f=1.16, ec=1e-15, epa=1e-10):
    up = min(ep + gam, 0.5)
    return n * (1 - h(up)) - f * h(eb) * n - math.log2(2 / ec) - 2 * math.log2(1 / (2 * epa)), up
ser = lambda n, k, e: math.sqrt(((n + k) * (k + 1) * math.log(1 / e)) / (2 * k * k * n))
n = 12288
print("  Serfling gamma n=k=12288: %.4f ; n=k=4096: %.4f" % (ser(n, n, 1e-10), ser(4096, 4096, 1e-10)))
print("  R_inf(f=1) two-party %.4f ; R_inf,f %.4f" % (1 - h(0.0162) - h(0.0225), 1 - h(0.0225) - 1.16 * h(0.0162)))
print("  EC leakage f*h(e_bit)*n = %.0f bits ; security terms = %.1f bits"
      % (1.16 * h(0.0162) * n, math.log2(2 / 1e-15) + 2 * math.log2(1 / (2e-10))))
l_ser = ell(n, n, 0.0162, 0.0225, ser(n, n, 1e-10))[0]
gH = math.sqrt(math.log(1 / 1e-10) / (2 * n))
gN = norm.isf(1e-10) * math.sqrt(0.0225 * (1 - 0.0225) / n)
print("  Serfling ell %.0f ; Hoeffding-style gamma=sqrt(ln(1/eps)/2k) -> ell %.0f ; normal z*sqrt(p(1-p)/k) -> ell %.0f"
      "   (paper 6168 / 6789 / 8018)" % (l_ser, ell(n, n, 0.0162, 0.0225, gH)[0], ell(n, n, 0.0162, 0.0225, gN)[0]))
for nn in (4096, 12288, 10 ** 6):
    print("  fraction at n=k=%d: %.3f" % (nn, ell(nn, nn, 0.0162, 0.0225, ser(nn, nn, 1e-10))[0] / nn))

print("\n== Throughput (Sec. 8)")
for nm, raw in (("C", Craw), ("D", Draw)):
    rps = len(raw["records"]) * raw["shots"] / raw["usage"]
    print("  batch %s: %d circ x %d shots / %d s = %.1f shots/s" % (nm, len(raw["records"]), raw["shots"], raw["usage"], rps))
print("  12288/3825 = %.2f s -> %.0f b/s ; (12288+12288)/3825 = %.2f s -> %.0f b/s"
      % (12288 / 3825, 6168 / (12288 / 3825), 24576 / 3825, 6168 / (24576 / 3825)))

print("\n== Coherence numbers not in reproduce.py")
def expfit(x, y, guess):
    f = lambda t, a, tau, c: a * np.exp(-t / tau) + c
    p, cov = curve_fit(f, x, y, p0=[y[0] - y[-1], guess, y[-1]], maxfev=20000,
                       bounds=([0, 1, -0.5], [1.5, 5000, 1.0]))
    return p, np.sqrt(np.diag(cov))
def p0(c):
    t = sum(c.values()); return sum(v for k, v in c.items() if k.replace(" ", "")[-1] == "0") / t
delays = Araw["delays_us"]
for rep in range(Araw["reps"]):
    y = [p0(next(r for r in Araw["records"] if r["kind"] == "echo" and r["delay_us"] == t and r["rep"] == rep)["counts"]) for t in delays]
    p, e = expfit(np.array(delays, float), np.array(y), 120.0)
    print("  echo rep %d: tau %.1f +- %.1f us   (paper: 130 and 100)" % (rep, p[1], e[1]))
r = A["ramsey"]; x, y = np.array(r["x"], float), np.array(r["y"], float)
e = np.full_like(y, 1 / math.sqrt(2 * Araw["shots"]))
mod = lambda t, Amp, T2s, nn, d, ph: 0.5 + Amp * np.exp(-((t / T2s) ** nn)) * np.cos(2 * np.pi * d * t + ph)
p, cov = curve_fit(mod, x, y, p0=[0.49, 99, 1.0, 1 / 117.0, 0.0], sigma=e, absolute_sigma=True, maxfev=200000,
                   bounds=([0.1, 1, 0.4, 1 / 2000., -np.pi], [0.6, 2000, 3.0, 1 / 10., np.pi]))
se = np.sqrt(np.diag(cov))
print("  Ramsey: T2* %.1f +- %.1f us, n %.2f, delta %.2f +- %.2f kHz, period %.0f +- %.0f us"
      % (p[1], se[1], p[2], 1e3 * p[3], 1e3 * se[3], 1 / p[3], se[3] / p[3] ** 2))
tt = np.linspace(0, 200, 200001); yy = mod(tt, *p) - 0.5
z = tt[np.where(np.diff(np.sign(yy)))[0][0]]
print("  first zero crossing of fitted curve: %.1f us (paper 29)" % z)
print("  T2* +- 1 sigma (cov): %.0f-%.0f us (paper range 82-138; derivation not in any script)"
      % (p[1] - se[1], p[1] + se[1]))
print("  bare-idle single exp fit: %.1f +- %.1f us (paper 2.3 +- 11.9)" % (A["bell_bare"]["tau_us"], A["bell_bare"]["tau_err_us"]))
print("  swap purity %.3f (paper 0.774)" % D["swap"]["purity"])
print("  QPU usage per job:", {k: v["usage"] for k, v in (("A", Araw), ("B", Braw), ("C", Craw), ("D", Draw))})
print("  wall_s per job:", {k: round(v["wall_s"], 1) for k, v in (("A", Araw), ("B", Braw), ("C", Craw), ("D", Draw))})
