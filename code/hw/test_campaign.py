"""Local tests for campaign.py (no hardware). Run:  python -I test_campaign.py

1. Exact (statevector, no sampling) check of the GHZ [0, 2pi) phase grid: a GHZ state with a
   known phase alpha gives C = 1 and theta = -alpha (C3 convention) for N = 2, 4, 6, 8.
2. Ideal (noiseless Aer, statevector) dry run of every group through run_job + analyze_<group>:
   teleport F = 1 (def, ff, X3), swap F_Phi+ = 1 (def, ff), GHZ F = 1 and fitted phase 0,
   Bell t = 0 |rho_00,11| = 0.5 (and every delay, both arms), BBM92/CKA matched-basis errors 0,
   readout patterns read back exactly, Ramsey fringe at the programmed 10 kHz.
3. --estimate total <= 420 s.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

import campaign as CP
import _alib as A
from C3_ghz_phase import linfit

OUT = os.path.join(CP.DRY, "ideal")
FAILS = []


def check(name, cond, info=""):
    print("  %-55s %s %s" % (name, "OK" if cond else "FAIL", info))
    if not cond:
        FAILS.append(name)


def test_phase_grid():
    print("1. GHZ phase grid recovers amplitude and phase (exact)")
    for n in (2, 4, 6, 8):
        for alpha in (0.0, 0.3, -1.1):
            ph = np.array(CP.ghz_phases(n))
            E = []
            for p in ph:
                qc = QuantumCircuit(n)
                qc.h(0)
                for i in range(n - 1):
                    qc.cx(i, i + 1)
                qc.p(alpha, n - 1)                     # (|0..0> + e^{i alpha}|1..1>)/sqrt2
                for t in range(n):
                    qc.rz(p, t)
                for t in range(n):
                    qc.h(t)
                pr = Statevector(qc).probabilities_dict()
                E.append(sum(v * (-1) ** (k.count("1") % 2) for k, v in pr.items()))
            coef, _ = linfit(ph, np.array(E), np.ones(len(ph)), n, extra_harm=True)
            C, th = math.hypot(coef[0], coef[1]), math.atan2(coef[1], coef[0])
            check("N=%d alpha=%+.1f" % (n, alpha), abs(C - 1) < 1e-9 and abs(th + alpha) < 1e-9,
                  "C=%.6f theta=%+.6f" % (C, th))
        # orthogonality of harmonics 0..N on the grid
        ph = np.array(CP.ghz_phases(n))
        cols = [np.ones_like(ph)] + [f(m * ph) for m in range(1, n + 1) for f in (np.cos, np.sin)]
        G = np.array(cols) @ np.array(cols).T
        off = G - np.diag(np.diag(G))
        check("N=%d harmonics 0..N orthogonal on 2N+2 grid" % n, np.abs(off).max() < 1e-9)


def run_ideal(group, shots):
    return CP.run_job(None, group, 1, shots=shots, dry=True, ideal=True, outdir=OUT, quiet=True)


def test_link():
    import analyze_LINK as AL
    print("2a. LINK ideal")
    o = AL.analyse(A.load("LINK", [run_ideal("LINK", 1024)]))
    j = o["jobs"][0]
    check("teleport deferred F = 1 (6 states)", all(abs(v[0] - 1) < 1e-12 for v in j["tel"].values()))
    check("teleport ff F = 1 (6 states)", all(abs(v[1] - 1) < 1e-12 for v in j["tel"].values()))
    check("teleport ff F = 1 in all 4 mid branches", all(abs(v - 1) < 1e-12 for v in j["branch_F"].values()),
          str(j["branch_F"]))
    check("swap deferred F_Phi+ = 1", abs(j["swap_def"]["F_phi_plus"] - 1) < 1e-9, "%.6f" % j["swap_def"]["F_phi_plus"])
    check("swap ff F_Phi+ = 1", abs(j["swap_ff"]["F_phi_plus"] - 1) < 1e-9, "%.6f" % j["swap_ff"]["F_phi_plus"])
    check("X3 teleport-through-swap F = 1 (6 states, Pauli frame)", all(abs(v - 1) < 1e-12 for v in j["x3"].values()))
    check("X3 prediction (2F+1)/3 = 1", abs(j["x3_pred_ideal_ops"] - 1) < 1e-9)
    # negative control: without the frame correction the X3 '+' state is 0.5
    import json
    d = json.load(open(os.path.join(OUT, "LINK_job1.json")))
    r = [x for x in d["records"] if x["id"] == "LINK_x3_+"][0]
    raw = r["counts"]["out"].get("0", 0) / r["shots"]
    check("X3 negative control: uncorrected |+> ~ 0.5", abs(raw - 0.5) < 0.06, "%.3f" % raw)


def test_key():
    import analyze_KEY as AK
    print("2b. KEY ideal")
    o = AK.analyse(A.load("KEY", [run_ideal("KEY", 8192)]))
    b = o["bbm92"]
    check("BBM92 Q_Z = 0 and Q_X = 0", b["Q_Z"] == 0 and b["Q_X"] == 0)
    check("BBM92 mismatched-basis disagreement ~ 0.5", abs(b["mismatch_disagree"] - 0.5) < 0.05, "%.3f" % b["mismatch_disagree"])
    check("BBM92 basis bias ~ p_X", abs(b["bias_A"] - b["p_X"]) < 0.02 and abs(b["bias_B"] - b["p_X"]) < 0.02)
    for lab in ("cka3", "cka4"):
        c = o[lab]
        check("%s Q_X = 0 and all Q_AB = 0" % lab, c["Q_X"] == 0 and all(q == 0 for q in c["Q_AB"]))
        check("%s basis bias ~ p_X" % lab, abs(c["bias"] - c["p_X"]) < 0.02, "%.3f" % c["bias"])
    import json
    d = json.load(open(os.path.join(OUT, "KEY_job1.json")))
    check("per-shot bitstrings saved for bas and key", all(len(r["bitstrings"]["bas"]) == 8192 and
                                                         len(r["bitstrings"]["key"]) == 8192 for r in d["records"]))


def test_mem():
    import analyze_MEM as AM
    print("2c. MEM ideal")
    o = AM.analyse(A.load("MEM", [run_ideal("MEM", 2048)]), nboot=20)
    rows = o["x4"]["jobs"][0]
    r0 = rows["bare"]["rows"][0]
    check("Bell t=0 |rho_00,11| = 0.5", abs(r0["abs_rho"] - 0.5) < 0.01, "%.4f" % r0["abs_rho"])
    check("Bell F_fixed = 1 at every delay, both arms",
          all(abs(r["F_fixed"] - 1) < 1e-9 for a in ("bare", "xy4") for r in rows[a]["rows"]))
    check("Bell |rho| = 0.5 at every delay, both arms",
          all(abs(r["abs_rho"] - 0.5) < 0.02 for a in ("bare", "xy4") for r in rows[a]["rows"]))
    f = o["jobs"][0]["ramsey"]["f_kHz"]
    check("Ramsey fringe at programmed 10 kHz", abs(f - 10.0) < 0.1, "%.3f kHz" % f)
    e = o["jobs"][0]["echo_P0"]
    check("ideal echo P0 = 1 at every delay", all(abs(v - 1) < 1e-12 for v in e))


def test_ghz():
    import analyze_GHZ as AG
    print("2d. GHZ ideal")
    o = AG.analyse(A.load("GHZ", [run_ideal("GHZ", 4096)]))
    j = o["jobs"][0]
    ro = j["readout"]
    check("readout patterns read back exactly (identity)", min(ro["pattern_exact"]) == 1.0)
    check("assignment errors all 0", max(ro["p10"] + ro["p01"]) == 0)
    for n, t in j["x7"].items():
        check("X7 N=%d P_pop = 1, F_max ~ 1, theta ~ 0" % n,
              t["P"] == 1 and abs(t["F_max"] - 1) < 0.02 and abs(t["theta"]) < 0.05,
              "F %.4f theta %+.4f" % (t["F_max"], t["theta"]))
    check("X6 all 9 configurations F ~ 1, theta ~ 0",
          all(abs(t["F_max"] - 1) < 0.02 and abs(t["theta"]) < 0.05 for t in j["x6"].values()))


def test_estimate():
    print("3. estimate")
    rows, tot = CP.estimate()
    check("total estimated QPU <= 420 s", tot <= 420, "%.1f s" % tot)


if __name__ == "__main__":
    test_phase_grid()
    test_link()
    test_key()
    test_mem()
    test_ghz()
    test_estimate()
    print("\nALL TESTS PASSED" if not FAILS else "\nFAILED: %s" % FAILS)
    sys.exit(1 if FAILS else 0)
