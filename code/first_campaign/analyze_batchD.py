"""Analyze batch D. Full two-qubit tomography of the swapped pair plus BBM92.

Reconstructs rho by linear inversion over the 9 Pauli settings, then compares
the full-state fidelity against the restricted three-correlator estimator that
reviewer comment #24 questions.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os, itertools
import numpy as np

import exp_lib as L

d = json.load(open(os.path.join(L.RESULTS, "batchD_swap_tomo.json")))
recs = d["records"]
REPS = d["reps"]
SHOTS = d["shots"]

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]], dtype=complex)
P = {"I": I2, "X": X, "Y": Y, "Z": Z}

print("=" * 70)
print("BATCH D  --  job", d["job_id"], " QPU usage", d["usage"], "s")
print("=" * 70)

summary = {"job_id": d["job_id"], "usage_s": d["usage"], "shots": SHOTS, "reps": REPS}


def single_and_joint(counts):
    """Return <A1>, <A2>, <A1A2> for a 2-bit register (bit0 = first measured)."""
    tot = sum(counts.values())
    e1 = e2 = e12 = 0.0
    for k, v in counts.items():
        b = k.replace(" ", "")[-2:]
        # qiskit orders clbits right-to-left, clbit0 is last char
        s2 = 1 - 2 * int(b[0])
        s1 = 1 - 2 * int(b[1])
        e1 += v * s1
        e2 += v * s2
        e12 += v * s1 * s2
    return e1 / tot, e2 / tot, e12 / tot


def reconstruct(rep):
    exp = {("I", "I"): 1.0}
    for b0, b1 in itertools.product("XYZ", "XYZ"):
        m = [r for r in recs if r["kind"] == "swap_tomo" and r["b0"] == b0
             and r["b1"] == b1 and r["rep"] == rep]
        if not m:
            continue
        e1, e2, e12 = single_and_joint(m[0]["counts"])
        exp[(b0, b1)] = e12
        exp.setdefault((b0, "I"), []).append(e1) if False else None
        exp[(b0, "I")] = exp.get((b0, "I"), 0.0) + e1 / 3.0
        exp[("I", b1)] = exp.get(("I", b1), 0.0) + e2 / 3.0
    rho = np.zeros((4, 4), dtype=complex)
    for a in "IXYZ":
        for b in "IXYZ":
            c = exp.get((a, b), 0.0)
            rho += c * np.kron(P[a], P[b])
    return rho / 4.0


phi_plus = np.zeros(4, dtype=complex)
phi_plus[0] = phi_plus[3] = 1 / np.sqrt(2)


def concurrence(rho):
    sy = np.kron(Y, Y)
    rt = sy @ rho.conj() @ sy
    ev = np.linalg.eigvals(rho @ rt)
    ev = np.sqrt(np.abs(np.sort_complex(ev).real[::-1]))
    return float(max(0.0, ev[0] - ev[1] - ev[2] - ev[3]))


fid_full, fid_3c, conc, purity = [], [], [], []
for rep in range(REPS):
    rho = reconstruct(rep)
    f = float(np.real(phi_plus.conj() @ rho @ phi_plus))
    fid_full.append(f)
    conc.append(concurrence(rho))
    purity.append(float(np.real(np.trace(rho @ rho))))
    # restricted three-correlator estimator used in the manuscript
    e = {}
    for b in ("X", "Y", "Z"):
        m = [r for r in recs if r["kind"] == "swap_tomo" and r["b0"] == b
             and r["b1"] == b and r["rep"] == rep]
        if m:
            e[b] = single_and_joint(m[0]["counts"])[2]
    fid_3c.append(0.25 * (1 + e["X"] - e["Y"] + e["Z"]))

print("\nE3 swapped pair, %d submissions" % REPS)
print("   three-correlator estimator  F = %.4f +/- %.4f" %
      (np.mean(fid_3c), np.std(fid_3c, ddof=1)))
print("   full tomography             F = %.4f +/- %.4f" %
      (np.mean(fid_full), np.std(fid_full, ddof=1)))
print("   concurrence                 C = %.4f +/- %.4f" %
      (np.mean(conc), np.std(conc, ddof=1)))
print("   purity                  Tr(p2) = %.4f" % np.mean(purity))
print("   estimator bias (3corr - tomo) = %+.4f" % (np.mean(fid_3c) - np.mean(fid_full)))

summary["swap"] = {
    "three_correlator": {"mean": float(np.mean(fid_3c)), "sd": float(np.std(fid_3c, ddof=1))},
    "tomography": {"mean": float(np.mean(fid_full)), "sd": float(np.std(fid_full, ddof=1))},
    "concurrence": {"mean": float(np.mean(conc)), "sd": float(np.std(conc, ddof=1))},
    "purity": float(np.mean(purity)),
    "bias": float(np.mean(fid_3c) - np.mean(fid_full)),
}

# ---------- BBM92 ----------
print("\nE4 BBM92 disagreement by basis pair")
qb = {}
for b0, b1 in itertools.product(["Z", "X"], ["Z", "X"]):
    vals = []
    for rep in range(REPS):
        m = [r for r in recs if r["kind"] == "bbm92" and r["b0"] == b0
             and r["b1"] == b1 and r["rep"] == rep]
        if not m:
            continue
        c = m[0]["counts"]
        tot = sum(c.values())
        dis = sum(v for k, v in c.items()
                  if k.replace(" ", "")[-2:][0] != k.replace(" ", "")[-2:][1])
        vals.append(dis / tot)
    qb[b0 + b1] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
    print("   %s   Q = %.4f +/- %.4f" % (b0 + b1, qb[b0 + b1][0], qb[b0 + b1][1]))

sift = (qb["ZZ"][0] + qb["XX"][0]) / 2
sift_e = 0.5 * np.sqrt(qb["ZZ"][1] ** 2 + qb["XX"][1] ** 2)
print("   sifted key error Q = %.4f +/- %.4f   (11 percent threshold)" % (sift, sift_e))
summary["bbm92"] = {"by_basis": qb, "sifted": sift, "sifted_err": float(sift_e)}

L.save("batchD_summary.json", summary)
