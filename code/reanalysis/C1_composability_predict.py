"""C1 composability: predict the 6-state average teleportation fidelity through a
measured two-qubit resource state.

Usage
    python -I C1_composability_predict.py [path/to/batchD_swap_tomo.json]

What it does
 1. Reconstructs the swapped-pair density matrix rho from the 9 Pauli settings of
    first-campaign batch D (linear inversion), per repetition and pooled.
 2. Projects rho onto the nearest physical state (Smolin, Gambetta, Smith,
    PRL 108, 070502 (2012): eigenvalue truncation in the 2-norm).
 3. Simulates the standard teleportation protocol (Bell measurement on input+A,
    Pauli correction X^m2 Z^m1 on B) with that rho as the resource, for the six
    cardinal input states, and returns the average fidelity.  Ideal local
    operations are assumed in this step.
 4. Checks the simulation against F_avg = (2 F_phi+ + 1)/3 (exact for the
    standard protocol with ideal local operations, any resource), and reports the
    fully entangled fraction F_max (optimal protocol, Horodecki PRA 60, 1888).
 5. Adds a local-operation (Bell-measurement + correction + U^dagger + readout)
    depolarizing factor estimated from the first-campaign direct teleportation (batch C)
    and first-campaign Bell pair at t=0 (batch A).  This factor comes from other qubits
    (127,137,147) and is therefore only an illustration of the method.
 6. Shot-level multinomial bootstrap (pooled counts) for uncertainties, plus the
    between-repetition spread.

Bit order: qiskit count strings are 'c1 c0'; c0 = circuit qubit 0 (layout 21),
c1 = circuit qubit 3 (layout 16).  Index 0 of rho is qubit 21, index 1 is 16.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT = os.path.join(paths.FIRST,
                       "batchD_swap_tomo.json")
RES = paths.FIRST

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
P = {"I": I2, "X": X, "Y": Y, "Z": Z}
PHI_P = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)


# ---------------------------------------------------------------- tomography
def expectations(counts):
    """<A x I>, <I x B>, <A x B> from a 2-bit count dict (c0 = rightmost)."""
    tot = sum(counts.values())
    e0 = e1 = e01 = 0.0
    for k, v in counts.items():
        b = k.replace(" ", "")[-2:]
        s0 = 1 - 2 * int(b[1])  # clbit 0 -> circuit qubit 0 (q21)
        s1 = 1 - 2 * int(b[0])  # clbit 1 -> circuit qubit 3 (q16)
        e0 += v * s0
        e1 += v * s1
        e01 += v * s0 * s1
    return e0 / tot, e1 / tot, e01 / tot


def linear_inversion(cset, ro=None):
    """cset: dict (b0,b1) -> counts.  ro: optional (e0, e1) symmetric readout
    flip probabilities used to rescale the Pauli expectations."""
    g0 = g1 = 1.0
    if ro is not None:
        g0, g1 = 1 - 2 * ro[0], 1 - 2 * ro[1]
    ex = {("I", "I"): 1.0}
    for (a, b), c in cset.items():
        e0, e1, e01 = expectations(c)
        ex[(a, b)] = e01 / (g0 * g1)
        ex[(a, "I")] = ex.get((a, "I"), 0.0) + e0 / g0 / 3.0
        ex[("I", b)] = ex.get(("I", b), 0.0) + e1 / g1 / 3.0
    rho = np.zeros((4, 4), dtype=complex)
    for a in "IXYZ":
        for b in "IXYZ":
            rho += ex.get((a, b), 0.0) * np.kron(P[a], P[b])
    return rho / 4.0


def nearest_physical(rho):
    """Smolin-Gambetta-Smith 2012 projection onto the positive cone, trace 1."""
    rho = (rho + rho.conj().T) / 2
    w, V = np.linalg.eigh(rho)
    idx = np.argsort(w)[::-1]
    w, V = w[idx].real.copy(), V[:, idx]
    w = w / w.sum()
    d = len(w)
    acc = 0.0
    i = d
    while i > 0 and w[i - 1] + acc / i < 0:
        acc += w[i - 1]
        w[i - 1] = 0.0
        i -= 1
    w[:i] += acc / i
    return (V * w) @ V.conj().T


def concurrence(rho):
    yy = np.kron(Y, Y)
    R = rho @ yy @ rho.conj() @ yy
    ev = np.sqrt(np.abs(np.sort(np.linalg.eigvals(R).real)[::-1]))
    return float(max(0.0, ev[0] - ev[1] - ev[2] - ev[3]))


def fully_entangled_fraction(rho):
    """max over maximally entangled |e> of <e|rho|e>.  In the magic basis every
    maximally entangled two-qubit state is a real vector up to a global phase,
    so F_max = largest eigenvalue of Re(rho_magic)."""
    M = np.array([[1, 0, 0, 1],
                  [1j, 0, 0, -1j],
                  [0, 1j, 1j, 0],
                  [0, 1, -1, 0]], dtype=complex) / np.sqrt(2)  # rows = magic states
    rm = M.conj() @ rho @ M.T
    return float(np.linalg.eigvalsh(rm.real).max())


# ---------------------------------------------------------------- teleportation
SIX = {
    "0": np.array([1, 0], dtype=complex),
    "1": np.array([0, 1], dtype=complex),
    "+": np.array([1, 1], dtype=complex) / np.sqrt(2),
    "-": np.array([1, -1], dtype=complex) / np.sqrt(2),
    "+i": np.array([1, 1j], dtype=complex) / np.sqrt(2),
    "-i": np.array([1, -1j], dtype=complex) / np.sqrt(2),
}


def teleport_fidelities(rho_AB, sender_is_first=True):
    """Standard protocol.  Qubit order in the 3-qubit register: in, A, B.
    A = sender end of the resource, B = receiver end.
    Bell measurement = CNOT(in->A), H(in), measure in (m1), A (m2);
    correction on B = X^m2 then Z^m1."""
    r = rho_AB if sender_is_first else _swap_parties(rho_AB)
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
                    dtype=complex)
    U_bm = np.kron(np.kron(H, I2), I2) @ np.kron(cnot, I2)
    out = {}
    for name, psi in SIX.items():
        rho = np.kron(np.outer(psi, psi.conj()), r)
        rho = U_bm @ rho @ U_bm.conj().T
        rho_B = np.zeros((2, 2), dtype=complex)
        for m1, m2 in itertools.product((0, 1), (0, 1)):
            proj = np.zeros((4, 4))
            proj[2 * m1 + m2, 2 * m1 + m2] = 1
            Pm = np.kron(proj, I2)
            blk = (Pm @ rho @ Pm).reshape(2, 2, 2, 2, 2, 2)
            # partial trace over in, A
            rb = np.einsum("ijkijl->kl", blk)
            C = np.linalg.matrix_power(Z, m1) @ np.linalg.matrix_power(X, m2)
            rho_B += C @ rb @ C.conj().T
        out[name] = float(np.real(psi.conj() @ rho_B @ psi))
    return out


def _swap_parties(rho):
    S = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
                 dtype=complex)
    return S @ rho @ S


def lam_from_favg(f):
    """Qubit depolarizing parameter from average fidelity: f = (1+lam)/2."""
    return 2 * f - 1


def lam_from_fent(fe):
    """Depolarizing parameter from Bell-state (entanglement) fidelity."""
    return (4 * fe - 1) / 3


def summarize(rho):
    fp = float(np.real(PHI_P.conj() @ rho @ PHI_P))
    tel_a = teleport_fidelities(rho, True)
    tel_b = teleport_fidelities(rho, False)
    return {
        "F_phi_plus": fp,
        "F_max": fully_entangled_fraction(rho),
        "concurrence": concurrence(rho),
        "purity": float(np.real(np.trace(rho @ rho))),
        "min_eig": float(np.linalg.eigvalsh(rho).min()),
        "tel_sender_q21": tel_a,
        "tel_sender_q16": tel_b,
        "Favg_sender_q21": float(np.mean(list(tel_a.values()))),
        "Favg_sender_q16": float(np.mean(list(tel_b.values()))),
        "formula_(2F+1)/3": (2 * fp + 1) / 3,
    }


# ---------------------------------------------------------------- main
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    d = json.load(open(path))
    recs = [r for r in d["records"] if r["kind"] == "swap_tomo"]
    reps = sorted({r["rep"] for r in recs})
    cal = json.load(open(os.path.join(RES, "calibration_snapshot.json")))
    lay = recs[0]["layout"]
    ro = (cal["qubits"][str(lay[0])]["readout_error"],
          cal["qubits"][str(lay[3])]["readout_error"])

    def cset_for(rr):
        out = {}
        for r in recs:
            if r["rep"] in rr:
                k = (r["b0"], r["b1"])
                c = out.setdefault(k, {})
                for s, v in r["counts"].items():
                    c[s] = c.get(s, 0) + v
        return out

    print("file:", path)
    print("output pair qubits: %d (index 0), %d (index 1)" % (lay[0], lay[3]))
    print("calibration readout errors used for the mitigated variant:", ro)

    results = {}
    for label, rr in [("rep%d" % r, [r]) for r in reps] + [("pooled", reps)]:
        cs = cset_for(rr)
        raw = linear_inversion(cs)
        phys = nearest_physical(raw)
        phys_m = nearest_physical(linear_inversion(cs, ro))
        results[label] = {"raw_min_eig": float(np.linalg.eigvalsh(raw).min()),
                          "raw_F_phi_plus": float(np.real(PHI_P @ raw @ PHI_P)),
                          "phys": summarize(phys), "phys_ro_mitigated": summarize(phys_m)}

    for label, v in results.items():
        s, m = v["phys"], v["phys_ro_mitigated"]
        print("\n[%s] raw: F=%.4f min eig=%.4f" % (label, v["raw_F_phi_plus"], v["raw_min_eig"]))
        print("   physical:  F=%.4f Fmax=%.4f C=%.4f purity=%.4f | Favg(sender 21)=%.4f "
              "Favg(sender 16)=%.4f (2F+1)/3=%.4f" % (
                  s["F_phi_plus"], s["F_max"], s["concurrence"], s["purity"],
                  s["Favg_sender_q21"], s["Favg_sender_q16"], s["formula_(2F+1)/3"]))
        print("   ro-mitig.: F=%.4f Fmax=%.4f C=%.4f purity=%.4f | Favg(sender 21)=%.4f "
              "Favg(sender 16)=%.4f (2F+1)/3=%.4f" % (
                  m["F_phi_plus"], m["F_max"], m["concurrence"], m["purity"],
                  m["Favg_sender_q21"], m["Favg_sender_q16"], m["formula_(2F+1)/3"]))

    pooled = results["pooled"]["phys"]
    print("\nper-state prediction (pooled, physical, sender q16):")
    for k, v in pooled["tel_sender_q16"].items():
        print("   %-3s %.4f" % (k, v))

    rep_vals = [results["rep%d" % r]["phys"]["Favg_sender_q16"] for r in reps]
    print("\nbetween-rep spread of Favg (sender 16): mean %.4f sd %.4f" % (
        np.mean(rep_vals), np.std(rep_vals, ddof=1)))

    # ---- shot-level bootstrap on pooled counts
    rng = np.random.default_rng(20261129)
    cs = cset_for(reps)
    keys = ["00", "01", "10", "11"]
    boot = []
    for _ in range(1000):
        cb = {}
        for k, c in cs.items():
            n = sum(c.values())
            p = np.array([c.get(s, 0) for s in keys], float) / n
            cb[k] = dict(zip(keys, rng.multinomial(n, p)))
        rho_b = nearest_physical(linear_inversion(cb))
        boot.append(np.mean(list(teleport_fidelities(rho_b, False).values())))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print("shot bootstrap 95%% interval of Favg (pooled, physical): [%.4f, %.4f]" % (lo, hi))

    # ---- add a local-operations factor (illustrative, other qubits)
    bc = json.load(open(os.path.join(RES, "batchC_summary.json")))
    ba = json.load(open(os.path.join(RES, "batchA_summary.json")))
    f_tel_direct = bc["teleport"]["mean"]           # 127,137,147
    f_bell0 = ba["bell_dd"]["y"][0]                  # 127,137, t = 0
    lam_ops = lam_from_favg(f_tel_direct) / lam_from_fent(f_bell0)
    lam_res = lam_from_favg(pooled["Favg_sender_q16"])
    f_pred_ops = (1 + lam_res * lam_ops) / 2
    print("\nlocal-ops factor from first-campaign direct teleport (%.4f) and Bell t=0 (%.4f): "
          "lambda_ops = %.4f" % (f_tel_direct, f_bell0, lam_ops))
    print("prediction with ops factor (raw resource, double-counts resource readout): %.4f"
          % f_pred_ops)
    lam_res_m = lam_from_favg(results["pooled"]["phys_ro_mitigated"]["Favg_sender_q16"])
    print("prediction with ops factor (readout-mitigated resource):              %.4f"
          % ((1 + lam_res_m * lam_ops) / 2))

    out = {"results": results, "bootstrap95": [float(lo), float(hi)],
           "rep_values": rep_vals, "lambda_ops": lam_ops,
           "pred_with_ops_raw": f_pred_ops,
           "pred_with_ops_mitigated": (1 + lam_res_m * lam_ops) / 2}
    op = os.path.join(paths.OUT_REANA, "C1_composability_predict_out.json")
    json.dump(out, open(op, "w"), indent=2)
    print("\nwrote", op)


if __name__ == "__main__":
    main()
