"""C2d: noise model connecting the deferred-measurement and feed-forward implementations.

Key identity (exact): a projective Z measurement whose (possibly flipped) bit classically
controls a Pauli on another qubit, followed by discarding the measured qubit, is the same
channel as a bit-flip channel (p = readout error) on that qubit followed by a NOISELESS
quantum-controlled Pauli.  So F_ff is computed exactly with density matrices as the deferred
circuit with (i) noiseless correction gates, (ii) no routing SWAP, (iii) readout flips on the
measured qubits and (iv) thermal relaxation for t_wait on every qubit still in use.

Error model, all from results/calibration_snapshot.json (2026-09-03) unless marked:
  * each CZ   -> 2-qubit depolarizing, lambda = 4/3 * r (r = calibrated error of that pair)
  * each CZ step lasts T_STEP = 116 ns (68 ns CZ from snapshot + ~48 ns 1q gates, ASSUMED);
    qubits idle in that step get thermal relaxation (T1, T2 of that qubit)
  * readout   -> symmetric bit flip, calibrated readout error of that physical qubit
  * 1q gate errors ignored; no crosstalk, no measurement-induced dephasing (NOT modelled)
Physical placement: offline transpilation (c2_transpile_check.out).  Deferred versions get one
router SWAP (3 CZ); receiver ends on 137 (teleport) / 23 (swap).  ff versions need no SWAP.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os, sys, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
ROOT = os.path.dirname(os.path.dirname(HERE))
snap = json.load(open(os.path.join(paths.FIRST,
                                   "calibration_snapshot.json")))
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Operator, SuperOp
from qiskit_aer.noise import depolarizing_error, thermal_relaxation_error, pauli_error
import circuits_c2 as C

T_STEP = 116e-9
def cz_r(a, b): return snap["two_qubit"]["%d_%d" % (a, b)]["error"]
def ro(q): return snap["qubits"][str(q)]["readout_error"]
def t12(q):
    s = snap["qubits"][str(q)]; return s["T1_us"] * 1e-6, min(s["T2_us"], 2 * s["T1_us"]) * 1e-6

class Sim:
    def __init__(self, n, phys):
        self.n, self.phys = n, list(phys)
        self.rho = DensityMatrix.from_label("0" * n)
    def g(self, name, *qs):               # noiseless gate
        qc = QuantumCircuit(len(qs)); getattr(qc, name)(*range(len(qs)))
        self.rho = self.rho.evolve(Operator(qc), list(qs))
    def ch(self, err, qs): self.rho = self.rho.evolve(SuperOp(err.to_quantumchannel()), list(qs))
    def idle(self, qs, t):
        for i in qs:
            T1, T2 = t12(self.phys[i]); self.ch(thermal_relaxation_error(T1, T2, t), [i])
    def dep(self, a, b): self.ch(depolarizing_error(4 * cz_r(self.phys[a], self.phys[b]) / 3, 2), [a, b])
    def g2(self, name, a, b):              # noisy 2q gate occupying one step
        self.g(name, a, b); self.dep(a, b); self.idle([i for i in range(self.n) if i not in (a, b)], T_STEP)
    def swap_cost(self, a, b):             # 3 noisy CZ steps; logical labels unchanged
        for _ in range(3):
            self.dep(a, b); self.idle([i for i in range(self.n) if i not in (a, b)], T_STEP)
    def flip(self, i, p): self.ch(pauli_error([("X", p), ("I", 1 - p)]), [i])
    def probs(self, qs): return self.rho.probabilities(list(qs))

def apply_seq(S, q, seq):
    for x in seq: S.g(x, q)

def tel(state, ff, t_wait=0.0, ro_mid=True):
    S = Sim(3, [127, 137, 147])
    apply_seq(S, 0, C.PREP[state]); S.g("h", 1); S.g2("cx", 1, 2); S.g2("cx", 0, 1); S.g("h", 0)
    if not ff:
        S.swap_cost(1, 2); S.phys = [127, 147, 137]          # Bob now on 137
        S.g2("cz", 0, 2); S.g2("cx", 1, 2)
    else:
        if ro_mid: S.flip(0, ro(127)); S.flip(1, ro(137))
        S.idle([2], t_wait)
        S.g("cz", 0, 2); S.g("cx", 1, 2)                     # = classically controlled Z, X
    apply_seq(S, 2, [C.INV[x] for x in reversed(C.PREP[state])])
    S.flip(2, ro(S.phys[2]))
    return float(S.probs([2])[0])

def swp_rho(ff, t_wait=0.0, ro_mid=True):
    S = Sim(4, [21, 22, 23, 16])
    S.g("h", 0); S.g("h", 2); S.g("cx", 0, 1); S.g("cx", 2, 3); S.dep(0, 1); S.dep(2, 3)
    S.g2("cx", 1, 2); S.g("h", 1)
    if not ff:
        S.swap_cost(2, 3); S.phys = [21, 22, 16, 23]          # logical 3 now on 23
        S.g2("cz", 1, 3); S.g2("cx", 2, 3)
    else:
        if ro_mid: S.flip(1, ro(22)); S.flip(2, ro(23))
        S.idle([0, 3], t_wait)
        S.g("cz", 1, 3); S.g("cx", 2, 3)
    return S

def swap_F(ff, t_wait=0.0, ro_mid=True):
    S = swp_rho(ff, t_wait, ro_mid)
    p0, p3 = ro(S.phys[0]), ro(S.phys[3])
    d = {}
    for b0, b1 in itertools.product(C.BASES, C.BASES):
        T = Sim(4, S.phys); T.rho = S.rho
        for q, b in ((0, b0), (3, b1)):
            if b == "X": T.g("h", q)
            elif b == "Y": T.g("sdg", q); T.g("h", q)
        T.flip(0, p0); T.flip(3, p3)
        pr = T.probs([0, 3])                                  # index = q0 + 2*q3 -> key "q3q0"
        d[(b0, b1)] = {format(i, "02b"): float(pr[i]) for i in range(4)}
    return C.f_phi_plus(d)[0]

if __name__ == "__main__":
    print("snapshot", snap["captured_utc"], "; T_STEP %.0f ns (assumed)" % (T_STEP * 1e9))
    print("t_wait 2.16 us = 1.56 us measure (FakeFez props) + 0.60 us latency (IBM blog Nov 2025)")
    Fd = np.mean([tel(s, False) for s in C.STATES])
    print("teleport deferred (model) six-state mean F = %.4f   [measured 0.9515]" % Fd)
    Fi = np.mean([tel(s, True, 0.0, False) for s in C.STATES])
    print("teleport ff, t_wait 0, no mid readout error  F = %.4f  (gate-count effect alone %+.4f)" % (Fi, Fi - Fd))
    for tw in (0.0, 0.5e-6, 1.0e-6, 2.16e-6, 4e-6, 8e-6, 16e-6):
        Ff = np.mean([tel(s, True, tw) for s in C.STATES])
        print("teleport ff t_wait %5.2f us  F = %.4f  F_ff - F_def = %+.4f" % (tw * 1e6, Ff, Ff - Fd))
    Sd = swap_F(False)
    print("swap deferred (model) F(Phi+) = %.4f   [measured 0.8702]" % Sd)
    Si = swap_F(True, 0.0, False)
    print("swap ff, t_wait 0, no mid readout error  F = %.4f  (gate-count effect alone %+.4f)" % (Si, Si - Sd))
    for tw in (0.0, 0.5e-6, 1.0e-6, 2.16e-6, 4e-6, 8e-6, 16e-6):
        Sf = swap_F(True, tw)
        print("swap ff t_wait %5.2f us  F = %.4f  F_ff - F_def = %+.4f" % (tw * 1e6, Sf, Sf - Sd))
    # sanity: noiseless model reproduces 1
    print("sanity: per-state deferred model", {s: round(tel(s, False), 4) for s in C.STATES})
