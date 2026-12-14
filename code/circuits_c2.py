"""Reviewer comment 2 -- teleportation and entanglement swapping, deferred vs feed-forward.

Four circuit builders (Qiskit 2.4):

    teleport_deferred(state)   -- identical gates to step4_fidelities.teleport()
    teleport_ff(state)         -- mid-circuit Bell measurement + if_test corrections
    swap_deferred(b0, b1)      -- identical gates to step5_swap_tomo.swapped_pair()
    swap_ff(b0, b1)            -- relay measures qubits 1, 2 mid-circuit, X/Z on qubit 3

Qubit roles
    teleport : q0 = Alice input (U|0>), q1 = Alice half of Bell pair, q2 = Bob
    swap     : pair A = (q0, q1), pair B = (q2, q3); relay holds q1, q2;
               Bell measurement on (q1, q2); retained output pair = (q0, q3)

Classical registers
    every circuit writes its final result to a register named "out".
    the ff circuits also own a register "mid" (2 bits) that holds the relay /
    sender Bell-measurement outcomes. "mid" is never re-used for the final read.
    On SamplerV2 read the final result with  pub.data.out.get_counts()  --
    NOT  pub.data[list(pub.data.keys())[0]]  as in the first-campaign analysis code, because
    for the ff circuits the first register is "mid".

Bit conventions
    teleport : out[0] = receiver after U^dagger; F_tel = P(out = 0)
    swap     : out[0] = qubit 0 in basis b0, out[1] = qubit 3 in basis b1
               (same as step5: bitstring "b1b0", clbit 0 is the right-most char)

Run   python -I circuits_c2.py   for the local ideal test (no hardware).
"""
import itertools

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import IfElseOp
from qiskit.quantum_info import Operator, Statevector

# state label -> gate sequence applied to |0>  (copied from step4_fidelities.py)
PREP = {
    "0": [],
    "1": ["x"],
    "+": ["h"],
    "-": ["x", "h"],
    "+i": ["h", "s"],
    "-i": ["x", "h", "s"],
}
INV = {"x": "x", "h": "h", "s": "sdg"}
STATES = list(PREP)
BASES = ["X", "Y", "Z"]


def _prep(qc, q, state):
    for g in PREP[state]:
        getattr(qc, g)(q)


def _unprep(qc, q, state):
    for g in reversed(PREP[state]):
        getattr(qc, INV[g])(q)


def _meas_basis(qc, q, b):
    if b == "X":
        qc.h(q)
    elif b == "Y":
        qc.sdg(q)
        qc.h(q)


# ---------------------------------------------------------------- teleportation
def teleport_deferred(state):
    """Deferred-measurement teleportation (gates identical to step4 teleport())."""
    q = QuantumRegister(3, "q")
    out = ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, out, name="tel_def_" + state)
    _prep(qc, 0, state)                  # Alice input U|0>
    qc.h(1); qc.cx(1, 2)                 # Bell pair q1 (Alice) - q2 (Bob)
    qc.barrier()
    qc.cx(0, 1); qc.h(0)                 # Alice Bell-basis rotation
    qc.barrier()
    qc.cz(0, 2); qc.cx(1, 2)             # coherent (quantum-controlled) corrections
    qc.barrier()
    _unprep(qc, 2, state)                # U^dagger on Bob
    qc.measure(2, out[0])
    return qc


def teleport_ff(state):
    """Teleportation with mid-circuit measurement and classical feed-forward."""
    q = QuantumRegister(3, "q")
    mid = ClassicalRegister(2, "mid")
    out = ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, mid, out, name="tel_ff_" + state)
    _prep(qc, 0, state)
    qc.h(1); qc.cx(1, 2)
    qc.barrier()
    qc.cx(0, 1); qc.h(0)
    qc.measure(0, mid[0])                # m0 -> Z correction
    qc.measure(1, mid[1])                # m1 -> X correction
    with qc.if_test((mid[1], 1)):
        qc.x(2)
    with qc.if_test((mid[0], 1)):
        qc.z(2)
    qc.barrier()
    _unprep(qc, 2, state)
    qc.measure(2, out[0])
    return qc


# ---------------------------------------------------------------- swapping
def _two_pairs(qc):
    qc.h(0); qc.cx(0, 1)                 # pair A (q0, q1)
    qc.h(2); qc.cx(2, 3)                 # pair B (q2, q3)
    qc.barrier()
    qc.cx(1, 2); qc.h(1)                 # relay Bell-basis rotation on (q1, q2)


def swap_deferred(b0, b1):
    """Deferred-measurement swapping (gates identical to step5 swapped_pair())."""
    q = QuantumRegister(4, "q")
    out = ClassicalRegister(2, "out")
    qc = QuantumCircuit(q, out, name="swap_def_%s%s" % (b0, b1))
    _two_pairs(qc)
    qc.barrier()
    qc.cz(1, 3); qc.cx(2, 3)             # coherent corrections onto q3
    qc.barrier()
    _meas_basis(qc, 0, b0)
    _meas_basis(qc, 3, b1)
    qc.measure(0, out[0])
    qc.measure(3, out[1])
    return qc


def swap_ff(b0, b1):
    """Swapping with mid-circuit relay Bell measurement and feed-forward onto q3."""
    q = QuantumRegister(4, "q")
    mid = ClassicalRegister(2, "mid")
    out = ClassicalRegister(2, "out")
    qc = QuantumCircuit(q, mid, out, name="swap_ff_%s%s" % (b0, b1))
    _two_pairs(qc)
    qc.measure(1, mid[0])                # relay outcome m1 -> Z on q3
    qc.measure(2, mid[1])                # relay outcome m2 -> X on q3
    with qc.if_test((mid[1], 1)):
        qc.x(3)
    with qc.if_test((mid[0], 1)):
        qc.z(3)
    qc.barrier()
    _meas_basis(qc, 0, b0)
    _meas_basis(qc, 3, b1)
    qc.measure(0, out[0])
    qc.measure(3, out[1])
    return qc


# ---------------------------------------------------------------- exact simulator
_P = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]


def exact_out_distribution(qc):
    """Exact distribution of the "out" register for a circuit with mid-circuit
    measurements and if_test blocks, by enumerating every measurement branch.
    Returns {bitstring (out[-1]...out[0]): probability}."""
    nq = qc.num_qubits
    branches = [(Statevector.from_label("0" * nq), {}, 1.0)]

    def run(data, qmap, cmap, brs):
        for inst in data:
            op = inst.operation
            qs = [qmap[qc_b] for qc_b in inst.qubits]
            cs = [cmap[c] for c in inst.clbits]
            if op.name == "barrier":
                continue
            if op.name == "measure":
                new = []
                for sv, cl, p in brs:
                    for v in (0, 1):
                        s2 = sv.evolve(Operator(_P[v]), [qs[0]])
                        pv = float(np.real(s2.inner(s2)))
                        if pv * p < 1e-14:
                            continue
                        c2 = dict(cl); c2[cs[0]] = v
                        new.append((s2 / np.sqrt(pv), c2, p * pv))
                brs = new
            elif isinstance(op, IfElseOp):
                cond_bit, cond_val = op.condition
                cidx = cmap[cond_bit]
                body = op.blocks[0]
                bq = {b: qs[i] for i, b in enumerate(body.qubits)}
                bc = {b: cs[i] for i, b in enumerate(body.clbits)}
                new = []
                for br in brs:
                    if br[1].get(cidx, 0) == cond_val:
                        new.extend(run(body.data, bq, bc, [br]))
                    elif len(op.blocks) > 1 and op.blocks[1] is not None:
                        eb = op.blocks[1]
                        new.extend(run(eb.data, {b: qs[i] for i, b in enumerate(eb.qubits)},
                                       {b: cs[i] for i, b in enumerate(eb.clbits)}, [br]))
                    else:
                        new.append(br)
                brs = new
            else:
                brs = [(sv.evolve(Operator(op), qs), cl, p) for sv, cl, p in brs]
        return brs

    qmap = {b: i for i, b in enumerate(qc.qubits)}
    cmap = {b: i for i, b in enumerate(qc.clbits)}
    branches = run(qc.data, qmap, cmap, branches)
    out = next(r for r in qc.cregs if r.name == "out")
    oidx = [cmap[b] for b in out]
    dist = {}
    for _, cl, p in branches:
        key = "".join(str(cl.get(i, 0)) for i in reversed(oidx))
        dist[key] = dist.get(key, 0.0) + p
    return dist


# ---------------------------------------------------------------- estimators
def f_teleport(dist):
    return dist.get("0", 0.0)


def correlators(dist):
    """<A0>, <A3>, <A0 A3> from a 2-bit out distribution (clbit 0 right-most)."""
    e0 = e3 = e03 = 0.0
    for k, p in dist.items():
        s0 = 1 - 2 * int(k[-1]); s3 = 1 - 2 * int(k[-2])
        e0 += p * s0; e3 += p * s3; e03 += p * s0 * s3
    return e0, e3, e03


def rho_from_settings(dists):
    """Linear-inversion rho of (q0, q3) from {(b0, b1): dist} over 9 settings.
    Kron order: q0 first, so |Phi+> = (|00> + |11>)/sqrt2 in either order."""
    I2 = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1]); P = {"I": I2, "X": X, "Y": Y, "Z": Z}
    e = {("I", "I"): 1.0}
    for (b0, b1), d in dists.items():
        a0, a3, a03 = correlators(d)
        e[(b0, b1)] = a03
        e[(b0, "I")] = e.get((b0, "I"), 0.0) + a0 / 3
        e[("I", b1)] = e.get(("I", b1), 0.0) + a3 / 3
    rho = sum(e.get((a, b), 0.0) * np.kron(P[a], P[b]) for a in "IXYZ" for b in "IXYZ")
    return rho / 4


PHI_PLUS = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)


def f_phi_plus(dists):
    rho = rho_from_settings(dists)
    return float(np.real(PHI_PLUS.conj() @ rho @ PHI_PLUS)), rho


# ---------------------------------------------------------------- local test
def _test(shots=20000, tol_shot=0.01):
    ok = True
    print("Exact branch-enumeration test (Statevector, no sampling)")
    for st in STATES:
        fd = f_teleport(exact_out_distribution(teleport_deferred(st)))
        ff = f_teleport(exact_out_distribution(teleport_ff(st)))
        good = abs(fd - 1) < 1e-9 and abs(ff - 1) < 1e-9
        ok &= good
        print("  teleport |%-2s>  F_def = %.12f  F_ff = %.12f  %s" % (st, fd, ff, "OK" if good else "FAIL"))
    for name, fn in (("deferred", swap_deferred), ("ff", swap_ff)):
        d = {(a, b): exact_out_distribution(fn(a, b)) for a, b in itertools.product(BASES, BASES)}
        f, rho = f_phi_plus(d)
        dev = float(np.max(np.abs(rho - np.outer(PHI_PLUS, PHI_PLUS.conj()))))
        good = abs(f - 1) < 1e-9 and dev < 1e-9
        ok &= good
        print("  swap %-8s  F(Phi+) = %.12f  max|rho - Phi+| = %.1e  %s" % (name, f, dev, "OK" if good else "FAIL"))

    print("StatevectorSampler (deferred circuits only: it rejects control flow)")
    from qiskit.primitives import StatevectorSampler
    sam = StatevectorSampler(seed=7)
    res = sam.run([teleport_deferred(s) for s in STATES], shots=shots).result()
    for st, r in zip(STATES, res):
        c = r.data.out.get_counts(); f = c.get("0", 0) / shots
        good = f == 1.0; ok &= good
        print("  teleport_deferred |%-2s>  F = %.4f  %s" % (st, f, "OK" if good else "FAIL"))
    prs = list(itertools.product(BASES, BASES))
    res = sam.run([swap_deferred(a, b) for a, b in prs], shots=shots).result()
    d = {}
    for (a, b), r in zip(prs, res):
        c = r.data.out.get_counts(); d[(a, b)] = {k: v / shots for k, v in c.items()}
    f, _ = f_phi_plus(d)
    good = abs(f - 1) < tol_shot; ok &= good
    print("  swap_deferred  F(Phi+) = %.4f (shot noise on marginals only)  %s" % (f, "OK" if good else "FAIL"))

    try:
        from qiskit_aer import AerSimulator
    except ImportError:
        print("qiskit-aer not installed: skipping sampled ff test")
        return ok
    print("AerSimulator (ideal, sampled; runs if_test natively)")
    sim = AerSimulator(seed_simulator=11)
    res = sim.run([teleport_ff(s) for s in STATES], shots=shots).result()
    for st in STATES:
        c = res.get_counts("tel_ff_" + st)
        n0 = sum(v for k, v in c.items() if k.split(" ")[0] == "0")   # "out mid"
        f = n0 / shots; good = f == 1.0; ok &= good
        print("  teleport_ff |%-2s>  F = %.4f  %s" % (st, f, "OK" if good else "FAIL"))
    res = sim.run([swap_ff(a, b) for a, b in prs], shots=shots).result()
    d = {}
    for a, b in prs:
        c = res.get_counts("swap_ff_%s%s" % (a, b)); dd = {}
        for k, v in c.items():
            o = k.split(" ")[0]; dd[o] = dd.get(o, 0) + v / shots
        d[(a, b)] = dd
    f, _ = f_phi_plus(d)
    good = abs(f - 1) < tol_shot; ok &= good
    print("  swap_ff  F(Phi+) = %.4f  %s" % (f, "OK" if good else "FAIL"))
    return ok


if __name__ == "__main__":
    import sys
    passed = _test()
    print("ALL TESTS PASSED" if passed else "SOME TESTS FAILED")
    sys.exit(0 if passed else 1)
