"""Hardware campaign on ibm_fez : circuit builders, transpile checks, job runner.

Groups (LOCKED plan, 2026-11-29)
  KEY  (X9)        BBM92 (127,137), CKA3 (127,137,147), CKA4 (21,22,23,16); per-shot random basis from
                   an ancilla (RY bias, mid-circuit measure, if_test).        2 jobs x 32768 shots
  LINK (X1,X2,X3)  teleport def/ff x 6 states, swap def/ff x 9 settings, teleport-through-swap x 6
                   (Pauli-frame method M1 of C1b).                             3 jobs x 2048 shots
  MEM  (X4,X8)     Bell (127,137) ZZ/XX/YY/XY/YX bare + XY4 at 6 delays; Ramsey (2 quadratures,
                   16 delays, artificial detuning 10 kHz) and Hahn echo (12 delays) on q127.
                                                                               3 jobs x 1024 shots
  GHZ  (X5,X6,X7)  readout patterns (17), GHZ N=2,4,6,8 nested prefixes of 21,22,23,16,3,4,5,6,
                   matched gate/idle/XY4 configurations on GHZ4.               2 jobs x 1024 shots

Usage
  python -I campaign.py --estimate                      (offline, FakeFez target)
  python -I campaign.py --group LINK --job 1 --dry      (FakeFez noise model, AerSimulator)
  python -I campaign.py --group LINK --job 1 --dry --ideal   (noiseless Aer)
  python -I campaign.py --group LINK --job 1            (REAL ibm_fez submission -- central run only)

Every record keeps the counts of every classical register separately plus the joint counts
(key = register bitstrings joined by spaces, order in `joint_order`, Qiskit convention: last
register leftmost). KEY records also keep per-shot bitstrings of each register.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import argparse, json, math, os, sys, time

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import ControlFlowOp
from qiskit.quantum_info import Operator
from qiskit.transpiler import generate_preset_pass_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, os.pardir)))
import hw_lib as L                  # noqa: E402
import circuits_c2 as C2            # noqa: E402
try:
    import archive_utils as AU      # noqa: E402
except Exception:                   # pragma: no cover
    AU = None

DRY = os.path.join(L.DATA, "dryrun")
SEED_TRANSPILER = 1234
FF_LATENCY_S = 0.6e-6     # feed-forward latency for duration estimates only (C2: IBM blog, UNVERIFIED for fez)
PER_SHOT_S = 0.27e-3      # billed-usage unit measured on the first-campaign jobs

# ------------------------------------------------------------------ layouts (physical qubits)
TEL = [127, 137, 147]
SWAP = [21, 22, 23, 16]
# Input-qubit choice on 2026-11-30: q3 readout is 0.040 today (2x first-campaign), q20 is 0.007
# (T2 230 us, CZ 21_20 = 0.0037). Mirrored chain, same swapped pair (16, 21):
X3_LAYOUT = [16, 23, 22, 21, 20]         # q0 receiver 16, relay 23/22, sender 21, input 20
BELL = [127, 137]
RAMSEY_Q = [127]
CHAIN8 = [21, 22, 23, 16, 3, 4, 5, 6]    # first-campaign N=8 chain
RO_QUBITS = [127, 137, 147, 2, 21, 22, 23, 16, 3, 4, 5, 6, 20]   # C6 X5 list + X3 input q20
# KEY ancillas (today's snapshot 2026-11-29T1558): not nearest neighbours of any key qubit.
#   144: ro 0.0034, T1 155, T2 166 us, 3 hops from 127/137/147
#   130: ro 0.0078, T1 183, T2 171 us, 3 hops
#   2  : ro 0.0046, T1 195, T2 143 us, 2 hops from 16 (via 3), included in X5 readout list
KEY_LAYOUT = {"bbm92": [127, 137, 144, 130], "cka3": [127, 137, 147, 144], "cka4": [21, 22, 23, 16, 2]}
# basis bias p_Z = P(Z basis), C4 Sec 4.2 optimum for M = 65536 pooled shots (2 jobs x 32768)
KEY_PZ = {"bbm92": 0.76, "cka3": 0.80, "cka4": 0.82}

GROUPS = {"KEY": dict(jobs=2, shots=32768), "LINK": dict(jobs=3, shots=2048),
          "MEM": dict(jobs=3, shots=1024), "GHZ": dict(jobs=2, shots=1024),
          "DIAG": dict(jobs=2, shots=2048), "X3B": dict(jobs=3, shots=2048)}
GROUP_INDEX = {"KEY": 1, "LINK": 2, "MEM": 3, "GHZ": 4, "DIAG": 5, "X3B": 6}

# MEM delays
X4_DELAYS_NS = [0, 7936, 16128, 28160, 44032, 59904]                     # C3 (k x 256 ns)
RAMSEY_US = [0, 4, 8, 12, 18, 24, 32, 40, 50, 60, 75, 90, 110, 140, 180, 240]   # C7 X8a
RAMSEY_FA_HZ = 10e3                                                       # artificial detuning (C7)
ECHO_US = [0, 10, 20, 40, 60, 90, 120, 160, 200, 250, 320, 400]          # C7 X8b
GRAN_NS = 64
X6_GATE_K = [1, 2, 4, 8]
X6_DELAY_K = [2, 4, 8]
X6_XY4_K = [4, 8]


def rnd(t_ns, g=GRAN_NS):
    return 0 if t_ns <= 0 else int(round(t_ns / g) * g)


def ghz_phases(n):
    """phi_k = 2 pi k/(2N+2), k = 0..2N+1: spans [0, 2 pi). Harmonics 0..N are orthogonal on
    this grid (N < M/2 = N+1), so a cos(N phi)+b sin(N phi)+c recovers amplitude AND phase."""
    m = 2 * n + 2
    return [2 * math.pi * k / m for k in range(m)]


# ------------------------------------------------------------------ backend timing helpers
def _dur(target, name, qubits):
    try:
        p = target[name][tuple(qubits)]
        return p.duration if p is not None else None
    except Exception:
        return None


def timing(backend):
    t = backend.target
    tpi = _dur(t, "x", [RAMSEY_Q[0]]) or 0.0
    czs = {}
    for a, b in zip(SWAP[:-1], SWAP[1:]):
        czs["%d_%d" % (a, b)] = _dur(t, "cz", [a, b]) or _dur(t, "cz", [b, a])
    return {"dt_s": float(backend.dt), "x_duration_s": tpi, "x_duration_q127_q137": [
        _dur(t, "x", [127]), _dur(t, "x", [137])], "cz_chain4_s": czs,
        "measure_s": _dur(t, "measure", [127]), "granularity_dt": getattr(t, "granularity", 1)}


# ------------------------------------------------------------------ KEY (X9)
def _theta(p_one):
    return 2 * math.asin(math.sqrt(p_one))


def bbm92_random(pz):
    q = QuantumRegister(4, "q")              # q0 Alice key, q1 Bob key, q2 Alice anc, q3 Bob anc
    bas = ClassicalRegister(2, "bas")
    key = ClassicalRegister(2, "key")
    qc = QuantumCircuit(q, bas, key, name="bbm92_rand")
    th = _theta(1 - pz)                       # ancilla reads 1 (X basis) with prob p_X
    qc.ry(th, 2); qc.ry(th, 3)
    qc.measure(2, bas[0]); qc.measure(3, bas[1])        # ancillas FIRST (C4)
    qc.h(0); qc.cx(0, 1)
    with qc.if_test((bas[0], 1)):
        qc.h(0)
    with qc.if_test((bas[1], 1)):
        qc.h(1)
    qc.measure(0, key[0]); qc.measure(1, key[1])
    return qc


def cka_random(n, pz):
    q = QuantumRegister(n + 1, "q")          # q0..q(n-1) key, q(n) shared ancilla
    bas = ClassicalRegister(1, "bas")
    key = ClassicalRegister(n, "key")
    qc = QuantumCircuit(q, bas, key, name="cka%d_rand" % n)
    qc.ry(_theta(1 - pz), n)
    qc.measure(n, bas[0])
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    with qc.if_test((bas[0], 1)):
        for t in range(n):
            qc.h(t)
    for t in range(n):
        qc.measure(t, key[t])
    return qc


# ------------------------------------------------------------------ X3 teleport through swap (M1)
def teleport_through_swap(state):
    """Pauli-frame composite (C1b, method M1). Logical: q0=21 receiver, q1=22, q2=23 relay,
    q3=16 sender, q4=3 input. No if_test, no routing; corrections applied in post-processing:
    corrected bit = out XOR x3_flip(state, ms[1]^mt[1], ms[0]^mt[0])."""
    q = QuantumRegister(5, "q")
    ms = ClassicalRegister(2, "ms")          # relay: ms[0]=q1 -> Z, ms[1]=q2 -> X  (as swap_ff)
    mt = ClassicalRegister(2, "mt")          # teleport: mt[0]=q4 -> Z, mt[1]=q3 -> X (as teleport_ff)
    out = ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, ms, mt, out, name="x3_" + state)
    C2._prep(qc, 4, state)
    qc.h(0); qc.cx(0, 1)
    qc.h(2); qc.cx(2, 3)
    qc.barrier()
    qc.cx(1, 2); qc.h(1)
    qc.measure(1, ms[0]); qc.measure(2, ms[1])
    qc.barrier()
    qc.cx(4, 3); qc.h(4)
    qc.measure(4, mt[0]); qc.measure(3, mt[1])
    qc.barrier()
    C2._unprep(qc, 0, state)
    qc.measure(0, out[0])
    return qc


_PX = np.array([[0, 1], [1, 0]], complex)
_PZ = np.diag([1, -1]).astype(complex)


def x3_flip(state, a, b):
    """1 if Pauli X^a Z^b on the receiver, propagated through U^dagger, flips the Z outcome."""
    qc = QuantumCircuit(1)
    C2._prep(qc, 0, state)
    U = Operator(qc).data
    P = np.linalg.matrix_power(_PX, a) @ np.linalg.matrix_power(_PZ, b)
    v = U.conj().T @ P @ U @ np.array([1, 0], complex)
    return int(abs(v[1]) > 0.5)


# ------------------------------------------------------------------ MEM (X4, X8)
def _basis2(qc, s):
    for qi, b in zip((0, 1), s):
        if b == "X":
            qc.h(qi)
        elif b == "Y":
            qc.sdg(qi); qc.h(qi)


def xy4_block(qc, qubits, q_ns):
    """step2_coherence.xy4 schedule (left-aligned): [d q]-X-[d q]-Y-[d q]-X-[d q]-Y, barriers."""
    for gate in ("x", "y", "x", "y"):
        if q_ns > 0:
            for t in qubits:
                qc.delay(q_ns, t, unit="ns")
        qc.barrier(qubits)
        for t in qubits:
            getattr(qc, gate)(t)
        qc.barrier(qubits)


def bell_idle(arm, T_ns, basis, tpi_ns):
    q = QuantumRegister(2, "q"); c = ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c, name="bell_%s_%d_%s" % (arm, T_ns, basis))
    qc.h(0); qc.cx(0, 1)
    qc.barrier()
    if T_ns > 0:
        if arm == "xy4":
            xy4_block(qc, [0, 1], T_ns // 4)
        else:  # bare arm idles T + 4 t_pi to match the XY4 total (C3 recommendation)
            d = int(round((T_ns + 4 * tpi_ns) / 4.0)) * 4       # dt = 4 ns
            qc.delay(d, 0, unit="ns"); qc.delay(d, 1, unit="ns")
    qc.barrier()
    _basis2(qc, basis)
    qc.measure([0, 1], [0, 1])
    return qc


def ramsey(t_ns, quad, fa_hz=RAMSEY_FA_HZ):
    q = QuantumRegister(1, "q"); c = ClassicalRegister(1, "c")
    qc = QuantumCircuit(q, c, name="ramsey_%s_%d" % (quad, t_ns))
    qc.h(0)
    if t_ns > 0:
        qc.delay(t_ns, 0, unit="ns")
    qc.rz(2 * math.pi * fa_hz * t_ns * 1e-9, 0)       # virtual artificial detuning
    if quad == "Y":
        qc.sdg(0)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def echo(t_ns):
    q = QuantumRegister(1, "q"); c = ClassicalRegister(1, "c")
    qc = QuantumCircuit(q, c, name="echo_%d" % t_ns)
    qc.h(0)
    if t_ns > 0:
        half = rnd(t_ns / 2.0)
        qc.delay(half, 0, unit="ns"); qc.x(0); qc.delay(half, 0, unit="ns")
    qc.h(0)
    qc.measure(0, 0)
    return qc


# ------------------------------------------------------------------ GHZ (X5, X6, X7)
def hadamard_rows(n=16):
    H = np.array([[1]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def ro_patterns():
    H = hadamard_rows(16)
    nq = len(RO_QUBITS)                       # <= 15 columns of H16 (column 0 is all +1)
    assert nq <= 15
    pats = [[int(H[r, c] < 0) for c in range(1, nq + 1)] for r in range(16)]
    pats.append([1] * nq)
    return pats


def ro_circuit(bits):
    q = QuantumRegister(len(bits), "q"); c = ClassicalRegister(len(bits), "c")
    qc = QuantumCircuit(q, c, name="ro_" + "".join(map(str, bits)))
    for i, b in enumerate(bits):
        if b:
            qc.x(i)
    qc.barrier()
    qc.measure(range(len(bits)), range(len(bits)))
    return qc


def _ghz_prep(qc, n):
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.barrier()


def _ghz_read(qc, n, phi):
    if phi is not None:
        for t in range(n):
            qc.rz(phi, t)
        for t in range(n):
            qc.h(t)
    qc.measure(range(n), range(n))


def ghz_circuit(n, phi=None, insert=None, name=None):
    """phi None -> population circuit; insert(qc) adds the X6 block after preparation."""
    q = QuantumRegister(n, "q"); c = ClassicalRegister(n, "c")
    qc = QuantumCircuit(q, c, name=name or "ghz%d_%s" % (n, "pop" if phi is None else "%.4f" % phi))
    _ghz_prep(qc, n)
    if insert is not None:
        insert(qc)
        qc.barrier()
    _ghz_read(qc, n, phi)
    return qc


def x6_insert(arm, k, tk_ns, tpi_ns):
    def f(qc):
        allq = list(range(4))
        if arm == "gates":
            for j in range(k):
                a = j % 3
                qc.cz(a, a + 1); qc.barrier(allq)
                qc.cz(a, a + 1); qc.barrier(allq)
        elif arm == "delay":
            for t in allq:
                qc.delay(tk_ns, t, unit="ns")
        elif arm == "xy4":
            qd = int(round(max(tk_ns - 4 * tpi_ns, 0) / 4.0 / 4.0)) * 4   # total = T_k (filled)
            xy4_block(qc, allq, qd)
    return f


# ------------------------------------------------------------------ group builders
DIAG_CFGS = ["idle", "m_near", "m_both", "m_far", "m_both_echo"]


def _meas_ns(backend):
    try:
        return backend.target["measure"][(16,)].duration * 1e9
    except Exception:
        return 1660.0


def diag_circuit(cfg, basis, t_meas_ns):
    """q0 = receiver (16), q1/q2 = relay neighbours (23, 22), q3/q4 = far pair (21, 20)."""
    q = QuantumRegister(5, "q")
    mid = ClassicalRegister(4, "mid")
    out = ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, mid, out, name="diag_%s_%s" % (cfg, basis))
    qc.h(0)
    qc.h([1, 2, 3, 4])                       # measured qubits in superposition, as in X3 (random outcomes)
    qc.barrier()
    if cfg == "idle":
        qc.delay(2 * t_meas_ns, 0, unit="ns")
    else:
        if cfg in ("m_near", "m_both", "m_both_echo"):
            qc.measure(1, mid[0]); qc.measure(2, mid[1])
        else:
            qc.delay(t_meas_ns, 0, unit="ns")
        qc.barrier()
        if cfg == "m_both_echo":
            qc.x(0)
        if cfg in ("m_both", "m_both_echo", "m_far"):
            qc.measure(3, mid[2]); qc.measure(4, mid[3])
        else:
            qc.delay(t_meas_ns, 0, unit="ns")
        qc.barrier()
        if cfg == "m_both_echo":
            qc.x(0)
    if basis == "Y":
        qc.sdg(0)
    qc.h(0)
    qc.measure(0, out[0])
    return qc


def x3_bloch_circuit(basis):
    """Same as teleport_through_swap('+') but the receiver is read in X or Y (no U^dagger)."""
    q = QuantumRegister(5, "q")
    ms = ClassicalRegister(2, "ms"); mt = ClassicalRegister(2, "mt"); out = ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, ms, mt, out, name="x3bloch_" + basis)
    C2._prep(qc, 4, "+")
    qc.h(0); qc.cx(0, 1)
    qc.h(2); qc.cx(2, 3)
    qc.barrier()
    qc.cx(1, 2); qc.h(1)
    qc.measure(1, ms[0]); qc.measure(2, ms[1])
    qc.barrier()
    qc.cx(4, 3); qc.h(4)
    qc.measure(4, mt[0]); qc.measure(3, mt[1])
    qc.barrier()
    if basis == "Y":
        qc.sdg(0)
    qc.h(0)
    qc.measure(0, out[0])
    return qc


def _spec(group, kind, layout, uid, expected_2q, no_swap, **params):
    return {"id": uid, "group": group, "kind": kind, "layout": list(layout),
            "expected_2q": expected_2q, "no_swap": no_swap, "params": params}


def build_group(name, backend=None):
    """Return list of (spec_dict, logical QuantumCircuit). backend (FakeFez if None) supplies
    t_pi and CZ durations for the time-matched X4/X6 arms."""
    if backend is None:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        backend = FakeFez()
    tm = timing(backend)
    tpi_ns = (tm["x_duration_s"] or 0) * 1e9
    items = []
    if name == "KEY":
        items.append((_spec(name, "bbm92_rand", KEY_LAYOUT["bbm92"], "KEY_bbm92", 1, True,
                            p_Z=KEY_PZ["bbm92"], key_qubits=2), bbm92_random(KEY_PZ["bbm92"])))
        for n, lab in ((3, "cka3"), (4, "cka4")):
            items.append((_spec(name, "cka_rand", KEY_LAYOUT[lab], "KEY_" + lab, n - 1, True,
                                p_Z=KEY_PZ[lab], N=n), cka_random(n, KEY_PZ[lab])))
    elif name == "LINK":
        for st in C2.STATES:
            items.append((_spec(name, "tel_def", TEL, "LINK_tel_def_" + st, 7, False, state=st,
                                note="deferred: 4 logical 2q + 1 routing SWAP (C2)"), C2.teleport_deferred(st)))
            items.append((_spec(name, "tel_ff", TEL, "LINK_tel_ff_" + st, 2, True, state=st),
                          C2.teleport_ff(st)))
        for b0 in C2.BASES:
            for b1 in C2.BASES:
                s = b0 + b1
                items.append((_spec(name, "swap_def", SWAP, "LINK_swap_def_" + s, 8, False, b0=b0, b1=b1,
                                    note="deferred: 5 logical 2q + 1 routing SWAP (C2)"), C2.swap_deferred(b0, b1)))
                items.append((_spec(name, "swap_ff", SWAP, "LINK_swap_ff_" + s, 3, True, b0=b0, b1=b1),
                              C2.swap_ff(b0, b1)))
        for st in C2.STATES:
            items.append((_spec(name, "x3_frame", X3_LAYOUT, "LINK_x3_" + st, 4, True, state=st,
                                flip_table={"%d%d" % (a, b): x3_flip(st, a, b) for a in (0, 1) for b in (0, 1)},
                                flip_key="a=ms[1]^mt[1] (X), b=ms[0]^mt[0] (Z)"),
                          teleport_through_swap(st)))
    elif name == "MEM":
        for T in X4_DELAYS_NS:
            for arm in ("bare", "xy4"):
                if arm == "xy4" and T == 0:
                    continue                     # t = 0 shared with bare
                for s in ("ZZ", "XX", "YY", "XY", "YX"):
                    idle = (T + 4 * tpi_ns) if T > 0 else 0.0
                    items.append((_spec(name, "bell_x4", BELL, "MEM_bell_%s_%d_%s" % (arm, T, s), 1, True,
                                        arm=arm, delay_ns=T, delay_us=T / 1000.0, basis=s,
                                        total_idle_ns=idle, t_pi_ns=tpi_ns, xy4=arm == "xy4"),
                                  bell_idle(arm, T, s, tpi_ns)))
        for tu in RAMSEY_US:
            t = rnd(tu * 1000)
            for quad in ("X", "Y"):
                items.append((_spec(name, "ramsey", RAMSEY_Q, "MEM_ramsey_%s_%d" % (quad, t), 0, True,
                                    delay_ns=t, delay_us=t / 1000.0, quad=quad, fa_hz=RAMSEY_FA_HZ),
                              ramsey(t, quad)))
        for tu in ECHO_US:
            t = 2 * rnd(tu * 1000 / 2.0)
            items.append((_spec(name, "echo", RAMSEY_Q, "MEM_echo_%d" % t, 0, True,
                                delay_ns=t, delay_us=t / 1000.0), echo(t)))
    elif name == "GHZ":
        for i, bits in enumerate(ro_patterns()):
            items.append((_spec(name, "readout", RO_QUBITS, "GHZ_ro_%02d" % i, 0, True, pattern=bits),
                          ro_circuit(bits)))
        for n in (2, 4, 6, 8):
            lay = CHAIN8[:n]
            items.append((_spec(name, "ghz_pop", lay, "GHZ_x7_N%d_pop" % n, n - 1, True, N=n),
                          ghz_circuit(n)))
            for k, ph in enumerate(ghz_phases(n)):
                items.append((_spec(name, "ghz_parity", lay, "GHZ_x7_N%d_phi%02d" % (n, k), n - 1, True,
                                    N=n, phi=ph, k=k), ghz_circuit(n, ph)))
        cz = [tm["cz_chain4_s"]["%d_%d" % (SWAP[j], SWAP[j + 1])] * 1e9 for j in range(3)]
        tk = {k: 4 * int(round(sum(2 * cz[j % 3] for j in range(k)) / 4.0)) for k in (1, 2, 4, 8)}
        cfgs = [("gates", k) for k in X6_GATE_K] + [("delay", k) for k in X6_DELAY_K] + \
               [("xy4", k) for k in X6_XY4_K]
        for arm, k in cfgs:
            e2q = 3 + (2 * k if arm == "gates" else 0)
            ins = x6_insert(arm, k, tk[k], tpi_ns)
            common = dict(N=4, arm=arm, k=k, added_cz=2 * k if arm == "gates" else 0,
                          T_k_ns=tk[k], t_pi_ns=tpi_ns, xy4=arm == "xy4")
            tag = "GHZ_x6_%s%d" % (arm, k)
            items.append((_spec(name, "x6_pop", CHAIN8[:4], tag + "_pop", e2q, True, **common),
                          ghz_circuit(4, None, ins, name=tag + "_pop")))
            for j, ph in enumerate(ghz_phases(4)):
                items.append((_spec(name, "x6_parity", CHAIN8[:4], tag + "_phi%02d" % j, e2q, True,
                                    phi=ph, kphi=j, **common),
                              ghz_circuit(4, ph, ins, name=tag + "_phi%02d" % j)))
    elif name == "X3B":
        # Added 2026-11-30 after DIAG job 2: same-job X3 fidelity, X3 output Bloch vector and the
        # feed-forward swap tomography that feeds the prediction (three jobs at different times).
        for b0 in C2.BASES:
            for b1 in C2.BASES:
                s = b0 + b1
                items.append((_spec(name, "swap_ff", SWAP, "X3B_swap_ff_" + s, 3, True, b0=b0, b1=b1),
                              C2.swap_ff(b0, b1)))
        for st in C2.STATES:
            items.append((_spec(name, "x3_frame", X3_LAYOUT, "X3B_x3_" + st, 4, True, state=st,
                                flip_table={"%d%d" % (a, b): x3_flip(st, a, b) for a in (0, 1) for b in (0, 1)},
                                flip_key="a=ms[1]^mt[1] (X), b=ms[0]^mt[0] (Z)"),
                          teleport_through_swap(st)))
        for basis in ("X", "Y"):
            items.append((_spec(name, "x3bloch", X3_LAYOUT, "X3B_x3bloch_%s" % basis, 4, True,
                                basis=basis), x3_bloch_circuit(basis)))
    elif name == "DIAG":
        # Added 2026-11-30 after LINK job 1: X3 receiver (q16) loses its phase in every outcome
        # branch. Spectator test on the X3 layout: q16 in |+>, neighbours measured mid-circuit as in
        # X3, then <X> and <Y> of q16. 'idle' uses a delay equal to two measurement rounds.
        t_meas_ns = 4 * int(round(_meas_ns(backend) / 4.0))
        for cfg in DIAG_CFGS:
            for basis in ("X", "Y"):
                items.append((_spec(name, "diag", X3_LAYOUT, "DIAG_%s_%s" % (cfg, basis), 0, True,
                                    cfg=cfg, basis=basis, t_meas_ns=t_meas_ns),
                              diag_circuit(cfg, basis, t_meas_ns)))
        # Added for DIAG job 2 (2026-11-30 after DIAG job 1): X3 with input |+>, receiver read in X
        # and Y; Pauli frame applied per branch -> full equator Bloch vector (rotation vs dephasing).
        for basis in ("X", "Y"):
            items.append((_spec(name, "x3bloch", X3_LAYOUT, "DIAG_x3bloch_%s" % basis, 4, True,
                                basis=basis, frame="X: sign (-1)^b ; Y: sign (-1)^(a xor b); "
                                "a=ms[1]^mt[1], b=ms[0]^mt[0]"),
                          x3_bloch_circuit(basis)))
    else:
        raise ValueError(name)
    ids = [s["id"] for s, _ in items]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for s, qc in items:
        assert qc.num_qubits == len(s["layout"]), s["id"]
        s["registers"] = [(r.name, r.size) for r in qc.cregs]
    return items


# ------------------------------------------------------------------ transpile + checks
def _count(circ, names):
    n = 0
    for inst in circ.data:
        op = inst.operation
        if isinstance(op, ControlFlowOp):
            for b in op.blocks:
                if b is not None:
                    n += _count(b, names)
        elif op.name in names:
            n += 1
    return n


def _x_per_qubit(circ):
    out = {}
    for inst in circ.data:
        if inst.operation.name == "x":
            q = circ.find_bit(inst.qubits[0]).index
            out[q] = out.get(q, 0) + 1
    return out


def transpile_group(backend, items):
    """opt level 1, fixed initial_layout per item, seed 1234. Asserts the 2q count of every circuit
    equals the design (so no hidden SWAP where none is expected) and the layout is unchanged."""
    pms, out = {}, []
    for spec, qc in items:
        key = tuple(spec["layout"])
        if key not in pms:
            pms[key] = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                                    initial_layout=list(key),
                                                    seed_transpiler=SEED_TRANSPILER)
        t = pms[key].run(qc)
        n2q = _count(t, ("cz", "cx", "ecr"))
        assert n2q == spec["expected_2q"], "%s: %d two-qubit gates, design says %d" % (
            spec["id"], n2q, spec["expected_2q"])
        init = t.layout.initial_index_layout(filter_ancillas=True)
        assert list(init) == spec["layout"], (spec["id"], init)
        if spec["no_swap"]:
            perm = t.layout.routing_permutation()
            assert all(i == p for i, p in enumerate(perm)), "%s: routing permutation" % spec["id"]
        if spec["params"].get("xy4") and spec["params"].get("delay_ns", 1) != 0:
            xs = _x_per_qubit(t)
            assert all(xs.get(p, 0) >= 4 for p in spec["layout"]), (spec["id"], xs)
        spec["n2q"] = n2q
        spec["depth"] = t.depth()
        spec["duration_s"] = circuit_duration(t, backend.target)
        out.append(t)
    return out


def circuit_duration(circ, target, _t0=None):
    """Critical-path duration (s) of an ISA circuit from target durations; barriers synchronise;
    if_else = condition wait + FF_LATENCY_S + body. Estimate only."""
    dt = target.dt or 4e-9
    qt = {} if _t0 is None else dict(_t0)
    ct = {}

    def qidx(q):
        return circ.find_bit(q).index

    for inst in circ.data:
        op = inst.operation
        qs = [qidx(q) for q in inst.qubits]
        cs = [circ.find_bit(c).index for c in inst.clbits]
        start = max([qt.get(q, 0.0) for q in qs] + [ct.get(c, 0.0) for c in cs] + [0.0])
        if op.name == "barrier":
            d = 0.0
        elif op.name == "delay":
            d = float(op.duration) * (dt if op.unit == "dt" else {"s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}[op.unit])
        elif isinstance(op, ControlFlowOp):
            body = op.blocks[0]
            sub = 0.0
            for bi in body.data:
                n = bi.operation.name
                if n in ("barrier", "rz"):
                    continue
                bq = [qs[body.find_bit(q).index] for q in bi.qubits]
                sub += _dur(target, n, bq) or 0.0
            d = FF_LATENCY_S + sub
        else:
            d = _dur(target, op.name, qs) or 0.0
        end = start + d
        for q in qs:
            qt[q] = end
        for c in cs:
            ct[c] = end
    return max(list(qt.values()) + [0.0])


# ------------------------------------------------------------------ results
def _bitstrings(pub, name):
    return getattr(pub.data, name).get_bitstrings()


def pub_record(spec, qc, pub, keep_shots=False):
    regs = [r.name for r in qc.cregs]
    bs = {r: _bitstrings(pub, r) for r in regs}
    counts = {r: getattr(pub.data, r).get_counts() for r in regs}
    order = list(reversed(regs))
    joint = {}
    for i in range(len(bs[regs[0]])):
        k = " ".join(bs[r][i] for r in order)
        joint[k] = joint.get(k, 0) + 1
    rec = dict(spec)
    rec.update({"counts": counts, "joint_order": order, "joint_counts": joint,
                "shots": len(bs[regs[0]])})
    if keep_shots:
        rec["bitstrings"] = bs
    return rec


def _order(n, group, job_index):
    rng = np.random.default_rng(7000 + 100 * GROUP_INDEX[group] + int(job_index))
    return rng.permutation(n).tolist()


def run_job(backend, group, job_index, shots=None, dry=False, ideal=False, outdir=None, quiet=False,
            fetch_job_id=None, service=None):
    """Build, transpile, archive, run, save data/second_campaign/<group>_job<k>.json (or dryrun/...)."""
    shots = int(shots or GROUPS[group]["shots"])
    if dry:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        from qiskit_aer import AerSimulator
        backend = backend or FakeFez()
        # method="statevector" is REQUIRED: with method="automatic" (default), qiskit-aer 0.17.2 +
        # FakeFez noise model returns wrong counts for some circuits of a mixed batch (verified:
        # LINK swap_def_ZZ gives only '00' inside the batch, correct Bell statistics alone or with
        # method="statevector").
        mode = AerSimulator(method="statevector", seed_simulator=1000 + job_index) if ideal else \
            AerSimulator.from_backend(backend, method="statevector", seed_simulator=1000 + job_index)
        outdir = outdir or (os.path.join(DRY, "ideal") if ideal else DRY)
    else:
        assert backend is not None and "fake" not in backend.name, "real run needs the ibm_fez backend"
        mode = backend
        outdir = outdir or L.DATA
    tag = "%s_job%d" % (group, job_index)
    items = build_group(group, backend)
    perm = _order(len(items), group, job_index)          # interleave configurations at random
    items = [items[i] for i in perm]
    for pos, (s, _) in enumerate(items):
        s["position"] = pos
    tcircs = transpile_group(backend, items)
    logical = [qc for _, qc in items]
    if fetch_job_id:
        # Results of an already-submitted job: use the transpiled circuits saved AT SUBMISSION
        # (byte-identical to what ran), and check they match a fresh rebuild in gate counts.
        from qiskit import qpy
        with open(os.path.join(L.DATA, "circuits", tag, "transpiled.qpy"), "rb") as f:
            saved = qpy.load(f)
        assert len(saved) == len(tcircs)
        for (s, _), a, b in zip(items, saved, tcircs):
            assert dict(a.count_ops()).get("cz", 0) == dict(b.count_ops()).get("cz", 0), s["id"]
        tcircs = saved
    elif dry:
        L.save_circuits_dir(os.path.join(outdir, "circuits", tag), logical, tcircs)
    else:
        L.save_circuits(tag, logical, tcircs)
    xy4 = {}
    if AU is not None:
        for (s, _), t in zip(items, tcircs):
            if s["params"].get("xy4"):
                try:
                    r = AU.xy4_schedule_report(t, backend.dt, target=backend.target, as_markdown=False)
                    xy4[s["id"]] = {"total_duration_ns": r["total_duration_ns"], "dd": r["dd"]}
                except Exception as e:
                    xy4[s["id"]] = {"error": repr(e)}
    snap = L.snapshot(backend)                           # fresh snapshot just before submission
    if not dry and AU is not None and not fetch_job_id:
        try:
            AU.save_backend_snapshot(backend, outdir=os.path.join(L.DATA, "calibration"), tag=tag)
        except Exception as e:
            print("full snapshot failed:", repr(e))
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=mode)
    t0 = time.time()
    submitted = L.now()
    if fetch_job_id:
        job = service.job(fetch_job_id)
        submitted = str(job.creation_date)
        print("fetching", tag, "job id", fetch_job_id, "(snapshot in payload is from fetch time; "
              "the submission-time snapshot is in data/second_campaign/calibration/)")
    else:
        job = sampler.run(tcircs, shots=shots)
    if not dry:
        with open(os.path.join(L.DATA, "job_ids.txt"), "a") as f:
            f.write("%s %s %s\n" % (L.now(), tag, job.job_id()))
    if not quiet:
        print("submitted", tag, "job id", job.job_id(), flush=True)
    res = job.result()
    wall = time.time() - t0
    keep = group == "KEY"
    records = [pub_record(s, qc, pub, keep) for (s, qc), pub in zip(items, res)]
    meta = {"submitted_utc": submitted, "wall_s": wall}
    if not dry:
        meta.update(L.job_meta(job))
        if AU is not None:
            try:
                AU.save_job_meta(job, outdir=os.path.join(L.DATA, "jobs"), shots=shots)
            except Exception as e:
                meta["archive_meta_error"] = repr(e)
    try:
        meta["result_metadata"] = json.loads(json.dumps(res.metadata, default=str))
    except Exception:
        meta["result_metadata"] = str(res.metadata)
    payload = {"group": group, "job_index": job_index, "dry": dry, "ideal": ideal,
               "backend": backend.name, "shots": shots, "n_circuits": len(records),
               "versions": L.versions(), "timing": timing(backend), "seed_transpiler": SEED_TRANSPILER,
               "order_permutation": perm, "job": meta, "billed_usage_s": meta.get("usage_s"),
               "calibration_snapshot": snap, "xy4_schedule": xy4, "records": records}
    path = os.path.join(outdir, tag + ".json")
    L.save_json_path(path, payload)
    return path


# ------------------------------------------------------------------ estimate
def estimate(backend=None, groups=None, verbose=True):
    if backend is None:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        backend = FakeFez()
    rows, total = [], 0.0
    for g in groups or GROUPS:
        items = build_group(g, backend)
        transpile_group(backend, items)
        shots, jobs = GROUPS[g]["shots"], GROUPS[g]["jobs"]
        durs = [s["duration_s"] for s, _ in items]
        tot_shots = len(items) * shots * jobs
        qpu = jobs * shots * sum(PER_SHOT_S + d for d in durs)
        rows.append((g, len(items), shots, jobs, tot_shots, max(durs) * 1e6, qpu))
        total += qpu
    if verbose:
        print("%-5s %9s %7s %5s %11s %14s %10s" % ("group", "circuits", "shots", "jobs", "total shots",
                                                  "max dur (us)", "QPU s"))
        for r in rows:
            print("%-5s %9d %7d %5d %11d %14.1f %10.1f" % r)
        print("TOTAL %s %11d %14s %10.1f   (0.27 ms/shot + circuit duration; FakeFez durations)"
              % (" " * 22, sum(r[4] for r in rows), "", total))
    return rows, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(GROUPS))
    ap.add_argument("--job", type=int, default=1)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--ideal", action="store_true", help="with --dry: noiseless AerSimulator")
    ap.add_argument("--shots", type=int)
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--fetch", metavar="JOB_ID", help="attach results of an already-submitted job")
    a = ap.parse_args()
    if a.estimate:
        _, tot = estimate(groups=[a.group] if a.group else None)
        if not a.group:
            print("budget check (<= 420 s):", "OK" if tot <= 420 else "OVER")
        return
    if not a.group:
        ap.error("--group required")
    if a.dry:
        run_job(None, a.group, a.job, a.shots, dry=True, ideal=a.ideal)
    else:
        svc = L.get_service()
        backend = svc.backend("ibm_fez")
        run_job(backend, a.group, a.job, a.shots, dry=False, fetch_job_id=a.fetch, service=svc)


if __name__ == "__main__":
    main()
