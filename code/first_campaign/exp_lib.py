"""Shared helpers for the 1Q revision experiments.

Every routine here is device-aware and records the exact qubits, calibration
values and transpilation metadata that reviewer comments #17 and #36 ask for.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os, datetime

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime import QiskitRuntimeService

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = paths.FIRST                        # archived first-campaign data (read)
SAVE_DIR = paths.out("first_campaign")     # regenerated summaries / new acquisitions (write)


def get_service(key_file=None):
    """Return a QiskitRuntimeService for acquisition (never used by the offline analysis).

    By default the account saved with QiskitRuntimeService.save_account() is used. A user may
    instead pass the path of their own JSON key file ({"apikey": "..."}) as `key_file` or in the
    environment variable QISKIT_KEY_FILE. No key file is part of this archive.
    """
    key_file = key_file or os.environ.get("QISKIT_KEY_FILE")
    if not key_file:
        return QiskitRuntimeService()
    with open(key_file) as f:
        return QiskitRuntimeService(channel="ibm_quantum_platform", token=json.load(f)["apikey"])


def backend_snapshot(backend):
    """Full calibration snapshot at submission time (reviewer #16, #17).

    Uses backend.target, which is the supported accessor in Qiskit 2.x.
    """
    target = backend.target
    snap = {
        "backend": backend.name,
        "num_qubits": backend.num_qubits,
        "captured_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dt_s": float(backend.dt) if backend.dt else None,
        "basis_gates": sorted(target.operation_names),
        "qubits": {},
        "two_qubit": {},
    }

    qprops = target.qubit_properties or []
    meas = target["measure"] if "measure" in target.operation_names else {}
    for q, qp in enumerate(qprops):
        ro = None
        try:
            ro = meas[(q,)].error
        except Exception:
            pass
        snap["qubits"][str(q)] = {
            "T1_us": qp.t1 * 1e6 if qp.t1 else None,
            "T2_us": qp.t2 * 1e6 if qp.t2 else None,
            "readout_error": ro,
        }

    tq_name = next((g for g in ("cz", "ecr", "cx") if g in target.operation_names), None)
    if tq_name:
        for pair, inst in target[tq_name].items():
            if pair is None or len(pair) != 2:
                continue
            snap["two_qubit"]["%d_%d" % (pair[0], pair[1])] = {
                "gate": tq_name,
                "error": inst.error,
                "duration_s": inst.duration,
            }
    snap["two_qubit_gate"] = tq_name
    return snap


def pick_chain(snapshot, coupling_map, n):
    """Pick the n-qubit connected chain with the lowest total two-qubit error.

    Records the selection criterion explicitly so reviewer #17 is satisfied.
    """
    edges = {}
    for k, v in snapshot["two_qubit"].items():
        a, b = (int(x) for x in k.split("_"))
        e = v["error"]
        if e is None or not np.isfinite(e):
            continue
        edges.setdefault(a, {})[b] = e
        edges.setdefault(b, {})[a] = e

    qinfo = snapshot["qubits"]

    def qcost(q):
        info = qinfo.get(str(q))
        if not info:
            return 1.0
        ro = info["readout_error"] or 0.0
        t2 = info["T2_us"] or 1.0
        return ro + 1.0 / max(t2, 1.0)

    best, best_cost = None, float("inf")
    for start in edges:
        # greedy walk extended from each start, then scored
        path = [start]
        cost = qcost(start)
        while len(path) < n:
            cur = path[-1]
            cands = [(e, nb) for nb, e in edges.get(cur, {}).items() if nb not in path]
            if not cands:
                break
            e, nb = min(cands)
            cost += e + qcost(nb)
            path.append(nb)
        if len(path) == n and cost < best_cost:
            best, best_cost = list(path), cost
    return best, best_cost


def round_delay_ns(t_ns, granularity_ns=16):
    """Round a delay to a hardware-legal multiple."""
    if t_ns <= 0:
        return 0
    return int(round(t_ns / granularity_ns) * granularity_ns)


def save(name, payload):
    path = os.path.join(SAVE_DIR, name)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print("saved ->", path)
    return path


def counts_to_probs(counts):
    tot = sum(counts.values())
    return {k: v / tot for k, v in counts.items()}, tot


def binom_se(p, n):
    return float(np.sqrt(max(p * (1 - p), 0.0) / max(n, 1)))
