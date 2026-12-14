"""Shared helpers for the Nov/Dec 2026 revision campaign on ibm_fez .

Acquisition uses a saved IBM Quantum account or a user-supplied key file (see get_service).
Every job writes: raw counts (+ per-shot bitstrings when requested), job id, IBM timestamps,
billed usage, software versions, logical + transpiled circuits (QPY and OpenQASM 3).
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import datetime, json, os, platform

import numpy as np
import qiskit, qiskit_ibm_runtime
from qiskit import qpy, qasm3
from qiskit_ibm_runtime import QiskitRuntimeService

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = paths.SECOND       # acquisition writes new job files here; analysis only reads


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


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def versions():
    return {"qiskit": qiskit.__version__, "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
            "numpy": np.__version__, "python": platform.python_version()}


def snapshot(backend):
    """Calibration snapshot from backend.properties() (asymmetric readout included) and target."""
    props = backend.properties()
    t = backend.target
    snap = {"backend": backend.name, "captured_utc": now(),
            "properties_last_update": str(props.last_update_date),
            "dt_s": float(backend.dt), "qubits": {}, "two_qubit": {}, "one_qubit": {}}
    scale = {"us": 1e-6, "ns": 1e-9, "s": 1.0, "GHz": 1e9, "MHz": 1e6, "": 1.0}
    for q in range(backend.num_qubits):
        d = {p.name: (p.value * scale.get(p.unit, 1.0) if p.value is not None else None)
             for p in props.qubits[q]}          # SI units
        snap["qubits"][str(q)] = {
            "T1_us": d["T1"] * 1e6 if d.get("T1") else None,
            "T2_us": d["T2"] * 1e6 if d.get("T2") else None,
            "frequency_GHz": d["frequency"] / 1e9 if d.get("frequency") else None,
            "readout_error": d.get("readout_error"),
            "prob_meas1_prep0": d.get("prob_meas1_prep0"),
            "prob_meas0_prep1": d.get("prob_meas0_prep1"),
            "readout_length_ns": d["readout_length"] * 1e9 if d.get("readout_length") else None,
        }
    for name in ("sx", "x"):
        if name in t.operation_names:
            for qargs, inst in t[name].items():
                if inst is not None:
                    snap["one_qubit"].setdefault(name, {})[str(qargs[0])] = {
                        "error": inst.error, "duration_s": inst.duration}
    for qargs, inst in t["cz"].items():
        if inst is not None:
            snap["two_qubit"]["%d_%d" % qargs] = {"error": inst.error, "duration_s": inst.duration}
    if "measure" in t.operation_names:
        m = t["measure"].get((0,))
        snap["measure_duration_s"] = m.duration if m else None
    return snap


def save_json(name, payload):
    p = os.path.join(DATA, name)
    with open(p, "w") as f:
        json.dump(payload, f, indent=1, default=str)
    print("saved", p)
    return p


def save_circuits(tag, logical, transpiled):
    d = os.path.join(DATA, "circuits", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "logical.qpy"), "wb") as f:
        qpy.dump(logical, f)
    with open(os.path.join(d, "transpiled.qpy"), "wb") as f:
        qpy.dump(transpiled, f)
    with open(os.path.join(d, "transpiled.qasm3"), "w") as f:
        for i, c in enumerate(transpiled):
            f.write("// ---- circuit %d : %s\n" % (i, c.name))
            f.write(qasm3.dumps(c) + "\n")


def job_meta(job):
    meta = {"job_id": job.job_id(), "backend": job.backend().name, "status": str(job.status())}
    try:
        m = job.metrics()
        meta["timestamps"] = m.get("timestamps")
        meta["usage"] = m.get("usage")
        meta["executions"] = m.get("executions")
    except Exception as e:
        meta["metrics_error"] = repr(e)
    try:
        meta["usage_s"] = job.usage()
    except Exception:
        pass
    return meta


# ---- added 2026-11-30 for campaign.py (dry-run outputs go to a separate folder) ----
def save_json_path(path, payload):
    """Like save_json, but to an explicit path (used for data/second_campaign/dryrun/...)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, default=str)
    print("saved", path)
    return path


def save_circuits_dir(d, logical, transpiled):
    """Like save_circuits, but into an explicit directory d."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "logical.qpy"), "wb") as f:
        qpy.dump(logical, f)
    with open(os.path.join(d, "transpiled.qpy"), "wb") as f:
        qpy.dump(transpiled, f)
    with open(os.path.join(d, "transpiled.qasm3"), "w") as f:
        for i, c in enumerate(transpiled):
            f.write("// ---- circuit %d : %s\n" % (i, c.name))
            f.write(qasm3.dumps(c) + "\n")
