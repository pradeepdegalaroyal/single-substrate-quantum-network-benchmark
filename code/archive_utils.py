"""Archive helpers for the Hardware campaign .

Four functions record what the first-campaign 2026 campaign did not keep:

    save_circuits(name, logical, transpiled, outdir)   QPY + OpenQASM 3 + manifest
    save_job_meta(job, outdir, shots=None)             job id, backend, timestamps,
                                                       execution spans, usage, versions
    save_backend_snapshot(backend, outdir)             full target + BackendProperties,
                                                       incl. prob_meas1_prep0 / prob_meas0_prep1
    xy4_schedule_report(transpiled, dt, target=None)   start time and duration of every
                                                       delay and pulse, plus DD spacing

Rules
  * No function reads, stores or prints an API token. Any key whose name looks like a
    credential (token, apikey, api_key, password, secret, crn, instance) is dropped before
    a JSON file is written.
  * Every function works offline on a fake backend (qiskit_ibm_runtime.fake_provider)
    and degrades gracefully when a field is missing; missing fields are written as null
    with a note, never guessed.

Tested offline with qiskit 2.4.2 / qiskit-ibm-runtime 0.47.0 by test_archive_utils.py.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import sys
from typing import Any, Iterable

_CRED_KEY = re.compile(r"(token|api_?key|password|secret|crn|^instance$|authorization)", re.I)


# --------------------------------------------------------------------------- helpers
def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _jsonable(x: Any) -> Any:
    """Convert to JSON-safe types and drop credential-like keys."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not _CRED_KEY.search(str(k))}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (_dt.datetime, _dt.date)):
        return x.isoformat()
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    if isinstance(x, float):
        return x if x == x and abs(x) != float("inf") else None
    try:  # numpy scalars and arrays
        import numpy as np
        if isinstance(x, np.generic):
            return _jsonable(x.item())
        if isinstance(x, np.ndarray):
            return _jsonable(x.tolist())
    except Exception:
        pass
    return str(x)


def _write_json(path: str, payload: dict) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_jsonable(payload), f, indent=2, sort_keys=False)
    return path


def software_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("qiskit", "qiskit_ibm_runtime", "qiskit_aer", "numpy", "scipy", "matplotlib"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    try:
        from qiskit import qpy
        out["qpy_format_version"] = int(qpy.QPY_VERSION)
    except Exception:
        out["qpy_format_version"] = None
    return out


def _as_list(c) -> list:
    if c is None:
        return []
    if isinstance(c, (list, tuple)):
        return list(c)
    return [c]


def _layout_info(circ) -> dict:
    lay = getattr(circ, "layout", None)
    if lay is None:
        return {"initial_physical_qubits": None, "final_physical_qubits": None}
    info = {}
    try:
        info["initial_physical_qubits"] = list(lay.initial_index_layout(filter_ancillas=True))
    except Exception:
        info["initial_physical_qubits"] = None
    try:
        info["final_physical_qubits"] = list(lay.final_index_layout(filter_ancillas=True))
    except Exception:
        info["final_physical_qubits"] = None
    return info


# --------------------------------------------------------------------------- circuits
def save_circuits(name: str, logical, transpiled=None, outdir: str = "archive/circuits",
                  specs: list | None = None) -> dict:
    """Write logical and transpiled circuits as QPY and OpenQASM 3, with a manifest.

    name        batch label, e.g. "X1_teleport_rep0"
    logical     QuantumCircuit or list of them (pre-transpilation)
    transpiled  QuantumCircuit or list of them (ISA circuits actually submitted), or None
    specs       optional list of dicts (one per circuit) describing the experiment point
    Returns the manifest dict (also written to <outdir>/<name>/manifest.json).
    """
    from qiskit import qpy, qasm3

    root = os.path.join(outdir, name)
    os.makedirs(root, exist_ok=True)
    manifest = {"name": name, "written_utc": _now(), "versions": software_versions(),
                "groups": {}}

    for tag, circs in (("logical", _as_list(logical)), ("transpiled", _as_list(transpiled))):
        if not circs:
            manifest["groups"][tag] = None
            continue
        qpy_path = os.path.join(root, "%s.qpy" % tag)
        with open(qpy_path, "wb") as f:
            qpy.dump(circs, f)
        with open(qpy_path, "rb") as f:          # round-trip check
            back = qpy.load(f)
        qdir = os.path.join(root, "%s_qasm3" % tag)
        os.makedirs(qdir, exist_ok=True)
        rows = []
        for i, c in enumerate(circs):
            row = {"index": i, "circuit_name": c.name, "num_qubits": c.num_qubits,
                   "num_clbits": c.num_clbits, "depth": int(c.depth()),
                   "count_ops": {k: int(v) for k, v in c.count_ops().items()},
                   "metadata": c.metadata or {}}
            if specs and i < len(specs):
                row["spec"] = specs[i]
            if tag == "transpiled":
                row.update(_layout_info(c))
                row["two_qubit_gates"] = int(sum(v for k, v in c.count_ops().items()
                                                 if k in ("cz", "ecr", "cx", "rzz")))
                row["scheduled"] = _start_times(c) is not None
            try:
                txt = qasm3.dumps(c)
                fn = "%s_%04d.qasm" % (tag, i)
                with open(os.path.join(qdir, fn), "w", encoding="utf-8", newline="\n") as f:
                    f.write(txt)
                row["qasm3_file"] = "%s_qasm3/%s" % (tag, fn)
                row["qasm3_sha256"] = hashlib.sha256(txt.encode()).hexdigest()
            except Exception as e:  # keep going; QPY is the primary record
                row["qasm3_file"] = None
                row["qasm3_error"] = "%s: %s" % (type(e).__name__, e)
            rows.append(row)
        with open(qpy_path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        manifest["groups"][tag] = {"qpy_file": "%s.qpy" % tag, "qpy_sha256": sha,
                                   "count": len(circs), "qpy_roundtrip_ok": len(back) == len(circs),
                                   "circuits": rows}
    _write_json(os.path.join(root, "manifest.json"), manifest)
    return manifest


# --------------------------------------------------------------------------- jobs
def _spans(result) -> list | None:
    try:
        spans = result.metadata["execution"]["execution_spans"]
    except Exception:
        return None
    out = []
    for s in spans:
        try:
            out.append({"start": s.start, "stop": s.stop, "duration_s": s.duration,
                        "size": int(s.size), "pub_idxs": list(s.pub_idxs)})
        except Exception as e:
            out.append({"error": "%s: %s" % (type(e).__name__, e)})
    return out


def save_job_meta(job, outdir: str = "archive/jobs", shots: int | None = None,
                  extra: dict | None = None, include_result_metadata: bool = True) -> dict:
    """Record everything needed to identify and time one IBM job.

    Fields: job id, backend, status, creation date, metrics()['timestamps']
    (created / running / finished), metrics()['usage'], job.usage(), execution spans
    (per-pub start/stop from the result metadata), session id, tags, shots, number of
    pubs, software versions. Missing fields are null with a reason in "notes".
    """
    notes = []

    def grab(label, fn):
        try:
            return fn()
        except Exception as e:
            notes.append("%s unavailable: %s" % (label, type(e).__name__))
            return None

    jid = grab("job_id", job.job_id)
    be = grab("backend", job.backend)
    be_name = getattr(be, "name", be) if be is not None else None
    if callable(be_name):
        be_name = be_name()
    status = grab("status", job.status)
    metrics = grab("metrics", job.metrics) if hasattr(job, "metrics") else None
    if metrics is None and not hasattr(job, "metrics"):
        notes.append("metrics unavailable: job type %s has no metrics()" % type(job).__name__)
    ts = (metrics or {}).get("timestamps") if isinstance(metrics, dict) else None
    usage_m = (metrics or {}).get("usage") if isinstance(metrics, dict) else None
    usage = grab("usage", job.usage) if hasattr(job, "usage") else None

    n_pubs, pub_shots = None, None
    inputs = grab("inputs", lambda: job.inputs) if hasattr(job, "inputs") else None
    if isinstance(inputs, dict):
        pubs = inputs.get("pubs") or []
        n_pubs = len(pubs)
        pub_shots = []
        for p in pubs:
            s = None
            if isinstance(p, (list, tuple)) and len(p) >= 3:
                s = p[2]
            pub_shots.append(s)
        if shots is None:
            shots = (inputs.get("options") or {}).get("default_shots") or \
                    inputs.get("shots")
    spans, res_meta = None, None
    if include_result_metadata:
        res = grab("result", job.result)
        if res is not None:
            spans = _spans(res)
            try:
                res_meta = {k: v for k, v in res.metadata.items() if k != "execution"}
            except Exception:
                res_meta = None
            if n_pubs is None:
                try:
                    n_pubs = len(res)
                except Exception:
                    pass

    payload = {
        "job_id": jid,
        "backend": be_name,
        "status": str(status) if status is not None else None,
        "creation_date": grab("creation_date", lambda: job.creation_date),
        "timestamps": {"created": (ts or {}).get("created"),
                       "running": (ts or {}).get("running"),
                       "finished": (ts or {}).get("finished")},
        "usage_seconds_job_usage": usage,
        "usage_metrics": usage_m,
        "execution_spans": spans,
        "session_id": grab("session_id", lambda: job.session_id) if hasattr(job, "session_id") else None,
        "primitive_id": grab("primitive_id", lambda: job.primitive_id) if hasattr(job, "primitive_id") else None,
        "tags": grab("tags", lambda: job.tags) if hasattr(job, "tags") else None,
        "shots": shots,
        "num_pubs": n_pubs,
        "pub_shots": pub_shots,
        "result_metadata": res_meta,
        "metrics_raw": metrics,
        "versions": software_versions(),
        "captured_utc": _now(),
        "notes": notes,
    }
    if extra:
        payload["extra"] = extra
    _write_json(os.path.join(outdir, "job_%s.json" % (jid or "unknown")), payload)
    return _jsonable(payload)


# --------------------------------------------------------------------------- backend
def save_backend_snapshot(backend, outdir: str = "archive/calibration", tag: str = "") -> dict:
    """Full calibration snapshot: target (every op, every qargs, duration + error),
    qubit T1/T2/frequency, readout error, prob_meas1_prep0 / prob_meas0_prep1 and
    readout_length when the backend exposes BackendProperties, coupling map, dt and
    timing constraints. No network call other than backend.properties()."""
    target = backend.target
    snap = {"backend": backend.name, "num_qubits": backend.num_qubits,
            "captured_utc": _now(), "dt_s": getattr(backend, "dt", None),
            "versions": software_versions(), "notes": []}
    try:
        snap["backend_version"] = backend.backend_version
    except Exception:
        snap["backend_version"] = None
    try:
        tc = target.timing_constraints()
        snap["timing_constraints"] = {"granularity": tc.granularity, "min_length": tc.min_length,
                                      "pulse_alignment": tc.pulse_alignment,
                                      "acquire_alignment": tc.acquire_alignment}
    except Exception as e:
        snap["timing_constraints"] = None
        snap["notes"].append("timing_constraints: %s" % type(e).__name__)
    snap["operation_names"] = sorted(target.operation_names)
    try:
        snap["coupling_map"] = [list(e) for e in target.build_coupling_map().get_edges()]
    except Exception:
        snap["coupling_map"] = None

    ops = {}
    for name in target.operation_names:
        entries = {}
        try:
            for qargs, props in target[name].items():
                key = "global" if qargs is None else "_".join(str(q) for q in qargs)
                entries[key] = None if props is None else {"duration_s": props.duration,
                                                           "error": props.error}
        except Exception as e:
            entries = {"error": type(e).__name__}
        ops[name] = entries
    snap["operations"] = ops

    qubits = {}
    qprops = target.qubit_properties or []
    for q in range(backend.num_qubits):
        qp = qprops[q] if q < len(qprops) else None
        qubits[str(q)] = {"T1_s": getattr(qp, "t1", None), "T2_s": getattr(qp, "t2", None),
                          "frequency_Hz": getattr(qp, "frequency", None)}
        try:
            qubits[str(q)]["readout_error_target"] = target["measure"][(q,)].error
        except Exception:
            qubits[str(q)]["readout_error_target"] = None

    props = None
    try:
        props = backend.properties()
    except Exception as e:
        snap["notes"].append("properties() unavailable: %s" % type(e).__name__)
    if props is not None:
        try:
            snap["properties_last_update"] = props.last_update_date
        except Exception:
            snap["properties_last_update"] = None
        for q, nduvs in enumerate(getattr(props, "qubits", []) or []):
            row = qubits.setdefault(str(q), {})
            for nd in nduvs:
                row[nd.name] = nd.value
                row[nd.name + "_unit"] = getattr(nd, "unit", None)
                row[nd.name + "_date"] = getattr(nd, "date", None)
        gl = []
        for g in getattr(props, "gates", []) or []:
            gl.append({"gate": g.gate, "qubits": list(g.qubits), "name": getattr(g, "name", None),
                       "parameters": {p.name: p.value for p in g.parameters}})
        snap["properties_gates"] = gl
    else:
        snap["properties_last_update"] = None
    for row in qubits.values():
        row.setdefault("prob_meas1_prep0", None)
        row.setdefault("prob_meas0_prep1", None)
    snap["qubits"] = qubits
    fn = "backend_%s%s_%s.json" % (backend.name, ("_" + tag) if tag else "",
                                    snap["captured_utc"][:19].replace(":", ""))
    _write_json(os.path.join(outdir, fn), snap)
    snap["file"] = os.path.join(outdir, fn)
    return _jsonable(snap)


# --------------------------------------------------------------------------- schedule
def _start_times(circ):
    """op_start_times, or None when the circuit is unscheduled (the property raises)."""
    try:
        return circ.op_start_times
    except AttributeError:
        return None


def _schedule(circ, target):
    """Return a scheduled copy with op_start_times, using ALAP analysis on the target."""
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay
    if target is None:
        raise ValueError("circuit has no op_start_times; pass target= (backend.target) to schedule it")
    pm = PassManager([ALAPScheduleAnalysis(target=target), PadDelay(target=target)])
    return pm.run(circ)


def xy4_schedule_report(transpiled, dt: float, target=None, include_virtual: bool = False,
                        as_markdown: bool = True, active_only: bool = True) -> dict:
    """List every delay and pulse with start time and duration (in dt and ns).

    transpiled  an ISA circuit (delays in dt). If it has no op_start_times it is
                scheduled here with ALAPScheduleAnalysis + PadDelay on `target`.
    dt          backend sample time in seconds (4e-9 on ibm_fez).
    Returns {"rows": [...], "dd": {qubit: [...pulse list with spacing...]}, "markdown": str}.

    active_only drops qubits that carry only scheduler padding delays.

    Pulse labels: an `x` immediately preceded on the same qubit by rz(+-pi) is labelled
    "Y (rz(pi)+x)", because the transpiler implements Y as a virtual Z frame change plus
    an X pulse. rz is virtual (zero duration) and is omitted unless include_virtual=True.
    """
    import math
    circ = transpiled if _start_times(transpiled) is not None else _schedule(transpiled, target)
    starts = _start_times(circ)
    rows, last_rz = [], {}
    durs = None
    if target is not None:
        from qiskit.transpiler import InstructionDurations
        durs = InstructionDurations.from_target(target) if hasattr(InstructionDurations, "from_target") else None

    def duration_dt(inst, qidx):
        op = inst.operation
        if op.name == "delay":
            d = op.duration
            return int(d) if op.unit == "dt" else int(round(float(d) * _unit_s(op.unit) / dt))
        if op.name in ("barrier", "rz"):
            return 0
        if target is not None and op.name in target.operation_names:
            try:
                p = target[op.name][tuple(qidx)]
                if p is not None and p.duration is not None:
                    return int(round(p.duration / dt))
            except Exception:
                pass
        if durs is not None:
            try:
                return int(durs.get(op, qidx, unit="dt"))
            except Exception:
                pass
        return None

    for inst, t0 in zip(circ.data, starts):
        name = inst.operation.name
        qidx = [circ.find_bit(q).index for q in inst.qubits]
        if name == "barrier":
            continue
        if name == "rz":
            for q in qidx:
                last_rz[q] = float(inst.operation.params[0])
            if not include_virtual:
                continue
        d = duration_dt(inst, qidx)
        label = name
        if name == "x" and len(qidx) == 1 and qidx[0] in last_rz and \
                abs(abs(last_rz[qidx[0]]) - math.pi) < 1e-6:
            label = "Y (rz(pi)+x)"
        if name not in ("rz",):
            for q in qidx:
                last_rz.pop(q, None)
        rows.append({"qubits": qidx, "op": label,
                     "params": [float(p) for p in inst.operation.params
                                if isinstance(p, (int, float))] if name != "delay" else [],
                     "start_dt": int(t0), "duration_dt": d,
                     "start_ns": t0 * dt * 1e9,
                     "duration_ns": None if d is None else d * dt * 1e9,
                     "end_ns": None if d is None else (t0 + d) * dt * 1e9})

    # Active qubits: those with at least one operation that is not a delay. Qubits that
    # only carry scheduler padding are dropped from rows and from the DD view.
    active = sorted({q for r in rows if r["op"] != "delay" for q in r["qubits"]})
    if active_only:
        rows = [r for r in rows if all(q in active for q in r["qubits"])]

    # DD view. Idle window of a qubit = from the end of its last multi-qubit gate to the
    # start of its first measurement. DD pulses = pi pulses (x, or Y = rz(pi)+x) inside that
    # window. sx (pi/2) pulses are basis changes, not DD pulses, and are excluded.
    dd = {}
    for q in active:
        mine = [r for r in rows if q in r["qubits"]]
        multi = [r for r in mine if len(r["qubits"]) > 1 and r["op"] not in ("delay", "measure")]
        meas = [r for r in mine if r["op"] == "measure"]
        w0 = max((r["start_dt"] + (r["duration_dt"] or 0) for r in multi), default=0)
        w1 = min((r["start_dt"] for r in meas), default=max(r["start_dt"] + (r["duration_dt"] or 0) for r in mine))
        pulses = [r for r in mine if r["qubits"] == [q] and (r["op"] == "x" or r["op"].startswith("Y"))
                  and w0 <= r["start_dt"] < w1]
        if not pulses:
            continue
        free = sum(r["duration_dt"] for r in mine if r["op"] == "delay" and r["duration_dt"]
                   and w0 <= r["start_dt"] < w1)
        out, prev = [], None
        for p in pulses:
            c = p["start_dt"] + (p["duration_dt"] or 0) / 2.0
            out.append({"pulse": p["op"], "start_ns": p["start_ns"], "duration_ns": p["duration_ns"],
                        "centre_ns": c * dt * 1e9,
                        "gap_from_prev_end_ns": None if prev is None else
                        (p["start_dt"] - (prev["start_dt"] + (prev["duration_dt"] or 0))) * dt * 1e9,
                        "centre_spacing_ns": None if prev is None else
                        (c - (prev["start_dt"] + (prev["duration_dt"] or 0) / 2.0)) * dt * 1e9})
            prev = p
        dd[str(q)] = {"window_start_ns": w0 * dt * 1e9, "window_end_ns": w1 * dt * 1e9,
                      "window_ns": (w1 - w0) * dt * 1e9, "delay_in_window_ns": free * dt * 1e9,
                      "first_pulse_offset_ns": out[0]["start_ns"] - w0 * dt * 1e9,
                      "num_pulses": len(out), "pulses": out}

    rep = {"dt_s": dt, "total_duration_ns": max((r["end_ns"] or 0) for r in rows) if rows else 0,
           "rows": rows, "dd": dd}
    if as_markdown:
        lines = ["| qubit(s) | op | start (ns) | duration (ns) | end (ns) |",
                 "|---|---|---:|---:|---:|"]
        for r in rows:
            lines.append("| %s | %s | %.0f | %s | %s |" % (
                ",".join(str(q) for q in r["qubits"]), r["op"], r["start_ns"],
                "-" if r["duration_ns"] is None else "%.0f" % r["duration_ns"],
                "-" if r["end_ns"] is None else "%.0f" % r["end_ns"]))
        rep["markdown"] = "\n".join(lines)
    return rep


def _unit_s(unit: str) -> float:
    return {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}[unit]


__all__ = ["save_circuits", "save_job_meta", "save_backend_snapshot", "xy4_schedule_report",
           "software_versions"]
