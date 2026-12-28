"""R14: dense storage-window scan on ibm_fez (AQT 6515257, minor revision).

Same circuits as the first-campaign storage scan (step3_t5_dense.py): GHZ_N preparation,
idle delay T on every qubit (bare, or XY4 with tau = T/4 and barriers), basis change and
readout. Delays are multiples of 64 ns inside 0 to 2.048 us.

Usage (run from anywhere; use -I so the script folder is not imported by accident):
    python -I r14_submit.py --dry          transpile check only, no QPU time
    python -I r14_submit.py --job 1        submit one job (72 circuits x 2048 shots)
    python -I r14_submit.py --job 2        second, independent submission

The API key is read from the account file at runtime. It is never printed or written.
Job IDs go only to _private_job_ids_R3.txt. Raw counts files carry no job IDs.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths
import argparse, datetime, json, os, platform, sys, time

import numpy as np
import qiskit
import qiskit_ibm_runtime
from qiskit import QuantumCircuit, qasm3
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

ROOT = paths.ARCHIVE
KEYFILE = os.environ.get("QISKIT_KEY_FILE")  # path to your own IBM key file; never part of this archive
SEL = os.path.join(paths.FIRST, "selected_qubits.json")
BATCHB = os.path.join(paths.FIRST, "batchB_t5_dense.json")
OUT = paths.THIRD

SHOTS = 2048
REPS = 2                      # two copies of 2048 shots per circuit inside one run -> 4096 per basis
DELAYS_US = [0, 0.256, 0.512, 0.768, 1.024, 1.28, 1.536, 1.792, 2.048, 2.56]   # 2.56 only brackets
NS = [3, 4]
GRAN_NS = 64
TAG = "job%d"          # file tag; set to job3_N4 for the N = 4-only run


def round_delay_ns(t_ns, g=GRAN_NS):
    return 0 if t_ns <= 0 else int(round(t_ns / g) * g)


def get_service():
    with open(KEYFILE) as f:
        token = json.load(f)["apikey"]
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=token)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def xy4(qc, qubits, total_ns):
    """Same schedule as step3_t5_dense.xy4: tau X tau Y tau X tau Y with barriers."""
    if total_ns <= 0:
        return
    q = round_delay_ns(total_ns / 4.0)
    for gate in ("x", "y", "x", "y"):
        for t in qubits:
            qc.delay(q, t, unit="ns")
        qc.barrier(qubits)
        for t in qubits:
            getattr(qc, gate)(t)
        qc.barrier(qubits)


def ghz(n, idle_ns, basis, dd=False):
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.barrier()
    if idle_ns > 0:
        if dd:
            xy4(qc, list(range(n)), idle_ns)
        else:
            for t in range(n):
                qc.delay(idle_ns, t, unit="ns")
    qc.barrier()
    if basis == "X":
        for t in range(n):
            qc.h(t)
    qc.measure(range(n), range(n))
    return qc


def snapshot(backend):
    """Calibration snapshot, same fields as hw_lib.snapshot (T1, T2, readout, CZ, SX/X)."""
    props = backend.properties()
    t = backend.target
    scale = {"us": 1e-6, "ns": 1e-9, "s": 1.0, "GHz": 1e9, "MHz": 1e6, "": 1.0}
    snap = {"backend": backend.name, "captured_utc": now(),
            "properties_last_update": str(props.last_update_date),
            "dt_s": float(backend.dt), "qubits": {}, "two_qubit": {}, "one_qubit": {}}
    for q in range(backend.num_qubits):
        d = {p.name: (p.value * scale.get(p.unit, 1.0) if p.value is not None else None)
             for p in props.qubits[q]}
        snap["qubits"][str(q)] = {
            "T1_us": d["T1"] * 1e6 if d.get("T1") else None,
            "T2_us": d["T2"] * 1e6 if d.get("T2") else None,
            "readout_error": d.get("readout_error"),
            "prob_meas1_prep0": d.get("prob_meas1_prep0"),
            "prob_meas0_prep1": d.get("prob_meas0_prep1"),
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
    m = t["measure"].get((0,)) if "measure" in t.operation_names else None
    snap["measure_duration_s"] = m.duration if m else None
    return snap


def build_specs(sel):
    """Return list of (spec, logical circuit) in a fixed order: rep, N, delay, basis, dd."""
    specs = []
    for rep in range(REPS):
        for n in NS:
            layout = sel[str(n)]["qubits"]
            for us in DELAYS_US:
                ns = round_delay_ns(us * 1000.0)
                for basis in ("Z", "X"):
                    for dd in (False, True):
                        specs.append(({"rep": rep, "N": n, "delay_us": us, "delay_ns": ns,
                                       "basis": basis, "dd": dd, "layout": layout},
                                      ghz(n, ns, basis, dd=dd)))
    return specs


def transpile_all(backend, specs):
    pms = {}
    out = []
    for spec, qc in specs:
        n = spec["N"]
        if n not in pms:
            pms[n] = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                                  initial_layout=spec["layout"])
        t = pms[n].run(qc)
        rec = dict(spec)
        rec["depth"] = int(t.depth())
        rec["n2q"] = int(sum(t.count_ops().get(g, 0) for g in ("cz", "ecr", "cx")))
        out.append((rec, t))
    return out


def dry_run(service, backend):
    sel = json.load(open(SEL))
    tr = transpile_all(backend, build_specs(sel))
    print("transpiled circuits per job:", len(tr))
    base = {(r["N"], r["delay_us"], r["basis"], r["dd"]): r for r in
            json.load(open(BATCHB))["records"]}
    print("N  delay_us  basis  dd    depth n2q  | first campaign depth n2q (same delay)")
    for rec, _ in tr:
        if rec["rep"] == 0 and rec["basis"] == "Z" and rec["delay_us"] in (0, 2):
            b = base.get((rec["N"], rec["delay_us"], "Z", rec["dd"]))
            bs = "%d %d" % (b["depth"], b["n2q"]) if b else "-"
            print("%d  %-8s  %s  %-5s %5d %3d  | %s" % (rec["N"], rec["delay_us"], rec["basis"],
                                                     rec["dd"], rec["depth"], rec["n2q"], bs))
    # XY4 tau vs pulse duration on the used qubits (target durations)
    t = backend.target
    for n in NS:
        q = sel[str(n)]["qubits"]
        xd = [t["x"][(a,)].duration if (a,) in t["x"] else None for a in q]
        print("N=%d layout %s  x-pulse durations (ns): %s" % (
            n, q, [round(d * 1e9, 1) if d else None for d in xd]))
    print("XY4 tau at 0.256 us = %d ns (4 pulses per qubit, barriers)" % round_delay_ns(256 / 4.0))
    # calibration of the chains now vs the first campaign snapshot
    first = json.load(open(os.path.join(paths.FIRST, "calibration_snapshot.json")))
    cur = snapshot(backend)
    for n in NS:
        q = sel[str(n)]["qubits"]
        for a in q:
            c = cur["qubits"][str(a)]; f = first["qubits"].get(str(a), {})
            print("  q%-4d now T1 %6.1f T2 %6.1f RO %.4f | first T1 %s T2 %s RO %s" % (
                a, c["T1_us"] or 0, c["T2_us"] or 0, c["readout_error"] or 0,
                f.get("T1_us"), f.get("T2_us"), f.get("readout_error")))
        for a, b in zip(q[:-1], q[1:]):
            k = "%d_%d" % (a, b) if "%d_%d" % (a, b) in cur["two_qubit"] else "%d_%d" % (b, a)
            cz = cur["two_qubit"].get(k, {}).get("error")
            print("  CZ %s now %s" % (k, cz))
    u = service.usage()
    print("usage: consumed %s s, remaining %s s (limit %s s)" % (
        u.get("usage_consumed_seconds"), u.get("usage_remaining_seconds"), u.get("usage_limit_seconds")))
    est = 72.0 / (128 * 2048)     # first-campaign measured QPU seconds per shot-circuit (batchB usage 72 s)
    print("estimated QPU per job: %.0f s (%d circuits x %d shots at %.2e s per shot-circuit)"
          % (len(tr) * SHOTS * est, len(tr), SHOTS, est))


def submit(service, backend, job):
    sel = json.load(open(SEL))
    snap = snapshot(backend)
    tr = transpile_all(backend, build_specs(sel))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "calibration_snapshot_%s.json" % TAG), "w") as f:
        json.dump(snap, f, indent=1, default=str)
    with open(os.path.join(OUT, "transpiled_%s.qasm3" % TAG), "w") as f:
        for i, (rec, t) in enumerate(tr):
            f.write("// ---- circuit %d : N=%d delay=%s us basis=%s dd=%s\n" % (
                i, rec["N"], rec["delay_us"], rec["basis"], rec["dd"]))
            f.write(qasm3.dumps(t) + "\n")
    tcircs = [t for _, t in tr]
    sampler = SamplerV2(mode=backend)
    t0 = now()
    job_obj = sampler.run(tcircs, shots=SHOTS)
    with open(os.path.join(OUT, "_private_job_ids_R3.txt"), "a") as f:
        f.write("job %d  ibm_fez  submitted %s  id %s\n" % (job, t0, job_obj.job_id()))
    print("submitted job", job, "(id written to the private file only)")
    finish(job_obj, tr, sel, job, t0, backend.name)


def finish(job_obj, tr, sel, job, t0, backend_name):
    """Wait for a submitted job and write its counts. Used by submit() and by --fetch."""
    res = job_obj.result()
    usage = None
    try:
        usage = job_obj.usage()
    except Exception as e:  # noqa: BLE001
        usage = "unavailable: %r" % (e,)
    records = []
    for (rec, t), pub in zip(tr, res):
        counts = pub.data[list(pub.data.keys())[0]].get_counts()
        r = dict(rec)
        r["counts"] = counts
        records.append(r)
    payload = {"backend": backend_name, "shots": SHOTS, "copies": REPS, "job_index": job, "tag": TAG,
               "delays_us": DELAYS_US, "Ns": NS, "layouts": {str(n): sel[str(n)]["qubits"] for n in NS},
               "submitted_utc": t0, "finished_utc": now(), "qpu_usage_s": usage,
               "versions": {"qiskit": qiskit.__version__, "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
                            "numpy": np.__version__, "python": platform.python_version()},
               "records": records}
    path = os.path.join(OUT, "counts_%s.json" % TAG)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, default=str)
    print("saved", path, "| QPU usage s:", usage)


def fetch(service, backend, job, job_id):
    """Attach the counts of an already submitted job. Nothing is resubmitted."""
    sel = json.load(open(SEL))
    tr = transpile_all(backend, build_specs(sel))
    job_obj = service.job(job_id)
    finish(job_obj, tr, sel, job, "fetched %s" % now(), backend.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--job", type=int, choices=[1, 2, 3])
    ap.add_argument("--n4only", action="store_true", help="run 3: N = 4 chain only (21, 22, 23, 16)")
    ap.add_argument("--fetch", metavar="JOB_ID", help="attach results of an already submitted job (with --job)")
    a = ap.parse_args()
    global TAG
    if a.n4only:
        NS[:] = [4]
        TAG = "job%d_N4" % (a.job or 3)
    service = get_service()
    backend = service.backend("ibm_fez")
    if a.dry:
        dry_run(service, backend)
    elif a.job and a.fetch:
        fetch(service, backend, a.job, a.fetch)
    elif a.job:
        submit(service, backend, a.job)
    else:
        ap.error("give --dry or --job 1|2")


if __name__ == "__main__":
    main()
