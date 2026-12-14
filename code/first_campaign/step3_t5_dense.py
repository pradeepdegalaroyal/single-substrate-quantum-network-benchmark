"""Batch B -- dense T5 timing scan, bare idle and XY4 DD.

Answers reviewer comments:
  #13 sample the 0-20 us window densely and locate the key-rate zero crossing
  #34 test whether dynamical decoupling extends the settlement window
  #3  repeated submissions give a spread on every point
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os, time

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2

import exp_lib as L

SHOTS = 2048
REPS = 2
DELAYS_US = [0, 2, 4, 6, 8, 10, 14, 20]
NS = [3, 4]
GRAN_NS = 64


def xy4(qc, qubits, total_ns):
    if total_ns <= 0:
        return
    q = L.round_delay_ns(total_ns / 4.0, GRAN_NS)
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


def main():
    service = L.get_service()
    backend = service.backend("ibm_fez")
    sel = json.load(open(os.path.join(L.RESULTS, "selected_qubits.json")))

    specs, tcircs = [], []
    for rep in range(REPS):
        for n in NS:
            layout = sel[str(n)]["qubits"]
            pm = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                              initial_layout=layout)
            for us in DELAYS_US:
                ns = L.round_delay_ns(us * 1000.0, GRAN_NS)
                for basis in ("Z", "X"):
                    for dd in (False, True):
                        qc = ghz(n, ns, basis, dd=dd)
                        specs.append({"N": n, "delay_us": us, "basis": basis,
                                      "dd": dd, "rep": rep, "layout": layout})
                        tcircs.append(pm.run(qc))

    print("circuits:", len(tcircs), "shots:", SHOTS)
    sampler = SamplerV2(mode=backend)
    t0 = time.time()
    job = sampler.run(tcircs, shots=SHOTS)
    print("job id:", job.job_id())
    res = job.result()
    wall = time.time() - t0
    try:
        usage = job.usage()
    except Exception:
        usage = None

    out = {"backend": "ibm_fez", "job_id": job.job_id(), "shots": SHOTS,
           "reps": REPS, "delays_us": DELAYS_US, "Ns": NS,
           "wall_s": wall, "usage": usage, "records": []}
    for spec, pub, t in zip(specs, res, tcircs):
        counts = pub.data[list(pub.data.keys())[0]].get_counts()
        rec = dict(spec)
        rec["counts"] = counts
        rec["depth"] = int(t.depth())
        rec["n2q"] = int(sum(t.count_ops().get(g, 0) for g in ("cz", "ecr", "cx")))
        out["records"].append(rec)

    L.save("batchB_t5_dense.json", out)
    print("wall %.1f s   usage %s" % (wall, usage))


if __name__ == "__main__":
    main()
