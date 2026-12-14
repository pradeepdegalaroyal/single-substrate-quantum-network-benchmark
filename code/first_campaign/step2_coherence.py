"""Batch A -- coherence reconciliation and dynamical decoupling.

Answers reviewer comments:
  #7  reconcile the 36 us effective Bell budget against the vendor T2
  #34 show how much of the gap bare idle leaves is recoverable with DD
  #3  repeated submissions give run-to-run spread

Design
  Ramsey  H . delay . H            -> T2*   (no echo)
  Echo    H . d/2 . X . d/2 . H    -> T2    (echo, comparable to vendor number)
  Bell    prepare, idle, 3 correlators -> F(t), bare and with XY4 DD
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os, sys, time

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2

import exp_lib as L

SHOTS = 2048
REPS = 2
DELAYS_US = [0, 10, 20, 40, 80, 140, 200]
GRAN_NS = 64  # dt = 4 ns on ibm_fez; 64 ns is a safe multiple


def d_ns(us):
    return L.round_delay_ns(us * 1000.0, GRAN_NS)


def ramsey(q_idle_ns, echo=False):
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    if echo and q_idle_ns > 0:
        half = L.round_delay_ns(q_idle_ns / 2.0, GRAN_NS)
        qc.delay(half, 0, unit="ns")
        qc.x(0)
        qc.delay(half, 0, unit="ns")
    elif q_idle_ns > 0:
        qc.delay(q_idle_ns, 0, unit="ns")
    qc.h(0)
    qc.measure(0, 0)
    return qc


def xy4(qc, qubits, total_ns):
    """XY4 on every listed qubit, total idle preserved."""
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


def bell(idle_ns, basis, dd=False):
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    if idle_ns > 0:
        if dd:
            xy4(qc, [0, 1], idle_ns)
        else:
            qc.delay(idle_ns, 0, unit="ns")
            qc.delay(idle_ns, 1, unit="ns")
    qc.barrier()
    if basis == "XX":
        qc.h(0); qc.h(1)
    elif basis == "YY":
        qc.sdg(0); qc.h(0); qc.sdg(1); qc.h(1)
    qc.measure([0, 1], [0, 1])
    return qc


def main():
    service = L.get_service()
    backend = service.backend("ibm_fez")
    sel = json.load(open(os.path.join(L.RESULTS, "selected_qubits.json")))
    pair = sel["2"]["qubits"]
    print("using Bell pair qubits", pair)

    specs, circs = [], []
    for rep in range(REPS):
        for us in DELAYS_US:
            n = d_ns(us)
            specs.append({"kind": "ramsey", "delay_us": us, "rep": rep})
            circs.append(ramsey(n, echo=False))
            specs.append({"kind": "echo", "delay_us": us, "rep": rep})
            circs.append(ramsey(n, echo=True))
            for basis in ("ZZ", "XX", "YY"):
                for dd in (False, True):
                    specs.append({"kind": "bell", "delay_us": us, "basis": basis,
                                  "dd": dd, "rep": rep})
                    circs.append(bell(n, basis, dd=dd))

    print("circuits:", len(circs), "shots:", SHOTS)

    pm = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                      initial_layout=None)
    # map the 1q circuits onto the better qubit of the pair, 2q onto the pair
    tcircs = []
    for spec, qc in zip(specs, circs):
        layout = [pair[0]] if qc.num_qubits == 1 else pair
        pmx = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                           initial_layout=layout)
        tcircs.append(pmx.run(qc))

    depths = [int(t.depth()) for t in tcircs]
    print("transpiled depth  min %d  median %d  max %d" % (min(depths), int(np.median(depths)), max(depths)))

    sampler = SamplerV2(mode=backend)
    t0 = time.time()
    job = sampler.run(tcircs, shots=SHOTS)
    print("job id:", job.job_id())
    res = job.result()
    wall = time.time() - t0

    usage = None
    try:
        usage = job.usage()
    except Exception as e:
        print("usage() unavailable:", type(e).__name__)

    out = {"backend": "ibm_fez", "job_id": job.job_id(), "shots": SHOTS,
           "reps": REPS, "delays_us": DELAYS_US, "bell_qubits": pair,
           "wall_s": wall, "usage": usage, "records": []}

    for spec, pub, t in zip(specs, res, tcircs):
        counts = pub.data[list(pub.data.keys())[0]].get_counts()
        rec = dict(spec)
        rec["counts"] = counts
        rec["shots"] = int(sum(counts.values()))
        rec["depth"] = int(t.depth())
        rec["n2q"] = int(sum(t.count_ops().get(g, 0) for g in ("cz", "ecr", "cx")))
        out["records"].append(rec)

    L.save("batchA_coherence.json", out)
    print("wall %.1f s   usage %s" % (wall, usage))


if __name__ == "__main__":
    main()
