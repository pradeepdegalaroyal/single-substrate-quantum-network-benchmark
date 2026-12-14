"""Batch D -- swapped-pair tomography and BBM92 with repetitions.

Answers reviewer comments:
  #24 three correlators do not determine a two-qubit state. Full tomography gives
      the density matrix, concurrence and the coherent-error structure the
      restricted estimator is blind to
  #3  repetitions give a spread on the swap fidelity and the QBER
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os, time, itertools

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2

import exp_lib as L

SHOTS = 4096
REPS = 3
BASES = ["X", "Y", "Z"]


def meas_basis(qc, q, b):
    if b == "X":
        qc.h(q)
    elif b == "Y":
        qc.sdg(q); qc.h(q)


def swapped_pair(b0, b1):
    """Entanglement swapping on 4 qubits, deferred-measurement style.

    Bell(0,1) and Bell(2,3); Bell rotation on (1,2); coherent corrections onto 3.
    The surviving pair is (0,3).
    """
    qc = QuantumCircuit(4, 2)
    qc.h(0); qc.cx(0, 1)
    qc.h(2); qc.cx(2, 3)
    qc.barrier()
    qc.cx(1, 2); qc.h(1)
    qc.barrier()
    qc.cz(1, 3); qc.cx(2, 3)
    qc.barrier()
    meas_basis(qc, 0, b0)
    meas_basis(qc, 3, b1)
    qc.measure([0, 3], [0, 1])
    return qc


def bbm92(b0, b1):
    qc = QuantumCircuit(2, 2)
    qc.h(0); qc.cx(0, 1)
    qc.barrier()
    meas_basis(qc, 0, b0)
    meas_basis(qc, 1, b1)
    qc.measure([0, 1], [0, 1])
    return qc


def main():
    service = L.get_service()
    backend = service.backend("ibm_fez")
    sel = json.load(open(os.path.join(L.RESULTS, "selected_qubits.json")))
    lay4 = sel["4"]["qubits"]
    lay2 = sel["2"]["qubits"]

    pm4 = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                       initial_layout=lay4)
    pm2 = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                       initial_layout=lay2)

    specs, tcircs = [], []
    for rep in range(REPS):
        for b0, b1 in itertools.product(BASES, BASES):
            specs.append({"kind": "swap_tomo", "b0": b0, "b1": b1, "rep": rep,
                          "layout": lay4})
            tcircs.append(pm4.run(swapped_pair(b0, b1)))
        for b0, b1 in itertools.product(["Z", "X"], ["Z", "X"]):
            specs.append({"kind": "bbm92", "b0": b0, "b1": b1, "rep": rep,
                          "layout": lay2})
            tcircs.append(pm2.run(bbm92(b0, b1)))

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
           "reps": REPS, "wall_s": wall, "usage": usage, "records": []}
    for spec, pub, t in zip(specs, res, tcircs):
        counts = pub.data[list(pub.data.keys())[0]].get_counts()
        rec = dict(spec)
        rec["counts"] = counts
        rec["depth"] = int(t.depth())
        rec["n2q"] = int(sum(t.count_ops().get(g, 0) for g in ("cz", "ecr", "cx")))
        out["records"].append(rec)

    L.save("batchD_swap_tomo.json", out)
    print("wall %.1f s   usage %s" % (wall, usage))


if __name__ == "__main__":
    main()
