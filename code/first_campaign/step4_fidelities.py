"""Batch C -- teleportation and GHZ fidelity with repetitions.

Answers reviewer comments:
  #3  repeated submissions give an uncertainty on every headline fidelity
  #18 extends GHZ characterisation to N=8, matching the T1 quorum claim
  #28 per-state teleportation values with a spread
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

SHOTS = 4096
REPS = 3
GHZ_NS = [2, 3, 4, 5, 6, 8]

# state -> gate sequence applied to |0>
PREP = {
    "0":  [],
    "1":  [("x", None)],
    "+":  [("h", None)],
    "-":  [("x", None), ("h", None)],
    "+i": [("h", None), ("s", None)],
    "-i": [("x", None), ("h", None), ("s", None)],
}
INV = {"x": "x", "h": "h", "s": "sdg"}


def apply_seq(qc, q, seq):
    for g, _ in seq:
        getattr(qc, g)(q)


def apply_inv(qc, q, seq):
    for g, _ in reversed(seq):
        getattr(qc, INV[g])(q)


def teleport(state):
    """Deferred-measurement teleportation, as in Fig. 3 of the manuscript."""
    qc = QuantumCircuit(3, 1)
    apply_seq(qc, 0, PREP[state])          # q0 = U|0>
    qc.h(1); qc.cx(1, 2)                    # Bell pair on q1,q2
    qc.barrier()
    qc.cx(0, 1); qc.h(0)                    # Bell rotation on q0,q1
    qc.barrier()
    qc.cz(0, 2); qc.cx(1, 2)                # coherent corrections
    qc.barrier()
    apply_inv(qc, 2, PREP[state])           # U-dagger on receiver
    qc.measure(2, 0)
    return qc


def ghz_pop(n):
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure(range(n), range(n))
    return qc


def ghz_parity(n, phi):
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.barrier()
    for t in range(n):
        qc.rz(phi, t)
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
        # teleportation on the 3-qubit chain
        layout3 = sel["3"]["qubits"]
        pm3 = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                           initial_layout=layout3)
        for st in PREP:
            specs.append({"kind": "teleport", "state": st, "rep": rep, "layout": layout3})
            tcircs.append(pm3.run(teleport(st)))

        # GHZ fidelity for each N
        for n in GHZ_NS:
            layout = sel[str(n)]["qubits"]
            pm = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                              initial_layout=layout)
            specs.append({"kind": "ghz_pop", "N": n, "rep": rep, "layout": layout})
            tcircs.append(pm.run(ghz_pop(n)))
            npts = 2 * n + 2
            for k in range(npts):
                phi = 2 * np.pi * k / (npts * n)
                specs.append({"kind": "ghz_parity", "N": n, "phi": phi,
                              "k": k, "npts": npts, "rep": rep, "layout": layout})
                tcircs.append(pm.run(ghz_parity(n, phi)))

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
           "reps": REPS, "ghz_Ns": GHZ_NS, "wall_s": wall, "usage": usage,
           "records": []}
    for spec, pub, t in zip(specs, res, tcircs):
        counts = pub.data[list(pub.data.keys())[0]].get_counts()
        rec = dict(spec)
        rec["counts"] = counts
        rec["depth"] = int(t.depth())
        rec["n2q"] = int(sum(t.count_ops().get(g, 0) for g in ("cz", "ecr", "cx")))
        out["records"].append(rec)

    L.save("batchC_fidelities.json", out)
    print("wall %.1f s   usage %s" % (wall, usage))


if __name__ == "__main__":
    main()
