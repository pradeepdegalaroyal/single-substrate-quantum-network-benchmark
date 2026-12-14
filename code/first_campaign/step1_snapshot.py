"""Capture the ibm_fez calibration snapshot and select qubits. No QPU time used."""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import exp_lib as L

service = L.get_service()
backend = service.backend("ibm_fez")

snap = L.backend_snapshot(backend)
L.save("calibration_snapshot.json", snap)

qs = snap["qubits"]
t1 = [v["T1_us"] for v in qs.values() if v.get("T1_us")]
t2 = [v["T2_us"] for v in qs.values() if v.get("T2_us")]
ro = [v["readout_error"] for v in qs.values() if v.get("readout_error") is not None]
tq = [v["error"] for v in snap["two_qubit"].values() if v.get("error") is not None]

import numpy as np
print("device medians")
print("  T1  median %.1f us   range %.1f - %.1f" % (np.median(t1), min(t1), max(t1)))
print("  T2  median %.1f us   range %.1f - %.1f" % (np.median(t2), min(t2), max(t2)))
print("  readout median %.4f  range %.4f - %.4f" % (np.median(ro), min(ro), max(ro)))
print("  2q error median %.5f range %.5f - %.5f" % (np.median(tq), min(tq), max(tq)))

sel = {}
for n in (2, 3, 4, 5, 6, 8):
    chain, cost = L.pick_chain(snap, backend.coupling_map, n)
    sel[str(n)] = {"qubits": chain, "cost": cost}
    if chain:
        det = [
            {
                "q": q,
                "T1_us": round(qs[str(q)]["T1_us"], 1),
                "T2_us": round(qs[str(q)]["T2_us"], 1),
                "readout": round(qs[str(q)]["readout_error"], 4),
            }
            for q in chain
        ]
        print("n=%d chain %s" % (n, chain))
        for d in det:
            print("     q%-3d T1=%-7.1f T2=%-7.1f ro=%.4f" % (d["q"], d["T1_us"], d["T2_us"], d["readout"]))

L.save("selected_qubits.json", sel)
