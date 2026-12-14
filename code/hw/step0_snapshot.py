"""Take today's calibration snapshot (no QPU time) and compare the first-campaign qubits."""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os, sys
import hw_lib as L

svc = L.get_service()
b = svc.backend("ibm_fez")
snap = L.snapshot(b)
L.save_json("calibration_snapshot_%s.json" % snap["captured_utc"][:16].replace(":", ""), snap)
med = lambda k: float(__import__("numpy").nanmedian([v[k] for v in snap["qubits"].values() if v[k] is not None]))
print("medians T1 %.1f T2 %.1f ro %.4f" % (med("T1_us"), med("T2_us"), med("readout_error")))
import numpy as np
print("median CZ err %.5f" % np.nanmedian([v["error"] for v in snap["two_qubit"].values() if v["error"] is not None]))
for q in [127, 137, 147, 21, 22, 23, 16, 3, 4, 5, 6, 2]:
    v = snap["qubits"][str(q)]
    print(q, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
for p in ["127_137", "137_147", "21_22", "22_23", "23_16", "16_3", "3_4", "4_5", "5_6", "2_3"]:
    a, c = p.split("_"); e = snap["two_qubit"].get(p) or snap["two_qubit"].get(c + "_" + a)
    print(p, e)
print("usage now:", svc.usage().get("usage_remaining_seconds"))
