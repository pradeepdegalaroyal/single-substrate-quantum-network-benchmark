"""DIAG group: receiver (q16) coherence under neighbour mid-circuit readout, and the frame-corrected
equator Bloch vector of the X3 output (input |+>).   python analyze_DIAG.py DIAG_job*.json"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, math, sys
import numpy as np


def ev(c):
    t = sum(c.values())
    return (c.get("0", 0) - c.get("1", 0)) / t, t


def main(files):
    rows = {}
    for f in files:
        d = json.load(open(f))
        for r in d["records"]:
            p = r["params"]
            if r["kind"] == "diag":
                v, t = ev(r["counts"]["out"])
                rows.setdefault((p["cfg"], p["basis"]), []).append(v)
            elif r["kind"] == "x3bloch":
                s = n = 0
                for k, c in r["joint_counts"].items():
                    o, mt, ms = k.split()            # strings b1b0
                    a = int(ms[0]) ^ int(mt[0])      # bit 1 -> X correction
                    b = int(ms[1]) ^ int(mt[1])      # bit 0 -> Z correction
                    sign = (-1) ** b if p["basis"] == "X" else (-1) ** (a ^ b)
                    s += c * sign * (1 if o == "0" else -1); n += c
                rows.setdefault(("x3bloch", p["basis"]), []).append(s / n)
    out = {}
    for cfg in ["idle", "m_near", "m_far", "m_both", "m_both_echo", "x3bloch"]:
        if (cfg, "X") not in rows:
            continue
        x = np.array(rows[(cfg, "X")]); y = np.array(rows[(cfg, "Y")])
        coh = np.hypot(x, y); ph = np.degrees(np.arctan2(y, x))
        out[cfg] = dict(X=x.tolist(), Y=y.tolist(), coh=coh.tolist(), phase_deg=ph.tolist())
        print("%-12s <X>=%s <Y>=%s |coh|=%s phase(deg)=%s" % (
            cfg, np.round(x, 3), np.round(y, 3), np.round(coh, 3), np.round(ph, 1)))
        if cfg == "x3bloch":
            c = coh.mean()
            print("   if the rotation were removed, equator fidelity would be (1+|coh|)/2 = %.3f" % ((1 + c) / 2))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
