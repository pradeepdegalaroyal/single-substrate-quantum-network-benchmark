"""X3B group: same-job composability test (teleport through the swapped pair).

  python analyze_X3B.py X3B_job*.json

Per job:
  measured six-state mean F_meas (Pauli frame in post-processing, as LINK X3),
  prediction F_pred from the SAME job's feed-forward swap tomography (ideal local operations,
    standard protocol; Horodecki relation, C1b),
  equator Bloch vector of the output for input |+> (frame-corrected per branch): |coh|, phase,
  phase-corrected six-state mean  F_pc = [F(0) + F(1) + 4 (1 + |coh|)/2] / 6
    (removes only a deterministic rotation about Z of the receiver frame; assumes the four equator
    inputs share one |coh|, which the Pauli-frame symmetry of the protocol implies).
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, sys
import numpy as np
import _alib as A
import analyze_LINK as AL


def bloch(rec, basis):
    s = n = 0
    for k, c in rec["joint_counts"].items():
        o, mt, ms = k.split()
        a = int(ms[0]) ^ int(mt[0])      # string b1b0: index 0 = bit 1 -> X correction
        b = int(ms[1]) ^ int(mt[1])      # bit 0 -> Z correction
        sign = (-1) ** b if basis == "X" else (-1) ** (a ^ b)
        s += c * sign * (1 if o == "0" else -1); n += c
    return s / n


def main(files):
    rows = []
    for f in files:
        d = json.load(open(f))
        R = {r["id"]: r for r in d["records"]}
        cset = {(b0, b1): R["X3B_swap_ff_%s%s" % (b0, b1)]["counts"]["out"] for b0 in "XYZ" for b1 in "XYZ"}
        rlin = AL.C1.linear_inversion(cset)
        fsw = float(np.real(AL.C1.PHI_P.conj() @ rlin @ AL.C1.PHI_P))
        pred = float(np.mean(list(AL.C1.teleport_fidelities(rlin, sender_is_first=False).values())))
        x3 = {st: AL.x3_fidelity(R["X3B_x3_" + st]) for st in AL.STATES}
        meas = float(np.mean(list(x3.values())))
        bx, by = bloch(R["X3B_x3bloch_X"], "X"), bloch(R["X3B_x3bloch_Y"], "Y")
        coh = float(np.hypot(bx, by)); ph = float(np.degrees(np.arctan2(by, bx)))
        fpc = (x3["0"] + x3["1"] + 4 * (1 + coh) / 2) / 6
        ts = d["job"].get("timestamps") or {}
        label = _os.path.relpath(_os.path.abspath(f), paths.ARCHIVE).replace(_os.sep, "/")
        rows.append(dict(file=label, job_id=d["job"].get("job_id"), running=ts.get("running"),
                         F_swap_ff=fsw, F_pred=pred, F_meas=meas, x3=x3, bloch=(bx, by), coh=coh,
                         phase_deg=ph, F_pc=fpc, delta=meas - pred, delta_pc=fpc - pred))
        print("%s  run %s\n  swap_ff F %.4f  pred %.4f  meas %.4f (delta %+.4f)  |coh| %.3f  phase %+.1f deg  "
              "F_pc %.4f (delta_pc %+.4f)\n  per state %s"
              % (d["job"].get("job_id"), ts.get("running"), fsw, pred, meas, meas - pred, coh, ph, fpc,
                 fpc - pred, {k: round(v, 3) for k, v in x3.items()}))
    for k in ("F_pred", "F_meas", "delta", "coh", "phase_deg", "F_pc", "delta_pc"):
        m, s = A.mean_sd([r[k] for r in rows])
        print("  %-10s mean %+.4f  between-job sd %.4f" % (k, m, s))
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
