"""Analyze batch B. Conference key rate vs idle delay, bare vs XY4 DD.

r = 1 - h(Qx) - h(Qz)
  Qz  average pairwise disagreement against the reference member (Z basis)
  Qx  phase error from the N-fold X parity, Qx = (1 - <X..X>)/2
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os
import numpy as np

import exp_lib as L

d = json.load(open(os.path.join(L.RESULTS, "batchB_t5_dense.json")))
recs = d["records"]


def h(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def qz_from(counts, n):
    tot = sum(counts.values())
    dis = 0.0
    for k, v in counts.items():
        b = k.replace(" ", "")[-n:]
        ref = b[0]
        dis += v * sum(1 for c in b[1:] if c != ref) / (n - 1)
    return dis / tot


def qx_from(counts, n):
    tot = sum(counts.values())
    s = 0
    for k, v in counts.items():
        b = k.replace(" ", "")[-n:]
        s += v * (-1) ** (b.count("1") % 2)
    return (1 - s / tot) / 2


def get(n, us, basis, dd, rep):
    for r in recs:
        if (r["N"] == n and r["delay_us"] == us and r["basis"] == basis
                and r["dd"] == dd and r["rep"] == rep):
            return r
    return None


print("=" * 74)
print("BATCH B  --  dense T5 scan on ibm_fez   job", d["job_id"], " usage", d["usage"], "s")
print("=" * 74)

summary = {"job_id": d["job_id"], "usage_s": d["usage"], "shots": d["shots"],
           "reps": d["reps"], "curves": {}}

for n in d["Ns"]:
    for dd in (False, True):
        tag = "N=%d %s" % (n, "XY4 DD" if dd else "bare  ")
        xs, rs, es, qzs, qxs = [], [], [], [], []
        for us in d["delays_us"]:
            vals = []
            for rep in range(d["reps"]):
                rz, rx = get(n, us, "Z", dd, rep), get(n, us, "X", dd, rep)
                if not rz or not rx:
                    continue
                qz = qz_from(rz["counts"], n)
                qx = qx_from(rx["counts"], n)
                vals.append((1 - h(qx) - h(qz), qz, qx))
            if not vals:
                continue
            r_m = float(np.mean([v[0] for v in vals]))
            spread = float(np.std([v[0] for v in vals], ddof=1)) if len(vals) > 1 else 0.0
            xs.append(us); rs.append(r_m); es.append(spread)
            qzs.append(float(np.mean([v[1] for v in vals])))
            qxs.append(float(np.mean([v[2] for v in vals])))

        # zero crossing by linear interpolation between bracketing points
        cross = None
        for i in range(len(xs) - 1):
            if rs[i] > 0 >= rs[i + 1]:
                f = rs[i] / (rs[i] - rs[i + 1])
                cross = xs[i] + f * (xs[i + 1] - xs[i])
                break
        if rs and rs[0] <= 0:
            cross = 0.0

        print("\n%s   zero crossing: %s" %
              (tag, ("%.1f us" % cross) if cross is not None else "not reached in range"))
        for x, r_, e, qz, qx in zip(xs, rs, es, qzs, qxs):
            print("    %5.1f us   r = %+.4f +/- %.4f   Qz=%.4f  Qx=%.4f" % (x, r_, e, qz, qx))

        summary["curves"]["N%d_%s" % (n, "dd" if dd else "bare")] = {
            "delay_us": xs, "rate": rs, "rate_err": es, "Qz": qzs, "Qx": qxs,
            "zero_crossing_us": cross}

L.save("batchB_summary.json", summary)
