"""LINK group (X1, X2, X3): headline quantities of C2 and C1b.

  python -I analyze_LINK.py [--dry | --ideal | files...]

X1  six-state teleport fidelity, deferred vs feed-forward, paired difference; ff fidelity per
    mid-circuit outcome (four correction branches).
X2  swap output pair: linear-inversion rho (+ nearest physical), F_Phi+, concurrence, def vs ff.
X3  teleport-through-swap (Pauli frame): measured six-state mean vs prediction (2F+1)/3 from the
    same job's ff swap rho with ideal local operations (C1_composability_predict.teleport_fidelities);
    Delta = meas - pred.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _alib as A
import C1_composability_predict as C1

STATES = ["0", "1", "+", "-", "+i", "-i"]


def p0(c):
    return c.get("0", 0) / sum(c.values())


def x3_fidelity(rec):
    """corrected receiver bit from joint counts 'out mt ms' (each register 'b1b0')."""
    assert rec["joint_order"] == ["out", "mt", "ms"]
    good = tot = 0
    ft = rec["params"]["flip_table"]
    for k, v in rec["joint_counts"].items():
        o, mt, ms = k.split(" ")
        a = int(ms[0]) ^ int(mt[0])          # bit 1 of each register = X-correction bits
        b = int(ms[1]) ^ int(mt[1])          # bit 0 = Z-correction bits
        good += v * ((int(o) ^ ft["%d%d" % (a, b)]) == 0)
        tot += v
    return good / tot


def analyse(jobs):
    out = {"jobs": []}
    for d in jobs:
        R = {r["id"]: r for r in d["records"]}
        j = {"file": d["_file"], "tel": {}, "branch": {}}
        for st in STATES:
            fd = p0(R["LINK_tel_def_" + st]["counts"]["out"])
            ff = p0(R["LINK_tel_ff_" + st]["counts"]["out"])
            j["tel"][st] = (fd, ff)
            rec = R["LINK_tel_ff_" + st]          # joint 'out mid'
            for k, v in rec["joint_counts"].items():
                o, m = k.split(" ")
                g = j["branch"].setdefault(m, [0, 0])
                g[0] += v * (o == "0"); g[1] += v
        j["F_def"] = float(np.mean([v[0] for v in j["tel"].values()]))
        j["F_ff"] = float(np.mean([v[1] for v in j["tel"].values()]))
        j["dF_tel"] = j["F_ff"] - j["F_def"]
        j["branch_F"] = {m: g[0] / g[1] for m, g in sorted(j["branch"].items())}
        for arm in ("def", "ff"):
            cset = {(b0, b1): R["LINK_swap_%s_%s%s" % (arm, b0, b1)]["counts"]["out"]
                    for b0 in "XYZ" for b1 in "XYZ"}
            rlin = C1.linear_inversion(cset)
            rho = C1.nearest_physical(rlin)
            j["swap_" + arm] = {"F_phi_plus": float(np.real(C1.PHI_P.conj() @ rlin @ C1.PHI_P)),
                                "F_phi_plus_phys": float(np.real(C1.PHI_P.conj() @ rho @ C1.PHI_P)),
                                "min_eig_lin": float(np.linalg.eigvalsh(rlin).min()),
                                "concurrence": C1.concurrence(rho), "rho": rho, "rho_lin": rlin}
        j["dF_swap"] = j["swap_ff"]["F_phi_plus"] - j["swap_def"]["F_phi_plus"]
        j["x3"] = {st: x3_fidelity(R["LINK_x3_" + st]) for st in STATES}
        j["x3_meas"] = float(np.mean(list(j["x3"].values())))
        # linear in rho, so the unprojected estimate keeps the prediction unbiased (C1b: identical when rho >= 0)
        tf = C1.teleport_fidelities(j["swap_ff"]["rho_lin"], sender_is_first=False)   # sender = q16
        j["x3_pred_ideal_ops"] = float(np.mean(list(tf.values())))
        j["x3_delta"] = j["x3_meas"] - j["x3_pred_ideal_ops"]
        out["jobs"].append(j)
    for k in ("F_def", "F_ff", "dF_tel", "dF_swap", "x3_meas", "x3_pred_ideal_ops", "x3_delta"):
        out[k] = A.mean_sd([j[k] for j in out["jobs"]])
    for arm in ("def", "ff"):
        out["Fswap_" + arm] = A.mean_sd([j["swap_" + arm]["F_phi_plus"] for j in out["jobs"]])
    return out


def report(o):
    for i, j in enumerate(o["jobs"]):
        print("job %d  %s" % (i + 1, j["file"]))
        print("  teleport per state (def, ff): " + "  ".join("%s %.4f/%.4f" % (s, *j["tel"][s]) for s in STATES))
        print("  six-state mean: def %.4f  ff %.4f  dF %.4f ; ff by mid outcome %s"
              % (j["F_def"], j["F_ff"], j["dF_tel"], {k: round(v, 4) for k, v in j["branch_F"].items()}))
        print("  swap F_Phi+ (linear inversion; physical proj.; concurrence): def %.4f; %.4f; %.3f   "
              "ff %.4f; %.4f; %.3f   dF %.4f"
              % (j["swap_def"]["F_phi_plus"], j["swap_def"]["F_phi_plus_phys"], j["swap_def"]["concurrence"],
                 j["swap_ff"]["F_phi_plus"], j["swap_ff"]["F_phi_plus_phys"], j["swap_ff"]["concurrence"],
                 j["dF_swap"]))
        print("  X3 per state: " + "  ".join("%s %.4f" % (s, j["x3"][s]) for s in STATES))
        print("  X3 measured %.4f  predicted (ideal ops, ff swap rho) %.4f  Delta %.4f"
              % (j["x3_meas"], j["x3_pred_ideal_ops"], j["x3_delta"]))
    print("ACROSS %d JOBS (mean, between-job sd):" % len(o["jobs"]))
    for k in ("F_def", "F_ff", "dF_tel", "Fswap_def", "Fswap_ff", "dF_swap", "x3_meas",
              "x3_pred_ideal_ops", "x3_delta"):
        print("  %-18s %.4f  sd %.4f" % (k, *o[k]))
    print("  ensemble ff teleport vs 2/3 margin: %.4f" % (o["F_ff"][0] - 2 / 3))


if __name__ == "__main__":
    report(analyse(A.load("LINK", sys.argv[1:])))
