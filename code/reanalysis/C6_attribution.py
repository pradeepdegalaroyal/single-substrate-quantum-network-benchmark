# -*- coding: utf-8 -*-
"""C6 re-analysis: GHZ error attribution, per chain, with uncertainty and scheduled exposure.

Reads only the archived first-campaign-2026 campaign files (read-only):
    data/first_campaign/{batchC_fidelities, batchB_t5_dense,
                                              calibration_snapshot, selected_qubits}.json
Writes: output/reanalysis/C6_attribution_out.json
Run:    python -I C6_attribution.py

No IBM access. Single-qubit gate and measurement durations are NOT in the snapshot;
where needed they are taken from qiskit_ibm_runtime FakeFez (props dated 2025-02-26)
and are flagged ASSUMED in the output.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
RES = paths.FIRST
L = lambda f: json.load(open(os.path.join(RES, f)))
CR = L("batchC_fidelities.json")
BR = L("batchB_t5_dense.json")
CAL = L("calibration_snapshot.json")
SEL = L("selected_qubits.json")
Q, TQ = CAL["qubits"], CAL["two_qubit"]
rng = np.random.default_rng(20261129)
NB = 4000
OUT = {}


def bits(k, n):
    return k.replace(" ", "")[-n:]


def pair(a, b):
    for k in ("%d_%d" % (a, b), "%d_%d" % (b, a)):
        if k in TQ and TQ[k].get("error") is not None:
            return TQ[k]
    raise KeyError((a, b))


def hdr(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


# ---------------------------------------------------------------------------
# 1. Measured P_pop, C per rep, with parametric (binomial) shot-noise bootstrap.
#    C is the amplitude of a fixed-frequency fit A cos(N phi + s) with no offset,
#    identical to reproduce.py; written as linear least squares a cos + b sin.
# ---------------------------------------------------------------------------
Ns = CR["ghz_Ns"]
REPS = CR["reps"]
meas = {}
for n in Ns:
    layout = None
    Pp, Cc, Pp_b, Cc_b = [], [], [], []
    for rep in range(REPS):
        rp = [r for r in CR["records"] if r["kind"] == "ghz_pop" and r["N"] == n and r["rep"] == rep][0]
        layout = rp["layout"]
        tot = sum(rp["counts"].values())
        k = sum(v for s, v in rp["counts"].items() if bits(s, n) in ("0" * n, "1" * n))
        pts = sorted([r for r in CR["records"] if r["kind"] == "ghz_parity" and r["N"] == n
                      and r["rep"] == rep], key=lambda r: r["phi"])
        ph = np.array([r["phi"] for r in pts])
        ev = np.array([sum(v for s, v in r["counts"].items() if bits(s, n).count("1") % 2 == 0)
                       for r in pts], float)
        sh = np.array([sum(r["counts"].values()) for r in pts], float)
        X = np.column_stack([np.cos(n * ph), np.sin(n * ph)])
        pinv = np.linalg.pinv(X)
        par = 2 * ev / sh - 1
        ab = pinv @ par
        Pp.append(k / tot)
        Cc.append(float(np.hypot(*ab)))
        # bootstrap
        kb = rng.binomial(tot, k / tot, NB) / tot
        evb = rng.binomial(sh.astype(int)[None, :], (ev / sh)[None, :], (NB, len(sh)))
        parb = 2 * evb / sh[None, :] - 1
        abb = parb @ pinv.T
        Pp_b.append(kb)
        Cc_b.append(np.hypot(abb[:, 0], abb[:, 1]))
    Pp, Cc = np.array(Pp), np.array(Cc)
    F = 0.5 * (Pp + Cc)
    Fb = 0.5 * (np.mean(Pp_b, axis=0) + np.mean(Cc_b, axis=0))
    meas[n] = dict(layout=layout, P=Pp, C=Cc, F=F,
                   P_m=Pp.mean(), C_m=Cc.mean(), F_m=F.mean(),
                   F_sd_rep=F.std(ddof=1), P_sd_rep=Pp.std(ddof=1), C_sd_rep=Cc.std(ddof=1),
                   F_se_shot=float(Fb.std()),
                   P_se_shot=float(np.mean(Pp_b, axis=0).std()),
                   C_se_shot=float(np.mean(Cc_b, axis=0).std()),
                   Fb=Fb)
    m = meas[n]
    m["F_se"] = max(m["F_sd_rep"] / math.sqrt(REPS), m["F_se_shot"])

hdr("1. MEASURED GHZ TERMS (mean of 3 in-job copies; rep sd; shot SE of the mean)")
for n in Ns:
    m = meas[n]
    print("N=%d %-28s P_pop %.4f (sd %.4f, shot %.4f)  C %.4f (sd %.4f, shot %.4f)  F %.4f +- %.4f"
          % (n, m["layout"], m["P_m"], m["P_sd_rep"], m["P_se_shot"], m["C_m"], m["C_sd_rep"],
             m["C_se_shot"], m["F_m"], m["F_se"]))

# ---------------------------------------------------------------------------
# 2. Reproduce the paper's 47 / 10 / 43 (device-median model, reproduce.py)
# ---------------------------------------------------------------------------
hdr("2. PAPER'S DEVICE-MEDIAN MODEL (exact reproduction of reproduce.py)")
ero_med = float(np.median([v["readout_error"] for v in Q.values() if v["readout_error"] is not None]))
e2q_med = float(np.median([v["error"] for v in TQ.values() if v["error"] is not None]))
uniq = {tuple(sorted(map(int, k.split("_")))): v["error"] for k, v in TQ.items() if v["error"] is not None}
e2q_med_u = float(np.median(list(uniq.values())))
print("median readout %.5f   median 2q error (352 directed keys) %.5f  (%d unique pairs: %.5f)"
      % (ero_med, e2q_med, len(uniq), e2q_med_u))
ero, e2q = 0.0094, 0.00286
tot = meas[2]["F_m"] - meas[8]["F_m"]
R = lambda N: 0.5 * ((1 - ero) ** N + (1 - 2 * ero) ** N)
read = R(2) - R(8)
gate = (1 - e2q) ** 1 - (1 - e2q) ** 7
print("total loss F(2)-F(8) = %.4f ; readout %.4f (%.1f%%) ; gate %.4f (%.1f%%) ; residual %.4f (%.1f%%)"
      % (tot, read, 100 * read / tot, gate, 100 * gate / tot, tot - read - gate,
         100 * (tot - read - gate) / tot))
print("NOTE: gate term is the drop of (1-e)^(N-1) alone, added (not multiplied) to readout;"
      " N=2 and N=8 use different chains (127-137 vs 21..6) but a single median e_ro.")
OUT["median_model"] = dict(total=tot, readout=read, gate=gate, residual=tot - read - gate,
                           shares=[read / tot, gate / tot, (tot - read - gate) / tot],
                           median_readout=ero_med, median_2q=e2q_med)

# ---------------------------------------------------------------------------
# 3. Per-chain model with conversion conventions and uncertainty
# ---------------------------------------------------------------------------
# IBM reports the CZ 'error' as an RB error per gate, i.e. average-gate infidelity r.
# Conventions for the state-fidelity factor per CZ:
#   'paper' : (1 - r)                      [reproduce.py]
#   'GHZ'   : 1 - (14/15)(5/4) r = 1-(7/6)r [depolarising, process infidelity (d+1)/d r, ZZ is a stabiliser]
#   'proc'  : 1 - (5/4) r                  [all process infidelity lost]
CONV = {"paper": 1.0, "GHZ": 7.0 / 6.0, "proc": 5.0 / 4.0}


def chain_model(n, s_ro=1.0, s_2q=1.0, conv=1.0, ro=None):
    lay = meas[n]["layout"]
    e = np.array([Q[str(q)]["readout_error"] for q in lay]) * s_ro if ro is None else ro
    g = np.array([pair(lay[i], lay[i + 1])["error"] for i in range(n - 1)]) * s_2q
    G = float(np.prod(1 - conv * g))
    Rp, Rc = float(np.prod(1 - e)), float(np.prod(1 - 2 * e))
    return dict(Rp=Rp, Rc=Rc, RF=0.5 * (Rp + Rc), G=G, Pp=Rp * G, Cp=Rc * G, F=0.5 * (Rp + Rc) * G,
                e_ro=e.tolist(), e_2q=g.tolist())


hdr("3a. PER-CHAIN CALIBRATION INPUTS")
chains = {}
for n in Ns:
    lay = meas[n]["layout"]
    cm = chain_model(n)
    durs = [pair(lay[i], lay[i + 1])["duration_s"] * 1e9 for i in range(n - 1)]
    chains[n] = dict(layout=lay, e_ro=cm["e_ro"], e_2q=cm["e_2q"], cz_ns=durs,
                     T1=[Q[str(q)]["T1_us"] for q in lay], T2=[Q[str(q)]["T2_us"] for q in lay])
    print("N=%d layout %s" % (n, lay))
    print("     e_ro   " + " ".join("%.4f" % x for x in cm["e_ro"]) + "   (x4096 = %s)"
          % [round(x * 4096, 2) for x in cm["e_ro"]])
    print("     e_2q   " + " ".join("%.5f" % x for x in cm["e_2q"]) + "   mean %.5f" % np.mean(cm["e_2q"]))
    print("     CZ ns  %s" % durs)
    print("     T1 us  " + " ".join("%.0f" % x for x in chains[n]["T1"]))
    print("     T2 us  " + " ".join("%.0f" % x for x in chains[n]["T2"]))
OUT["chains"] = {str(k): v for k, v in chains.items()}

hdr("3b. PER-CHAIN BUDGET OF 1-F AT EACH N (no chain-difference confound)")
print("  N   F_meas+-se      Rpop    Rcoh    G(paper) F_model  | readout  gate    residual  (shares of 1-F)  | resid/gate")
rows = []
for n in Ns:
    m = meas[n]
    cm = chain_model(n)
    inf = 1 - m["F_m"]
    r_ro = 1 - cm["RF"]
    r_g = cm["RF"] - cm["F"]
    r_res = cm["F"] - m["F_m"]
    # uncertainty on shares: measured F stat (normal, F_se) x calibration range
    Fd = m["F_m"] + m["F_se"] * rng.standard_normal(NB)
    sh = []
    for s_ro in (0.75, 1.0, 1.25):
        for s_2q in (0.75, 1.0, 1.25):
            for cv in CONV.values():
                c2 = chain_model(n, s_ro, s_2q, cv)
                sh.append(((1 - c2["RF"]) / (1 - m["F_m"]), (c2["RF"] - c2["F"]) / (1 - m["F_m"]),
                           (c2["F"] - m["F_m"]) / (1 - m["F_m"])))
    sh = np.array(sh)
    st = np.array([((1 - cm["RF"]) / (1 - f), (cm["RF"] - cm["F"]) / (1 - f), (cm["F"] - f) / (1 - f))
                   for f in Fd])
    lo, hi = np.percentile(st, [2.5, 97.5], axis=0)
    row = dict(N=n, layout=m["layout"], F=m["F_m"], F_se=m["F_se"], P=m["P_m"], C=m["C_m"],
               Rp=cm["Rp"], Rc=cm["Rc"], G=cm["G"], F_model=cm["F"],
               P_model=cm["Pp"], C_model=cm["Cp"],
               inf=inf, readout=r_ro, gate=r_g, residual=r_res,
               share=[r_ro / inf, r_g / inf, r_res / inf],
               share_stat95=[lo.tolist(), hi.tolist()],
               share_cal_range=[sh.min(axis=0).tolist(), sh.max(axis=0).tolist()],
               resid_over_gates=r_res / (n - 1), P_resid=cm["Pp"] - m["P_m"], C_resid=cm["Cp"] - m["C_m"])
    rows.append(row)
    print("  %d   %.4f+-%.4f  %.4f  %.4f  %.4f   %.4f  | %.4f   %.4f  %.4f   (%2.0f/%2.0f/%2.0f %%) | %.4f"
          % (n, m["F_m"], m["F_se"], cm["Rp"], cm["Rc"], cm["G"], cm["F"], r_ro, r_g, r_res,
             100 * r_ro / inf, 100 * r_g / inf, 100 * r_res / inf, r_res / (n - 1)))
print("\n  share uncertainty: stat 95%% (from F_se) and calibration range (s_ro, s_2q in 0.75..1.25,"
      " conversion paper/GHZ/proc)")
for r in rows:
    print("  N=%d  readout %4.1f%% [stat %4.1f-%4.1f; cal %4.1f-%4.1f]  gate %4.1f%% [%4.1f-%4.1f; %4.1f-%4.1f]"
          "  resid %4.1f%% [%4.1f-%4.1f; %4.1f-%4.1f]"
          % (r["N"], *(100 * np.array([r["share"][0], r["share_stat95"][0][0], r["share_stat95"][1][0],
                                         r["share_cal_range"][0][0], r["share_cal_range"][1][0],
                                         r["share"][1], r["share_stat95"][0][1], r["share_stat95"][1][1],
                                         r["share_cal_range"][0][1], r["share_cal_range"][1][1],
                                         r["share"][2], r["share_stat95"][0][2], r["share_stat95"][1][2],
                                         r["share_cal_range"][0][2], r["share_cal_range"][1][2]]))))
print("\n  residual split by term (model - measured):")
for r in rows:
    print("  N=%d  population resid %.4f   coherence resid %.4f" % (r["N"], r["P_resid"], r["C_resid"]))
OUT["per_chain_rows"] = rows

hdr("3c. PAPER'S 2->8 DIFFERENCE SHARES WITH PER-CHAIN MODEL, WITH UNCERTAINTY")
d_rows = []
cfgs = [(s_ro, s_2q, cv) for s_ro in (0.75, 1.0, 1.25) for s_2q in (0.75, 1.0, 1.25) for cv in CONV.values()]
c2, c8 = chain_model(2), chain_model(8)
totm = meas[2]["F_m"] - meas[8]["F_m"]
ro_d = c2["RF"] - c8["RF"]
mod_d = c2["F"] - c8["F"]
print("  total %.4f ; readout(2->8) %.4f (%.1f%%) ; gate %.4f (%.1f%%) ; residual %.4f (%.1f%%)"
      % (totm, ro_d, 100 * ro_d / totm, mod_d - ro_d, 100 * (mod_d - ro_d) / totm, totm - mod_d,
         100 * (totm - mod_d) / totm))
t_b = (meas[2]["F_m"] + meas[2]["F_se"] * rng.standard_normal(NB)) - \
      (meas[8]["F_m"] + meas[8]["F_se"] * rng.standard_normal(NB))
st = np.array([ro_d / t_b, (mod_d - ro_d) / t_b, (t_b - mod_d) / t_b])
lo, hi = np.percentile(st, [2.5, 97.5], axis=1)
cal = []
for s_ro, s_2q, cv in cfgs:
    a, b = chain_model(2, s_ro, s_2q, cv), chain_model(8, s_ro, s_2q, cv)
    cal.append(((a["RF"] - b["RF"]) / totm, ((a["F"] - b["F"]) - (a["RF"] - b["RF"])) / totm,
                (totm - (a["F"] - b["F"])) / totm))
cal = np.array(cal)
for i, nm in enumerate(("readout", "gate", "residual")):
    print("  %-8s %.1f%%   stat95 [%.1f, %.1f]   calibration range [%.1f, %.1f]"
          % (nm, 100 * st[i].mean() if False else 100 * [ro_d, mod_d - ro_d, totm - mod_d][i] / totm,
             100 * lo[i], 100 * hi[i], 100 * cal[:, i].min(), 100 * cal[:, i].max()))
OUT["diff_2to8_perchain"] = dict(total=totm, readout=ro_d, gate=mod_d - ro_d, residual=totm - mod_d,
                                 stat95=[lo.tolist(), hi.tolist()],
                                 cal_range=[cal.min(0).tolist(), cal.max(0).tolist()])

# readout asymmetry effect (snapshot gives only the average; FakeFez median ratio used as illustration)
hdr("3d. READOUT ASYMMETRY SENSITIVITY (snapshot has only (p01+p10)/2)")
try:
    import qiskit_ibm_runtime
    pp = os.path.join(os.path.dirname(qiskit_ibm_runtime.__file__), "fake_provider", "backends",
                      "fez", "props_fez.json")
    pr = json.load(open(pp))
    a_, b_, r_ = [], [], []
    for qq in pr["qubits"]:
        mm = {x["name"]: x["value"] for x in qq}
        if "prob_meas1_prep0" in mm:
            a_.append(mm["prob_meas1_prep0"]); b_.append(mm["prob_meas0_prep1"]); r_.append(mm["readout_error"])
    a_, b_, r_ = map(np.array, (a_, b_, r_))
    frac = float(np.median(b_ / (a_ + b_)))
    print("  FakeFez props (%s): readout_error == (p10+p01)/2 to %.1e; median p(0|1)/(p(0|1)+p(1|0)) = %.2f"
          % (pr.get("last_update_date"), float(np.max(np.abs((a_ + b_) / 2 - r_))), frac))
except Exception as ex:  # pragma: no cover
    frac = 0.75
    print("  FakeFez not available (%s); using b/(a+b)=0.75 as illustration" % ex)
for n in (4, 8):
    e = np.array(chains[n]["e_ro"])
    a, b = 2 * e * (1 - frac), 2 * e * frac
    Pasym = 0.5 * (np.prod(1 - a) + np.prod(1 - b))
    Csym = np.prod(1 - a - b)
    print("  N=%d  pop factor symmetric %.4f vs asymmetric %.4f ; parity factor %.4f both (exact under"
          " independence)" % (n, np.prod(1 - e), Pasym, Csym))
OUT["asym_fraction_fakefez"] = frac

# ---------------------------------------------------------------------------
# 4. Residual scaling and the '0.013 / 5-6x'
# ---------------------------------------------------------------------------
hdr("4. RESIDUAL SCALING: what '0.013 per gate' is, and whether it is identifiable")
res = np.array([r["residual"] for r in rows])
g = np.array([n - 1 for n in Ns], float)
dep = np.array([4 * n for n in Ns], float)
sig_paper = np.maximum(np.array([(meas[n]["C_sd_rep"] + meas[n]["P_sd_rep"]) / 2 for n in Ns]), 5e-4)
sig = np.array([meas[n]["F_se"] for n in Ns])


def wls(Xm, y, s):
    W = 1 / s ** 2
    A = Xm * np.sqrt(W)[:, None]
    bb = y * np.sqrt(W)
    p, *_ = np.linalg.lstsq(A, bb, rcond=None)
    cov = np.linalg.inv(A.T @ A)
    chi = float(np.sum(((y - Xm @ p) / s) ** 2))
    return p, np.sqrt(np.diag(cov)), chi / max(len(y) - len(p), 1)


fits = {}
for lab, sel in (("all N (paper)", np.ones(len(Ns), bool)), ("N>=4 only (one region)", g >= 3)):
    for sname, s in (("paper sigma", sig_paper), ("SE of mean", sig)):
        for mname, Xm in (("a*g", g[:, None]), ("a*depth", dep[:, None]),
                          ("b+a*g", np.column_stack([np.ones_like(g), g])),
                          ("a*g^2", (g ** 2)[:, None])):
            p, pe, chi = wls(Xm[sel], res[sel], s[sel])
            fits[(lab, sname, mname)] = (p.tolist(), pe.tolist(), chi)
            print("  %-24s %-11s %-8s p=%s +- %s  chi2/dof %.1f"
                  % (lab, sname, mname, np.round(p, 5), np.round(pe, 5), chi))
e8 = float(np.mean(chains[8]["e_2q"]))
a_g = fits[("all N (paper)", "paper sigma", "a*g")][0][0]
print("\n  paper slope %.5f / mean chain-8 e_2q %.5f = %.2fx ; / device median %.5f = %.2fx"
      % (a_g, e8, a_g / e8, e2q_med, a_g / e2q_med))
print("  NOTE: slope is EXCESS per gate on top of the e_2q already in the model; the implied total"
      " per-gate loss is %.4f = %.1fx e8" % (a_g + e8, (a_g + e8) / e8))
print("  corr(gates, depth) over N = %.4f ; depth = 4*gates + 4 exactly" % np.corrcoef(g, dep)[0, 1])
OUT["residual_fits"] = {" | ".join(k): v for k, v in fits.items()}
OUT["ratio"] = dict(slope=a_g, e_chain8=e8, e_median=e2q_med, ratio_chain=a_g / e8, ratio_median=a_g / e2q_med)

# ---------------------------------------------------------------------------
# 5. Scheduled exposure per qubit (transpile + schedule locally on a snapshot target)
# ---------------------------------------------------------------------------
hdr("5. SCHEDULED EXPOSURE PER QUBIT AND PREDICTED IDLE LOSS")
SX_NS, MEAS_NS = 24.0, 1560.0          # ASSUMED (FakeFez); not in the first-campaign snapshot
exposure = {}
try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CZGate, SXGate, XGate, RZGate
    from qiskit.circuit import Measure, Delay
    from qiskit.transpiler import Target, InstructionProperties, PassManager
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, ASAPScheduleAnalysis

    dt = CAL["dt_s"]
    tgt = Target(num_qubits=CAL["num_qubits"], dt=dt)
    one = lambda d, e=None: {(q,): InstructionProperties(duration=d, error=e) for q in range(CAL["num_qubits"])}
    tgt.add_instruction(SXGate(), one(SX_NS * 1e-9))
    tgt.add_instruction(XGate(), one(SX_NS * 1e-9))
    tgt.add_instruction(RZGate(Parameter("t")), one(0.0))
    tgt.add_instruction(Measure(), {(int(q),): InstructionProperties(duration=MEAS_NS * 1e-9,
                                    error=v["readout_error"]) for q, v in Q.items()})
    tgt.add_instruction(Delay(Parameter("d")), one(None))
    tgt.add_instruction(CZGate(), {tuple(map(int, k.split("_"))): InstructionProperties(
        duration=v["duration_s"], error=v["error"]) for k, v in TQ.items()})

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

    def ghz_pop(n):
        qc = QuantumCircuit(n, n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        qc.measure(range(n), range(n))
        return qc

    def sched(tc, method):
        P = ALAPScheduleAnalysis if method == "alap" else ASAPScheduleAnalysis
        pm = PassManager([P(target=tgt)])
        pm.run(tc)
        st = pm.property_set["node_start_time"]
        ev = []
        for node, t0 in st.items():
            if not hasattr(node, "op") or node.op.name in ("barrier",):
                continue
            ev.append((t0 * dt * 1e9, node.op.name, [tc.find_bit(qb).index for qb in node.qargs]))
        return sorted(ev)

    for n in Ns:
        lay = meas[n]["layout"]
        exposure[n] = {}
        for kind, builder in (("parity", lambda: ghz_parity(n, 0.3)), ("pop", lambda: ghz_pop(n))):
            tc = generate_preset_pass_manager(optimization_level=1, target=tgt, initial_layout=lay,
                                              seed_transpiler=1).run(builder())
            for method in ("alap", "asap"):
                ev = sched(tc, method)
                per = []
                for q in lay:
                    evq = [e for e in ev if q in e[2]]
                    sxs = [e[0] for e in evq if e[1] in ("sx", "x")]
                    czs = [e[0] for e in evq if e[1] == "cz"]
                    mq = [e[0] for e in evq if e[1] == "measure"][0]
                    start = sxs[0]                      # first pi/2 pulse puts q in superposition
                    if kind == "parity":
                        end = [t for t in sxs if t > max(czs)][-1]  # basis-change H after the barrier
                    else:
                        end = mq
                    per.append(dict(q=q, start=start, end=end, tau=end - start,
                                    cz_end=max(czs) + 68.0, meas=mq))
                exposure[n][kind + "_" + method] = dict(per=per, depth=tc.depth(),
                                                        ncz=tc.count_ops().get("cz", 0),
                                                        nsx=tc.count_ops().get("sx", 0) + tc.count_ops().get("x", 0))
    print("  target built from snapshot CZ durations; sx=x=%d ns and measure=%d ns ASSUMED (FakeFez)" %
          (SX_NS, MEAS_NS))
    sched_ok = True
except Exception as ex:
    print("  local scheduling failed: %r ; falling back to analytic schedule" % ex)
    sched_ok = False


def analytic(n):
    """Linear chain, ALAP: qubit i enters superposition at its pre-CZ H, idles until final H."""
    lay = meas[n]["layout"]
    durs = chains[n]["cz_ns"]
    t = SX_NS                      # H on q0 ends
    starts = [0.0]
    for k in range(1, n):
        starts.append(t - SX_NS if k > 0 else 0.0)   # pre-H on target just before CZ (ALAP)
        t += durs[k - 1] + SX_NS                    # CZ then post-H on target
    end = t                                         # barrier; final H starts here
    return [dict(q=q, start=s, end=end, tau=end - s) for q, s in zip(lay, starts)]


def idle_prediction(per, n, f_t2=1.0, rho=0.0):
    lay = [p["q"] for p in per]
    tau = np.array([p["tau"] for p in per]) * 1e-3   # us
    T1 = np.array([Q[str(q)]["T1_us"] for q in lay])
    T2 = np.array([Q[str(q)]["T2_us"] for q in lay]) * f_t2
    gphi = np.maximum(1 / T2 - 1 / (2 * T1), 0)
    g1 = 1 / (2 * T1)
    expo = np.sum(g1 * tau) + np.sum(gphi * tau)
    if rho > 0:
        for i in range(n):
            for j in range(n):
                if i != j:
                    expo += rho * math.sqrt(gphi[i] * gphi[j]) * min(tau[i], tau[j])
    Cf = math.exp(-expo)
    Pf = 0.5 * (1 + math.exp(-np.sum(tau / T1)))     # |1..1> branch relaxes
    return Cf, Pf, tau


rows5 = []
print("\n  N  sched   T_prep(ns)  tau_i (ns, chain order)                         sum tau  "
      "C_idle(rho0) C_idle(rho1) C_idle(T2/2,rho1)  dF_idle   residual")
for n in Ns:
    if sched_ok:
        cand = [("alap", exposure[n]["parity_alap"]["per"]), ("asap", exposure[n]["parity_asap"]["per"])]
    else:
        cand = []
    cand.append(("analytic", analytic(n)))
    for lab, per in cand:
        C0, _, tau = idle_prediction(per, n, 1.0, 0.0)
        C1, _, _ = idle_prediction(per, n, 1.0, 1.0)
        C2, _, _ = idle_prediction(per, n, 0.5, 1.0)
        if sched_ok:
            ppop = exposure[n]["pop_" + ("asap" if lab == "asap" else "alap")]["per"]
            _, Pf, _ = idle_prediction(ppop, n)
        else:
            _, Pf, _ = idle_prediction(per, n)
        dF = 0.5 * ((1 - Pf) + (1 - C0))
        dF_w = 0.5 * ((1 - Pf) + (1 - C2))
        r = [x for x in rows if x["N"] == n][0]
        rows5.append(dict(N=n, sched=lab, tau_ns=[p["tau"] for p in per], C_idle_rho0=C0, C_idle_rho1=C1,
                          C_idle_T2half_rho1=C2, P_idle=Pf, dF_idle=dF, dF_idle_worst=dF_w,
                          residual=r["residual"], C_resid=r["C_resid"], P_resid=r["P_resid"]))
        print("  %d  %-8s %6.0f   %-48s %6.0f   %.4f      %.4f      %.4f          %.4f-%.4f  %.4f"
              % (n, lab, max(p["end"] for p in per), [round(p["tau"]) for p in per], tau.sum() * 1e3,
                 C0, C1, C2, dF, dF_w, r["residual"]))
OUT["exposure"] = rows5
if sched_ok:
    OUT["transpiled"] = {str(n): dict(depth=exposure[n]["parity_alap"]["depth"],
                                      ncz=exposure[n]["parity_alap"]["ncz"],
                                      pop_meas_ns_asap=[p["meas"] for p in exposure[n]["pop_asap"]["per"]])
                         for n in Ns}
    for n in Ns:
        print("  N=%d transpiled (snapshot target): parity depth %d, CZ %d, sx+x %d ; pop depth %d, sx+x %d"
              % (n, exposure[n]["parity_alap"]["depth"], exposure[n]["parity_alap"]["ncz"],
                 exposure[n]["parity_alap"]["nsx"], exposure[n]["pop_alap"]["depth"],
                 exposure[n]["pop_alap"]["nsx"]))
    print("\n  pop circuit (no barrier): ASAP measurement start per qubit at N=8 (ns):",
          [round(p["meas"]) for p in exposure[8]["pop_asap"]["per"]])
    print("  paper's prep time = depth 32 x 68 ns = %.2f us; scheduled prep (ALAP parity) = %.2f us"
          % (32 * 0.068, max(p["end"] for p in exposure[8]["parity_alap"]["per"]) * 1e-3))

# ---------------------------------------------------------------------------
# 6. Empirical idle rate on the GHZ_4 chain from Batch B (same qubits 21,22,23,16)
# ---------------------------------------------------------------------------
hdr("6. EMPIRICAL GHZ_4 IDLE SENSITIVITY FROM BATCH B (chain 21,22,23,16)")
emp = {}
for dd in (False, True):
    xs, xp, pp_ = [], [], []
    for us in BR["delays_us"]:
        vx, vp = [], []
        for rep in range(BR["reps"]):
            for r in BR["records"]:
                if r["N"] == 4 and r["delay_us"] == us and r["dd"] == dd and r["rep"] == rep:
                    tot_ = sum(r["counts"].values())
                    if r["basis"] == "X":
                        vx.append(sum(v * (-1) ** (bits(s, 4).count("1") % 2) for s, v in r["counts"].items()) / tot_)
                    else:
                        vp.append(sum(v for s, v in r["counts"].items() if bits(s, 4) in ("0000", "1111")) / tot_)
        xs.append(us); xp.append(np.mean(vx)); pp_.append(np.mean(vp))
    xs, xp, pp_ = map(np.array, (xs, xp, pp_))
    emp["dd" if dd else "bare"] = dict(t=xs.tolist(), XXXX=xp.tolist(), Ppop=pp_.tolist())
    print("  %-4s t(us) %s\n       <XXXX> %s\n       P_pop  %s" % ("DD" if dd else "bare", xs.tolist(),
          np.round(xp, 4).tolist(), np.round(pp_, 4).tolist()))
d0 = emp["dd"]
t_ = np.array(d0["t"]); x_ = np.array(d0["XXXX"])
selm = t_ <= 10
k_dd = -np.polyfit(t_[selm], np.log(x_[selm]), 1)[0]
k_02 = -(math.log(x_[1]) - math.log(x_[0])) / 2.0
print("  XY4 <XXXX>: decay rate (0-10 us fit) %.4f /us, (0-2 us) %.4f /us for 4 qubits"
      " -> per qubit-us %.5f / %.5f" % (k_dd, k_02, k_dd / 4, k_02 / 4))
emp_pred = {}
for sch in (("alap", "asap") if sched_ok else ("analytic",)):
    per8 = exposure[8]["parity_" + sch]["per"] if sched_ok else analytic(8)
    tau8 = np.array([p["tau"] for p in per8]) * 1e-3
    for lab, kk in (("0-10us fit", k_dd / 4), ("0-2us", k_02 / 4)):
        Cp = math.exp(-kk * tau8.sum())
        emp_pred["%s %s" % (sch, lab)] = 0.5 * (1 - Cp)
        print("  [%s, %s] applied to N=8 exposure (sum tau %.2f qubit-us): C factor %.4f -> dF ~ %.4f"
              % (sch, lab, tau8.sum(), Cp, 0.5 * (1 - Cp)))
OUT["batchB_N4"] = dict(curves=emp, k_dd_fit=k_dd, k_dd_02=k_02)
T2_4 = np.array([Q[str(q)]["T2_us"] for q in (21, 22, 23, 16)])
T1_4 = np.array([Q[str(q)]["T1_us"] for q in (21, 22, 23, 16)])
print("  independent-T2 prediction for GHZ_4 coherence rate: sum 1/T2 = %.4f /us -> measured/predicted %.2f"
      % (np.sum(1 / T2_4), k_dd / np.sum(1 / T2_4)))
pb = np.array(emp["bare"]["Ppop"]); pdd = np.array(emp["dd"]["Ppop"])
kp_b = (pb[0] - pb[1]) / 2.0; kp_d = (pdd[0] - pdd[1]) / 2.0
print("  P_pop(0->2us) slope: bare %.4f /us, DD %.4f /us ; T1 prediction 0.5*sum(1/T1) = %.4f /us"
      % (kp_b, kp_d, 0.5 * np.sum(1 / T1_4)))
OUT["batchB_N4"].update(dict(sum_invT2=float(np.sum(1 / T2_4)), ratio=float(k_dd / np.sum(1 / T2_4)),
                             pop_slope_bare=kp_b, pop_slope_dd=kp_d, pop_T1_pred=float(0.5 * np.sum(1 / T1_4))))

# ---------------------------------------------------------------------------
# 7. X6 design check: do barrier-separated CZ pairs survive opt level 1?
# ---------------------------------------------------------------------------
hdr("7. X6 DESIGN CHECK: CZ-pair survival at optimization_level=1 (snapshot target)")
if sched_ok:
    lay4 = [21, 22, 23, 16]
    for use_barrier in (False, True):
        qc = QuantumCircuit(4, 4)
        qc.h(0)
        for i in range(3):
            qc.cx(i, i + 1)
        qc.barrier()
        edges = [(0, 1), (1, 2), (2, 3)]
        for k in range(4):
            a, b = edges[k % 3]
            qc.cz(a, b)
            if use_barrier:
                qc.barrier()
            qc.cz(a, b)
            if use_barrier:
                qc.barrier()
        qc.measure(range(4), range(4))
        tc = generate_preset_pass_manager(optimization_level=1, target=tgt, initial_layout=lay4,
                                          seed_transpiler=1).run(qc)
        print("  barriers=%-5s : CZ count after transpile = %d (expected 3 + 8 = 11)"
              % (use_barrier, tc.count_ops().get("cz", 0)))
        OUT["x6_check_barrier_%s" % use_barrier] = int(tc.count_ops().get("cz", 0))

# ---------------------------------------------------------------------------
# 7b. Identifiability: one-multiplier models fitted to F(N) at all six N
# ---------------------------------------------------------------------------
hdr("7b. IDENTIFIABILITY: which single multiplier fits F(N)? (sigma = SE of mean, and paper sigma)")
from scipy.optimize import minimize_scalar
Fm_arr = np.array([meas[n]["F_m"] for n in Ns])
idle_alap = {n: [x for x in rows5 if x["N"] == n and x["sched"] in ("alap", "analytic")][0] for n in Ns}


def F_pred(n, s_ro=1.0, s_2q=1.0, s_idle=0.0):
    cm = chain_model(n, s_ro, s_2q, 1.0)
    i = idle_alap[n]
    Cf = i["C_idle_rho0"] ** s_idle
    Pf = 1 - s_idle * (1 - i["P_idle"])
    return 0.5 * (cm["Rp"] * Pf + cm["Rc"] * Cf) * cm["G"]


ident = {}
for sname, s in (("SE of mean", sig), ("paper sigma", sig_paper)):
    for nm, fn, bnd in (("readout x s", lambda k: [F_pred(n, s_ro=k) for n in Ns], (0.5, 4)),
                        ("CZ error x s", lambda k: [F_pred(n, s_2q=k) for n in Ns], (0.5, 20)),
                        ("idle(T1,T2,ALAP) x s", lambda k: [F_pred(n, s_idle=k) for n in Ns], (0, 40))):
        obj = lambda k: float(np.sum(((Fm_arr - np.array(fn(k))) / s) ** 2))
        r_ = minimize_scalar(obj, bounds=bnd, method="bounded")
        ident[(sname, nm)] = (float(r_.x), r_.fun / (len(Ns) - 1))
        print("  %-11s %-22s best s = %.2f   chi2/dof = %.1f" % (sname, nm, r_.x, r_.fun / (len(Ns) - 1)))
OUT["identifiability"] = {" | ".join(k): v for k, v in ident.items()}

# ---------------------------------------------------------------------------
# 7c. Bounded statement for the per-gate excess at N=8
# ---------------------------------------------------------------------------
hdr("7c. BOUNDED EXCESS PER CZ AT N=8 (residual minus idle minus 1q, over calibration range)")
SX_ERR = 2.3e-4   # ASSUMED: FakeFez median sx error (2025-02-26); first-campaign value not in snapshot
n1q = (exposure[8]["parity_alap"]["nsx"] + exposure[8]["pop_alap"]["nsx"]) / 2 if sched_ok else 19
d1q = n1q * SX_ERR
idl = [x["dF_idle"] for x in rows5 if x["N"] == 8] + list(emp_pred.values())
vals = []
for s_ro in (0.75, 1.0, 1.25):
    for s_2q in (0.75, 1.0, 1.25):
        for cv in CONV.values():
            c8 = chain_model(8, s_ro, s_2q, cv)
            for di in (min(idl), max(idl)):
                for dq in (0.0, d1q):
                    ex = (c8["F"] - meas[8]["F_m"] - di - dq) / 7
                    vals.append((ex, ex / e8, (ex + cv * e8 * s_2q) / e8))
vals = np.array(vals)
c8 = chain_model(8)
cen = (c8["F"] - meas[8]["F_m"] - float(np.median(idl)) - d1q) / 7
print("  1q term ~ %.1f sx x %.1e = %.4f (ASSUMED); idle term range %.4f-%.4f" % (n1q, SX_ERR, d1q, min(idl), max(idl)))
print("  central excess per CZ %.4f (%.1fx e8); range %.4f-%.4f = %.1fx-%.1fx e8 ;"
      " total per-CZ loss incl. calibrated part %.1fx-%.1fx"
      % (cen, cen / e8, vals[:, 0].min(), vals[:, 0].max(), vals[:, 1].min(), vals[:, 1].max(),
         vals[:, 2].min(), vals[:, 2].max()))
OUT["bounded_excess_N8"] = dict(central=cen, lo=float(vals[:, 0].min()), hi=float(vals[:, 0].max()),
                                ratio_lo=float(vals[:, 1].min()), ratio_hi=float(vals[:, 1].max()),
                                total_ratio_lo=float(vals[:, 2].min()), total_ratio_hi=float(vals[:, 2].max()),
                                d1q=d1q, idle_range=[min(idl), max(idl)])

# QPU-time estimate per circuit from the first-campaign usage
hdr("8. QPU TIME PER CIRCUIT FROM FIRST USAGE")
for nm, f in (("A", "batchA_coherence.json"), ("B", "batchB_t5_dense.json"), ("C", "batchC_fidelities.json")):
    dd_ = L(f)
    nc = len(dd_["records"])
    print("  batch %s: %d circuits x %d shots, usage %s s -> %.2f s/circuit"
          % (nm, nc, dd_["shots"], dd_["usage"], dd_["usage"] / nc))

json.dump(OUT, open(os.path.join(paths.OUT_REANA, "C6_attribution_out.json"), "w"), indent=1, default=float)
print("\nwrote", os.path.join(paths.OUT_REANA, "C6_attribution_out.json"))
