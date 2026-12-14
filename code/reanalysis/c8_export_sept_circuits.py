"""C8: rebuild the first-campaign 2026 logical circuits, archive them, and test the rebuild.

1. Rebuild every logical circuit of batches A-D with the original builder functions
   (imported read-only from code/first_campaign; no bytecode is written there),
   in the original submission order.
2. Check that the rebuilt list matches the archived records one-to-one (kind, delay,
   basis, dd, state, N, phi, b0/b1, rep, layout).
3. Save the logical circuits as QPY + OpenQASM 3 (archive_utils.save_circuits).
4. Transpile the rebuilt circuits against FakeFez (opt level 1, same pinned layouts) and
   compare depth and two-qubit-gate count with the values recorded in first-campaign. This is a
   consistency check only. FakeFez is a Feb-2025 snapshot, not the 3 Sep 2026 target, so the
   transpiled circuits produced here are NOT the circuits that ran and are not saved.
5. Tabulate the XY4 schedules of batches A and B (segment delay, pulse count, total idle).

Usage:  python -I c8_export_sept_circuits.py
Writes: output/first_campaign/circuits_logical_rebuilt/ (archived copy: data/first_campaign/circuits_logical/)  and
        output/reanalysis/c8_export_sept_circuits_out.json
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
ART = os.path.join(paths.CODE, "first_campaign")      # first-campaign acquisition scripts
sys.path.insert(0, paths.CODE)
sys.path.insert(0, ART)

import numpy as np
import archive_utils as AU
import step2_coherence as S2
import step3_t5_dense as S3
import step4_fidelities as S4
import step5_swap_tomo as S5
import exp_lib as L
import itertools

from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez

RES = paths.FIRST
OUT = paths.out("first_campaign", "circuits_logical_rebuilt")
sel = json.load(open(os.path.join(RES, "selected_qubits.json")))
load = lambda f: json.load(open(os.path.join(RES, f)))


# ---------------------------------------------------------------- rebuild, original order
def batch_a():
    pair = sel["2"]["qubits"]
    specs, circs, lays = [], [], []
    for rep in range(S2.REPS):
        for us in S2.DELAYS_US:
            n = S2.d_ns(us)
            specs.append({"kind": "ramsey", "delay_us": us, "rep": rep}); circs.append(S2.ramsey(n, False)); lays.append([pair[0]])
            specs.append({"kind": "echo", "delay_us": us, "rep": rep}); circs.append(S2.ramsey(n, True)); lays.append([pair[0]])
            for basis in ("ZZ", "XX", "YY"):
                for dd in (False, True):
                    specs.append({"kind": "bell", "delay_us": us, "basis": basis, "dd": dd, "rep": rep})
                    circs.append(S2.bell(n, basis, dd=dd)); lays.append(pair)
    return specs, circs, lays


def batch_b():
    specs, circs, lays = [], [], []
    for rep in range(S3.REPS):
        for n in S3.NS:
            layout = sel[str(n)]["qubits"]
            for us in S3.DELAYS_US:
                ns = L.round_delay_ns(us * 1000.0, S3.GRAN_NS)
                for basis in ("Z", "X"):
                    for dd in (False, True):
                        specs.append({"N": n, "delay_us": us, "basis": basis, "dd": dd, "rep": rep, "layout": layout})
                        circs.append(S3.ghz(n, ns, basis, dd=dd)); lays.append(layout)
    return specs, circs, lays


def batch_c():
    specs, circs, lays = [], [], []
    for rep in range(S4.REPS):
        l3 = sel["3"]["qubits"]
        for st in S4.PREP:
            specs.append({"kind": "teleport", "state": st, "rep": rep, "layout": l3})
            circs.append(S4.teleport(st)); lays.append(l3)
        for n in S4.GHZ_NS:
            lay = sel[str(n)]["qubits"]
            specs.append({"kind": "ghz_pop", "N": n, "rep": rep, "layout": lay})
            circs.append(S4.ghz_pop(n)); lays.append(lay)
            npts = 2 * n + 2
            for k in range(npts):
                phi = 2 * np.pi * k / (npts * n)
                specs.append({"kind": "ghz_parity", "N": n, "phi": phi, "k": k, "npts": npts, "rep": rep, "layout": lay})
                circs.append(S4.ghz_parity(n, phi)); lays.append(lay)
    return specs, circs, lays


def batch_d():
    specs, circs, lays = [], [], []
    l4, l2 = sel["4"]["qubits"], sel["2"]["qubits"]
    for rep in range(S5.REPS):
        for b0, b1 in itertools.product(S5.BASES, S5.BASES):
            specs.append({"kind": "swap_tomo", "b0": b0, "b1": b1, "rep": rep, "layout": l4})
            circs.append(S5.swapped_pair(b0, b1)); lays.append(l4)
        for b0, b1 in itertools.product(["Z", "X"], ["Z", "X"]):
            specs.append({"kind": "bbm92", "b0": b0, "b1": b1, "rep": rep, "layout": l2})
            circs.append(S5.bbm92(b0, b1)); lays.append(l2)
    return specs, circs, lays


BATCHES = {"A_coherence": (batch_a, "batchA_coherence.json"),
           "B_t5_dense": (batch_b, "batchB_t5_dense.json"),
           "C_fidelities": (batch_c, "batchC_fidelities.json"),
           "D_swap_tomo": (batch_d, "batchD_swap_tomo.json")}

backend = FakeFez()
report = {"note": "FakeFez transpilation is a consistency check, not the first-campaign transpiled circuits",
          "fakefez_x_duration_s": backend.target["x"][(127,)].duration,
          "fakefez_cz_duration_s": backend.target["cz"][(127, 137)].duration, "batches": {}}
pm_cache = {}
for name, (fn, rawfile) in BATCHES.items():
    specs, circs, lays = fn()
    raw = load(rawfile)
    recs = raw["records"]
    same_len = len(recs) == len(specs)
    mism_spec = 0
    for s, r in zip(specs, recs):
        for k, v in s.items():
            rv = r.get(k)
            if isinstance(v, float):
                ok = rv is not None and abs(rv - v) < 1e-12
            else:
                ok = rv == v
            if not ok and not (k in ("layout",) and rv is None):
                mism_spec += 1
                break
    for i, c in enumerate(circs):
        c.name = "%s_%04d" % (name, i)
        c.metadata = dict(specs[i], intended_layout=lays[i], job_id=raw["job_id"])
    man = AU.save_circuits(name, circs, None, OUT, specs=specs)

    # FakeFez consistency check of recorded depth and 2q-gate count
    d_ok = g_ok = 0
    d_bad = []
    for i, (c, lay, r) in enumerate(zip(circs, lays, recs)):
        key = tuple(lay)
        if key not in pm_cache:
            pm_cache[key] = generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=lay)
        t = pm_cache[key].run(c)
        d = int(t.depth()); g = int(sum(t.count_ops().get(x, 0) for x in ("cz", "ecr", "cx")))
        init = list(t.layout.initial_index_layout(filter_ancillas=True))
        d_ok += d == r["depth"]; g_ok += g == r["n2q"]
        if d != r["depth"] or g != r["n2q"] or init != lay:
            d_bad.append({"i": i, "spec": specs[i], "recorded": [r["depth"], r["n2q"]], "fakefez": [d, g], "layout": init})
    report["batches"][name] = {"job_id": raw["job_id"], "circuits": len(circs), "records": len(recs),
                               "same_count": same_len, "spec_mismatches": mism_spec,
                               "depth_match": d_ok, "n2q_match": g_ok, "first_mismatches": d_bad[:5],
                               "n_mismatch": len(d_bad),
                               "qpy_sha256": man["groups"]["logical"]["qpy_sha256"]}
    print("%-13s job %s  circuits %3d  records %3d  spec mismatches %d  depth match %3d/%d  2q match %3d/%d"
          % (name, raw["job_id"], len(circs), len(recs), mism_spec, d_ok, len(circs), g_ok, len(circs)))
    for b in d_bad[:3]:
        print("     mismatch", b)

# ---------------------------------------------------------------- XY4 schedule table
xdur = backend.target["x"][(127,)].duration * 1e9
rows = []
for batch, delays, f_total in (("A (Bell, q127/q137)", S2.DELAYS_US, lambda us: S2.d_ns(us)),
                               ("B (GHZ N=3,4)", S3.DELAYS_US, lambda us: L.round_delay_ns(us * 1000.0, S3.GRAN_NS))):
    for us in delays:
        bare = f_total(us)
        q = L.round_delay_ns(bare / 4.0, 64) if bare > 0 else 0
        rows.append({"batch": batch, "nominal_us": us, "bare_delay_ns": bare, "segment_ns": q,
                     "pulses": 4 if bare > 0 else 0, "dd_free_evolution_ns": 4 * q,
                     "dd_total_ns_if_x_%dns" % round(xdur): 4 * q + (4 * xdur if bare > 0 else 0)})
report["xy4_table"] = rows
print("\nXY4 schedule (first-campaign construction; pulse duration from FakeFez = %.0f ns, first-campaign value not recorded)" % xdur)
print("%-20s %6s %8s %8s %6s %9s %9s" % ("batch", "nom_us", "bare_ns", "tau_ns", "pulses", "4tau_ns", "DD_ns"))
for r in rows:
    print("%-20s %6g %8d %8d %6d %9d %9.0f" % (r["batch"], r["nominal_us"], r["bare_delay_ns"], r["segment_ns"],
                                             r["pulses"], r["dd_free_evolution_ns"], list(r.values())[-1]))

# one full schedule listing, GHZ N=3 at 4 us with XY4, on FakeFez (illustrative)
qc = S3.ghz(3, L.round_delay_ns(4000.0, 64), "X", dd=True)
t = generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=sel["3"]["qubits"],
                                 scheduling_method="alap").run(qc)
rep = AU.xy4_schedule_report(t, backend.dt, target=backend.target)
report["example_schedule_N3_4us_dd_fakefez"] = {"dd": rep["dd"], "markdown": rep["markdown"]}
print("\nexample N=3, 4 us, XY4 (FakeFez durations):")
for q, v in rep["dd"].items():
    print("  q%s window %.0f ns, pulses %s, centre spacing %s ns" % (
        q, v["window_ns"], [p["pulse"] for p in v["pulses"]],
        [None if p["centre_spacing_ns"] is None else round(p["centre_spacing_ns"]) for p in v["pulses"]]))

with open(os.path.join(paths.OUT_REANA, "c8_export_sept_circuits_out.json"), "w", encoding="utf-8") as f:
    json.dump(AU._jsonable(report), f, indent=1)
print("\nwrote", OUT)
