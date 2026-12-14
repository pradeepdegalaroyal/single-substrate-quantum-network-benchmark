"""C2: reproduce transpiled 2q-gate counts / depths offline (FakeFez target, no hardware)
and list which logical 2q gates are non-adjacent on the pinned chains."""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, os, sys, itertools, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = paths.FIRST
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez
import circuits_c2 as C

snap = json.load(open(os.path.join(RES, "calibration_snapshot.json")))
sel = json.load(open(os.path.join(RES, "selected_qubits.json")))
cpl = set(tuple(map(int, k.split("_"))) for k in snap["two_qubit"])
L3, L4 = sel["3"]["qubits"], sel["4"]["qubits"]
print("snapshot", snap["captured_utc"])
for lay in (L3, L4):
    print("layout", lay, "coupled pairs:",
          [(a, b) for a, b in itertools.combinations(lay, 2) if (a, b) in cpl])

def logical_2q(qc):
    return [(qc.find_bit(i.qubits[0]).index, qc.find_bit(i.qubits[1]).index, i.operation.name)
            for i in qc.data if i.operation.num_qubits == 2 and i.operation.name != "barrier"]

for name, qc, lay in (("teleport_deferred", C.teleport_deferred("+"), L3),
                      ("swap_deferred", C.swap_deferred("Z", "Z"), L4)):
    g = logical_2q(qc)
    print(name, "logical 2q gates", g,
          "non-adjacent:", [(a, b, n) for a, b, n in g if (lay[a], lay[b]) not in cpl])

# recorded values from the first-campaign jobs
for fn, kind, key in (("batchC_fidelities.json", "teleport", "state"),
                      ("batchD_swap_tomo.json", "swap_tomo", "b0")):
    d = json.load(open(os.path.join(RES, fn)))
    c = collections.Counter((r[key] if key == "state" else r["b0"] + r["b1"], r["depth"], r["n2q"])
                            for r in d["records"] if r["kind"] == kind)
    print("recorded", kind, sorted(c.items()))

be = FakeFez()
print("FakeFez: measure %.2f us, cz %.0f ns, sx %.0f ns" % (
    be.target["measure"][(147,)].duration * 1e6, be.target["cz"][(137, 147)].duration * 1e9,
    be.target["sx"][(147,)].duration * 1e9))
def n2q(t): return sum(t.count_ops().get(x, 0) for x in ("cz", "cx", "ecr"))
for seed in (1, 2, 3):
    pm3 = generate_preset_pass_manager(1, backend=be, initial_layout=L3, seed_transpiler=seed)
    pm4 = generate_preset_pass_manager(1, backend=be, initial_layout=L4, seed_transpiler=seed)
    row = []
    for st in C.STATES:
        a = pm3.run(C.teleport_deferred(st)); b = pm3.run(C.teleport_ff(st))
        row.append("%s def %d/%d ff %d/%d" % (st, n2q(a), a.depth(), n2q(b), b.depth()))
    print("seed", seed, "teleport (n2q/depth):", "; ".join(row))
    row = []
    for b0, b1 in (("X", "X"), ("Y", "Y"), ("Z", "Z")):
        a = pm4.run(C.swap_deferred(b0, b1)); b = pm4.run(C.swap_ff(b0, b1))
        row.append("%s%s def %d/%d ff %d/%d" % (b0, b1, n2q(a), a.depth(), n2q(b), b.depth()))
    print("seed", seed, "swap (n2q/depth):", "; ".join(row))
t = pm3.run(C.teleport_deferred("+"))
print("transpiled teleport_deferred('+'), final layout:", t.layout.final_index_layout())
print([(i.operation.name, [t.find_bit(q).index for q in i.qubits]) for i in t.data if i.operation.num_qubits >= 1 and i.operation.name in ("cz","measure","barrier")])
t = pm4.run(C.swap_deferred("Z", "Z"))
print("transpiled swap_deferred('Z','Z'), final layout:", t.layout.final_index_layout())
print([(i.operation.name, [t.find_bit(q).index for q in i.qubits]) for i in t.data if i.operation.num_qubits >= 1 and i.operation.name in ("cz","measure","barrier")])
# negative control: ff circuit with corrections removed must fail
qc = C.teleport_ff("+"); qc.data = [i for i in qc.data if i.operation.name != "if_else"]
print("negative control (ff, corrections removed) F(+) =", C.f_teleport(C.exact_out_distribution(qc)))
