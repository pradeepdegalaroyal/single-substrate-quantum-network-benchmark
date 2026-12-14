"""C5a -- throughput recomputed from stored job data (reviewer comment 5a).

Reads only the archived JSON files in data/first_campaign.
'usage' is the billed quantum seconds of the WHOLE job (integer, rounded by
IBM), not a per-circuit or per-shot time. A "rounds per second" figure is
therefore a job-average shot rate: total shots in the job / usage. It
includes the per-shot repetition delay, readout and reset, and any per-job
and per-circuit overhead (loading, compilation of the payload), on a shared
cloud device. It is not a source clock rate.

Run:  python -I C5_throughput.py
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = paths.FIRST


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def h(p):
    p = min(max(p, 1e-15), 1 - 1e-15)
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def serfling(n, k, eps):
    return math.sqrt((n + k) * (k + 1) * math.log(1 / eps) / (2 * k * k * n))


def ell(n, k, eb, ep, f=1.16, epe=1e-10, ec=1e-15, epa=1e-10):
    """Manuscript Eq. (finitekey) with the manuscript's epsilons."""
    up = min(ep + serfling(n, k, epe), 0.5)
    return (n * (1 - h(up)) - f * h(eb) * n - math.log2(2 / ec)
            - 2 * math.log2(1 / (2 * epa)))


print("=" * 78)
print("1. Job-average shot rate for every first-campaign batch (shots / billed usage)")
print("=" * 78)
rates = {}
for tag, name in (("A", "batchA_coherence.json"), ("B", "batchB_t5_dense.json"),
                  ("C", "batchC_fidelities.json"), ("D", "batchD_swap_tomo.json")):
    d = load(name)
    ncirc = len(d["records"])
    shots = sum(sum(r["counts"].values()) for r in d["records"])
    u = d["usage"]
    rates[tag] = shots / u
    lo, hi = shots / (u + 0.5), shots / (u - 0.5)  # usage is an integer
    print("  batch %s  job %s  %3d circ x %4d = %7d shots  usage %3d s  "
          "-> %6.1f shots/s  (usage rounding: %6.1f-%6.1f)  wall %.0f s"
          % (tag, d["job_id"], ncirc, d["shots"], shots, u, rates[tag], lo, hi,
             d["wall_s"]))
print("  -> 3825/s in the paper = batch C (GHZ/teleport fidelity job), "
      "3631/s = batch D (swap tomography + BBM92 job).")
print("  -> the BBM92 key data come from batch D, so 3631/s is the rate of the job"
      " that produced the key; the CKA data come from batch B.")

print("\n" + "=" * 78)
print("2. BBM92 rounds actually collected (batch D, kind == 'bbm92')")
print("=" * 78)
D = load("batchD_swap_tomo.json")
by = {}
for r in D["records"]:
    if r["kind"] != "bbm92":
        continue
    key = r["b0"] + r["b1"]
    c = by.setdefault(key, {"n": 0, "err": 0})
    for b, v in r["counts"].items():
        c["n"] += v
        c["err"] += v if b[0] != b[1] else 0
for k in sorted(by):
    print("  %s  rounds %6d  disagreement %.4f" % (k, by[k]["n"], by[k]["err"] / by[k]["n"]))
nZ, nX = by["ZZ"]["n"], by["XX"]["n"]
eb, ep = by["ZZ"]["err"] / nZ, by["XX"]["err"] / nX
nmis = by["ZX"]["n"] + by["XZ"]["n"]
L2 = math.floor(ell(nZ, nX, eb, ep))
print("  key block n = %d, test block k = %d, e_bit = %.4f, e_ph = %.4f -> ell = %d bits"
      % (nZ, nX, eb, ep, L2))

print("\n" + "=" * 78)
print("3. Secret bits per second of billed processor time")
print("=" * 78)
cases = (("key rounds only (paper)", nZ),
         ("key + test rounds (reviewer)", nZ + nX),
         ("all BBM92 rounds incl. mismatched-basis ZX/XZ", nZ + nX + nmis))
out = {"rates_shots_per_s": rates, "bbm92": {"n_key": nZ, "n_test": nX,
       "n_mismatch": nmis, "e_bit": eb, "e_ph": ep, "ell": L2}, "throughput": []}
for rate_tag in ("C", "D"):
    R = rates[rate_tag]
    for label, n in cases:
        t = n / R
        print("  rate %-1s %6.1f/s  %-48s %6d rounds  %5.2f s  -> %6.0f bit/s"
              % (rate_tag, R, label, n, t, L2 / t))
        out["throughput"].append({"rate_batch": rate_tag, "rate": R, "case": label,
                                  "rounds": n, "time_s": t, "bits_per_s": L2 / t})

print("\n" + "=" * 78)
print("4. Conference key (batch B, delay 0): bits per second of batch-B time")
print("=" * 78)
B = load("batchB_t5_dense.json")


def qz(counts, n):
    tot = sum(counts.values()); s = 0.0
    for k, v in counts.items():
        b = k.replace(" ", "")[-n:]
        s += v * sum(1 for c in b[1:] if c != b[0]) / (n - 1)
    return s / tot


def qx(counts, n):
    tot = sum(counts.values()); s = 0
    for k, v in counts.items():
        b = k.replace(" ", "")[-n:]
        s += v * (-1) ** (b.count("1") % 2)
    return (1 - s / tot) / 2


for N in (3, 4):
    rz = [r for r in B["records"] if r["N"] == N and r["delay_us"] == 0 and not r["dd"] and r["basis"] == "Z"]
    rx = [r for r in B["records"] if r["N"] == N and r["delay_us"] == 0 and not r["dd"] and r["basis"] == "X"]
    n = sum(sum(r["counts"].values()) for r in rz)
    k = sum(sum(r["counts"].values()) for r in rx)
    ebb = sum(qz(r["counts"], N) * sum(r["counts"].values()) for r in rz) / n
    epp = sum(qx(r["counts"], N) * sum(r["counts"].values()) for r in rx) / k
    Lc = math.floor(ell(n, k, ebb, epp))
    t = (n + k) / rates["B"]
    print("  N=%d  n=%d k=%d  e_bit=%.4f e_ph=%.4f  ell=%d bits  (n+k)/rate_B = %.2f s"
          "  -> %4.0f bit/s" % (N, n, k, ebb, epp, Lc, t, Lc / t))
    out["cka_N%d" % N] = {"n": n, "k": k, "ell": Lc, "time_s": t, "bits_per_s": Lc / t}

with open(os.path.join(paths.OUT_REANA, "C5_throughput_out.json"), "w") as f:
    json.dump(out, f, indent=1)
