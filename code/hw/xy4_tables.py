"""Tabulate the saved XY4 schedules (`xy4_schedule` in data/second_campaign/{MEM,GHZ}_job*.json).

Each entry was written at submission by archive_utils.xy4_schedule_report() from the ALAP-scheduled
ISA circuit and the backend target of that day. Circuits that differ only in the measurement basis
or the GHZ phase have the same idle schedule, so rows are grouped by
(job, nominal delay / configuration) and the table prints one row per qubit group.

    python code/hw/xy4_tables.py            (prints Markdown; reproduce_all.py does not need it)
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import glob, json, os, re


def rows_for(path):
    d = json.load(open(path))
    tag = os.path.basename(path)[:-5]
    out = {}
    for cid, e in sorted(d.get("xy4_schedule", {}).items()):
        if "dd" not in e:
            out.setdefault(("error", cid), e)
            continue
        m = re.match(r"MEM_bell_xy4_(\d+)_", cid) or re.match(r"GHZ_x6_(xy4\d+)_", cid)
        cfg = m.group(1) if m else cid
        for q, s in e["dd"].items():
            p = s["pulses"]
            sig = (cfg, q)
            if sig in out:
                continue
            out[sig] = dict(job=tag, cfg=cfg, qubit=q, example=cid, total=e["total_duration_ns"],
                            window=s["window_ns"], delay=s["delay_in_window_ns"], first=s["first_pulse_offset_ns"],
                            n=s["num_pulses"], seq=" ".join("X" if x["pulse"] == "x" else "Y" for x in p),
                            dur=sorted({round(x["duration_ns"], 1) for x in p}),
                            gap=sorted({round(x["gap_from_prev_end_ns"], 1) for x in p if x["gap_from_prev_end_ns"]}),
                            spacing=sorted({round(x["centre_spacing_ns"], 1) for x in p if x["centre_spacing_ns"]}),
                            starts=[round(x["start_ns"], 1) for x in p])
    return out


def main():
    print("| Job | Config | Qubit | Pulses | t_pulse (ns) | Window (ns) | Free delay (ns) | First pulse after window start (ns) | Gap between pulses (ns) | Centre spacing (ns) | Pulse starts (ns) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for g in ("MEM", "GHZ"):
        for f in sorted(glob.glob(os.path.join(paths.SECOND, "%s_job*.json" % g))):
            for k, r in rows_for(f).items():
                if k[0] == "error":
                    print("| %s | %s | error | %s |" % (os.path.basename(f), k[1], r)); continue
                print("| %s | %s | %s | %s | %s | %.0f | %.0f | %.0f | %s | %s | %s |" % (
                    r["job"], r["cfg"], r["qubit"], r["seq"], "/".join("%g" % x for x in r["dur"]), r["window"],
                    r["delay"], r["first"], "/".join("%g" % x for x in r["gap"]),
                    "/".join("%g" % x for x in r["spacing"]), ", ".join("%g" % x for x in r["starts"])))


if __name__ == "__main__":
    main()
