"""Shared helpers for analyze_<group>.py: load job JSONs, import reanalysis functions.

load(group, args)  -> list of job payloads. args: explicit files, or --dry / --ideal to read
                      data/second_campaign/dryrun[/ideal]/<group>_job*.json; default data/second_campaign/<group>_job*.json.
reuse(file, names) -> functions defined in a reanalysis script that runs code at import time
                      (C6_attribution.py, C7_bootstrap.py): only the named top-level `def`s and the
                      module imports are executed, nothing else.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import ast, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = paths.CODE                     # code/ (was the revision folder)
DATA = paths.SECOND
REANA = os.path.join(paths.CODE, "reanalysis")
for p in (HERE, paths.CODE, REANA):
    if p not in sys.path:
        sys.path.insert(0, p)


def files_for(group, argv):
    files = [a for a in argv if a.endswith(".json")]
    if files:
        return files
    d = DATA
    if "--dry" in argv:
        d = os.path.join(DATA, "dryrun")
    if "--ideal" in argv:
        d = os.path.join(DATA, "dryrun", "ideal")
    return sorted(glob.glob(os.path.join(d, "%s_job*.json" % group)))


def load(group, argv=()):
    fs = files_for(group, list(argv))
    if not fs:
        raise SystemExit("no %s job files found" % group)
    jobs = []
    for f in fs:
        with open(f) as fh:
            d = json.load(fh)
        assert d["group"] == group or (group == "LINK" and d["group"] == "X3B"), f
        d["_file"] = os.path.relpath(os.path.abspath(f), paths.ARCHIVE).replace(os.sep, "/")  # archive-relative label
        jobs.append(d)
    return jobs


def reuse(fname, names):
    path = os.path.join(REANA, fname)
    tree = ast.parse(open(path, encoding="utf-8").read())
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) or
            (isinstance(n, ast.FunctionDef) and n.name in names)]
    ns = {"__name__": "reuse_" + fname}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    return {k: ns[k] for k in names}


def mean_sd(v):
    import numpy as np
    v = np.asarray([x for x in v if x is not None], float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))
