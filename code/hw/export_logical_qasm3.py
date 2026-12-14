"""Write logical.qasm3 next to every data/second_campaign/circuits/<GROUP>_job<k>/logical.qpy.

The campaign saved logical.qpy, transpiled.qpy and transpiled.qasm3 for every job. This script adds
the OpenQASM 3 text of the logical (pre-transpilation) circuits, read from the archived QPY file.
It needs qiskit only (offline).      python code/hw/export_logical_qasm3.py
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import glob, os

from qiskit import qasm3, qpy


def main():
    n = 0
    for d in sorted(glob.glob(os.path.join(paths.SECOND, "circuits", "*"))):
        src = os.path.join(d, "logical.qpy")
        if not os.path.exists(src):
            continue
        with open(src, "rb") as f:
            circs = qpy.load(f)
        with open(os.path.join(d, "logical.qasm3"), "w", encoding="utf-8", newline="\n") as f:
            for i, c in enumerate(circs):
                f.write("// ---- circuit %d : %s\n" % (i, c.name))
                f.write(qasm3.dumps(c) + "\n")
        n += len(circs)
        print("%-12s %4d logical circuits -> logical.qasm3" % (os.path.basename(d), len(circs)))
    print("total", n)


if __name__ == "__main__":
    main()
