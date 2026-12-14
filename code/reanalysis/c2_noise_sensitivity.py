"""C2d sensitivity: scale every CZ error by k (the manuscript's 'effective gate error' idea)
until the deferred model reproduces the measured fidelity, then recompute F_ff - F_def."""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
import c2_noise_model as M, circuits_c2 as C
base = M.cz_r
def set_k(k): M.cz_r = lambda a, b: k * base(a, b)
def Ftel(ff, tw=0.0): return np.mean([M.tel(s, ff, tw) for s in C.STATES])
for label, f_def, target in (("teleport", lambda: Ftel(False), 0.9515),
                             ("swap", lambda: M.swap_F(False), 0.8702)):
    def g(k): set_k(k); return f_def() - target
    k = brentq(g, 1.0, 40.0, xtol=1e-3); set_k(k); Fd = f_def()
    print("%s: k = %.2f reproduces measured deferred F = %.4f" % (label, k, Fd))
    for tw in (0.0, 1.0e-6, 2.16e-6, 4e-6):
        Ff = Ftel(True, tw) if label == "teleport" else M.swap_F(True, tw)
        print("   ff t_wait %.2f us  F = %.4f  F_ff - F_def = %+.4f" % (tw * 1e6, Ff, Ff - Fd))
    set_k(1.0)
