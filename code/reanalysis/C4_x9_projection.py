# -*- coding: utf-8 -*-
"""C4: projected key lengths for the proposed X9 randomised-basis runs.

Uses the first-campaign delay-0 error rates (C4_finite_key.py) and asks how many
rounds each protocol needs. PROJECTION ONLY, stationary i.i.d. noise assumed;
any extra idle error from mid-circuit measurement latency is NOT modelled.
"""
import os as _os, sys as _sys  # archive-relative paths (code/paths.py)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _os.pardir))
import paths  # noqa: E402
import math, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import C4_finite_key as F

EPS_SEC, EPS_COR = 1e-10, 1e-15
f = 1.16
QZ2, QX2 = 199 / 12288, 276 / 12288                  # BBM92, batch D
CKA = {3: (0.0444, [0.0229, 0.0446]),               # all four delay-0 copies
       4: (0.0685, [0.0201, 0.0277, 0.0332])}

print("BBM92, two independent ancilla bases with bias p_Z (T12 Supp. Thm 2)")
for M in (16384, 24576, 32768, 65536):
    best = None
    for pz in np.arange(0.5, 0.96, 0.02):
        n = int(M * pz * pz); k = int(M * (1 - pz) ** 2)
        l, _ = F.ell_T12_thm(n, k, QX2, f * n * F.h(QZ2), EPS_SEC, EPS_COR)
        if best is None or l > best[0]:
            best = (l, pz, n, k)
    print("  M = %6d shots: best p_Z = %.2f, n = %d, k = %d, l = %d bits (%.3f bits/shot)"
          % (M, best[1], best[2], best[3], best[0], best[0] / M))

print("\nCKA, one shared ancilla basis bit with bias p_Z")
for N, (QX, QAB) in CKA.items():
    for M in (16384, 32768, 65536, 131072, 262144, 524288, 1048576):
        bc = None
        for pz in np.arange(0.5, 0.96, 0.02):
            n = int(M * pz); mx = M - n
            l, _ = F.ell_G18_practical(N, n, mx, QX, QAB, EPS_SEC + EPS_COR, EPS_COR)
            if bc is None or l > bc[0]:
                bc = (l, pz, n, mx)
        # strict G18 Thm 3: L rounds, m X rounds, m Z rounds sacrificed, n = L - 2m
        bs = None
        for frac in np.arange(0.02, 0.34, 0.02):
            m = int(M * frac); n = M - 2 * m
            l, _ = F.ell_G18(N, n, m, m, QX, QAB, EPS_SEC + EPS_COR, EPS_COR)
            if bs is None or l > bs[0]:
                bs = (l, m, n)
        print("  N = %d, M = %7d: practical-code l = %6d (p_Z %.2f) | G18 Thm 3 strict l = %7d (m = %d)"
              % (N, M, bc[0], bc[1], bs[0], bs[1]))

print("\nCKA, net of the pre-shared basis-marking key L*h(p_X) that G18 Sec. 3 subtracts")
for N, (QX, QAB) in CKA.items():
    for M in (32768, 131072, 1048576):
        bc = None
        for px in np.concatenate([np.arange(0.005, 0.05, 0.005), np.arange(0.05, 0.5, 0.01)]):
            n = int(M * (1 - px)); mx = M - n
            l, _ = F.ell_G18_practical(N, n, mx, QX, QAB, EPS_SEC + EPS_COR, EPS_COR)
            net = l - M * F.h(px)
            if bc is None or net > bc[0]:
                bc = (net, px, l)
        print("  N = %d, M = %7d: best p_X = %.3f, gross l = %d, net l - L h(p_X) = %d"
              % (N, M, bc[1], bc[2], math.floor(bc[0])))
