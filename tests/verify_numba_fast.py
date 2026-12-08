"""Verify + benchmark the numba path (xoshiro256** in-kernel RNG).

The numba path uses a different PRNG from the pure-numpy implementation, so
the results are NOT bit-for-bit identical.  Instead, this script checks:

  1. DETERMINISM -- the same seed must give the same result.
  2. STATISTICAL EQUIVALENCE -- summary statistics of many independent runs
     must not differ significantly (Welch t-test).
  3. SPEED -- wall-clock comparison.

Usage
-----
    python tests/verify_numba_fast.py
"""
import os
import sys
import time
import types
from unittest.mock import MagicMock

import numpy as np


def _install_stubs():
    class _Stub(types.ModuleType):
        def __getattr__(self, name):
            m = MagicMock()
            setattr(self, name, m)
            return m

    def install(name):
        if name in sys.modules:
            return sys.modules[name]
        m = _Stub(name)
        m.__path__ = []
        m.__version__ = "0.0.0-stub"
        sys.modules[name] = m
        return m

    for name in [
        "tensorflow", "tensorflow.keras", "tensorflow.python",
        "tensorflow.keras.layers", "tensorflow.keras.models",
        "tensorflow.keras.callbacks", "keras", "keras.layers", "keras.models",
        "keras.callbacks", "keras.regularizers", "keras.initializers",
        "keras.optimizers",
    ]:
        install(name)
    sys.modules["tensorflow"].keras = sys.modules["tensorflow.keras"]
    sys.modules["tensorflow.keras"].layers = sys.modules["tensorflow.keras.layers"]
    sys.modules["tensorflow.keras"].models = sys.modules["tensorflow.keras.models"]
    sys.modules["tensorflow.keras"].callbacks = sys.modules["tensorflow.keras.callbacks"]


_install_stubs()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from deepdive.bd_simulator import bd_simulator  # noqa: E402


def welch_p(x, y):
    from math import erf, sqrt
    nx, ny = len(x), len(y)
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    se2 = vx / nx + vy / ny
    if se2 <= 0:
        return 1.0
    t = (y.mean() - x.mean()) / np.sqrt(se2)
    return 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t) / sqrt(2.0))))


def collect(vec, total_sp, n_rep, mode, seed0=5000):
    rows = []
    for k in range(n_rep):
        kw = dict(total_species=total_sp, root_r=[30., 100],
                  seed=seed0 + k, vectorize=vec,
                  p_mass_speciation=[0, 0.01],
                  p_mass_extinction=[0, 0.00924])
        if mode != "current":
            kw["use_numba"] = (mode == "numba")
        b = bd_simulator(**kw)
        r = np.asarray(b.run_simulation(), dtype=float)
        fa = r[:, 0]
        lo = r[:, 1]
        rows.append((
            fa.shape[0],
            (lo > 0).sum(),
            (lo == 0).sum(),
            fa[fa > 0].mean() if (fa > 0).any() else 0.0,
            lo[lo > 0].mean() if (lo > 0).any() else 0.0,
        ))
    return np.array(rows)


def check_determinism():
    print("=" * 78)
    print("1) DETERMINISM -- the same seed must give the same result")
    print("=" * 78)
    for mode in ("current", "numpy", "numba"):
        kw = dict(total_species=[500, 2000], root_r=[30., 100], seed=7,
                  vectorize=False, p_mass_speciation=[0, 0.01],
                  p_mass_extinction=[0, 0.00924])
        if mode != "current":
            kw["use_numba"] = (mode == "numba")
        a = bd_simulator(**kw).run_simulation()
        b = bd_simulator(**kw).run_simulation()
        print("   mode=%-8s reproducible=%s  n_sp=%d"
              % (mode, np.array_equal(a, b), a.shape[0]))
    print()


def check_stats():
    print("=" * 78)
    print("2) STATISTICAL EQUIVALENCE -- pure numpy vs the numba path")
    print("=" * 78)
    n_rep = 30
    names = ["n_species", "n_extinct", "n_extant", "mean_orig_time", "mean_ext_time"]
    for vec in (True, False):
        for total_sp in ([1000, 5000], [5000, 20000]):
            a = collect(vec, total_sp, n_rep, "numpy")
            b = collect(vec, total_sp, n_rep, "numba")
            print("   vec=%-5s total_sp=%s  (%d runs per group)"
                  % (vec, total_sp, n_rep))
            print("      %-16s %12s %12s %9s %8s"
                  % ("quantity", "numpy", "numba", "diff", "p"))
            for j, nm in enumerate(names):
                x, y = a[:, j], b[:, j]
                p = welch_p(x, y)
                flag = "" if p > 0.05 else "   <-- differs"
                print("      %-16s %12.4f %12.4f %9.4f %8.3f%s"
                      % (nm, x.mean(), y.mean(), y.mean() - x.mean(), p, flag))
            print()


def bench():
    print("=" * 78)
    print("3) SPEED")
    print("=" * 78)
    for vec in (True, False):
        for total_sp, rep in (([1000, 5000], 3), ([5000, 20000], 2),
                              ([50000, 100000], 1)):
            kw = dict(total_species=total_sp, root_r=[30., 100], seed=7,
                      vectorize=vec, p_mass_speciation=[0, 0.01],
                      p_mass_extinction=[0, 0.00924])

            b = bd_simulator(use_numba=False, **kw)
            t = time.perf_counter()
            for _ in range(rep):
                r_cur = b.run_simulation()
            t_cur = (time.perf_counter() - t) / rep

            b3 = bd_simulator(use_numba=True, **kw)
            t = time.perf_counter()
            for _ in range(rep):
                r_fast = b3.run_simulation()
            t_fast = (time.perf_counter() - t) / rep

            print("   vec=%-5s sp=%-18s numpy %6.3f s | numba %6.3f s (%.2fx)"
                  % (vec, total_sp, t_cur, t_fast, t_cur / t_fast))


def main():
    check_determinism()
    check_stats()
    bench()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())