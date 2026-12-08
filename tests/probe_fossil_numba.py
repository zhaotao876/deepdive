"""Critical feasibility probes for a numba `draw_fossils`.

The three questions that decide the design:

  A. How much of `fossil_simulator.run_simulation()` is `draw_fossils`?
     (i.e. what is the total prize?)

  B. Are numpy's vectorised `np.exp` / `np.log` bit-for-bit equal to the
     scalar `math.exp` / `math.log` that numba would use?
     -> decides whether the deterministic part can be numba'd bit-exactly.

  C. How many uniforms does numpy's `binomial` consume, and is it
     reproducible?
     -> decides whether the random part can be reproduced bit-exactly.

Usage
-----
    python tests/probe_fossil_numba.py
"""
import os
import sys
import types
import time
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

    for name in ["tensorflow", "tensorflow.keras", "tensorflow.python",
                 "tensorflow.keras.layers", "tensorflow.keras.models",
                 "tensorflow.keras.callbacks", "keras", "keras.layers",
                 "keras.models", "keras.callbacks", "keras.regularizers",
                 "keras.initializers", "keras.optimizers"]:
        install(name)
    sys.modules["tensorflow"].keras = sys.modules["tensorflow.keras"]
    sys.modules["tensorflow.keras"].layers = sys.modules["tensorflow.keras.layers"]
    sys.modules["tensorflow.keras"].models = sys.modules["tensorflow.keras.models"]
    sys.modules["tensorflow.keras"].callbacks = sys.modules["tensorflow.keras.callbacks"]


_install_stubs()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from deepdive.fossil_simulator import fossil_simulator  # noqa: E402


def probe_A():
    print("=" * 88)
    print("A.  where does fossil_simulator.run_simulation() spend its time?")
    print("=" * 88)
    from deepdive.bd_simulator import bd_simulator

    for n_sp, n_a, n_b in ((5000, 10, 20), (20000, 10, 20)):
        # use_numba=False: this probe measures where the PURE-NUMPY
        # implementation spends its time (the numba path is the DEFAULT in
        # this fork, and it would bypass the sub-steps being instrumented).
        fs = fossil_simulator(n_areas=n_a, n_bins=n_b, seed=7,
                              use_numba=False)
        # produce a realistic sp_x from the actual birth-death simulator
        bd = bd_simulator(total_species=[n_sp // 2, n_sp], root_r=[30., 100],
                          seed=7, p_mass_speciation=[0, 0.01],
                          p_mass_extinction=[0, 0.00924], vectorize=True,
                          use_numba=False)
        sp_x = bd.run_simulation()

        # instrument the sub-steps
        timings = {}
        orig_draw = fs.draw_fossils
        orig_geo = fs.simulate_geo_ranges

        def timed(name, fn):
            def wrapper(*a, **k):
                t = time.perf_counter()
                r = fn(*a, **k)
                timings[name] = timings.get(name, 0.0) + (time.perf_counter() - t)
                return r
            return wrapper

        fs.draw_fossils = timed("draw_fossils", orig_draw)
        fs.simulate_geo_ranges = timed("simulate_geo_ranges", orig_geo)

        t0 = time.perf_counter()
        fs.run_simulation(sp_x, min_age=0, max_age=100)
        total = time.perf_counter() - t0

        print("  n_sp=%-6d A=%-3d T=%-3d  total %6.3f s" % (n_sp, n_a, n_b, total))
        for k in sorted(timings, key=lambda x: timings[x], reverse=True):
            print("      %-26s %7.3f s  (%4.1f%%)"
                  % (k, timings[k], timings[k] / total * 100))
        other = total - sum(timings.values())
        print("      %-26s %7.3f s  (%4.1f%%)" % ("(everything else)", other, other / total * 100))
        print()


def probe_B():
    print("=" * 88)
    print("B.  is numpy's vectorised exp/log bit-identical to the scalar libm?")
    print("=" * 88)
    try:
        from numba import njit
    except ImportError:
        print("   (numba not available)")
        return

    @njit(cache=True)
    def exp_scalar(x, out):
        for i in range(x.shape[0]):
            out[i] = math_exp(x[i])

    import math
    globals()["math_exp"] = math.exp

    rs = np.random.default_rng(0)
    for name, npy_fn, mth in (("exp", np.exp, math.exp), ("log", np.log, math.log)):
        x = rs.random(100000) * 10.0
        ref = npy_fn(x)
        out = np.empty_like(x)
        # numba's math.exp / math.log
        try:
            exec("@njit(cache=True)\ndef _f(x, out):\n"
                 "    for i in range(x.shape[0]):\n"
                 "        out[i] = %s(x[i])\n" % mth.__name__, globals())
            _f(x, out)
            n_diff = int(np.count_nonzero(ref != out))
            max_ulp = np.max(np.abs(ref - out) / np.maximum(np.abs(ref), 1e-300))
            print("   %s: %d / %d differ from numpy   max rel diff = %.3e"
                  % (name, n_diff, len(x), max_ulp))
        except Exception as e:
            print("   %s: numba scalar failed: %s" % (name, e))
    print()


def probe_C():
    print("=" * 88)
    print("C.  how many uniforms does numpy's binomial consume per element?")
    print("=" * 88)
    # If binomial consumes exactly k uniforms per element, then the stream
    # after binomial(...) equals the stream after k * N uniforms.
    for n, p in ((1, 0.3), (1, 0.9), (10, 0.3), (100, 0.3), (1000, 0.5)):
        N = 1000
        r1 = np.random.default_rng(12345)
        r1.binomial(n, p, N)
        after_binom = r1.random(5)

        found = None
        for k in (1, 2, 3, 4, 5):
            r2 = np.random.default_rng(12345)
            r2.random(k * N)
            if np.array_equal(r2.random(5), after_binom):
                found = k
                break
        if found:
            print("   binomial(n=%-5d p=%.1f): consumes EXACTLY %d uniform(s) per element"
                  % (n, p, found))
        else:
            # data dependent?
            r3 = np.random.default_rng(999)
            r3.binomial(n, p, N)
            r4 = np.random.default_rng(999)
            r4.random(N)
            print("   binomial(n=%-5d p=%.1f): NOT a fixed number of uniforms "
                  "(data dependent)" % (n, p))
    print()


def main():
    probe_A()
    probe_B()
    probe_C()


if __name__ == "__main__":
    main()