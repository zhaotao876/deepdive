"""Final benchmark: the two implementations, work-normalised.

The metric used here is the cost per species classification, because the
two implementations use different random streams and therefore perform
different amounts of work in any given wall-clock measurement.

The two implementations are:
  * numpy  -- the original pure-numpy `bd_simulator.simulate()`
  * numba  -- numba kernel with xoshiro256** generating the uniforms
              inline (statistically equivalent, not bit-for-bit identical)

Usage
-----
    python tests/bench_final.py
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


def run_counted(mode, vec, total_sp, seed=7):
    """Run the whole simulation and count the real work."""
    kw = dict(total_species=total_sp, root_r=[30., 100], seed=seed,
              vectorize=vec, p_mass_speciation=[0, 0.01],
              p_mass_extinction=[0, 0.00924])
    if mode == "numba":
        kw["use_numba"] = True
    else:
        # the numba path is the DEFAULT in this fork, so the numpy reference
        # must be requested explicitly
        kw["use_numba"] = False
    b = bd_simulator(**kw)

    calls = {"n": 0, "t": 0.0, "sp": 0}
    saved_sim = bd_simulator.simulate
    saved_impl = b._simulate_impl

    def make_counted(fn):
        def counted(self, *a, **k):
            t0 = time.perf_counter()
            out = fn(self, *a, **k)
            calls["t"] += time.perf_counter() - t0
            calls["n"] += 1
            calls["sp"] += len(out[0])
            return out
        return counted

    bd_simulator.simulate = make_counted(saved_sim)
    if saved_impl is not None:
        b._simulate_impl = make_counted(saved_impl)

    t = time.perf_counter()
    try:
        r = b.run_simulation()
    finally:
        bd_simulator.simulate = saved_sim
        b._simulate_impl = saved_impl
    wall = time.perf_counter() - t
    return wall, calls["t"], calls["n"], calls["sp"], r.shape[0]


def main():
    modes = ["numpy", "numba"]
    for vec in (True, False):
        for total_sp in ([1000, 5000], [5000, 20000], [50000, 100000]):
            print("  vec=%-5s total_sp=%s" % (vec, total_sp))
            base = None
            for mode in modes:
                reps = 3 if total_sp[1] <= 5000 else (2 if total_sp[1] <= 20000 else 1)
                best = None
                for _ in range(reps):
                    w, t, n, sp, nsp = run_counted(mode, vec, total_sp)
                    # normalise by the species produced per simulate() call
                    key = t / max(sp, 1)
                    if best is None or key < best[0]:
                        best = (key, w, t, n, sp, nsp)
                key, w, t, n, sp, nsp = best
                if base is None:
                    base = key
                print("     %-12s wall=%7.3f s | in-simulate=%7.3f s | calls=%4d | species=%7d | %8.1f us/species | %5.2fx"
                      % (mode, w, t, n, sp, key * 1e6, base / key))
            print()


if __name__ == "__main__":
    main()