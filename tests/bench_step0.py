"""Focused benchmark: original vs optimised bd_simulator.simulate().

Separates the two branches (vectorize=True / vectorize=False) and profiles
where the extra time goes in the scalar branch.

Usage
-----
    python tests/bench_step0.py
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

sys.path.insert(0, os.path.join(ROOT, "tests"))
from verify_step0 import orig_simulate  # noqa: E402


def bench(label, vec, total_sp, seed=7, repeat=1):
    kw = dict(total_species=total_sp, root_r=[30., 100], seed=seed,
              vectorize=vec, p_mass_speciation=[0, 0.01],
              p_mass_extinction=[0, 0.00924])

    # use_numba=False: this benchmark compares the numpy `simulate()` against
    # the original implementation, and the numba path is the DEFAULT in this
    # fork (run_simulation() would dispatch to the kernel and ignore the
    # patched `simulate`).
    b_new = bd_simulator(use_numba=False, **kw)
    b_old = bd_simulator(use_numba=False, **kw)

    t = time.perf_counter()
    for _ in range(repeat):
        r_new = b_new.run_simulation()
    t_new = (time.perf_counter() - t) / repeat

    saved = bd_simulator.simulate
    bd_simulator.simulate = orig_simulate
    t = time.perf_counter()
    try:
        for _ in range(repeat):
            r_old = b_old.run_simulation()
    finally:
        bd_simulator.simulate = saved
    t_old = (time.perf_counter() - t) / repeat

    ok = np.array_equal(r_new, r_old)
    print("  %-34s original %7.3f s | optimised %7.3f s | %5.2fx | identical=%s | n_sp=%d"
          % (label, t_old, t_new, (t_old / t_new) if t_new else 0, ok, r_new.shape[0]))
    return t_old, t_new


def main():
    print("=" * 96)
    print("bd_simulator.simulate() -- original vs optimised")
    print("=" * 96)

    print("\n[vectorize=True]  (the mask-based branch)")
    bench("total_sp=[1000,5000]", True, [1000, 5000], repeat=3)
    bench("total_sp=[5000,20000]", True, [5000, 20000], repeat=2)
    bench("total_sp=[50000,100000]", True, [50000, 100000], repeat=1)

    print("\n[vectorize=False]  (the scalar Python-loop branch)")
    bench("total_sp=[1000,5000]", False, [1000, 5000], repeat=3)
    bench("total_sp=[5000,20000]", False, [5000, 20000], repeat=2)
    bench("total_sp=[50000,100000]", False, [50000, 100000], repeat=1)

    # --- where does the scalar branch spend its time?
    print("\n" + "=" * 96)
    print("profile of the optimised scalar branch")
    print("=" * 96)
    import cProfile
    import io
    import pstats

    kw = dict(total_species=[5000, 20000], root_r=[30., 100], seed=7,
              vectorize=False, p_mass_speciation=[0, 0.01],
              p_mass_extinction=[0, 0.00924])
    b = bd_simulator(use_numba=False, **kw)
    pr = cProfile.Profile()
    pr.enable()
    b.run_simulation()
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(12)
    print(s.getvalue())


if __name__ == "__main__":
    main()
