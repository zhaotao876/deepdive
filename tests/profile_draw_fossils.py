"""Profile `draw_fossils` to find where the time actually goes.

The function has three random draws and several deterministic reductions:

  1. `rs.binomial(number_of_localities, 1 - p_no_fossil)`   (a, t)      -- small
  2. pass 1: `rs.binomial(1, mul, (s, a, t))`                 (s, a, t)  -- MASK
  3. pass 2: `rs.binomial(n_loc * mask, p)`                   (s, a, t)  -- COUNTS

plus the deterministic work:
  * `frac_chunks()`  : einsum('sa, st -> sat')
  * `p_3d_chunks()`  : einsum('s, sat -> sat') with an exp()
  * `log_no_fossil_chunks()` + `_accumulate_reduce`

Note that `p_3d_chunks()` is a GENERATOR that is consumed TWICE (once for
the log product, once for pass 2), so all of the deterministic work is
performed twice.

Usage
-----
    python tests/profile_draw_fossils.py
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

from deepdive.fossil_simulator import fossil_simulator  # noqa: E402
from deepdive.feature_extraction import _accumulate_reduce  # noqa: E402


def profile(n_species, n_areas, n_bins, chunk=None):
    print("=" * 88)
    print("n_species=%d  n_areas=%d  n_bins=%d" % (n_species, n_areas, n_bins))
    print("=" * 88)

    # use_numba=False: this profile measures the PURE-NUMPY draw_fossils()
    # (the numba path is the DEFAULT in this fork and would bypass the code
    # being profiled).
    fs = fossil_simulator(n_areas=n_areas, n_bins=n_bins, seed=7,
                          use_numba=False)
    rs = fs._rs

    geo_table = rs.random((n_species, n_areas))
    spa = rs.random((n_species, n_bins))
    rate = rs.random(n_species) * 0.5
    n_loc = np.full((n_areas, n_bins), 100, dtype=np.int64)
    chunk = chunk or min(25000, n_species)

    n_elem = n_species * n_areas * n_bins
    print("  total elements = %d (%.1f MiB for a float64 (s,a,t) array)"
          % (n_elem, n_elem * 8 / 1024 / 1024))
    print()

    timings = {}

    # ---- 1. the mask draw (pass 1) -------------------------------------
    t = time.perf_counter()
    mask = np.empty((n_species, n_areas, n_bins), dtype=np.int8)
    for lo in range(0, n_species, chunk):
        hi = min(lo + chunk, n_species)
        mask[lo:hi] = rs.binomial(1, 0.3, (hi - lo, n_areas, n_bins))
    timings["1. mask draw (binomial n=1)"] = time.perf_counter() - t

    # ---- 2. the p_3d computation (done TWICE in the real code) ----------
    def p_3d_chunks():
        lo = 0
        for lo_ in range(0, n_species, chunk):
            hi = min(lo_ + chunk, n_species)
            f = np.einsum('sa, st -> sat', geo_table[lo_:hi], spa[lo_:hi])
            p = np.einsum('s, sat -> sat', (1 - np.exp(-rate[lo_:hi])), f)
            lo = hi
            yield p

    t = time.perf_counter()
    acc = None
    for p in p_3d_chunks():
        pnf = 1 - p
        pnf[pnf == 0] += 1e-10
        lg = np.log(pnf)
        if acc is None:
            acc = np.zeros((n_areas, n_bins))
        buf = np.empty((lg.shape[0] + 1, n_areas, n_bins))
        buf[0] = acc
        buf[1:] = lg
        np.add.accumulate(buf, axis=0, out=buf)
        acc = buf[-1].copy()
    timings["2. p_3d + log (ONE pass)"] = time.perf_counter() - t

    # ---- 3. the counts draw (pass 2) -----------------------------------
    t = time.perf_counter()
    fossils = np.empty((n_species, n_areas, n_bins), dtype=np.int64)
    lo = 0
    for p in p_3d_chunks():
        hi = lo + p.shape[0]
        fossils[lo:hi] = rs.binomial(n_loc[None, :, :] * mask[lo:hi], p)
        lo = hi
    timings["3. counts draw (binomial n>1) + p_3d"] = time.perf_counter() - t

    # ---- 4. the small binomial (a,t) ----------------------------------
    t = time.perf_counter()
    p_no_fossil = np.exp(acc)
    e = rs.binomial(n_loc, 1 - p_no_fossil)
    timings["4. small binomial (a,t)"] = time.perf_counter() - t

    # ---- 5. how much is pure numpy's binomial? ------------------------
    t = time.perf_counter()
    _ = rs.binomial(1, 0.3, (n_species, n_areas, n_bins))
    t_mask = time.perf_counter() - t
    timings["5. [ref] binomial(1,p) alone, full size"] = t_mask

    t = time.perf_counter()
    _ = rs.binomial(np.full((n_species, n_areas, n_bins), 100), 0.3)
    t_cnt = time.perf_counter() - t
    timings["6. [ref] binomial(n=100,p) alone, full size"] = t_cnt

    for k in sorted(timings, key=lambda x: timings[x], reverse=True):
        print("  %-46s %8.3f s" % (k, timings[k]))
    print()
    return timings


def main():
    profile(2000, 10, 20)
    profile(20000, 10, 20)


if __name__ == "__main__":
    main()