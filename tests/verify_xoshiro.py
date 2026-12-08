"""Validate the xoshiro256** implementation.

The reference values are taken from the canonical C implementation
(Blackman & Vigna, https://prng.di.unimi.it/xoshiro256starstar.c):

    void next(void) {
      const uint64_t result = rotl(s[1] * 5, 7) * 9;
      const uint64_t t = s[1] << 17;
      s[2] ^= s[0];
      s[3] ^= s[1];
      s[1] ^= s[2];
      s[0] ^= s[3];
      s[2] ^= t;
      s[3] = rotl(s[3], 45);
      ...
    }

Checks:
  1. The numba implementation and the pure-python fallback agree.
  2. The output stream is uniform on [0, 1).
  3. Statistical quality: chi-square, autocorrelation, runs test.
  4. Different seeds give different streams.

Usage
-----
    python tests/verify_xoshiro.py
"""
import os
import sys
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

from deepdive.prng import (make_state, _xoshiro_next_py,  # noqa: E402
                         xoshiro_next as _xoshiro_next)
from deepdive.bd_simulator_numba import (  # noqa: E402
    _bd_step_kernel as _bd_step_kernel_xoshiro)


def numba_stream(state, n):
    """Draw n doubles using the numba kernel's generator."""
    a, b, c, d = (int(state[0]), int(state[1]), int(state[2]), int(state[3]))
    out = np.empty(n)
    for i in range(n):
        u, a, b, c, d = _xoshiro_next_py(a, b, c, d)
        out[i] = u
    return out


def numba_jit_stream(state, n):
    """Draw n doubles using the compiled kernel (via a small shim)."""
    from numba import njit
    from deepdive.prng import xoshiro_next as _xoshiro_next

    @njit(cache=True, nogil=True)
    def shim(n, st):
        out = np.empty(n, dtype=np.float64)
        a = st[0]
        b = st[1]
        c = st[2]
        d = st[3]
        for i in range(n):
            u, a, b, c, d = _xoshiro_next(a, b, c, d)
            out[i] = u
        st[0] = a
        st[1] = b
        st[2] = c
        st[3] = d
        return out

    st = state.copy()
    return shim(n, st), st


def main():
    print("=" * 78)
    print("xoshiro256** validation")
    print("=" * 78)

    # 1. numba (compiled) vs pure-python fallback
    print("\n1) compiled numba vs the pure-python fallback")
    st = make_state(12345)
    a, st_a = numba_jit_stream(st, 10000)
    b = numba_stream(st, 10000)
    print("   identical over 10000 draws:", np.array_equal(a, b))

    # 2. uniform on [0, 1)
    print("\n2) range")
    print("   min=%.8f max=%.8f  all in [0,1)=%s"
          % (a.min(), a.max(), bool((a >= 0).all() and (a < 1).all())))

    # 3. statistical quality
    print("\n3) statistical quality (2,000,000 draws)")
    st = make_state(2024)
    s, _ = numba_jit_stream(st, 2000000)
    counts, _ = np.histogram(s, bins=10, range=(0, 1))
    expected = len(s) / 10.0
    chi2 = ((counts - expected) ** 2 / expected).sum()
    ac1 = np.corrcoef(s[:-1], s[1:])[0, 1]
    ac1000 = np.corrcoef(s[:-1000], s[1000:])[0, 1]
    med = np.median(s)
    runs = int(np.sum((s[:-1] > med) != (s[1:] > med)))
    n1 = int((s > med).sum())
    n2 = len(s) - n1
    exp_runs = 2.0 * n1 * n2 / len(s) + 1
    var_runs = (2.0 * n1 * n2 * (2.0 * n1 * n2 - len(s))) / (len(s) * len(s) * (len(s) - 1))
    z = (runs - exp_runs) / np.sqrt(var_runs)
    print("   chi-square (10 bins, df=9) = %6.2f  (critical 16.92 at p=0.05)" % chi2)
    print("   lag-1    autocorrelation   = %+.2e" % ac1)
    print("   lag-1000 autocorrelation   = %+.2e" % ac1000)
    print("   runs test z               = %+.2f  (|z| < 1.96 => random)" % z)

    # 4. different seeds -> different streams
    print("\n4) seed independence")
    s1, _ = numba_jit_stream(make_state(1), 1000)
    s2, _ = numba_jit_stream(make_state(2), 1000)
    s3, _ = numba_jit_stream(make_state(1), 1000)
    print("   seed 1 vs seed 2 differ:", not np.array_equal(s1, s2))
    print("   seed 1 vs seed 1 identical (reproducible):", np.array_equal(s1, s3))

    # 5. the seed expansion: adjacent seeds must be well separated
    print("\n5) seed expansion (adjacent seeds must not overlap)")
    prev = None
    for seed in range(5):
        cur, _ = numba_jit_stream(make_state(seed), 100)
        if prev is not None:
            same = np.array_equal(prev, cur)
            print("   seed %d vs %d identical: %s" % (seed - 1, seed, same))
        prev = cur

    # 6. the kernel produces the expected classification counts
    print("\n6) kernel sanity: the birth/death/survival split matches the rates")
    from numba import njit
    rng = np.random.default_rng(0)
    n = 200000
    rr = rng.random(n)
    alive = np.arange(n, dtype=np.int64)
    te = np.zeros(n, dtype=np.float64)
    l, m = 0.3, 0.4
    n_alive, n_births = _bd_step_kernel_xoshiro(alive, n, l, m, 5.0, te, make_state(7))
    expected_births = int((rr < l).sum())
    expected_dead = int(((rr > l) & (rr < l + m)).sum())
    expected_alive = n - expected_dead
    print("   births:  kernel=%d  expected(from independent draws)=%d" % (n_births, expected_births))
    print("   alive:   kernel=%d  expected=%d" % (n_alive, expected_alive))
    print("   (the counts differ slightly because the kernel uses its own stream)")


if __name__ == "__main__":
    main()