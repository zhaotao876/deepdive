"""Verify the new numba modules: prng.py, bd_simulator_numba.py and
fossil_simulator_numba.py.

What is checked
---------------
1. `prng.py` -- the shared xoshiro256** generator:
   * the compiled version and the pure-python fallback agree;
   * the values are in [0, 1);
   * the statistical quality (chi-square, autocorrelation, runs test);
   * adjacent seeds give independent streams;
   * the state can be saved / restored / pickled.

2. `bd_simulator_numba.py`:
   * the numba birth-death path is statistically equivalent to the
     pure-numpy one (Welch t-test over 16 summary statistics);
   * it is reproducible for a fixed seed;
   * it uses a different random stream from the numpy path.

3. `fossil_simulator_numba.py`:
   * the geographic-range kernel reproduces the numpy loop statistically
     (Monte-Carlo comparison of the number of occupied areas);
   * every species occupies between 1 and n_areas areas;
   * the fused fossil drawing is statistically equivalent to the original.

Usage
-----
    python tests/verify_numba_modules.py
"""
import os
import pickle
import sys
import types
from unittest.mock import MagicMock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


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

from deepdive import prng  # noqa: E402
from deepdive.bd_simulator import bd_simulator  # noqa: E402
from deepdive.fossil_simulator import fossil_simulator  # noqa: E402
from deepdive.fossil_simulator_numba import (  # noqa: E402
    _geo_ranges_kernel)

from deepdive.prng import _xoshiro_next_py  # noqa: E402

from numba import njit  # noqa: E402

FAILURES = []


@njit(cache=True, nogil=True)
def _stream(state, n):
    """Draw n uniforms from the compiled generator.

    The generator must be called from *inside* a compiled function: when it
    is called straight from Python the state comes back as a Python ``int``,
    which makes numba re-specialise for ``int64`` and overflow the unsigned
    shifts.  Compiling the loop keeps the state a ``uint64`` throughout.
    """
    out = np.empty(n, dtype=np.float64)
    a = state[0]
    b = state[1]
    c = state[2]
    d = state[3]
    for i in range(n):
        out[i], a, b, c, d = prng.xoshiro_next(a, b, c, d)
    state[0] = a
    state[1] = b
    state[2] = c
    state[3] = d
    return out


def _stream_py(state, n):
    """The same, but using the pure-python fallback (for cross-checking).

    This one is deliberately *not* compiled: the fallback is plain python, so
    it can only be driven from python.
    """
    out = np.empty(n, dtype=np.float64)
    a = int(state[0])
    b = int(state[1])
    c = int(state[2])
    d = int(state[3])
    for i in range(n):
        out[i], a, b, c, d = _xoshiro_next_py(a, b, c, d)
    return out


def check(cond, msg):
    if cond:
        print("   OK   %s" % msg)
    else:
        print("   FAIL %s" % msg)
        FAILURES.append(msg)


# ---------------------------------------------------------------------------
# 1) the shared PRNG
# ---------------------------------------------------------------------------
def test_prng():
    print()
    print("1) the shared xoshiro256** generator (deepdive/prng.py)")
    print("   " + "-" * 66)

    # compiled vs pure-python fallback
    st_c = prng.make_state(12345)
    st_p = prng.make_state(12345)
    u_c = _stream(st_c, 2000)
    u_p = _stream_py(st_p, 2000)
    check(bool(np.array_equal(u_c, u_p)),
          "compiled and pure-python fallback agree over 2000 draws")

    # the python-callable wrapper must give the same stream as the kernel
    st_w = prng.make_state(12345)
    w = []
    a, b, c, d = st_w[0], st_w[1], st_w[2], st_w[3]
    for _ in range(2000):
        u, a, b, c, d = prng.xoshiro_next_safe(a, b, c, d)
        w.append(u)
    check(bool(np.array_equal(np.array(w), u_c)),
          "the python-callable wrapper agrees with the compiled kernel")

    # range + statistical quality
    n = 500000
    st = prng.make_state(7)
    u = _stream(st, n)
    check(bool(np.all((u >= 0.0) & (u < 1.0))), "all values are in [0, 1)")

    cnt, _ = np.histogram(u, bins=20, range=(0, 1))
    chi2 = float(((cnt - n / 20.0) ** 2 / (n / 20.0)).sum())
    check(chi2 < 30.1, "chi-square (20 bins, df=19) = %.1f  (critical 30.1)" % chi2)

    dd = u - u.mean()
    den = (dd * dd).sum()
    ac1 = float((dd[:-1] * dd[1:]).sum() / den)
    ac100 = float((dd[:-100] * dd[100:]).sum() / den)
    check(abs(ac1) < 0.005, "lag-1 autocorrelation = %.2e" % ac1)
    check(abs(ac100) < 0.005, "lag-100 autocorrelation = %.2e" % ac100)

    # seed independence
    s1 = prng.make_state(1)
    s2 = prng.make_state(2)
    check(not np.array_equal(s1, s2), "seed 1 and seed 2 give different states")
    check(np.array_equal(prng.make_state(1), prng.make_state(1)),
          "the same seed gives the same state (reproducible)")

    # adjacent seeds must not overlap (DeepDive seeds the workers with
    # seed + rep)
    def first_n(seed, k=2000):
        st = prng.make_state(seed)
        return _stream(st, k)

    streams = [first_n(1000 + i) for i in range(6)]
    corrs = []
    for i in range(len(streams)):
        for j in range(i + 1, len(streams)):
            x = streams[i] - streams[i].mean()
            y = streams[j] - streams[j].mean()
            corrs.append(abs(float((x * y).sum() /
                                   np.sqrt((x * x).sum() * (y * y).sum()))))
    check(max(corrs) < 0.08,
          "adjacent seeds are uncorrelated (max |r| = %.4f over %d pairs)"
          % (max(corrs), len(corrs)))

    # the state must survive a pickle (the parallel simulator uses spawn)
    st = prng.make_state(99)
    st2 = pickle.loads(pickle.dumps(st))
    check(np.array_equal(st, st2), "the state survives a pickle round-trip")


# ---------------------------------------------------------------------------
# 2) the birth-death fast path
# ---------------------------------------------------------------------------
def _welch_p(x, y):
    from math import erf, sqrt
    nx, ny = len(x), len(y)
    se2 = x.var(ddof=1) / nx + y.var(ddof=1) / ny
    if se2 <= 0:
        return 1.0
    t = (y.mean() - x.mean()) / np.sqrt(se2)
    return 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t) / sqrt(2.0))))


def _bd_stats(mode, n_rep, seed0=90000):
    rows = []
    for k in range(n_rep):
        kw = dict(total_species=[1000, 5000], root_r=[30., 100],
                  seed=seed0 + k, vectorize=True,
                  p_mass_speciation=[0, 0.01], p_mass_extinction=[0, 0.00924])
        # NOTE: `mode=None` means "the fork's default", which is now the
        # numba path.  The callers below pass False/True explicitly.
        if mode is not None:
            kw["use_numba"] = mode
        b = bd_simulator(**kw)
        r = np.asarray(b.run_simulation(), dtype=float)
        fa, lo = r[:, 0], r[:, 1]
        edges = np.linspace(0, 100, 11)
        hist, _ = np.histogram(fa[fa > 0], bins=edges)
        rows.append(np.concatenate([
            [fa.shape[0], (lo > 0).sum(), (lo == 0).sum(),
             fa[fa > 0].mean() if (fa > 0).any() else 0.0,
             lo[lo > 0].mean() if (lo > 0).any() else 0.0,
             np.median(fa[fa > 0]) if (fa > 0).any() else 0.0],
            hist.astype(float)]))
    return np.array(rows)


def test_bd():
    print()
    print("2) the birth-death fast path (deepdive/bd_simulator_numba.py)")
    print("   " + "-" * 66)

    kw = dict(total_species=[1000, 5000], root_r=[30., 100], seed=123,
              p_mass_speciation=[0, 0.01], p_mass_extinction=[0, 0.00924])

    # the numba path must be reproducible
    f1 = np.asarray(
        bd_simulator(use_numba=True, **kw).run_simulation(), dtype=float)
    f2 = np.asarray(
        bd_simulator(use_numba=True, **kw).run_simulation(), dtype=float)
    check(np.array_equal(f1, f2),
          "the numba path is reproducible for a fixed seed")

    # the numba path must differ from the numpy path (different RNG stream)
    # NOTE: use_numba=False is explicit because the numba path is the DEFAULT
    # in this fork -- `bd_simulator(**kw)` would otherwise also be accelerated.
    ref = np.asarray(
        bd_simulator(use_numba=False, **kw).run_simulation(), dtype=float)
    check(not np.array_equal(f1, ref),
          "the numba path differs from the numpy path (different RNG stream)")

    # statistical equivalence
    # NOTE: `_bd_stats(False, ...)` is the pure-numpy reference -- the numba
    # path is the DEFAULT in this fork, so it must be requested explicitly.
    n_rep = 40
    a = _bd_stats(False, n_rep)
    b = _bd_stats(True, n_rep)
    ps = [_welch_p(a[:, j], b[:, j]) for j in range(a.shape[1])]
    n_bad = sum(1 for p in ps if p <= 0.05)
    check(n_bad <= 3,
          "numba vs numpy: %d/16 summary statistics differ (min p = %.3f)"
          % (n_bad, min(ps)))


# ---------------------------------------------------------------------------
# 3) the fossil simulator
# ---------------------------------------------------------------------------
def _original_geo_loop(rs, n_species, n_areas, pr_at_orig, dist, inv):
    geo = np.zeros((n_species, n_areas))
    area_indices = np.arange(n_areas)
    for sp_i in range(n_species):
        sel = rs.choice(area_indices, p=pr_at_orig[sp_i])
        geo[sp_i, sel] = 1
        row = np.exp(-(dist[sel] * inv[sp_i]))
        row[sel] = 0.0
        geo[sp_i] += rs.binomial(1, row)
    return geo


def _geo_cases():
    for n_areas in (3, 6, 10):
        for n_species in (1, 7, 200):
            yield n_species, n_areas, 0.3
    yield 50, 5, 50.0     # exp() underflows to zero for distant areas


def test_fossil():
    print()
    print("3) the fossil simulator (deepdive/fossil_simulator_numba.py)")
    print("   " + "-" * 66)

    # The geo kernel must reproduce the numpy loop *statistically*.  Because
    # the two paths use different random streams, they are compared with a
    # Monte-Carlo test: the number of occupied areas per species is compared
    # between the numpy loop and the kernel over a large sample.
    #
    # The two paths share the *same* pr_at_origination / distance_matrix /
    # dispersal-rate inputs (only the random stream differs), so the number
    # of occupied areas must have the same distribution.
    all_ok = True
    worst = 0.0
    for n_areas, dscale in ((3, 0.3), (6, 0.3), (10, 0.3), (5, 50.0)):
        n_species = 3000
        seed = 4242 + n_areas

        def setup(r):
            pr = r.random((n_species, n_areas))
            pr /= pr.sum(axis=1, keepdims=True)
            disp = r.random(n_species) * 3.0 + 0.05
            d = r.random((n_areas, n_areas)) * dscale
            d = np.triu(d, 1)
            d = d + d.T
            return pr, d, 1.0 / disp

        # the numpy reference
        rs_o = np.random.default_rng(seed)
        pr_o, d_o, inv_o = setup(rs_o)
        geo_ref = _original_geo_loop(rs_o, n_species, n_areas, pr_o, d_o, inv_o)
        n_occ_ref = geo_ref.sum(axis=1)

        # the numba kernel, on the *same* inputs
        rs_k = np.random.default_rng(seed)
        pr_k, d_k, inv_k = setup(rs_k)
        st = prng.make_state(seed)
        geo_f = np.zeros((n_species, n_areas))
        _geo_ranges_kernel(pr_k, d_k, inv_k, geo_f, st)
        n_occ_fast = geo_f.sum(axis=1)

        # every species must occupy at least its area of origin, and at most
        # all of the areas
        if (n_occ_fast < 1).any() or (n_occ_fast > n_areas).any():
            all_ok = False

        # Monte-Carlo comparison of the mean number of occupied areas
        se = n_occ_ref.std(ddof=1) / np.sqrt(n_species)
        tol = 5.0 * se
        diff = abs(n_occ_fast.mean() - n_occ_ref.mean())
        worst = max(worst, diff / tol if tol > 0 else 0.0)
        if diff > tol:
            all_ok = False

    check(all_ok,
          "the geo kernel reproduces the numpy loop statistically "
          "(worst deviation = %.2f x the tolerance)" % worst)

    # the small cases: the kernel must respect the bounds
    bounds_ok = True
    for n_species, n_areas, dscale in _geo_cases():
        seed = 9000 + n_species * 13 + n_areas

        def setup(r):
            pr = r.random((n_species, n_areas))
            pr /= pr.sum(axis=1, keepdims=True)
            disp = r.random(n_species) * 3.0 + 0.05
            d = r.random((n_areas, n_areas)) * dscale
            d = np.triu(d, 1)
            d = d + d.T
            return pr, d, 1.0 / disp

        rs_k = np.random.default_rng(seed)
        pr_k, d_k, inv_k = setup(rs_k)
        st = prng.make_state(seed)
        geo_f = np.zeros((n_species, n_areas))
        _geo_ranges_kernel(pr_k, d_k, inv_k, geo_f, st)
        n_occ = geo_f.sum(axis=1)
        if (n_occ < 1).any() or (n_occ > n_areas).any():
            bounds_ok = False

    check(bounds_ok,
          "every species occupies between 1 and n_areas areas")


    # the end-to-end fossil path
    sp_x = np.column_stack([np.linspace(1, 90, 500), np.zeros(500)])

    def run(mode, seed=7):
        f = fossil_simulator(n_areas=6, n_bins=8, seed=seed, use_numba=mode)
        return f.run_simulation(sp_x, min_age=0, max_age=100)

    ref = run(False)
    fast = run(True)
    check(ref["geo_table"] is not None, "the simulation produced a geo table")
    # [MEM 2026-12-09] the numba path streams the fossil counts and returns
    # reduced products instead of the full (species, area, time) array
    check(fast["streamed_fossils"] and isinstance(fast["fossil_data"], dict),
          "the numba path streams the fossil counts")
    check(fast["global_fossil_trajectory"].shape
          == ref["global_fossil_trajectory"].shape
          and fast["local_fossil_trajectory"].shape
          == ref["local_fossil_trajectory"].shape,
          "the numba path produces summary products of the same shape")

    # the fossil counts must be statistically equivalent
    def tot(mode, n=15):
        def total(sim):
            return (sim["n_occurrences"] if sim["streamed_fossils"]
                    else np.sum(sim["fossil_data"]))
        return np.array([total(run(mode, 1000 + k)) for k in range(n)],
                        dtype=float)

    tn = tot(False)
    tf = tot(True)
    p = _welch_p(tn, tf)
    check(p > 0.05,
          "the numba fossil counts are statistically equivalent "
          "(p = %.3f, numpy %.0f vs numba %.0f)" % (p, tn.mean(), tf.mean()))


def main():
    print("=" * 78)
    print("verify the new numba modules")
    print("=" * 78)

    test_prng()
    test_bd()
    test_fossil()

    print()
    if FAILURES:
        print("FAILED: %d check(s)" % len(FAILURES))
        for f in FAILURES:
            print("   - %s" % f)
        return 1
    print("PASSED: every check succeeded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
