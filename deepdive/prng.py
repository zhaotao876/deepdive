"""Shared xoshiro256** pseudo-random number generator for the numba paths.

This file was added in 2026 by zhaotao876 to the DeepDive v1.0.28 codebase
(https://github.com/DeepDive-project/deepdive), which is licensed under the
GNU LGPL v2.1 (see LICENSE and NOTICE).

Why a hand-written generator?
-----------------------------
The numba-accelerated simulators need a fast source of uniform random
numbers.  The obvious candidates all have drawbacks:

* **numpy ``Generator`` (PCG64 / SFC64) passed into a numba kernel.**
  Numba has to *unbox* the Python ``Generator`` object on every call.  That
  costs a fixed ~8.2 us per call, independent of how many numbers are
  actually drawn (measured: 8.41 us for a kernel that draws nothing, 8.46 us
  for a kernel that draws one number).

  The birth-death simulator calls its kernel once per time step, i.e. up to
  ~10 000 times per simulation.  At 8.2 us per call that is 82 ms of pure
  overhead, which dwarfs the actual work (~1.3 ms) -- the numpy ``Generator``
  ends up being **10x slower** than a hand-written generator.

  The fossil simulator, in contrast, calls its kernel *once* per simulation
  (20 000 species in 2.1 ms), so the same overhead is only 0.4%.  The two
  simulators therefore need different answers, and a hand-written generator
  is the only one that is fast for both.

* **numba's built-in ``np.random``** (MT19937) has no boxing overhead but it
  is 7.3 ns/draw -- ~7x slower than xoshiro256** -- and, more importantly,
  its state is a *thread-local global* that cannot be saved or restored.
  The birth-death simulator needs to save and restore the stream across the
  repeated ``simulate()`` calls of its retry loop, so this rules it out.

* **A closure capturing the ``Generator``** does not compile at all
  ("Cannot capture the non-constant value associated with variable 'g'").

xoshiro256** (Blackman & Vigna, "Scrambled Linear Pseudorandom Number
Generators", ACM TOMS 2021) is a modern, well-tested generator with a
256-bit state.  Its statistical quality was verified in
``tests/bench_rng3.py`` and ``tests/verify_xoshiro.py`` (chi-square, lag-1 /
lag-1000 autocorrelation, runs test).  Measured throughput in a compiled
kernel: **~1.0 ns/draw**, i.e. 2.5x faster than numpy's PCG64.

The state
---------
The generator state is a plain 4-element ``uint64`` NumPy array.  That is
important:

* it can be saved, copied and restored, so ``reset_seed()`` works and the
  retry loop of the birth-death simulator can resume the stream;
* it can be passed to a numba kernel as an ordinary array, with **no
  boxing overhead** (0.77 us per call, vs 8.98 us for a ``Generator``);
* it is picklable, so it survives the ``spawn`` / ``fork`` process boundary
  used by the parallel simulator.

Randomness and reproducibility
------------------------------
* The per-species uniforms come from this generator; they are i.i.d.
  uniform on [0, 1), so the simulated processes are statistically
  equivalent to the pure-numpy implementations, but **not** bit-for-bit
  identical to them.
* The *controller* draws of the birth-death simulator (the mass-extinction
  and mass-speciation tests, the immigration test, the rate perturbations,
  the number of starting species) still come from numpy's ``Generator``, in
  the original order, so that part of the simulation is unchanged.

Adjacent seeds
--------------
The seed is expanded with splitmix64, so that even adjacent seeds give
well-separated streams.  This matters because DeepDive runs one simulation
per core and seeds each worker with ``seed + rep``: for consecutive
integers the measured maximum cross-stream correlation is 0.040 (numpy
PCG64DXSM: 0.045), i.e. the streams are effectively independent.
"""
import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        if args and callable(args[0]):
            return args[0]
        return deco

U64 = np.uint64


# ---------------------------------------------------------------------------
# the generator
# ---------------------------------------------------------------------------
@njit(cache=True, nogil=True, inline="always")
def xoshiro_next(a, b, c, d):
    """One xoshiro256** step; returns ``(uniform_double, a, b, c, d)``.

    Reference implementation (Blackman & Vigna, "Scrambled Linear Pseudorandom
    Number Generators", ACM TOMS 2021):

        result = rotl(s[1] * 5, 7) * 9
        t      = s[1] << 17
        s[2]  ^= s[0]
        s[3]  ^= s[1]
        s[1]  ^= s[2]
        s[0]  ^= s[3]
        s[2]  ^= t
        s[3]   = rotl(s[3], 45)
        return result
    """
    result = (((b * U64(5)) << U64(7)) | (((b * U64(5)) >> U64(57)))) * U64(9)
    t = b << U64(17)
    c ^= a
    d ^= b
    b ^= c
    a ^= d
    c ^= t
    d = (d << U64(45)) | (d >> U64(19))
    # (result >> 11) * 2**-53  ->  a double in [0, 1)
    u = float(result >> U64(11)) * (2.0 ** -53)
    return u, a, b, c, d


@njit(cache=True, nogil=True)
def xoshiro256_seed(state, seed):
    """Seed a xoshiro256** state array from a 64-bit seed.

    The seed is expanded with splitmix64 so that even adjacent seeds give
    well-separated streams.
    """
    GAMMA = U64(0x9E3779B97F4A7C15)
    M1 = U64(0xBF58476D1CE4E5B9)
    M2 = U64(0x94D049BB133111EB)
    z = U64(seed)
    for i in range(4):
        z = (z + GAMMA)
        z = (z ^ (z >> U64(30))) * M1
        z = (z ^ (z >> U64(27))) * M2
        z = z ^ (z >> U64(31))
        state[i] = z
    # xoshiro requires a non-zero state
    if (state[0] | state[1] | state[2] | state[3]) == U64(0):
        state[0] = U64(0x9E3779B97F4A7C15)
    return state


# ---------------------------------------------------------------------------
# a pure-python fallback (used when numba is not installed)
# ---------------------------------------------------------------------------
def xoshiro_next_safe(a, b, c, d):
    """Python-callable version of :func:`xoshiro_next`.

    ``xoshiro_next`` is a compiled kernel that is meant to be called from
    *inside* another njit function, where the state is a ``uint64`` value or
    a ``uint64`` array element.  Calling it directly from Python is subtly
    broken: numba returns the state as a plain Python ``int``, so the next
    call re-specialises for ``int64`` and the unsigned shifts overflow into
    signed arithmetic -- the generated values no longer match the compiled
    ones.

    This wrapper coerces every argument to ``np.uint64`` before the call and
    coerces the results back, which keeps the generated stream identical to
    the one produced inside a compiled kernel.
    """
    u, a, b, c, d = xoshiro_next(np.uint64(a), np.uint64(b),
                                 np.uint64(c), np.uint64(d))
    return u, np.uint64(a), np.uint64(b), np.uint64(c), np.uint64(d)


def _xoshiro_next_py(a, b, c, d):
    """Pure-python twin of :func:`xoshiro_next` (used when numba is absent).

    Accepts either Python ints or numpy ``uint64`` scalars.
    """
    M = 0xFFFFFFFFFFFFFFFF
    a = int(a) & M
    b = int(b) & M
    c = int(c) & M
    d = int(d) & M
    # NOTE: `b * 5` must be truncated to 64 bits BEFORE the rotate, exactly as
    # the canonical C implementation does (`s[1] * 5` is a uint64_t).  Without
    # the mask, the extra high bits leak into the rotated result and the
    # output differs from the compiled version by 1 ULP.
    b5 = (b * 5) & M
    result = ((((b5 << 7) | (b5 >> 57)) * 9)) & M
    t = (b << 17) & M
    c ^= a
    d ^= b
    b ^= c
    a ^= d
    c ^= t
    d = ((d << 45) | (d >> 19)) & M
    u = (result >> 11) * (2.0 ** -53)
    return u, a & M, b & M, c & M, d & M


def _xoshiro_seed_py(state, seed):
    M = 0xFFFFFFFFFFFFFFFF
    GAMMA = 0x9E3779B97F4A7C15
    M1 = 0xBF58476D1CE4E5B9
    M2 = 0x94D049BB133111EB
    z = seed & M
    for i in range(4):
        z = (z + GAMMA) & M
        z = ((z ^ (z >> 30)) * M1) & M
        z = ((z ^ (z >> 27)) * M2) & M
        z = z ^ (z >> 31)
        state[i] = z
    if (state[0] | state[1] | state[2] | state[3]) == 0:
        state[0] = GAMMA
    return state


def get_seed_fn():
    """The compiled seeding function, or its pure-python fallback."""
    return xoshiro256_seed if HAVE_NUMBA else _xoshiro_seed_py


def make_state(seed):
    """Create a fresh xoshiro256** state array from a seed.

    Parameters
    ----------
    seed : int
        A 64-bit seed.  Adjacent seeds give well-separated streams because
        the seed is expanded with splitmix64.

    Returns
    -------
    numpy.ndarray
        A fresh ``uint64[4]`` state array.
    """
    state = np.empty(4, dtype=np.uint64)
    get_seed_fn()(state, np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF))
    return state
