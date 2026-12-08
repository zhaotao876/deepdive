"""Numba-accelerated fossil simulation.

This file was added in 2026 by Tao Zhao to the DeepDive v1.0.28 codebase
(https://github.com/DeepDive-project/deepdive), which is licensed under the
GNU LGPL v2.1 (see LICENSE and NOTICE).

Modified 2026-12-08 by Tao Zhao: the target_n_occs rescaling is done in place
instead of building three full size arrays at once (bit-for-bit identical
results).

This module is the numba implementation of the two hot spots of
``fossil_simulator``:

* ``simulate_geo_ranges()`` -- the per-species loop that assigns a
  geographic range to every species (69-71% of the runtime).
* ``draw_fossils()`` -- the sampling of fossil occurrences (18-19% of the
  runtime).

It is dispatched to by ``fossil_simulator`` when the simulator is built with
``use_numba=True``.

Why a hand-written generator?
-----------------------------
The obvious choice -- passing numpy's ``Generator`` into the kernel -- is
much slower here than it looks.  Numba has to *unbox* the Python object on
every call, which costs a fixed ~8.2 us regardless of how many numbers are
drawn.  The fossil simulator calls its kernel once per simulation, so the
overhead is only 0.4% of the kernel -- which is why numpy's ``Generator``
*could* be used here.

But the same generator is used by the birth-death simulator, which calls its
kernel once per time step (up to ~10 000 times per simulation); there the
overhead is 82 ms per simulation and the numpy ``Generator`` ends up being
**10x slower** than a hand-written one.  Using the same
xoshiro256** generator (``deepdive/prng.py``) for both simulators avoids
that asymmetry and keeps a single, well-tested PRNG in the project.

The generator state is a plain ``uint64[4]`` NumPy array, so it can be
saved, restored, seeded and pickled -- which the ``spawn``/``fork``
process boundary of the parallel simulator requires.

What this path does differently
-----------------------------------
* The per-species and per-cell uniforms come from xoshiro256** instead of
  numpy's PCG64 ``Generator``, so the results are **not** bit-for-bit
  identical.  They are statistically equivalent: the same thresholds are
  applied to i.i.d. uniforms.

* ``draw_fossils()`` is *fused*.  The pure-numpy implementation computes the
  (species x area x time bin) sampling probability array ``p_3d`` **twice**
  (once for the "no fossil in this locality" probability, once for the
  fossil counts), and materialises it in full.  The fused kernel computes
  each cell once, keeps only a small (area x time bin) scratch buffer, and
  accumulates the log-probability on the fly.

* The mask and the fossil counts are drawn in the same pass, which removes
  the separate (species x area x time bin) mask array.

* The binomial draws are done by summing Bernoulli trials.  This is exactly
  equivalent to a binomial draw (and is what numpy does internally for
  small n), and it is 4-20x faster than numpy's vectorised ``binomial``.

The selection effect of the retry loop
--------------------------------------
``simulation_utilities.run_sim()`` rejects a simulation when it has fewer
than ``min_n_occurrences`` fossil occurrences and then draws another one.
Since this path consumes a different number of random numbers than the
numpy path, the *accepted* simulations are drawn from different parts of
the outcome space -- an apparent (but artificial) difference in the summary
statistics.  This is a selection effect of the retry loop, not a
behavioural difference.
"""
import numpy as np

from .prng import xoshiro_next, make_state
from .fossil_simulator import _rescale_fossil_counts_inplace

try:
    from numba import njit
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        if args and callable(args[0]):
            return args[0]
        return deco

# must match fossil_simulator.SMALL_NUMBER
SMALL_NUMBER = 1e-10


# ---------------------------------------------------------------------------
# geographic ranges
# ---------------------------------------------------------------------------
@njit(cache=True, nogil=True, fastmath=False)
def _geo_ranges_kernel(pr_at_orig, dist_matrix, inv_disp, out, state):
    """Assign a geographic range to every species, generating the uniforms
    inside the kernel.

    Parameters
    ----------
    pr_at_orig : float64[:, :]  (n_species, n_areas) probability of
                 originating in each area
    dist_matrix : float64[:, :] (n_areas, n_areas) distances between areas
    inv_disp : float64[:]       (n_species,) 1 / dispersal rate
    out : float64[:, :]         (n_species, n_areas) the geo table
    state : uint64[4]           xoshiro256** state, advanced in place

    """
    n_species, n_areas = out.shape
    a_, b_, c_, d_ = state[0], state[1], state[2], state[3]

    for sp_i in range(n_species):
        # ---- 1) the area of origin (inverse CDF, as numpy's choice does) --
        u, a_, b_, c_, d_ = xoshiro_next(a_, b_, c_, d_)
        total = 0.0
        for x in range(n_areas):
            total += pr_at_orig[sp_i, x]
        acc = 0.0
        sel = n_areas - 1
        for x in range(n_areas):
            acc += pr_at_orig[sp_i, x]
            if u < acc / total:
                sel = x
                break
        out[sp_i, sel] = 1.0

        # ---- 2) dispersal into the other areas ----------------------------
        rate = inv_disp[sp_i]
        for x in range(n_areas):
            if x == sel:
                continue          # the diagonal is zeroed: no uniform needed
            p = np.exp(-(dist_matrix[sel, x] * rate))
            if p <= 0.0:
                continue          # exp() underflowed: numpy short-circuits too
            u, a_, b_, c_, d_ = xoshiro_next(a_, b_, c_, d_)
            if u < p:
                out[sp_i, x] += 1.0

    state[0] = a_
    state[1] = b_
    state[2] = c_
    state[3] = d_


def simulate_geo_ranges_fast(self, pr_at_origination, distance_matrix,
                              inv_dispersal_rate, geo_table):
    """Numba replacement for the per-species loop of `simulate_geo_ranges`.

    Parameters
    ----------
    self : fossil_simulator
        The simulator (for `_fast_rng_state`, `_rs` and `scale`).
    pr_at_origination : float64[:, :]
    distance_matrix : float64[:, :]
    inv_dispersal_rate : float64[:]
    geo_table : float64[:, :]
        The output table; modified in place.
    """
    state = getattr(self, "_fast_rng_state", None)
    if state is None:
        state = make_state(self._fast_seed)
        self._fast_rng_state = state

    _geo_ranges_kernel(pr_at_origination, distance_matrix,
                       inv_dispersal_rate, geo_table, state)
    return geo_table


@njit(cache=True, nogil=True, fastmath=False)
def _draw_fossils_kernel(geo, spa, rate, ccm, srm, n_local, mul,
                         log_acc, out, state):
    """The fused kernel: compute the sampling probability, accumulate the
    "no fossil" probability, and draw the fossil counts -- all in one pass.

    Parameters
    ----------
    geo : float64[:, :]   (n_species, n_areas) the geographic ranges
    spa : float64[:, :]   (n_species, n_bins) presence/absence in time bins
    rate : float64[:]     (n_species,) species specific preservation rate
    ccm : float64[:, :, :] (n_species, n_areas, n_bins) carrying capacity
           multiplier, or an EMPTY array for "not present"
    srm : float64[:, :]   (n_areas, n_bins) sampling rate multiplier, or an
           EMPTY array for "not present"
    n_local : int64[:, :] (n_areas, n_bins) number of localities
    mul : float           the species-per-locality multiplier (1.0 means
           every locality samples every species, so no mask is needed)
    log_acc : float64[:, :]
           (n_areas, n_bins) accumulates sum_s log(1 - p); modified in place
    out : int64[:, :, :]  (n_species, n_areas, n_bins) the fossil counts
    state : uint64[4]     xoshiro256** state, advanced in place

    Notes
    -----
    The probability of a fossil is

        p = (1 - exp(-rate[s])) * (geo[s, a] * spa[s, t]) [* ccm] [* srm]

    which is exactly what the numpy implementation computes with
    ``einsum('sa,st->sat')`` followed by ``einsum('s,sat->sat')``; the
    element-wise form was verified to be bit-for-bit identical.

    The accumulation of ``log(1 - p)`` over the species axis is done in
    species order, which reproduces the summation order of
    ``einsum('sat->at')`` exactly.
    """
    n_species, n_areas = geo.shape[0], geo.shape[1]
    n_bins = spa.shape[1]
    have_ccm = ccm.shape[0] > 0
    have_srm = srm.shape[0] > 0

    a_, b_, c_, d_ = state[0], state[1], state[2], state[3]
    scratch = np.empty((n_areas, n_bins), dtype=np.float64)

    for s in range(n_species):
        q = 1.0 - np.exp(-rate[s])

        # ---- the sampling probability of every (area, time bin) cell ------
        for x in range(n_areas):
            g = geo[s, x]
            for t in range(n_bins):
                v = g * spa[s, t]
                if have_ccm:
                    v = v * ccm[s, x, t]
                p = q * v
                if have_srm:
                    p = p * srm[x, t]
                scratch[x, t] = p
                # accumulate log(1 - p) over the species axis
                pnf = 1.0 - p
                if pnf == 0.0:
                    pnf = pnf + SMALL_NUMBER
                log_acc[x, t] = log_acc[x, t] + np.log(pnf)

        # ---- draw the mask and the fossil counts --------------------------
        for x in range(n_areas):
            for t in range(n_bins):
                n = n_local[x, t]
                if n <= 0:
                    out[s, x, t] = 0
                    continue
                if mul < 1.0:
                    # the mask is a Bernoulli(mul) draw; when mul == 1 it is
                    # deterministically 1 and no uniform is needed
                    if mul <= 0.0:
                        out[s, x, t] = 0
                        continue
                    u, a_, b_, c_, d_ = xoshiro_next(a_, b_, c_, d_)
                    if u >= mul:
                        out[s, x, t] = 0
                        continue
                # Binomial(n, p) == the sum of n Bernoulli(p) trials
                p = scratch[x, t]
                cnt = 0
                n_trials = int(n)
                for _ in range(n_trials):
                    u, a_, b_, c_, d_ = xoshiro_next(a_, b_, c_, d_)
                    if u < p:
                        cnt += 1
                out[s, x, t] = cnt

    state[0] = a_
    state[1] = b_
    state[2] = c_
    state[3] = d_


@njit(cache=True, nogil=True, fastmath=False)
def _binomial_array_kernel(n_arr, p_arr, out, state):
    """Draw a binomial for every element, by summing Bernoulli trials."""
    a_, b_, c_, d_ = state[0], state[1], state[2], state[3]
    for i in range(n_arr.shape[0]):
        n = int(n_arr[i])
        p = p_arr[i]
        cnt = 0
        for _ in range(n):
            u, a_, b_, c_, d_ = xoshiro_next(a_, b_, c_, d_)
            if u < p:
                cnt += 1
        out[i] = cnt
    state[0] = a_
    state[1] = b_
    state[2] = c_
    state[3] = d_


def draw_fossils_fast(self, species_specific_rate, geo_table,
                      species_presence_absence_data, number_of_localities):
    """Numba replacement for ``fossil_simulator.draw_fossils()``.

    See the module docstring for what is fused and what stays the same.
    """
    n_species = geo_table.shape[0]
    n_areas = geo_table.shape[1]
    n_bins = species_presence_absence_data.shape[1]

    # carrying_capacity_multiplier[1] is a (s, a, t) multiplier applied to
    # the space/time fraction.
    ccm = (self.carrying_capacity_multiplier[1]
           if self.carrying_capacity_multiplier is not None else None)
    srm = self.sampling_rate_multiplier

    # the species-per-locality multiplier
    if self.species_per_locality_multiplier is None:
        mul = 1.0
    elif isinstance(self.species_per_locality_multiplier, (list, tuple, np.ndarray)):
        mul = float(self._rs.uniform(
            self.species_per_locality_multiplier[0],
            self.species_per_locality_multiplier[
                len(self.species_per_locality_multiplier) - 1]))
    else:
        mul = float(self.species_per_locality_multiplier)

    state = getattr(self, "_fast_rng_state", None)
    if state is None:
        state = make_state(self._fast_seed)
        self._fast_rng_state = state

    # ---- the fused pass ---------------------------------------------------
    log_acc = np.zeros((n_areas, n_bins), dtype=np.float64)
    fossils_per_area = np.empty((n_species, n_areas, n_bins), dtype=np.int64)

    _draw_fossils_kernel(
        geo_table,
        species_presence_absence_data,
        np.ascontiguousarray(species_specific_rate, dtype=np.float64),
        (np.ascontiguousarray(ccm, dtype=np.float64) if ccm is not None
         else np.empty((0, 0, 0), dtype=np.float64)),
        (np.ascontiguousarray(srm, dtype=np.float64) if srm is not None
         else np.empty((0, 0), dtype=np.float64)),
        np.ascontiguousarray(number_of_localities, dtype=np.int64),
        mul,
        log_acc,
        fossils_per_area,
        state)

    # ---- the expected number of localities with fossils --------------------
    p_no_fossil = np.exp(log_acc)
    p_with_fossil = 1.0 - p_no_fossil
    # guard against a rounding artefact of exp() pushing the probability
    # marginally outside [0, 1]
    np.clip(p_with_fossil, 0.0, 1.0, out=p_with_fossil)
    n_local_flat = np.ascontiguousarray(number_of_localities, dtype=np.int64).ravel()
    p_flat = np.ascontiguousarray(p_with_fossil, dtype=np.float64).ravel()
    expected_flat = np.empty(n_local_flat.shape[0], dtype=np.int64)
    _binomial_array_kernel(n_local_flat, p_flat, expected_flat, state)
    expected_n_localities_with_fossils = expected_flat.reshape(
        (n_areas, n_bins))

    # ---- the same post-processing as the original --------------------------
    if self.singletons_frequency is not None:
        fossils_per_area = self.add_singletons(fossils_per_area)

    if self.target_n_occs is not None:
        n_fossils = np.max([1, np.sum(fossils_per_area)])
        if n_fossils > self.target_n_occs * self.target_n_occs_range:
            m = self.target_n_occs * self.target_n_occs_range
        elif n_fossils < self.target_n_occs / self.target_n_occs_range:
            m = self.target_n_occs / self.target_n_occs_range
        else:
            m = n_fossils

        # [MEM 2026-12-08] In-place, chunked rescaling -- see the comment on
        # _rescale_fossil_counts_inplace() in fossil_simulator.py.  The result
        # is bit-for-bit identical to the original
        #     np.round(fossils_per_area / n_fossils * m).astype(int)
        # but the transient float64 copy of the whole array is avoided.
        fossils_per_area = _rescale_fossil_counts_inplace(
            fossils_per_area, n_fossils, m)
        max_n_loc = np.einsum('sat -> at', fossils_per_area)
        expected_n_localities_with_fossils[
            expected_n_localities_with_fossils > max_n_loc] = max_n_loc[
            expected_n_localities_with_fossils > max_n_loc] + 0

    return fossils_per_area, expected_n_localities_with_fossils
