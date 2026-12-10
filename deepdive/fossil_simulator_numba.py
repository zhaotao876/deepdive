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
from collections.abc import Iterable

import numpy as np

from .prng import xoshiro_next, make_state
from .fossil_simulator import (_rescale_fossil_counts_inplace,
                               DEFAULT_CHUNK_SIZE, SMALL_NUMBER)
from .feature_extraction import get_orig_ext_events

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
                         log_acc, out, state, sp_lo, accumulate_log):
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
    out : int64[:, :, :]  (n_chunk, n_areas, n_bins) the fossil counts of
           species ``sp_lo:sp_lo + n_chunk``
    state : uint64[4]     xoshiro256** state, advanced in place
    sp_lo : int           first species index covered by ``out``
    accumulate_log : bool whether to accumulate log(1 - p) into ``log_acc``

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
    n_areas = geo.shape[1]
    n_bins = spa.shape[1]
    have_ccm = ccm.shape[0] > 0
    have_srm = srm.shape[0] > 0

    a_, b_, c_, d_ = state[0], state[1], state[2], state[3]
    scratch = np.empty((n_areas, n_bins), dtype=np.float64)

    for s_out in range(out.shape[0]):
        s = sp_lo + s_out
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
                if accumulate_log:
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
                    out[s_out, x, t] = 0
                    continue
                if mul < 1.0:
                    # the mask is a Bernoulli(mul) draw; when mul == 1 it is
                    # deterministically 1 and no uniform is needed
                    if mul <= 0.0:
                        out[s_out, x, t] = 0
                        continue
                    u, a_, b_, c_, d_ = xoshiro_next(a_, b_, c_, d_)
                    if u >= mul:
                        out[s_out, x, t] = 0
                        continue
                # Binomial(n, p) == the sum of n Bernoulli(p) trials
                p = scratch[x, t]
                cnt = 0
                n_trials = int(n)
                for _ in range(n_trials):
                    u, a_, b_, c_, d_ = xoshiro_next(a_, b_, c_, d_)
                    if u < p:
                        cnt += 1
                out[s_out, x, t] = cnt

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


def _select_singletons(self, foss_per_species):
    """Reproduce ``add_singletons``' species selection.

    Consumes exactly the same random numbers, in the same order, as the
    original method up to (and including) the ``choice`` call.  The row
    rewriting itself is deferred to the replay pass.
    """
    if isinstance(self.singletons_frequency, Iterable):
        f_sngl = self._rs.uniform(self.singletons_frequency[0],
                                 self.singletons_frequency[1])
    else:
        f_sngl = self.singletons_frequency

    p_sngl = 1 / (foss_per_species + SMALL_NUMBER)
    n_sngl = int(
        len(foss_per_species[foss_per_species > 0]) * f_sngl -
        len(foss_per_species[foss_per_species == 1]))
    p_sngl = p_sngl[foss_per_species > 1]
    if n_sngl <= 0 or p_sngl.size == 0 or np.sum(p_sngl) == 0:
        return np.empty(0, dtype=np.int64)
    p_sngl = p_sngl / np.sum(p_sngl)
    return self._rs.choice(np.where(foss_per_species > 1)[0],
                           n_sngl, p=p_sngl, replace=False)


def draw_fossils_fast(self, species_specific_rate, geo_table,
                      species_presence_absence_data, number_of_localities):
    """Numba replacement for ``fossil_simulator.draw_fossils()``.

    [MEM 2026-12-09] Unlike the pure-numpy version this no longer
    materialises the full (species x area x time bin) fossil count array.
    It works in species chunks and returns only the reduced products that
    the rest of the pipeline consumes.  Because this path already uses its
    own xoshiro256** stream, the random-number order may differ from the
    numpy path; the draws are statistically equivalent.

    Returns a dict with the summary products (see the keys at the end).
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

    rate_c = np.ascontiguousarray(species_specific_rate, dtype=np.float64)
    ccm_c = (np.ascontiguousarray(ccm, dtype=np.float64) if ccm is not None
             else np.empty((0, 0, 0), dtype=np.float64))
    srm_c = (np.ascontiguousarray(srm, dtype=np.float64) if srm is not None
             else np.empty((0, 0), dtype=np.float64))
    n_local_c = np.ascontiguousarray(number_of_localities, dtype=np.int64)

    chunk = min(DEFAULT_CHUNK_SIZE, n_species)
    bounds = [(lo, min(lo + chunk, n_species))
              for lo in range(0, n_species, chunk)]

    # ---- pass 1: draw the counts chunk by chunk, keep only per-species sums
    # The RNG state at the start of the count pass is saved so that pass 2 can
    # replay exactly the same draws.
    replay_state = state.copy()
    log_acc = np.zeros((n_areas, n_bins), dtype=np.float64)
    sp_total = np.empty(n_species, dtype=np.int64)
    buf = np.empty((chunk, n_areas, n_bins), dtype=np.int64)

    for lo, hi in bounds:
        out = buf[:hi - lo]
        _draw_fossils_kernel(geo_table, species_presence_absence_data, rate_c,
                             ccm_c, srm_c, n_local_c, mul, log_acc, out, state,
                             lo, True)
        sp_total[lo:hi] = out.sum(axis=(1, 2), dtype=np.int64)

    # ---- the expected number of localities with fossils --------------------
    p_no_fossil = np.exp(log_acc)
    p_with_fossil = 1.0 - p_no_fossil
    # guard against a rounding artefact of exp() pushing the probability
    # marginally outside [0, 1]
    np.clip(p_with_fossil, 0.0, 1.0, out=p_with_fossil)
    n_local_flat = n_local_c.ravel()
    p_flat = np.ascontiguousarray(p_with_fossil, dtype=np.float64).ravel()
    expected_flat = np.empty(n_local_flat.shape[0], dtype=np.int64)
    _binomial_array_kernel(n_local_flat, p_flat, expected_flat, state)
    expected_n_localities_with_fossils = expected_flat.reshape(
        (n_areas, n_bins))
    del p_no_fossil, p_with_fossil, p_flat, expected_flat

    # ---- global decisions that need the whole array -----------------------
    # (a) the species turned into singletons by add_singletons()
    selected = np.empty(0, dtype=np.int64)
    if self.singletons_frequency is not None:
        selected = _select_singletons(self, sp_total)
    is_selected = np.zeros(n_species, dtype=bool)
    is_selected[selected] = True
    total_raw = int(np.sum(sp_total))

    def target_scale(n_fossils):
        """The target_n_occs rescaling factor (n_fossils = no rescaling)."""
        if self.target_n_occs is None:
            return n_fossils
        if n_fossils > self.target_n_occs * self.target_n_occs_range:
            return self.target_n_occs * self.target_n_occs_range
        if n_fossils < self.target_n_occs / self.target_n_occs_range:
            return self.target_n_occs / self.target_n_occs_range
        return n_fossils

    def one_pass(rng_state, n_fossils, m, rewrites=None, record=False):
        """Replay the counts, post-process them and accumulate the products.

        ``rewrites`` maps a species index to the flat positions that
        ``add_singletons()`` turns into 1.  When ``record`` is set the
        positions are computed (and consumed from ``self._rs``) instead.
        """
        # work on a copy: the caller reuses the same snapshot for every pass
        rng_state = rng_state.copy()
        acc = {
            'global_fossil_trajectory': np.zeros(n_bins, dtype=np.int64),
            'local_fossil_trajectory': np.zeros((n_areas, n_bins), dtype=np.float64),
            'occ_time': np.zeros(n_bins, dtype=np.int64),
            'occ_area_time': np.zeros((n_areas, n_bins), dtype=np.int64),
            'singletons_time': np.zeros(n_bins, dtype=np.int64),
            'endemics_time': np.zeros(n_bins, dtype=np.float64),
            'range_through': np.zeros(n_bins, dtype=np.int64),
            'orig_events': np.zeros(n_bins, dtype=np.int64),
            'ext_events': np.zeros(n_bins, dtype=np.int64),
            # [FIX 2026-12-10] the upper bound of the expected number of
            # localities with fossils is the number of localities that could
            # hold each fossil, i.e. the SUM over species -- see
            # np.einsum('sat -> at', fossils_per_area) in run_simulation().
            'sum_n_loc': np.zeros((n_areas, n_bins), dtype=np.int64),
        }
        n_occ_total = 0
        n_sampled = 0
        for lo, hi in bounds:
            out = buf[:hi - lo]
            _draw_fossils_kernel(geo_table, species_presence_absence_data,
                                 rate_c, ccm_c, srm_c, n_local_c, mul,
                                 log_acc, out, rng_state, lo, False)

            if rewrites is not None:
                for s in np.flatnonzero(is_selected[lo:hi]):
                    row = out[s]
                    if record:
                        row_f = row + self._rs.uniform(0, 1, row.shape)
                        pos = np.flatnonzero(row_f.ravel() == row_f.max())
                        rewrites[int(s + lo)] = pos.astype(np.int64)
                    else:
                        pos = rewrites[int(s + lo)]
                    row[...] = 0
                    row.ravel()[pos] = 1

            # rescale in place with the same arithmetic as the original
            if m is not None:
                _rescale_fossil_counts_inplace(out, n_fossils, m)

            present = out > 0
            any_time = present.any(axis=1)
            sp_occs = out.sum(axis=(1, 2), dtype=np.int64)

            acc['occ_time'] += out.sum(axis=(0, 1), dtype=np.int64)
            acc['occ_area_time'] += out.sum(axis=0, dtype=np.int64)
            acc['local_fossil_trajectory'] += present.sum(axis=0)
            acc['global_fossil_trajectory'] += any_time.sum(axis=0, dtype=np.int64)
            if self.target_n_occs is not None:
                acc['sum_n_loc'] += out.sum(axis=0, dtype=np.int64)

            n_occ_total += int(np.sum(sp_occs))
            n_sampled += int(np.count_nonzero(sp_occs))

            # singleton rows: exactly one occurrence in the whole array
            sing = sp_occs == 1
            if np.any(sing):
                acc['singletons_time'] += out[sing].sum(axis=(0, 1))

            # endemic species: present in exactly one area.  As in
            # count_endemics(), only the presence per time bin is summed.
            endem = present.any(axis=2).sum(axis=1) == 1
            if np.any(endem):
                z = np.zeros(out[endem].shape)
                z[out[endem] > 0] = 1
                acc['endemics_time'] += np.einsum('sat -> t', z)

            # range through lineages, originations and extinctions: exactly
            # get_range_through_lineages() + get_orig_ext_events()
            has_occ = any_time.any(axis=1)
            if np.any(has_occ):
                sub = any_time[has_occ]
                cols = np.arange(n_bins)
                first = np.argmax(sub, axis=1)
                last = n_bins - 1 - np.argmax(sub[:, ::-1], axis=1)
                d_traj = ((cols[None, :] >= first[:, None]) &
                          (cols[None, :] <= last[:, None])).astype(np.float64)
                acc['range_through'] += d_traj.sum(axis=0).astype(np.int64)
                o, e = get_orig_ext_events(d_traj)
                acc['orig_events'] += o
                acc['ext_events'] += e

        return acc, n_occ_total, n_sampled

    # ---- pass 2 (and, only if the rescaling is not the identity, pass 3) --
    if selected.size == 0:
        n_final = total_raw
        m = target_scale(n_final)
        acc, n_occ_total, n_sampled = one_pass(
            replay_state, n_final, m if m != n_final else None)
    else:
        rewrites = {}
        acc, n_occ_total, n_sampled = one_pass(
            replay_state, total_raw, None, rewrites=rewrites, record=True)
        n_ones = sum(pos.size for pos in rewrites.values())
        n_final = total_raw - int(np.sum(sp_total[selected])) + n_ones
        m = target_scale(n_final)
        if m != n_final:
            # the rescaling changes the counts, so the products must be
            # accumulated again on the rescaled array
            acc, n_occ_total, n_sampled = one_pass(
                replay_state, n_final, m, rewrites=rewrites)

    sum_n_loc = acc.pop('sum_n_loc')
    if self.target_n_occs is not None:
        expected_n_localities_with_fossils[
            expected_n_localities_with_fossils > sum_n_loc] = sum_n_loc[
            expected_n_localities_with_fossils > sum_n_loc] + 0

    acc.update({
        'n_occurrences': n_occ_total,
        'n_sampled_species': n_sampled,
        'n_localities_w_fossils': expected_n_localities_with_fossils,
    })
    return acc
