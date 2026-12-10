"""A/B verification of the memory optimisations.

Compares the ORIGINAL (pre-optimisation) implementations against the current
ones and asserts that the outputs are BIT-FOR-BIT identical.

One change is checked:

  1. the ``target_n_occs`` rescaling, which is now done in place and chunk by
     chunk instead of building three full size arrays at once.

Usage
-----
    python tests/verify_memory_optimizations.py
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

from deepdive.fossil_simulator import (  # noqa: E402
    fossil_simulator,
    _rescale_fossil_counts_inplace,
)

FAILURES = []


def check(name, ok, detail=""):
    status = "OK  " if ok else "FAIL"
    print("  %s %s%s" % (status, name, ("  -- " + detail) if detail else ""))
    if not ok:
        FAILURES.append(name)
    return ok


# ---------------------------------------------------------------------------
# 1. the target_n_occs rescaling
# ---------------------------------------------------------------------------
def orig_rescale(fossils_per_area, n_fossils, m):
    """The original, single-expression implementation."""
    return np.round(fossils_per_area / n_fossils * m).astype(int)


def test_target_n_occs():
    print("=" * 88)
    print("1. the target_n_occs rescaling")
    print("=" * 88)
    rs = np.random.default_rng(42)

    shapes = [(1000, 8, 20), (3000, 3, 7), (17, 2, 3), (25001, 2, 2)]
    for shape in shapes:
        x = rs.integers(0, 500, size=shape).astype(np.int64)
        n_fossils = int(max(1, np.sum(x)))
        # the three branches of the original code
        for m in [float(n_fossils),
                  float(n_fossils) * 3,
                  float(n_fossils) / 3,
                  12345.0]:
            ref = orig_rescale(x, n_fossils, m)
            got = _rescale_fossil_counts_inplace(x.copy(), n_fossils, m)
            check("shape=%s m=%g bitwise identical" % (shape, m),
                  np.array_equal(ref, got))

    # a rescaling that is not a no-op, to make sure the values really change
    x = rs.integers(0, 100, size=(500, 4, 10)).astype(np.int64)
    n_fossils = int(np.sum(x))
    ref = orig_rescale(x, n_fossils, float(n_fossils) * 2)
    got = _rescale_fossil_counts_inplace(x.copy(), n_fossils, float(n_fossils) * 2)
    check("the rescaling actually changes the data",
          not np.array_equal(x, got) and np.array_equal(ref, got))
    check("the dtype is preserved (int64)",
          got.dtype == np.int64, str(got.dtype))
    print()


# ---------------------------------------------------------------------------
# 3. the fossil simulator end to end
# ---------------------------------------------------------------------------
def _make_sim(use_numba, seed=11):
    # the parameters are taken from the real insect_genus_config_v2.ini
    # (n_regions = 8, 21 time bins -> 20 bins), with the full set of values
    return fossil_simulator(
        n_areas=8, n_bins=20,
        eta=[1.0, 1.75], p_gap=[0.0, 0.3],
        disp_rate_mean=[0.061719037753887096, 1.5429759438471775],
        disp_rate_variance=1,
        area_mean=20.80625, area_variance=2245.4312109374996,
        size_concentration_parameter=[0.1, 3],
        link_area_size_carrying_capacity=[1, 10],
        p_origination_a_slope_mean=0.01, p_origination_a_slope_sd=0.002,
        sp_mean=[0.001, 0.003], sp_variance=0.0000002,
        slope=[-0.004, 0], intercept=[0.08, 0.25],
        sd_through_time=[0.001, 0.01],
        maximum_localities_per_bin=405,
        sd_through_time_skyline=1.5989012217755287, mean_n_epochs_skyline=4,
        fraction_skyline_sampling=0.5,
        mean_rate_skyline=[-4.27, -2.89],
        singletons_frequency=[0.47170801439368865, 0.6895348837209302],
        locality_rate_multiplier=np.array([1.1379730363952927, 1.159025650754704,
                                            2.6672840304868126, 1.1899330014414964,
                                            0.18782424608212395, 1.4283180167972425,
                                            0.11454433189099225, 0.11509768615133521]),
        bin_mean_rates=np.array([-5.371991, -6.428004, -5.421715, -10.669877,
                                 -7.788299, -7.249149, -6.021624, -6.640193,
                                 -6.147032, -6.678859, -6.303722, -6.963079,
                                 -9.826556, -6.197012, -8.639483, -7.194440,
                                 -5.926114, -6.933185, -7.296488, -7.099976]),
        bin_std_rates=np.array([2.504593332195329, 3.164546277957354, 2.5815927708882356,
                                4.349985195257465, 3.4552683662036703, 3.218377143521468,
                                1.9857691415828893, 0.8019045221485952, 1.9314479428667608,
                                3.0586528802162203, 2.1064877691007076, 3.2741192723239134,
                                4.043381590663534, 2.302577520949036, 3.5895841875499297,
                                2.870876119308086, 2.2093703018091064, 2.647598367875558,
                                3.0294349871948714, 2.795845792575794]),
        bin_sampling=0.67,
        target_n_occs=None,
        species_per_locality_multiplier=1,
        seed=seed,
        use_numba=use_numba,
    )


def test_fossil_simulator():
    print("=" * 88)
    print("3. the fossil simulator end to end")
    print("=" * 88)

    rs = np.random.default_rng(3)
    n_species = 200
    # sp_x[:, 0] is the FAD (origination time) and sp_x[:, 1] the LAD
    # (extinction time); the FAD must be >= the LAD.
    fad = rs.uniform(0, 100, n_species)
    lad = fad - rs.uniform(0, 40, n_species)
    sp_x = np.column_stack([fad, lad])

    target = 200.0
    target_range = 3

    for use_numba in (False, True):
        label = "numba" if use_numba else "numpy"

        # (a) the same simulation WITHOUT the target_n_occs rescaling
        fs_raw = _make_sim(use_numba)
        fs_raw.target_n_occs = None
        fs_raw.bd_sim_setup(sp_x, min_age=0, max_age=100)
        sim_raw = fs_raw.run_simulation(sp_x, min_age=0, max_age=100,
                                        return_sqs_data=False)
        raw = sim_raw['fossil_data']

        # (b) the same simulation WITH the rescaling
        fs = _make_sim(use_numba)
        fs.target_n_occs = target
        fs.target_n_occs_range = target_range
        fs.bd_sim_setup(sp_x, min_age=0, max_age=100)
        sim = fs.run_simulation(sp_x, min_age=0, max_age=100,
                                return_sqs_data=False)
        got = sim['fossil_data']

        if use_numba:
            # [MEM 2026-12-09] the numba path streams the counts and returns
            #   a dict of reduced products instead of the full array
            check("%s: the fossil data is streamed" % label,
                  sim['streamed_fossils'] and isinstance(got, dict),
                  "keys=%d" % len(got))
            check("%s: the streamed summary is internally consistent" % label,
                  int(np.sum(got['occ_time'])) == got['n_occurrences']
                  and np.all(got['global_fossil_trajectory']
                             <= got['occ_time'])
                  and got['local_fossil_trajectory'].sum()
                  >= got['global_fossil_trajectory'].sum())
            # [FIX 2026-12-10] n_localities_w_fossils is truncated by the SUM
            #   over species of the fossil counts, not by their maximum. Using
            #   the maximum capped it at ~1 per area and bin, which silently
            #   distorted this feature (and the n_locs_area_* features) in the
            #   simulation outputs.
            n_loc_raw = raw['n_localities_w_fossils']
            n_loc = got['n_localities_w_fossils']
            check("%s: n_localities_w_fossils is not capped per species" % label,
                  n_loc.sum() >= 0.5 * n_loc_raw.sum(),
                  "raw sum=%.1f -> numba sum=%.1f" % (n_loc_raw.sum(), n_loc.sum()))
            check("%s: n_localities_w_fossils is bounded by the fossil counts"
                  % label,
                  np.all(n_loc <= np.add(got['occ_area_time'], 1e-9)),
                  "max n_loc=%.1f  max occ_area_time=%d"
                  % (n_loc.max(), got['occ_area_time'].max()))
            # the rescaling is applied to the streamed counts as well: a total
            # outside [target / range, target * range] must be brought into it
            raw_total = raw['n_occurrences']
            res_total = got['n_occurrences']
            lo, hi = target / target_range, target * target_range
            check("%s: the rescaling brought the total into range" % label,
                  (lo <= raw_total <= hi and res_total == raw_total)
                  or lo <= res_total <= hi,
                  "raw total=%d -> rescaled total=%d" % (raw_total, res_total))
            continue

        check("%s: the fossil data is a sane array" % label,
              got.ndim == 3 and got.dtype == np.int64,
              "shape=%s dtype=%s" % (got.shape, got.dtype))

        # the rescaling is applied AFTER every random draw, so the raw run and
        # the rescaled run must have consumed the same random numbers and
        # the rescaled array must equal the ORIGINAL expression applied to the
        # raw array
        n_fossils = int(np.max([1, np.sum(raw)]))
        if n_fossils > target * target_range:
            m = target * target_range
        elif n_fossils < target / target_range:
            m = target / target_range
        else:
            m = n_fossils
        expected = orig_rescale(raw, n_fossils, m)

        check("%s: the rescaled data equals the original expression" % label,
              np.array_equal(expected, got))
        check("%s: the rescaling actually changed the data" % label,
              not np.array_equal(raw, got),
              "raw total=%d -> rescaled total=%d" % (int(np.sum(raw)),
                                                     int(np.sum(got))))
    print()


def main():
    test_target_n_occs()
    test_fossil_simulator()

    print("=" * 88)
    if FAILURES:
        print("FAILED: %d check(s) did not pass" % len(FAILURES))
        for f in FAILURES:
            print("  - %s" % f)
        return 1
    print("PASSED: every check succeeded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
