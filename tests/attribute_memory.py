"""Attribute the peak memory of the fossil simulation to specific arrays.

Runs the simulation step by step and reports the RSS after each stage, so
that the biggest memory consumer can be identified.

Usage
-----
    python tests/attribute_memory.py [n_species] [n_areas] [n_bins]
"""
import gc
import os
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import psutil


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

PROC = psutil.Process(os.getpid())
MB = 1024 * 1024


def rss():
    return PROC.memory_info().rss / MB


def report(label, before):
    gc.collect()
    after = rss()
    print("  %-42s %8.0f MB   (+%6.0f MB)" % (label, after, after - before))
    return after


def main():
    n_species = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    n_areas = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    n_bins = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    use_numba = (len(sys.argv) <= 4 or sys.argv[4] != "numpy")

    sat = n_species * n_areas * n_bins
    print("=" * 80)
    print("n_species=%d n_areas=%d n_bins=%d  path=%s"
          % (n_species, n_areas, n_bins, "numba" if use_numba else "numpy"))
    print("one (s,a,t) float64 array = %.0f MB;  int64 = %.0f MB;  int8 = %.0f MB"
          % (sat * 8 / MB, sat * 8 / MB, sat * 1 / MB))
    print("=" * 80)

    rs = np.random.default_rng(3)
    fad = rs.uniform(0, 100, n_species)
    lad = fad - rs.uniform(0, 40, n_species)
    sp_x = np.column_stack([fad, lad])

    fs = fossil_simulator(
        n_areas=n_areas, n_bins=n_bins,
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
        locality_rate_multiplier=np.linspace(0.1, 2.7, n_areas),
        bin_mean_rates=np.linspace(-6.0, -5.9, n_bins),
        bin_std_rates=np.full(n_bins, 2.5),
        bin_sampling=0.67,
        target_n_occs=24622.0,
        target_n_occs_range=3,
        species_per_locality_multiplier=1,
        seed=11,
        use_numba=use_numba,
    )

    m = report("baseline", rss())

    fs.bd_sim_setup(sp_x, min_age=0, max_age=100)
    m = report("bd_sim_setup (time bins)", m)

    area_size, alphas = fs.generate_area_size_table()
    m = report("generate_area_size_table", m)

    geo_table, slope_pr, pr_at, kappa, drm = fs.simulate_geo_ranges(area_size=area_size)
    m = report("simulate_geo_ranges  (s,a)", m)

    spa = fs.species_presence_absence_in_time_bin()
    m = report("species_presence_absence  (s,t)", m)

    ssr, smr = fs.generate_sp_preservation_rate_table()
    asr = fs.generate_preservation_rate_per_area_table()
    m = report("preservation rate tables", m)

    avar, r_eta, r_p_gap = fs.a_variance()
    m = report("a_variance", m)

    n_local, loc_rate = fs.draw_localities(area_rate=asr, area_size=area_size,
                                           time_rate=fs.preservation_rate_through_time_table()[0],
                                           a_var=avar, p_gap=r_p_gap)
    m = report("draw_localities", m)

    # now the big one
    from deepdive.fossil_simulator import _accumulate_reduce
    fda, exp_n = fs.draw_fossils(species_specific_rate=ssr,
                                  geo_table=geo_table,
                                  species_presence_absence_data=spa,
                                  number_of_localities=n_local)
    m = report("draw_fossils  (s,a,t) int64", m)

    from deepdive.feature_extraction import calculate_local_trajectory
    lft = calculate_local_trajectory(fda)
    m = report("calculate_local_trajectory", m)

    print()
    print("  the output array itself is %.0f MB" % (fda.nbytes / MB))
    print("  the peak RSS is %.0f MB = %.2fx the output array"
          % (rss(), rss() / (fda.nbytes / MB)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
