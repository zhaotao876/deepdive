"""Measure the peak memory of the fossil simulation.

Measures the peak RSS of the process while a fossil simulation runs, at a
few different scales, and reports the size of the biggest arrays that are
alive at the same time.

The point is to find out where the memory actually goes, and to check that
the memory optimisations of this branch really reduce the peak.

Usage
-----
    python tests/measure_memory.py [n_species] [n_areas] [n_bins]
"""
import gc
import os
import sys
import time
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


def rss_mb():
    return PROC.memory_info().rss / 1024 / 1024


class PeakWatcher:
    """Sample the RSS in the background and report the peak."""

    def __init__(self, interval=0.02):
        self.interval = interval
        self.peak = rss_mb()
        self._stop = False
        self._thread = None

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, rss_mb())
            time.sleep(self.interval)

    def __enter__(self):
        import threading
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self._thread.join()
        self.peak = max(self.peak, rss_mb())
        return False


def make_sim(n_areas, n_bins, use_numba, target_n_occs=24622.0):
    return fossil_simulator(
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
        target_n_occs=target_n_occs,
        target_n_occs_range=3,
        species_per_locality_multiplier=1,
        seed=11,
        use_numba=use_numba,
    )


def measure(n_species, n_areas, n_bins, use_numba, target_n_occs):
    rs = np.random.default_rng(3)
    fad = rs.uniform(0, 100, n_species)
    lad = fad - rs.uniform(0, 40, n_species)
    sp_x = np.column_stack([fad, lad])

    gc.collect()
    base = rss_mb()

    fs = make_sim(n_areas, n_bins, use_numba, target_n_occs)
    fs.bd_sim_setup(sp_x, min_age=0, max_age=100)

    t0 = time.perf_counter()
    with PeakWatcher() as w:
        sim = fs.run_simulation(sp_x, min_age=0, max_age=100,
                                return_sqs_data=False)
    dt = time.perf_counter() - t0

    fda = sim['fossil_data']
    # [MEM 2026-12-09] the numba path streams the counts and returns reduced
    # products instead of the full array
    fossil_total = (sim['n_occurrences'] if sim['streamed_fossils']
                    else int(np.sum(fda)))
    sat = n_species * n_areas * n_bins
    return {
        'n_species': n_species,
        'n_areas': n_areas,
        'n_bins': n_bins,
        'path': 'numba' if use_numba else 'numpy',
        'target_n_occs': 'yes' if target_n_occs else 'no',
        'base_mb': base,
        'peak_mb': w.peak,
        'delta_mb': w.peak - base,
        's_at_f64_mb': sat * 8 / 1024 / 1024,
        's_at_i64_mb': sat * 8 / 1024 / 1024,
        'fossil_total': fossil_total,
        'seconds': dt,
    }


def main():
    n_species = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    n_areas = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    n_bins = int(sys.argv[3]) if len(sys.argv) > 3 else 40

    print("=" * 100)
    print("n_species=%d  n_areas=%d  n_bins=%d" % (n_species, n_areas, n_bins))
    print("one full size (s, a, t) array = %.0f MB" %
          (n_species * n_areas * n_bins * 8 / 1024 / 1024))
    print("=" * 100)

    rows = []
    for use_numba in (False, True):
        for target in (None, 24622.0):
            r = measure(n_species, n_areas, n_bins, use_numba, target)
            rows.append(r)
            print("  %-6s target=%-4s  peak=%8.0f MB  (delta %8.0f MB)  "
                  "array=%8.0f MB  fossils=%8d  %.1f s"
                  % (r['path'], r['target_n_occs'], r['peak_mb'],
                     r['delta_mb'], r['s_at_f64_mb'], r['fossil_total'],
                     r['seconds']))

    print()
    print("  peak / one-array ratio:")
    for r in rows:
        print("    %-6s target=%-4s  %.2fx"
              % (r['path'], r['target_n_occs'], r['peak_mb'] / r['s_at_f64_mb']))
    return 0


if __name__ == "__main__":
    sys.exit(main())
