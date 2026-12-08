"""End-to-end check of the step-0 optimisations.

Runs the FULL simulation pipeline (birth-death -> fossil sampling -> feature
extraction) with the optimised code and with the original implementations
patched back in, and asserts that the resulting features and labels are
bit-for-bit identical.

Usage
-----
    python tests/verify_step0_e2e.py
"""

import os
import sys
import time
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
sys.path.insert(0, HERE)

from deepdive.bd_simulator import bd_simulator  # noqa: E402
from deepdive.fossil_simulator import fossil_simulator  # noqa: E402
import deepdive.feature_extraction as FE  # noqa: E402
from verify_step0 import orig_get_range_through_lineages, orig_simulate  # noqa: E402


def run_pipeline(seed, n_species_range, n_areas, n_bins, vectorize, use_orig):
    """Run BD -> fossil -> features, optionally with the ORIGINAL code."""
    saved_sim = bd_simulator.simulate
    saved_grtl = FE.get_range_through_lineages

    if use_orig:
        bd_simulator.simulate = orig_simulate
        FE.get_range_through_lineages = orig_get_range_through_lineages

    try:
        # use_numba=False is explicit: the numba path is the DEFAULT in this
        # fork, and this test compares the numpy code against the ORIGINAL
        # implementation by patching `simulate` -- with numba enabled
        # run_simulation() would dispatch to the kernel and the patch would
        # have no effect.
        bd = bd_simulator(
            total_species=n_species_range, root_r=[30., 100], seed=seed,
            p_mass_speciation=[0, 0.01], p_mass_extinction=[0, 0.00924],
            vectorize=vectorize, use_numba=False,
        )
        t0 = time.perf_counter()
        sp_x = bd.run_simulation()
        t_bd = time.perf_counter() - t0

        fs = fossil_simulator(n_areas=n_areas, n_bins=n_bins, seed=seed,
                              use_numba=False)
        t0 = time.perf_counter()
        sim = fs.run_simulation(sp_x, min_age=0, max_age=100)
        t_fs = time.perf_counter() - t0

        t0 = time.perf_counter()
        feats = FE.extract_sim_features(sim)
        t_fe = time.perf_counter() - t0

        return {
            "sp_x": sp_x,
            "fossil_data": sim["fossil_data"],
            "global_true_trajectory": sim["global_true_trajectory"],
            "local_true_trajectory": sim["local_true_trajectory"],
            "global_fossil_trajectory": sim["global_fossil_trajectory"],
            "local_fossil_trajectory": sim["local_fossil_trajectory"],
            "geo_table": sim["geo_table"],
            "species_presence_absence_data": sim["species_presence_absence_data"],
            "n_localities_w_fossils": sim["n_localities_w_fossils"],
            "features": feats,
            "t_bd": t_bd, "t_fs": t_fs, "t_fe": t_fe,
        }
    finally:
        bd_simulator.simulate = saved_sim
        FE.get_range_through_lineages = saved_grtl


FIELDS = ["sp_x", "fossil_data", "global_true_trajectory", "local_true_trajectory",
          "global_fossil_trajectory", "local_fossil_trajectory", "geo_table",
          "species_presence_absence_data", "n_localities_w_fossils", "features"]


def main():
    failures = []
    cases = [
        # (seed, n_species_range, n_areas, n_bins, vectorize)
        (7,   [500, 2000],   5,  6,  False),
        (11,  [500, 2000],   5,  6,  True),
        (123, [500, 2000],   4,  5,  False),
        (42,  [500, 2000],  10, 20,  True),
    ]

    print("=" * 78)
    print("End-to-end: BD -> fossil sampling -> feature extraction")
    print("=" * 78)
    for seed, rng, n_a, n_b, vec in cases:
        new = run_pipeline(seed, rng, n_a, n_b, vec, use_orig=False)
        old = run_pipeline(seed, rng, n_a, n_b, vec, use_orig=True)

        bad = []
        for f in FIELDS:
            a, b = old[f], new[f]
            if a.shape != b.shape or not np.array_equal(a, b):
                bad.append(f)
        if bad:
            failures.append("case seed=%s vectorize=%s: %s" % (seed, vec, bad))
        t_old = old["t_bd"] + old["t_fs"] + old["t_fe"]
        t_new = new["t_bd"] + new["t_fs"] + new["t_fe"]
        print("  seed=%-4s vectorize=%-5s A=%-3d T=%-3d identical=%-5s "
              "| orig %6.2f s -> opt %6.2f s (%.2fx)"
              % (seed, vec, n_a, n_b, not bad, t_old, t_new, t_old / t_new))
        if bad:
            print("       differing fields:", bad)

    print()
    print("=" * 78)
    if failures:
        print("FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("PASSED: the full pipeline is bitwise identical to the original")
    return 0


if __name__ == "__main__":
    sys.exit(main())
