"""Verify the config-file options for the numba acceleration.

The `[simulations]` section of the DeepDive `.ini` config supports:

    use_numba = TRUE | FALSE

It follows the same R-style boolean convention as the other boolean options
of the DeepDiveR-generated `.ini` files (`vectorize`, `log_uniform_rates`,
...), so `TRUE`/`FALSE` are the canonical spellings (configparser also
accepts `True`/`False`, `true`/`false`, `yes`/`no`, `on`/`off` and `1`/`0`).

This script builds a minimal config, reads it back through
`create_sim_obj_from_config()`, and checks that the options are parsed
correctly and that the resulting simulations behave as documented.

Usage
-----
    python tests/verify_config_options.py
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

import configparser  # noqa: E402
from deepdive.deepdiver_utilities import create_sim_obj_from_config  # noqa: E402


BASE = """
[general]
wd = {wd}
n_regions = 2
time_bins = 0 25 50 75 100

[simulations]
s_species = 1
total_sp = 500 2000
min_extinct_sp = 0
extant_sp = 0
pr_extant_clade = 0
root_r = 30 100
rangel = 0.2 0.5
rangem = 0.2 0.5
scale = 100
p_mass_extinction = 0.00924
magnitude_mass_ext = 0.8 0.95
p_mass_speciation = 0.01
poil = 3
poim = 3
p_constant_bd = 0.05
p_equilibrium = 0.1
p_dd_model = 0
dd_k = 100
dd_maxl = 0.1
log_uniform_rates = FALSE
vectorize = FALSE
training_seed = 7
test_seed = 8
n_CPUS = 1
n_training_simulations = 2
n_test_simulations = 2
sim_name = test
sims_folder = sims
min_n_occurrences = 1
use_empirical_sampling = FALSE
singletons_frequency = 0.1
target_n_occs = 100000
target_n_occs_range = 10
survive_age_condition = NA
eta = 1.5
p_gap = 0.1
dispersal_rate = 0.1
max_dist = 0.3
disp_rate_mean = 0.2 0.5
disp_rate_variance = 0.05
region_mean = 10
region_variance = 1
size_concentration_parameter = 0.5
link_region_size_carrying_capacity = 0.2
p_origination_a_slope_mean = 0
p_origination_a_slope_sd = 0.01
sp_mean = 0.5
sp_variance = 0.1
slope = 0
intercept = 1
sd_through_time = 0.1
sd_through_time_skyline = 0.1
mean_skyline_sampling = 1
mean_n_epochs_skyline = 2
fraction_skyline_sampling = 0.2
maximum_localities_per_bin = 100
{extra}
"""


def make_config(extra=""):
    cfg = configparser.ConfigParser()
    cfg.read_string(BASE.format(wd=ROOT, extra=extra))
    return cfg


def main():
    print("=" * 84)
    print("config options: use_numba")
    print("=" * 84)
    print()

    # NOTE: the numba path is the DEFAULT in this fork, so an absent
    # `use_numba` option means use_numba=True.  Set `use_numba = FALSE` to
    # get the original pure-numpy behaviour.
    # The value follows the R-style boolean convention of the DeepDiveR-
    # generated .ini files (TRUE / FALSE).
    cases = [
        ("", True),
        ("use_numba = FALSE", False),
        ("use_numba = TRUE", True),
        # configparser also accepts the other spellings
        ("use_numba = false", False),
        ("use_numba = true", True),
    ]

    failures = []
    for extra, exp_use in cases:
        cfg = make_config(extra)
        bd, _fossil = create_sim_obj_from_config(cfg)
        ok = (bd.use_numba == exp_use)
        if not ok:
            failures.append((extra, bd.use_numba))
        print("  config[%-46s] -> use_numba=%-6r  %s"
              % (extra.replace(chr(10), "; ") or "(none)", bd.use_numba,
                 "OK" if ok else "MISMATCH"))

    print()
    print("=" * 84)
    print("behaviour: the 'use_numba = TRUE' path must be reproducible")
    print("=" * 84)
    # the pure-numpy reference (the numba path is the default, so the
    # reference must disable it explicitly)
    bd_ref, _ = create_sim_obj_from_config(make_config("use_numba = FALSE"))
    ref = np.asarray(bd_ref.run_simulation(), dtype=float)
    extra = "use_numba = TRUE"
    bd, _ = create_sim_obj_from_config(make_config(extra))
    r = np.asarray(bd.run_simulation(), dtype=float)
    same = r.shape == ref.shape and np.array_equal(r, ref)
    print("  %-14s identical to numpy: %-5s  n_sp=%d"
          % ("TRUE", same, r.shape[0]))
    # the numba path uses a different PRNG, so it is NOT identical to the
    # numpy path; it must simply be reproducible.
    bd2, _ = create_sim_obj_from_config(make_config(extra))
    r2 = np.asarray(bd2.run_simulation(), dtype=float)
    repro = np.array_equal(r, r2)
    print("  %-14s reproducible:        %-5s  n_sp=%d"
          % ("TRUE", repro, r2.shape[0]))
    if not repro:
        failures.append(("TRUE", "not reproducible", ""))

    print()
    if failures:
        print("FAILED:")
        for f in failures:
            print("   ", f)
        return 1
    print("PASSED: all config combinations parse and behave as documented")
    return 0


if __name__ == "__main__":
    sys.exit(main())