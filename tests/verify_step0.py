"""A/B verification for the two step-0 optimisations.

Compares the ORIGINAL (pre-optimisation) implementations against the current
ones, and asserts that the outputs are BIT-FOR-BIT identical.

Original copies of the two functions live in this file (``orig_simulate`` and
``orig_get_range_through_lineages``); they were taken verbatim from the
pre-optimisation sources.

Usage
-----
    python tests/verify_step0.py
"""

import os
import sys
import types
import time
from unittest.mock import MagicMock

import numpy as np


# ---------------------------------------------------------------------------
# tensorflow / keras are imported by deepdive.__init__ but are not needed here.
# Stub them out so this script has no heavy dependencies.
# ---------------------------------------------------------------------------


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

from deepdive.bd_simulator import bd_simulator  # noqa: E402
from deepdive.feature_extraction import (  # noqa: E402
    extract_sim_features,
    get_range_through_lineages,
)


# ---------------------------------------------------------------------------
# The ORIGINAL implementations (verbatim copies of the pre-optimisation code)
# ---------------------------------------------------------------------------


def orig_get_range_through_lineages(sim):
    global_records = np.einsum('sat -> st', sim['fossil_data'])
    record_sampled = global_records[np.where(np.sum(global_records, 1) > 0)[0], :]
    d_traj = np.zeros(record_sampled.shape)
    for sp in range(record_sampled.shape[0]):
        occ = record_sampled[sp, :].nonzero()[0]
        fa = np.max(occ)
        la = np.min(occ)
        d_traj[sp, np.arange(la, fa + 1)] = 1
    return d_traj


def orig_simulate(self, L, M, timesL, timesM, root, dd_model=False, verbose=False):
    """The ORIGINAL bd_simulator.simulate() (pre-optimisation)."""
    from collections.abc import Iterable

    L, M, root = L / self.scale, M / self.scale, int(root * self.scale)
    I_events = 0

    if dd_model:
        M = self._rs.uniform(np.min(self.rangeM), np.max(self.rangeM), 1) / self.scale
        if isinstance(self.dd_K, Iterable):
            if self.log_uniform_species:
                k_cap_vec = np.exp(self._rs.uniform(np.min(self.dd_K),
                                                    np.max(self.dd_K),
                                                    len(timesL) - 1)).astype(int)
            else:
                k_cap_vec = self._rs.integers(np.min(self.dd_K), np.max(self.dd_K),
                                             len(timesL) - 1)
        else:
            k_cap_vec = np.ones(len(timesL) - 1) * (self.dd_K)

    if isinstance(self.p_mass_extinction, Iterable):
        mass_extinction_prob = self._rs.choice(self.p_mass_extinction) / self.scale
        mass_speciation_prob = self._rs.choice(self.p_mass_speciation) / self.scale
    else:
        mass_extinction_prob = self.p_mass_extinction / self.scale
        mass_speciation_prob = self.p_mass_speciation / self.scale

    if self.rangeI is not None:
        if isinstance(self.rangeI, Iterable):
            immigration_rate = self._rs.uniform(np.min(self.rangeI),
                                                np.max(self.rangeI), 1) / self.scale
        else:
            immigration_rate = self.rangeI / self.scale

    if isinstance(self.s_species, Iterable):
        if self.log_uniform_species:
            s_species = int(np.exp(self._rs.uniform(self.s_species[0],
                                                     self.s_species[1])))
        else:
            if self.s_species[0] == self.s_species[1]:
                self.s_species[1] = self.s_species[0] + 1
            s_species = self._rs.integers(self.s_species[0], self.s_species[1])
        n_init = int(s_species)
    else:
        n_init = int(self.s_species)

    cap = max(n_init, 1024)
    te = np.zeros(cap, dtype=np.float64)
    ts = np.zeros(cap, dtype=np.float64)
    n_te = 0
    if n_init > 0:
        te[:n_init] = 0.0
        ts[:n_init] = root
        n_te = n_init

    done = True
    if self.fixed_mass_extinction is not None:
        done = False
    if self.survive_age_condition is not None:
        done = False

    for t in range(root, 0):
        if self.rangeI is not None:
            if self._rs.random() < immigration_rate:
                if n_te >= cap:
                    new_cap = cap * 2
                    te = np.concatenate((te, np.zeros(new_cap - te.shape[0])))
                    ts = np.concatenate((ts, np.zeros(new_cap - ts.shape[0])))
                    cap = new_cap
                te[n_te] = 0.0
                ts[n_te] = t
                n_te += 1
                I_events += 1

        if not dd_model:
            for j in range(len(timesL) - 1):
                if -t / self.scale <= timesL[j] and -t / self.scale > timesL[j + 1]:
                    l = L[j]
            for j in range(len(timesM) - 1):
                if -t / self.scale <= timesM[j] and -t / self.scale > timesM[j + 1]:
                    m = M[j]

        TE = n_te
        if TE > self.maxSP:
            break
        ran_vec = self._rs.random(TE)
        te_extant = np.flatnonzero(te[:TE] == 0)

        no = self._rs.random(2)
        no_extant_lineages = len(te_extant)

        if no_extant_lineages == 0 and self.rangeI is None:
            return -ts[:n_te] / self.scale, -te[:n_te] / self.scale, done

        if dd_model:
            for j in range(len(timesL) - 1):
                if -t / self.scale <= timesL[j] and -t / self.scale > timesL[j + 1]:
                    k_cap = k_cap_vec[j]

            m = M[0]
            l = m * k_cap / np.max([1, no_extant_lineages])
            if self.dd_maxL is not None:
                l = np.min([l, self.dd_maxL / self.scale])

        if self.survive_age_condition is not None:
            delta_from_condition = np.min(
                np.abs(np.abs(t) - np.array(self.survive_age_condition) * self.scale))
            if delta_from_condition < 1:
                done = True

        if self.fixed_mass_extinction is not None:
            delta_from_condition = np.min(
                np.abs(np.abs(t) - np.array(self.fixed_mass_extinction) * self.scale))
            if delta_from_condition < 1:
                no[0] = 0
                m = self._rs.uniform(self.magnitude_mass_ext[0],
                                     self.magnitude_mass_ext[1])
                done = True

        if no[0] < mass_extinction_prob and no_extant_lineages > 10 and t > root:
            m = self._rs.uniform(self.magnitude_mass_ext[0], self.magnitude_mass_ext[1])
        if no[1] < mass_speciation_prob and t > root:
            l = self._rs.uniform(self.magnitude_mass_sp[0], self.magnitude_mass_sp[1])

        if self.vectorize:
            if m == 1:
                l = 0
            alive_mask = te[:TE] == 0
            ext_mask = alive_mask & (ran_vec > l) & (ran_vec < (l + m))
            te[np.flatnonzero(ext_mask)] = t

            rr = ran_vec[te_extant]
            n_new_species = int(np.count_nonzero(rr < l))
            if n_new_species > 0:
                if n_te + n_new_species > cap:
                    new_cap = max(n_te + n_new_species, cap * 2)
                    te = np.concatenate((te, np.zeros(new_cap - te.shape[0])))
                    ts = np.concatenate((ts, np.zeros(new_cap - ts.shape[0])))
                    cap = new_cap
                te[n_te:n_te + n_new_species] = 0.0
                ts[n_te:n_te + n_new_species] = t
                n_te += n_new_species
        else:
            for j in te_extant:
                ran = ran_vec[j]
                if ran < l:
                    if n_te >= cap:
                        new_cap = cap * 2
                        te = np.concatenate((te, np.zeros(new_cap - te.shape[0])))
                        ts = np.concatenate((ts, np.zeros(new_cap - ts.shape[0])))
                        cap = new_cap
                    te[n_te] = 0.0
                    ts[n_te] = t
                    n_te += 1
                elif ran > l and ran < (l + m):
                    te[j] = t

    return -ts[:n_te] / self.scale, -te[:n_te] / self.scale, done


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

BD_CONFIGS = [
    ("baseline",        dict()),
    ("vectorize=False", dict(vectorize=False)),
    ("immigration",     dict(rangeI=[0.001, 0.01])),
    ("dd_model",        dict(p_dd_model=1.0, dd_K=[10, 100])),
    ("mass_ext",        dict(p_mass_extinction=[0.05, 0.2])),
    ("mass_spec",       dict(p_mass_speciation=[0.05, 0.2])),
    ("fixed_mass_ext",  dict(fixed_mass_extinction=[50])),
    ("survive_age",     dict(survive_age_condition=20.0)),
    ("s_species_range", dict(s_species=[1, 50])),
    ("rangeL_var",      dict(rangeL=[0.2, 0.5], rangeM=[0.2, 0.5])),
]


def check_bd(failures):
    print("=" * 74)
    print("1) bd_simulator.simulate() -- alive-index vs. original")
    print("=" * 74)
    for name, extra in BD_CONFIGS:
        for seed in (7, 123):
            kw = dict(total_species=[500, 2000], root_r=[30., 100], seed=seed,
                      p_mass_speciation=[0, 0.01],
                      p_mass_extinction=[0, 0.00924])
            kw.update(extra)

            # use_numba=False is explicit: the numba path is the DEFAULT in
            # this fork, and this test compares the numpy `simulate()`
            # against the original implementation, so the numba path must be
            # out of the way (otherwise patching `simulate` would have no
            # effect, because run_simulation() dispatches to the kernel).
            b_new = bd_simulator(use_numba=False, **kw)
            b_old = bd_simulator(use_numba=False, **kw)

            r_new = b_new.run_simulation()

            saved = bd_simulator.simulate
            bd_simulator.simulate = orig_simulate
            try:
                r_old = b_old.run_simulation()
            finally:
                bd_simulator.simulate = saved

            ok = (r_new.shape == r_old.shape and np.array_equal(r_new, r_old))
            if not ok:
                failures.append("bd_simulator[%s seed=%s]" % (name, seed))
            print("  %-16s seed=%-4d identical=%-5s n_sp=%d"
                  % (name, seed, ok, r_new.shape[0]))
    print()


def check_features(failures):
    print("=" * 74)
    print("2) get_range_through_lineages() -- vectorised vs. original")
    print("=" * 74)
    rs = np.random.default_rng(11)
    shapes = [
        (1, 3, 4), (5, 2, 7), (100, 10, 40), (1000, 30, 40),
        (2600, 4, 5), (20000, 10, 40), (50000, 5, 20),
    ]
    for (n_sp, n_a, n_b) in shapes:
        # a mix of empty rows, single occurrences and dense rows
        data = rs.integers(0, 3, size=(n_sp, n_a, n_b))
        data[: n_sp // 10] = 0                      # fully unsampled rows
        sim = {"fossil_data": data}
        new = get_range_through_lineages(sim)
        old = orig_get_range_through_lineages(sim)
        ok = np.array_equal(new, old)
        if not ok:
            failures.append("get_range_through_lineages shape=%s" % ((n_sp, n_a, n_b),))
        print("  shape=%-18s identical=%-5s rows=%d" % (str((n_sp, n_a, n_b)), ok, new.shape[0]))
    print()


def check_timing():
    print("=" * 74)
    print("3) timing")
    print("=" * 74)

    # --- feature extraction
    rs = np.random.default_rng(1)
    n_sp, n_a, n_b = 200000, 10, 40
    data = rs.integers(0, 3, size=(n_sp, n_a, n_b))
    sim = {"fossil_data": data}

    t = time.perf_counter()
    orig_get_range_through_lineages(sim)
    t_old = time.perf_counter() - t

    t = time.perf_counter()
    get_range_through_lineages(sim)
    t_new = time.perf_counter() - t
    print("  get_range_through_lineages  n_species=%d" % n_sp)
    print("    original : %7.3f s" % t_old)
    print("    optimised: %7.3f s   (%.1fx faster)"
          % (t_new, (t_old / t_new) if t_new > 0 else float("inf")))

    # --- bd simulation
    kw = dict(total_species=[20000, 40000], root_r=[30., 100], seed=7,
              p_mass_speciation=[0, 0.01], p_mass_extinction=[0, 0.00924])
    b_new = bd_simulator(use_numba=False, **kw)
    b_old = bd_simulator(use_numba=False, **kw)

    t = time.perf_counter()
    r_new = b_new.run_simulation()
    t_new = time.perf_counter() - t

    saved = bd_simulator.simulate
    bd_simulator.simulate = orig_simulate
    t = time.perf_counter()
    try:
        r_old = b_old.run_simulation()
    finally:
        bd_simulator.simulate = saved
    t_old = time.perf_counter() - t

    print("  bd_simulator.simulate()    n_species=%d" % r_new.shape[0])
    print("    original : %7.3f s" % t_old)
    print("    optimised: %7.3f s   (%.1fx faster)"
          % (t_new, (t_old / t_new) if t_new > 0 else float("inf")))
    print()


def main():
    failures = []
    check_bd(failures)
    check_features(failures)
    check_timing()

    print("=" * 74)
    if failures:
        print("FAILED: %d case(s) differ" % len(failures))
        for f in failures:
            print("   -", f)
        return 1
    print("PASSED: all cases are bitwise identical to the original implementations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
