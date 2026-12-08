# Test suite

These scripts verify the correctness of the modifications made in this fork.
They were added in 2026 by zhaotao876.

| Script | What it checks |
|---|---|
| `verify_numba_modules.py` | the PRNG implementation, the statistical equivalence of the numba paths against the pure-numpy paths, the reproducibility of the accelerated path, and that the numpy fallback works when numba is absent |
| `verify_numba_fast.py` | a Welch t-test over the summary statistics of the numpy and numba paths (40/60/200 replicates) plus the wall-clock speed-up |
| `verify_fast_stats.py` | the same statistical comparison, standalone |
| `verify_xoshiro.py` | the statistical quality of the xoshiro256\*\* generator (chi-square, autocorrelation, runs test) |
| `verify_step0.py` | the memory refactor is **bit-for-bit identical** to the original implementation |
| `verify_step0_e2e.py` | the same, end to end over a full simulation |
| `verify_config_options.py` | the `use_numba` option is parsed correctly from an `.ini` file, and both values give a working simulator |
| `bench_final.py`, `bench_step0.py` | wall-clock benchmarks |
| `probe_fossil_numba.py`, `profile_draw_fossils.py` | profiling helpers |

Run them from the repository root, for example:

```bash
python tests/verify_numba_modules.py
python tests/verify_step0.py
```

## A note on the reference snapshots

`verify_step0.py` and `verify_step0_e2e.py` compare the current implementation
against reference snapshots stored under `tests/golden/`.  Those `.npz` files
are large binaries and are therefore **not** tracked in git (see the
`.gitignore`); the comparison is skipped when they are absent.  To regenerate
them, run the reference generator (`tests/golden_reference.py`) with the
upstream implementation checked out.
