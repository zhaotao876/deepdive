# deepdive-fast

> **Unofficial, performance-optimized fork of [DeepDive](https://github.com/DeepDive-project/deepdive) v1.0.28.**
> Not affiliated with, endorsed by, or supported by the DeepDive project or its authors.
> Distributed under the same [GNU LGPL v2.1](LICENSE) licence as the original (see also [NOTICE](NOTICE)).

If you use this code in a publication, please cite **both** this fork and the original paper:

> Cooper RB, Flannery-Sutherland JT, Silvestro D. *DeepDive: estimating global biodiversity patterns through time using deep learning.* **Nature Communications 15**, 4199 (2024). [doi:10.1038/s41467-024-47410-4](https://doi.org/10.1038/s41467-024-47410-4)

and this repository (GitHub renders a "Cite this repository" button from [`CITATION.cff`](CITATION.cff)):

> Zhao T. (2026) *deepdive-fast*, version 0.1.0. <https://github.com/zhaotao876/deepdive-fast> (ORCID: [0000-0003-3922-5218](https://orcid.org/0000-0003-3922-5218))

---

## What this fork changes

Relative to DeepDive v1.0.28:

### 1. numba-accelerated simulation kernels (default)

The two hot spots of the simulation are now compiled:

| Component | Speed-up | Notes |
|---|---|---|
| `bd_simulator` birth-death inner loop | 1.2 – 25× | only `n_alive` uniforms drawn per time step instead of `n_te` |
| `fossil_simulator.simulate_geo_ranges()` | ~4× | per-species loop replaced by a compiled kernel |
| `fossil_simulator.draw_fossils()` | ~1.2× | fused into a single pass; the 3-D probability tensor never exists, and the 3-D fossil counts are streamed (see §2) |

The speed-up is largest for the small/medium species ranges, where the per-time-step overhead of drawing `random(TE)` uniforms dominates; it shrinks towards ~1.2× for large simulations, where the actual birth-death work takes over. Measured numbers are in [`tests/bench_final.py`](tests/bench_final.py) and [`tests/verify_numba_fast.py`](tests/verify_numba_fast.py).

The kernels use a shared **xoshiro256\*\*** generator (`deepdive/prng.py`) whose 256-bit state lives in a plain `uint64[4]` array, so it can be seeded, saved, restored and pickled across the multiprocessing boundary.

> **The accelerated kernels are statistically equivalent to the original, but NOT bit-for-bit identical**, because a different pseudo-random number generator is used inside them. Equivalence is verified by [`tests/verify_numba_modules.py`](tests/verify_numba_modules.py) (Welch t-test over 16 summary statistics) and by [`tests/verify_numba_fast.py`](tests/verify_numba_fast.py) (30 runs per group, p-values 0.332 – 0.970 — i.e. no significant difference).
>
> To reproduce the original pure-numpy behaviour **exactly**, set `use_numba = FALSE` (see below).

### 2. Reduced peak memory

The fossil simulation and the feature extraction were rewritten to build the `(n_species × n_areas × n_time_bins)` arrays in chunks and to reduce them with an order-preserving accumulation, reducing the peak memory from **~6.15× to ~1.56×** of a full-size intermediate array. **These changes are bit-for-bit identical to the original** (verified by `tests/verify_step0.py`).

One further reduction removes the remaining transient peak:

* **`target_n_occs` rescaling** — the rescaling used to build three full-size arrays at once (the `int64` input, the `float64` result of the division/multiplication, and the `int64` result of the `astype()`), i.e. a transient peak of ~3× the array size. It is now done in place, chunk by chunk, which removes ~1 full-size array from the peak. Measured at 100 000 species / 10 areas / 40 bins: **1154 MB → 941 MB** (numpy) and **1189 MB → 881 MB** (numba), i.e. −18 % and −26 %. Bit-for-bit identical (verified by `tests/verify_memory_optimizations.py`).

After this change the peak RSS of a fossil simulation is **~1.7–1.9× the size of the output array itself** on the pure-numpy path, which is close to the theoretical minimum there (the output `fossil_data` array has to exist). Measured with `tests/attribute_memory.py` and `tests/measure_memory.py`.

#### Streaming the fossil counts (numba path only)

With `use_numba = TRUE` the `(n_species × n_areas × n_time_bins)` fossil counts are **no longer materialised at all**. `draw_fossils_fast()` works in species chunks and runs the pipeline in up to three passes over the same saved RNG state:

1. **draw** the counts chunk by chunk, keeping only the per-species totals `(n_species,)` (and the `(n_areas × n_time_bins)` "no fossil" log-probability);
2. **decide** the globally-dependent post-processing from those totals: which species `add_singletons()` turns into singletons, and the `target_n_occs` rescaling factor;
3. **replay** the identical draws, apply the singleton rewrite and the in-place rescaling, and accumulate the reduced products that the rest of the pipeline consumes.

Only a single chunk buffer of shape `(chunk, n_areas, n_time_bins)` ever exists. `run_simulation()` returns the reduced products in `sim['fossil_summary']` (with `sim['streamed_fossils']` set to `True`, and `sim['fossil_data']` holding that dict instead of the array); `extract_features_1D()` / `extract_features_2D()` read them directly.

Measured peak RSS with `tests/measure_memory.py` (10 areas, 40 bins):

| n_species | pure numpy | numba (streamed) | one full-size array |
|---:|---:|---:|---:|
| 200 000 | 1 639 MB | **632 MB** | 610 MB |
| 1 000 000 | 7 231 MB | **1 097 MB** | 3 052 MB |

At one million species the streamed path peaks at **~0.36×** of a single full-size array (the pure-numpy path: ~2.37×), and what remains is the input arrays that are linear in `n_species` (`geo_table`, the presence/time table, the per-species rates), not the counts. This is what makes the million-species regime usable: each worker of the parallel simulator no longer holds several GB per simulation.

The streamed summary was checked against a dense reference built from the *same* kernel draws, singleton selection and rewrite order: every reduced product is identical.

Notes and limitations of the streaming path:

* It relies on the numba path already using its own xoshiro256\*\* stream, so the random-number order may differ from the pure-numpy path (statistically equivalent, as in §1). The `use_numba = FALSE` path is unchanged and remains the bit-for-bit reference.
* `return_sqs_data = TRUE` is **not supported** with `use_numba = TRUE` (it needs the individual occurrences); use `use_numba = FALSE` for that.
* `numba` is now **required** when `use_numba = TRUE`: the silent fallback to pure numpy was removed, because it would quietly restore the high-memory path. `ImportError` is raised instead.
* When area constraints are active, the `(n_species × n_areas × n_time_bins)` carrying-capacity multiplier can still become the largest array; it is not part of this change.

### 3. Other fixes and optimisations

* `feature_extraction.get_range_through_lineages()` — vectorised (13× faster).
* `bd_simulator.simulate()` — alive-species index maintained incrementally instead of a full `np.flatnonzero` scan at every time step.
* The occurrence-level long table (`genus` / `collection_no` / `stg`) is no longer built by default; it is only needed by an external SQS implementation and nothing inside this package consumes it (1.64× faster simulation, bit-for-bit identical numerical outputs). With `use_numba = TRUE` it is rejected with `NotImplementedError`, since the streamed counts do not exist as an array.
* `config_runner` — the `Region` column of the empirical input CSV is cast to `str` before `np.unique()`, fixing a pandas dtype-inference `TypeError`.
* The scaling of `target_n_occs` no longer zeroes out the fossil records.

---

## ⚠️ Installation: package-name conflict

This fork keeps the **import name** `deepdive` for backwards compatibility, so it installs into the same `site-packages/deepdive/` directory as the official `deepdive` package.

**Install it in a clean virtual environment**, or uninstall the official package first:

```bash
python -m venv dd_env
source dd_env/bin/activate        # Windows: .\dd_env\Scripts\activate
pip uninstall deepdive            # if the official package is present
pip install git+https://github.com/zhaotao876/deepdive-fast@main
```

`numba` is a regular dependency and is installed automatically. It is **required** for the default `use_numba = TRUE` path: if it is missing anyway (e.g. because it could not be built for your platform), constructing a simulator with `use_numba=True` raises `ImportError` instead of silently falling back. Use `use_numba = FALSE` for the pure-numpy path.

Sanity check that you are running **this** fork and not the official package:

```python
>>> import deepdive as dd
>>> dd.__version__
'0.1.0'
>>> dd.__fork_of__
'DeepDive-project/deepdive@v1.0.28'
>>> dd.__author__
'Tao Zhao'
>>> dd.__disclaimer__[:40]
'Unofficial performance-optimized fork of De'
```

If `deepdive/prng.py` is missing from the imported package, the official DeepDive has shadowed this fork — the package emits a `RuntimeWarning` at import time in that case.

---

## Enabling / disabling the accelerated kernels

**In Python:**

```python
from deepdive.bd_simulator import bd_simulator
from deepdive.fossil_simulator import fossil_simulator

bd = bd_simulator(..., use_numba=True)      # the default
fossil = fossil_simulator(..., use_numba=True)   # the default
```

**In a `.ini` configuration file** (the `[simulations]` section) — the value follows the same R-style boolean convention as the other boolean options of the DeepDiveR-generated `.ini` files:

```ini
[simulations]
use_numba = TRUE        # the default; set to FALSE for the pure-numpy path
```

If `numba` is not installed, `use_numba = TRUE` raises `ImportError`; set `use_numba = FALSE` to use the pure-numpy path.

| `use_numba` | fossil counts | memory | `return_sqs_data` |
|---|---|---|---|
| `TRUE` (default) | streamed, never materialised | low | not supported |
| `FALSE` | full `(n_species, n_areas, n_time_bins)` array | high | supported |

---

## Running a DeepDiveR configuration file

Configuration files (.ini) generated in [DeepDiveR](https://github.com/DeepDive-project/DeepDiveR) can be executed in the terminal window (MacOS and Linux) or command prompt (Windows) using the [`run_dd_config.py`](run_dd_config.py) script:

```
python run_dd_config.py your_path/config_file.ini
```

On Windows use `py` instead of `python`. Note that, if you have multiple versions of Python installed you might have to use e.g. `python3` or `python3.10` to select the desired version for the installation.

The `run_dd_config.py` file referenced here reads variables from the config file and passes settings to wrapper functions that carry out the workflow in an automated pipeline.
The program will automatically run an **autotuning** function that adjusts the parameters of the simulations to reflect the nature of the empirical data. A new config file will be saved in the same directory with the name tag `_autotuned.ini`.
Details about the autotuning functions are provided in this [table](deepdive/deepdive_autotuning.md).
The output files of the DeepDive analysis (simulations, feature plots, and predictions) will be saved to the directory designated in the configuration file unless specified otherwise using the `-wd` command.

The working directory and number of CPUs can be directly adjusted in the command prompt. The number of simulations can be directly adjusted, for example to produce small batches of simulations and check the features are as expected:

```
python run_dd_config.py your_path/config_file.ini -wd your_path -cpu 10 plot_features -n_sims 100
```

---

## Running the test suite

The verification scripts live in [`tests/`](tests/):

| Script | What it checks |
|---|---|
| `tests/verify_numba_modules.py` | the PRNG quality, the statistical equivalence of the numba paths, the reproducibility of the accelerated path |
| `tests/verify_step0.py`, `tests/verify_step0_e2e.py` | the memory refactor is **bit-for-bit identical** to the original |
| `tests/verify_config_options.py` | the `use_numba` configuration option is parsed correctly |
| `tests/verify_xoshiro.py` | the statistical quality of the xoshiro256\*\* generator |
| `tests/verify_fast_stats.py` | a Welch t-test over 16 summary statistics, 40/60/200 replicates |
| `tests/verify_memory_optimizations.py` | the memory optimisations are **bit-for-bit identical** to the original, and the streamed numba summary is internally consistent |
| `tests/measure_memory.py`, `tests/attribute_memory.py` | the peak RSS of the fossil simulation, and where it goes |
| `tests/bench_final.py`, `tests/verify_numba_fast.py` | wall-clock benchmarks |

```bash
python tests/verify_numba_modules.py
python tests/verify_step0.py
```

---

## Licence

GNU Lesser General Public License v2.1 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

The original DeepDive is copyright (C) Daniele Silvestro and the DeepDive contributors; the modifications in this fork are copyright (C) 2026 Tao Zhao.
