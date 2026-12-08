"""deepdive-fast -- an unofficial, performance-optimized fork of DeepDive.

This package is NOT affiliated with, endorsed by, or supported by the
DeepDive project (https://github.com/DeepDive-project/deepdive) or by its
authors.  It is a modified work, distributed under the same GNU LGPL v2.1
licence as the original (see LICENSE and NOTICE).

Derived from:  DeepDive v1.0.28 (https://github.com/DeepDive-project/deepdive)
Original author:  Daniele Silvestro
Modified by:  Tao Zhao (ORCID 0000-0003-3922-5218)
Paper:  Cooper RB, Flannery-Sutherland JT, Silvestro D. (2024) DeepDive:
        estimating global biodiversity patterns through time using deep
        learning.  Nature Communications 15, 4199.
        https://doi.org/10.1038/s41467-024-47410-4

Differences from the original
------------------------------
* Optional (default-on) numba-accelerated simulation kernels:
  ``deepdive.bd_simulator_numba`` and ``deepdive.fossil_simulator_numba``,
  driven by a shared xoshiro256** generator (``deepdive.prng``).
  The results are **statistically equivalent** to the pure-numpy path but
  **not bit-for-bit identical**, because a different pseudo-random number
  generator is used inside the accelerated kernels.
  Set ``use_numba=False`` to reproduce the original pure-numpy behaviour
  exactly.
* Chunked / streaming computation in the fossil simulator and the feature
  extraction, reducing the peak memory from ~6.15x to ~1.56x of a
  full-size intermediate array.
* Vectorised geographic-range computation and an extant-species index in
  the birth-death simulator.

When reporting results produced with this code, please cite the original
paper above and this fork (see CITATION.cff).
"""
import os as _os
import warnings as _warnings

__version__ = '0.1.0'
__fork_of__ = 'DeepDive-project/deepdive@v1.0.28'
__author__ = 'Tao Zhao'
__orcid__ = '0000-0003-3922-5218'
__disclaimer__ = (
    "Unofficial performance-optimized fork of DeepDive v1.0.28. "
    "Not affiliated with or endorsed by the DeepDive project or its authors."
)


def _check_fork_installed():
    """Warn if the imported 'deepdive' package is not this fork.

    The import name is kept as ``deepdive`` for backwards compatibility, so
    the PyPI distribution ``deepdive-fast`` installs into the same
    ``site-packages/deepdive/`` directory as the official ``deepdive``
    package.  If both are installed, the official one may shadow this fork
    (or vice versa).  ``deepdive/prng.py`` exists only in the fork, so its
    absence is a reliable marker that the wrong package was imported.
    """
    here = _os.path.dirname(_os.path.abspath(__file__))
    if not _os.path.exists(_os.path.join(here, "prng.py")):
        _warnings.warn(
            "The 'deepdive' package that was imported does not contain the "
            "fork's modules (deepdive/prng.py is missing) -- this is most "
            "likely the OFFICIAL DeepDive package rather than deepdive-fast. "
            "Install the fork in a clean virtual environment, or run "
            "`pip uninstall deepdive` before installing deepdive-fast.",
            RuntimeWarning, stacklevel=2)


_check_fork_installed()

from . import bd_simulator
from .bd_simulator import *

from . import fossil_simulator
from .fossil_simulator import *

from . import plots
from .plots import *

from . import feature_extraction
from .feature_extraction import *

from . import rnn_builder
from .rnn_builder import *

from . import compare_time_series
from .compare_time_series import *

from . import utilities
from .utilities import *

from . import simulation_utilities
from .simulation_utilities import *

from . import deepdiver_utilities
from .deepdiver_utilities import *

from . import div_rates
from .div_rates import *
