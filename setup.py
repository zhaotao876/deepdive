import os
import sys
import setuptools

CURRENT_PYTHON = sys.version_info[:2]
REQUIRED_PYTHON = (3, 10)
MAX_PYTHON = (3, 12)

if CURRENT_PYTHON < REQUIRED_PYTHON or CURRENT_PYTHON > MAX_PYTHON:
    sys.stderr.write("""
==========================
Unsupported Python version
==========================
deepdive-fast requires Python versions between 3.%s and 3.%s, but you're
trying to install it on Python %s.%s.
""" % (REQUIRED_PYTHON[1], MAX_PYTHON[1], CURRENT_PYTHON[0], CURRENT_PYTHON[1]))
    sys.exit(1)


requirements_list = [
    "numpy>=2.0.2",
    "matplotlib>=3.5.2",
    "pandas>=1.4.3",
    "scipy>=1.8.1",
    "tensorflow>=2.18.0",
    "seaborn>=0.11.2",
    "keras>=3.0.0",
    "scikit-learn>=1.6.1",
    # numba is a CORE dependency: the accelerated simulation kernels are the
    # default code path in this fork.  Without numba the package still runs,
    # but on the much slower pure-numpy path (with a RuntimeWarning).
    "numba>=0.61.0",
]

# NOTE on the metadata below:
#
# This project is distributed through GitHub, not through PyPI, so the
# `author` / `author_email` / `maintainer` fields are deliberately omitted --
# they exist to populate a PyPI project page, which this project does not
# have, and the `author` field cannot express "the original author plus the
# fork maintainer" with more than one e-mail address anyway.
#
# Attribution is carried instead by:
#   * NOTICE   -- the copyright attribution and the full list of changes
#   * LICENSE  -- the GNU LGPL v2.1 that the original work is licensed under
#   * README.md and deepdive/__init__.py -- the fork statement
#   * the header of every modified source file (LGPL v2.1 section 2(b))
#   * CITATION.cff -- the machine-readable citation of this repository
#
setuptools.setup(
    name="deepdive-fast",
    version="0.1.0",
    description=(
        "Unofficial performance-optimized fork of DeepDive: diversity "
        "estimation using deep learning, with numba-accelerated simulation "
        "kernels and reduced peak memory"
    ),
    url="https://github.com/zhaotao876/deepdive-fast",
    project_urls={
        "Source": "https://github.com/zhaotao876/deepdive-fast",
        "Upstream project": "https://github.com/DeepDive-project/deepdive",
        "Paper": "https://doi.org/10.1038/s41467-024-47410-4",
    },
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        # NOTE: the LICENSE file of this project is the GNU Lesser General
        # Public License v2.1 (see LICENSE).  The upstream setup.py declared
        # the AGPL v3.0, which does not match the shipped LICENSE text.
        "License :: OSI Approved :: GNU Lesser General Public License v2 or later (LGPLv2+)",
        "Operating System :: OS Independent",
        "Development Status :: 4 - Beta",
    ],
    python_requires=">=3.10",
    install_requires=requirements_list,
)
