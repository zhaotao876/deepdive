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
    "numpy>=1.22.3",
    "matplotlib>=3.5.2",
    "pandas>=1.4.3",
    "scipy>=1.8.1",
    "tensorflow>=2.8.0",
    "seaborn>=0.11.2",
    "keras>=2.8.0",
    "scikit-learn>=1.6.1",
]

# numba is an *optional* dependency: the package works without it (the
# pure-numpy code path is used and a warning is emitted), but the accelerated
# simulation kernels require it.
extras_require = {
    "fast": ["numba>=0.61.0"],
}

setuptools.setup(
    name="deepdive-fast",
    version="0.1.0",
    author="Daniele Silvestro",
    author_email="zhaotao876@users.noreply.github.com",
    description=(
        "Unofficial performance-optimized fork of DeepDive: diversity "
        "estimation using deep learning, with numba-accelerated simulation "
        "kernels and reduced peak memory"
    ),
    long_description=open(os.path.join(os.path.dirname(__file__), "README.md"),
                         encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/zhaotao876/deepdive-fast",
    project_urls={
        "Source": "https://github.com/zhaotao876/deepdive-fast",
        "Upstream project": "https://github.com/DeepDive-project/deepdive",
        "Paper": ("https://doi.org/10.1038/s41467-024-47410-4"),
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
    extras_require=extras_require,
)
