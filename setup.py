"""Builds the mycpp extension when the package is installed (pip / uv).

Same sources and flags as mycpp/CMakeLists.txt, so the CMake build in build_all_conda.sh is not
needed. Everything else is configured in pyproject.toml. Needs Eigen 3 and the Boost headers:
`sudo apt install libeigen3-dev libboost-dev`, or eigen / boost-cpp from conda-forge. Set
EIGEN_INCLUDE_DIR or BOOST_INCLUDE_DIR if they are somewhere else.
"""
import os
from glob import glob

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup


def _first_dir_with(relative_file, candidates, what, hint):
    for directory in candidates:
        if directory and os.path.isfile(os.path.join(directory, relative_file)):
            return directory
    raise RuntimeError(f"{what} headers not found (looked in {[c for c in candidates if c]}). {hint}")


def _include_dirs():
    conda = os.environ.get("CONDA_PREFIX")
    eigen = _first_dir_with(
        os.path.join("Eigen", "Dense"),
        [
            os.environ.get("EIGEN_INCLUDE_DIR"),
            "/usr/include/eigen3",
            "/usr/local/include/eigen3",
            conda and os.path.join(conda, "include", "eigen3"),
        ],
        "Eigen 3",
        "Install libeigen3-dev or set EIGEN_INCLUDE_DIR.",
    )
    boost = _first_dir_with(
        os.path.join("boost", "format.hpp"),
        [
            os.environ.get("BOOST_INCLUDE_DIR"),
            "/usr/include",
            "/usr/local/include",
            conda and os.path.join(conda, "include"),
        ],
        "Boost",
        "Install libboost-dev or set BOOST_INCLUDE_DIR.",
    )
    dirs = ["mycpp/include", eigen]
    if boost not in ("/usr/include", "/usr/local/include"):  # those are searched anyway
        dirs.append(boost)
    return dirs


setup(
    ext_modules=[
        Pybind11Extension(
            "mycpp",
            sorted(glob("mycpp/src/*.cpp")) + ["mycpp/src/app/pybind_api.cpp"],
            include_dirs=_include_dirs(),
            cxx_std=14,
            extra_compile_args=["-fopenmp", "-O3"],
            extra_link_args=["-fopenmp"],
        )
    ],
)
