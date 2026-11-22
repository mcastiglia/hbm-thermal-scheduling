#!/bin/sh
# Prepare this checkout for scripts/run_thermal_study.slurm.
set -eu

cd "$(dirname "$0")/.."
root=$(pwd -P)
jobs=${BUILD_JOBS:-${SLURM_CPUS_PER_TASK:-4}}
cmake_bin=${CMAKE:-cmake}

supports_python() {
    command -v "$1" >/dev/null 2>&1 &&
        "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1
}

python_bin=${PYTHON:-}
if [ -n "$python_bin" ]; then
    if ! supports_python "$python_bin"; then
        printf 'PYTHON=%s must point to Python 3.11 or newer.\n' "$python_bin" >&2
        exit 1
    fi
else
    for candidate in python3 python3.15 python3.14 python3.13 python3.12 python3.11; do
        if supports_python "$candidate"; then
            python_bin=$candidate
            break
        fi
    done
    if [ -z "$python_bin" ]; then
        printf 'Python 3.11 or newer is required. Load it or set PYTHON to its executable.\n' >&2
        exit 1
    fi
fi
printf 'Using %s (%s)\n' "$python_bin" "$("$python_bin" --version)"

for tool in git tar "$cmake_bin" "${CC:-cc}"; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'Required tool not found: %s. Load it on this node and rerun setup.\n' "$tool" >&2
        exit 1
    fi
done
case "$jobs" in
    ''|0|*[!0-9]*)
        printf 'BUILD_JOBS must be a positive integer.\n' >&2
        exit 2
        ;;
esac
"$cmake_bin" --version | "$python_bin" -c '
import re, sys
version = re.search(r"cmake version (\d+)\.(\d+)", sys.stdin.read())
if not version or tuple(map(int, version.groups())) < (3, 22):
    sys.exit("CMake 3.22 or newer is required")
'

supports_cxx20() {
    command -v "$1" >/dev/null 2>&1 &&
        "$1" -std=c++20 -x c++ -fsyntax-only - >/dev/null 2>&1 <<'CPP'
#include <vector>

template <typename T>
constexpr bool has_value = requires { T::value; };

int main() {
    std::vector<int> values{0, 1};
    std::erase(values, 0);
    static_assert(!has_value<int>);
}
CPP
}

cxx_bin=${CXX:-}
if [ -n "$cxx_bin" ]; then
    if ! supports_cxx20 "$cxx_bin"; then
        printf 'CXX=%s failed the C++20 compiler and standard library check.\n' "$cxx_bin" >&2
        exit 1
    fi
else
    for candidate in c++ g++ g++-15 g++-14 g++-13 g++-12 g++-11 clang++; do
        if supports_cxx20 "$candidate"; then
            cxx_bin=$candidate
            break
        fi
    done
    if [ -z "$cxx_bin" ]; then
        printf 'Ramulator requires a compiler and standard library with C++20 support. Load a recent GCC module and rerun with CXX=g++.\n' >&2
        exit 1
    fi
fi
cxx_bin=$(command -v "$cxx_bin")
cc_bin=$(command -v "${CC:-cc}")
cxx_version=$("$cxx_bin" --version)
cc_version=$("$cc_bin" --version)
toolchain=$(printf '%s\n' "$cxx_bin" "$cxx_version" "$cc_bin" "$cc_version" | git hash-object --stdin)
toolchain_build="$root/build/toolchains/$toolchain"
printf 'Using C++ compiler %s\n' "$cxx_bin"

submodule_status=$(git submodule status --recursive)
if printf '%s\n' "$submodule_status" | grep -q '^[-+U]'; then
    git submodule update --init --recursive
fi
mkdir -p "$toolchain_build"
if [ ! -x build/venv/bin/python ]; then
    "$python_bin" -m venv build/venv
fi
venv_python="$root/build/venv/bin/python"
# Keep NumPy imports and validation within login-node thread limits.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if ! "$venv_python" -c 'import numpy, yaml' >/dev/null 2>&1; then
    "$venv_python" -m pip install numpy PyYAML
fi

ramulator_revision=$(git -C submodules/ramulator2 rev-parse HEAD)
ramulator="$toolchain_build/ramulator2-$ramulator_revision"
ramulator_build="$toolchain_build/ramulator-$ramulator_revision"
if [ ! -f "$ramulator/CMakeLists.txt" ]; then
    stage=$(mktemp -d "$toolchain_build/.ramulator.XXXXXX")
    trap 'rm -rf "$stage"' 0
    mkdir "$stage/source"
    git -C submodules/ramulator2 archive --output="$stage/source.tar" "$ramulator_revision"
    tar -xf "$stage/source.tar" -C "$stage/source"
    mv "$stage/source" "$ramulator"
    rm -f "$stage/source.tar"
    rmdir "$stage"
    trap - 0
fi

"$cmake_bin" -S "$ramulator" -B "$ramulator_build" \
    -DCMAKE_CXX_COMPILER="$cxx_bin" -DCMAKE_BUILD_TYPE=Release -DRAMULATOR_PYTHON_BINDINGS=OFF
"$cmake_bin" --build "$ramulator_build" --target ramulator --parallel "$jobs"

"$cmake_bin" -S . -B "$toolchain_build/native" -DCMAKE_CXX_COMPILER="$cxx_bin" -DCMAKE_BUILD_TYPE=Release \
    -DRAMULATOR_ROOT="$ramulator" -DRAMULATOR_LIBRARY="$ramulator/libramulator.so" \
    -DRAMULATOR_FMT_INCLUDE="$ramulator/ext/fmt/include"
"$cmake_bin" --build "$toolchain_build/native" --parallel "$jobs"

"$cmake_bin" -S submodules/HBM-Power -B "$toolchain_build/hbm-power" \
    -DCMAKE_C_COMPILER="$cc_bin" -DCMAKE_CXX_COMPILER="$cxx_bin" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 -DOPTIMIZE_FOR_NATIVE=OFF
"$cmake_bin" --build "$toolchain_build/hbm-power" --target HBM3_runner --parallel "$jobs"

native_driver="$toolchain_build/native/libhbm_epoch_driver.so"
hbm_runner="$toolchain_build/hbm-power/bin/HBM3_runner"
HBM_NATIVE_LIBRARY="$native_driver" \
    "$venv_python" scripts/validate_architecture.py --runner "$hbm_runner"

mkdir -p build/native build/hbm-power/bin
ln -sf "$native_driver" build/native/libhbm_epoch_driver.so
ln -sf "$hbm_runner" build/hbm-power/bin/HBM3_runner

printf '\nSetup complete. Submit from this directory with:\n  sbatch scripts/run_thermal_study.slurm\n'
