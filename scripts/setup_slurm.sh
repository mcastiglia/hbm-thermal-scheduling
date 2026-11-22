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

for tool in git tar "${CXX:-c++}" "$cmake_bin"; do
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

submodule_status=$(git submodule status --recursive)
if printf '%s\n' "$submodule_status" | grep -q '^[-+U]'; then
    git submodule update --init --recursive
fi
mkdir -p build/vendor
if [ ! -x build/venv/bin/python ]; then
    "$python_bin" -m venv build/venv
fi
venv_python="$root/build/venv/bin/python"
if ! "$venv_python" -c 'import numpy, yaml' >/dev/null 2>&1; then
    "$venv_python" -m pip install numpy PyYAML
fi

ramulator_revision=$(git -C submodules/ramulator2 rev-parse HEAD)
ramulator="$root/build/vendor/ramulator2-$ramulator_revision"
if [ ! -f "$ramulator/CMakeLists.txt" ]; then
    stage=$(mktemp -d "$root/build/vendor/.ramulator.XXXXXX")
    trap 'rm -rf "$stage"' 0
    mkdir "$stage/source"
    git -C submodules/ramulator2 archive --output="$stage/source.tar" "$ramulator_revision"
    tar -xf "$stage/source.tar" -C "$stage/source"
    mv "$stage/source" "$ramulator"
    rm -f "$stage/source.tar"
    rmdir "$stage"
    trap - 0
fi

"$cmake_bin" -S "$ramulator" -B "build/ramulator-$ramulator_revision" \
    -DCMAKE_BUILD_TYPE=Release -DRAMULATOR_PYTHON_BINDINGS=OFF
"$cmake_bin" --build "build/ramulator-$ramulator_revision" --target ramulator --parallel "$jobs"

"$cmake_bin" -S . -B build/native -DCMAKE_BUILD_TYPE=Release \
    -DRAMULATOR_ROOT="$ramulator" -DRAMULATOR_LIBRARY="$ramulator/libramulator.so" \
    -DRAMULATOR_FMT_INCLUDE="$ramulator/ext/fmt/include"
"$cmake_bin" --build build/native --parallel "$jobs"

"$cmake_bin" -S submodules/HBM-Power -B build/hbm-power \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 -DOPTIMIZE_FOR_NATIVE=OFF
"$cmake_bin" --build build/hbm-power --target HBM3_runner --parallel "$jobs"

HBM_NATIVE_LIBRARY="$root/build/native/libhbm_epoch_driver.so" \
    "$venv_python" scripts/validate_architecture.py --runner build/hbm-power/bin/HBM3_runner

printf '\nSetup complete. Submit from this directory with:\n  sbatch scripts/run_thermal_study.slurm\n'
