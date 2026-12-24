#!/bin/sh
# From the repository root, build the optional AArch64 parity executable.
set -eu
case "$(uname -m)" in
    arm64|aarch64) ;;
    *) echo "The Arm parity build requires AArch64" >&2; exit 1 ;;
esac

src=${SLEEF_SOURCE:-"$PWD/scratch/sleef"}
dep=${SLEEF_BUILD:-"$PWD/scratch/sleef-build"}
build=${PARITY_BUILD:-"$PWD/build-parity-arm"}
revision=5a1d179df9cf652951b59010a2d2075372d67f68
if [ ! -d "$src" ]; then
    git clone --depth 1 --branch 3.8 https://github.com/shibatch/sleef.git "$src"
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$revision" ]; then
    echo "Expected SLEEF 3.8 at $revision in $src" >&2
    exit 1
fi
cmake -S "$src" -B "$dep" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DSLEEF_BUILD_TESTS=OFF -DSLEEF_BUILD_DFT=OFF -DSLEEF_BUILD_QUAD=OFF \
    -DSLEEF_BUILD_GNUABI_LIBS=OFF
cmake --build "$dep" --target sleef --parallel 1
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DWARNINGS_AS_ERRORS=ON \
    -DBUILD_PARITY=ON -DSLEEF_ROOT="$dep"
cmake --build "$build" --parallel 1
ctest --test-dir "$build" --output-on-failure
