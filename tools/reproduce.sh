#!/bin/sh
# Run from the repository root. Offline modes do not download models.
set -eu
mode=${1:-audit}
if [ "$#" -gt 0 ]; then shift; fi
export THREADS=2 TILE=64 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2

build_engine() {
    cmake -S . -B "$1" -DCMAKE_BUILD_TYPE="$2" -DWARNINGS_AS_ERRORS=ON -DBUILD_PARITY=ON \
        -DSANITIZE=OFF -DSCALAR=OFF -DSCALAR_UNPACK=OFF
    cmake --build "$1" --parallel 2
    ctest --test-dir "$1" --output-on-failure
}

case "$mode" in
    audit)
        python tools/qwen_audit.py
        python tests/test_qwen_audit.py
        python tests/check_report.py
        python tests/check_int4.py
        python tools/sensitivity.py --check
        python tests/check_quality.py
        python tests/check_parity.py
        python tools/scaling_report.py --check
        python tools/corpus_report.py --check
        python tools/centered_report.py
        python tests/check_headlines.py
        python compare/report.py --check
        ;;
    smoke|debug)
        if [ "$mode" = debug ]; then
            build_engine build-repro-debug Debug
            engine=build-repro-debug/microinfer
        else
            build_engine build Release
            engine=build/microinfer
        fi
        echo '1 3 4 5' | "$engine" tests/tiny.minf generate 5
        echo '1 3 4 5' | "$engine" tests/tiny.minf bench 17
        ;;
    parity)
        tools/build_arm_parity.sh
        ENGINE=build-parity-arm/parity_arm python tools/verify.py --strict
        ;;
    quality)
        build_engine build Release
        tools/fetch.sh
        for bits in 32 8 4; do
            python tools/export.py "models/$bits.minf" --bits "$bits"
        done
        for policy in fit4 attention8 fit4-centered; do
            python tools/int4_study.py "$policy" --export-only
        done
        python tools/ppl.py --windows 280 --models torch 32 8 attention8 fit4-centered fit4 4
        ;;
    matched)
        if [ ! -e scratch/matched/sweep.json ]; then
            compare/prepare.sh
            compare/build_replay.sh
        fi
        python compare/sweep.py "$@"
        python compare/report.py
        ;;
    *)
        echo 'usage: tools/reproduce.sh audit|smoke|debug|parity|quality|matched' >&2
        exit 1
        ;;
esac
