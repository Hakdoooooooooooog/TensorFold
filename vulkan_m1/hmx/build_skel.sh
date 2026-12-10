#!/bin/sh
set -eu
DIR=$(cd "$(dirname -- "$0")" && pwd)
SDK=${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT to the Hexagon SDK 6.7 directory}
OUT="$DIR/build"
mkdir -p "$OUT"

# Builds libhmx_prefill_skel.so using ONLY our code + MIT-licensed HMX kernels (hmx_mit_kernels.h).
# Zero Qualcomm qhblas_hmx / qhl SDK source files are compiled or linked.
docker run --rm --platform linux/amd64 \
  -v "$SDK:/sdk:ro" \
  -v "$DIR:/work" \
  hexagon-cc:amd64 sh -eu -c '
    s=/sdk
    cc=$s/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang
    cd /work/build
    $s/ipc/fastrpc/qaic/Ubuntu/qaic -I$s/incs -I$s/incs/stddef ../hmx_prefill.idl
    CFLAGS="-mv81 -mhvx -mhvx-length=128B -mhmx -O3 -fPIC -I. -I.. -I$s/incs -I$s/incs/stddef -I$s/rtos/qurt/computev81/include/qurt"
    $cc $CFLAGS -c ../hmx_prefill_dsp.c -o dsp.o
    $cc -mv81 -O2 -fPIC -I. -I$s/incs -I$s/incs/stddef -c hmx_prefill_skel.c -o skel.o
    $cc -mv81 -shared -nostdlib -o libhmx_prefill_skel.so dsp.o skel.o -lm
    ls -lh libhmx_prefill_skel.so
  '
