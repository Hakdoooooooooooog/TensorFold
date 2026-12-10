#!/bin/sh
set -eu
DIR=$(cd "$(dirname -- "$0")" && pwd)
SDK=${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT to the Hexagon SDK 6.7 directory}
OUT="$DIR/build"
mkdir -p "$OUT"

docker run --rm --platform linux/amd64 \
  -v "$SDK:/sdk:ro" \
  -v "$DIR:/work" \
  hexagon-cc:amd64 sh -eu -c '
    s=/sdk
    cc=$s/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang
    cd /work/build
    $s/ipc/fastrpc/qaic/Ubuntu/qaic -I$s/incs -I$s/incs/stddef ../hmx_prefill.idl
    CFLAGS="-mv81 -mhvx -mhvx-length=128B -mhmx -O3 -fPIC -I. -I$s/incs -I$s/incs/stddef -I$s/rtos/qurt/computev81/include/qurt -I$s/libs/qhl_hmx/inc/qhblas_hmx -I$s/libs/qhl_hvx/inc/internal"
    $cc $CFLAGS -c ../hmx_prefill_dsp.c -o dsp.o
    $cc $CFLAGS -c $s/libs/qhl_hmx/src/qhblas_hmx/qhblas_hmx_matrix_matrix_mpy_ahf.c -o qh_mpy.o
    $cc $CFLAGS -c $s/libs/qhl_hmx/src/qhblas_hmx/qhblas_hmx_matrix_matrix_mpy_hf_sm.S -o qh_sm.o
    $cc $CFLAGS -c $s/libs/qhl_hmx/src/qhblas_hmx/qhblas_hmx_transfer_row_ahf.c -o qh_row.o
    $cc -mv81 -O2 -fPIC -I. -I$s/incs -I$s/incs/stddef -c hmx_prefill_skel.c -o skel.o
    $cc -mv81 -shared -nostdlib -o libhmx_prefill_skel.so dsp.o qh_mpy.o qh_sm.o qh_row.o skel.o -lm
    ls -lh libhmx_prefill_skel.so
  '
