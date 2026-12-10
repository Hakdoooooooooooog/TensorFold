/*
 * MIT-licensed Hexagon HMX FP16 tile matmul and HVX interleave/deinterleave kernels.
 *
 * Adapted from llama.cpp (ggml/src/ggml-hexagon/htp/hmx-utils.h and hmx-mm-f16-kernels.h):
 *
 * MIT License
 *
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#ifndef TF_HMX_MIT_KERNELS_H
#define TF_HMX_MIT_KERNELS_H

#include <stdint.h>
#include <stddef.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#define HMX_FP16_TILE_N_ROWS 32U
#define HMX_FP16_TILE_N_COLS 32U
#define HMX_FP16_TILE_N_ELMS 1024U
#define HMX_FP16_TILE_SIZE   2048U

/* HMX inline assembly macros (v73+ / v81 FP16 tile matmul) */
#define HMX_LOAD_MPY_F16(act, wt, range)              \
    "{\n"                                             \
    "    activation.hf = mxmem(" act ", " range ")\n" \
    "    weight.hf = mxmem(" wt ", " range ")\n"      \
    "}\n"

#define HMX_STORE_AFTER_F16(out, scale_reg) \
    "mxmem(" out ", " scale_reg "):after.hf = acc\n"

#define HMX_SET_BIAS(scales) \
    "bias = mxmem2(" scales ")\n"

/* Initialise 256-byte aligned VTCM area with unit FP16 scale (1.0 = 0x3C00) and zero bias. */
static inline void hmx_mit_init_unit_scales(void *out_scales) {
    volatile HVX_Vector *pv = (volatile HVX_Vector *)out_scales;
    pv[0] = Q6_V_vsplat_R(0x00003C00u); /* scale = 1.0 fp16, out_bias = 0 */
    pv[1] = Q6_V_vzero();
}

static inline void hmx_mit_set_bias(const void *vtcm_scales) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"(vtcm_scales) : "memory");
}

/*
 * Interleave a [32 x K_tile] row-major FP16 activation block (already in VTCM, 128B aligned)
 * into [K_tile/32] contiguous 2KB HMX activation tiles. K_tile must be a multiple of 64.
 */
static inline void hmx_mit_interleave_act_32xK(
    uint8_t * restrict vtcm_dst,
    const __fp16 * restrict vtcm_src,
    uint32_t k_tile
) {
    const uint32_t row_vecs = k_tile >> 6; /* 64 fp16 per HVX vector */
    for (uint32_t r1 = 0; r1 < 16U; r1++) {
        const HVX_Vector *pv0 = (const HVX_Vector *)(vtcm_src + (size_t)(2U * r1 + 0U) * k_tile);
        const HVX_Vector *pv1 = (const HVX_Vector *)(vtcm_src + (size_t)(2U * r1 + 1U) * k_tile);
        for (uint32_t cv = 0; cv < row_vecs; cv++) {
            HVX_Vector v0 = pv0[cv];
            HVX_Vector v1 = pv1[cv];
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            HVX_Vector *t0 = (HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 0U) * HMX_FP16_TILE_SIZE);
            HVX_Vector *t1 = (HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 1U) * HMX_FP16_TILE_SIZE);
            t0[r1] = Q6_V_lo_W(vp);
            t1[r1] = Q6_V_hi_W(vp);
        }
    }
}

/*
 * Multiply [32 x K_tile] HMX activation tiles by [K_tile x 32] HMX weight tiles -> [32 x 32] HMX output tile.
 * n_k_tiles = K_tile / 32 (e.g. 16 for K_tile = 512).
 */
static inline void hmx_mit_mpy_32x32(
    const uint8_t *vtcm_act,
    const uint8_t *vtcm_wgt,
    uint8_t *vtcm_out,
    uint32_t n_k_tiles
) {
    const __fp16 *act = (const __fp16 *)vtcm_act;
    const __fp16 *wgt = (const __fp16 *)vtcm_wgt;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            :
            : "r"(2047), "r"(act), "r"(wgt)
        );
        act += HMX_FP16_TILE_N_ELMS;
        wgt += HMX_FP16_TILE_N_ELMS;
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(vtcm_out), "r"(0)
        : "memory"
    );
}

/*
 * De-interleave two adjacent [32 x 32] HMX output tiles (cols 0..31 and cols 32..63)
 * into a contiguous [32 x 64] row-major FP16 block in VTCM (32 HVX vectors = 4096 bytes).
 */
static inline void hmx_mit_deinterleave_32x64(
    uint8_t * restrict dst_32x64,
    const uint8_t * restrict vtcm_out0,
    const uint8_t * restrict vtcm_out1
) {
    HVX_Vector *vd = (HVX_Vector *)dst_32x64;
    const HVX_Vector *t0 = (const HVX_Vector *)vtcm_out0;
    const HVX_Vector *t1 = (const HVX_Vector *)vtcm_out1;
    for (uint32_t r1 = 0; r1 < 16U; r1++) {
        HVX_VectorPair vp = Q6_W_vdeal_VVR(t1[r1], t0[r1], -2);
        vd[2U * r1 + 0U] = Q6_V_lo_W(vp);
        vd[2U * r1 + 1U] = Q6_V_hi_W(vp);
    }
}

#endif /* TF_HMX_MIT_KERNELS_H */
