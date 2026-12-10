#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "AEEStdDef.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include <hexagon_types.h>
#include "hvx_hexagon_protos.h"
#include <hvx_internal.h>
#include "qhblas_hmx.h"
#include "hmx_prefill.h"

#define HMX_TILE_M 32U
#define HMX_TILE_N 64U
#define K_TILE     512U
#define VTCM_REQ   (2U * 1024U * 1024U)

typedef enum {
    LOCK_NONE = 0,
    LOCK_LEGACY = 1,
    LOCK_3 = 2,
    LOCK_4 = 3
} lock_kind_t;

static int g_pstate = 0;
static uint32_t g_ctx_id = 0;
static uint8_t *g_vtcm = NULL;
static lock_kind_t g_lkind = LOCK_NONE;

static lock_kind_t pick_lock_api(void) {
    unsigned int cap = 0;
    if (HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &cap) != AEE_SUCCESS)
        return LOCK_LEGACY;
    if (cap & HAP_COMPUTE_RES_HMX_LOCK4) return LOCK_4;
    if (cap & HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION) return LOCK_3;
    return LOCK_LEGACY;
}

static void init_bias_block(uint8_t *bias_ptr) {
    memset(bias_ptr, 0, HMX_TILE_M * HMX_TILE_N * sizeof(__fp16));
    uint32_t *bias_lo = (uint32_t *)bias_ptr;
    uint32_t *bias_hi = (uint32_t *)(bias_ptr + 128);
    for (int ch = 0; ch < 32; ch++) {
        bias_lo[ch] = 0x00003C00u; /* scale=1.0 fp16, out_bias=0 */
        bias_hi[ch] = 0x00000000u; /* in_bias=0, passthrough */
    }
}

static inline void hvx_copy_128(uint8_t *dst, const uint8_t *src, size_t bytes) {
    HVX_Vector *vd = (HVX_Vector *)dst;
    const HVX_Vector *vs = (const HVX_Vector *)src;
    size_t nvec = bytes >> 7;
    size_t i = 0;
    for (; i + 3 < nvec; i += 4) {
        HVX_Vector v0 = vs[i];
        HVX_Vector v1 = vs[i + 1];
        HVX_Vector v2 = vs[i + 2];
        HVX_Vector v3 = vs[i + 3];
        vd[i] = v0;
        vd[i + 1] = v1;
        vd[i + 2] = v2;
        vd[i + 3] = v3;
    }
    for (; i < nvec; i++) {
        vd[i] = vs[i];
    }
}

static inline void hvx_add_fp16_32x64(uint8_t *acc, const uint8_t *src) {
    HVX_Vector *va = (HVX_Vector *)acc;
    const HVX_Vector *vs = (const HVX_Vector *)src;
    for (int i = 0; i < 32; i++) {
        va[i] = Q6_Vhf_vadd_VhfVhf(va[i], vs[i]);
    }
}

static inline void hvx_store_rows_strided(__fp16 *dst, const uint8_t *src, uint32_t N, uint32_t nrows) {
    HVX_Vector *vd = (HVX_Vector *)dst;
    const HVX_Vector *vs = (const HVX_Vector *)src;
    uint32_t stride_v = N >> 6;
    for (uint32_t r = 0; r < nrows; r++) {
        vd[(size_t)r * stride_v] = vs[r];
    }
}

static inline void hvx_dequant_q4_tile_to_vtcm(uint8_t *vtcm_b, const uint8_t *src_q4) {
    const HVX_Vector *src = (const HVX_Vector *)src_q4;
    const HVX_Vector v_mask0f = Q6_V_vsplat_R(0x0F0F0F0F);

    for (int h = 0; h < 2; h++) {
        HVX_Vector *dst = (HVX_Vector *)(vtcm_b + (size_t)h * 32768U);
        for (int g = 0; g < 8; g++) {
            HVX_Vector v_sc = *src++;
            HVX_Vector v_bi = *src++;
            for (int q = 0; q < 8; q++) {
                HVX_Vector v_pack = *src++;
                HVX_Vector v_lo = Q6_V_vand_VV(v_pack, v_mask0f);
                HVX_Vector v_hi = Q6_Vub_vlsr_VubR(v_pack, 4);

                HVX_VectorPair w01 = Q6_Wuh_vunpack_Vub(v_lo);
                HVX_VectorPair w23 = Q6_Wuh_vunpack_Vub(v_hi);

                HVX_Vector f0 = Q6_Vhf_vcvt_Vuh(Q6_V_lo_W(w01));
                HVX_Vector f1 = Q6_Vhf_vcvt_Vuh(Q6_V_hi_W(w01));
                HVX_Vector f2 = Q6_Vhf_vcvt_Vuh(Q6_V_lo_W(w23));
                HVX_Vector f3 = Q6_Vhf_vcvt_Vuh(Q6_V_hi_W(w23));

                dst[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f0, v_sc), v_bi));
                dst[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f1, v_sc), v_bi));
                dst[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f2, v_sc), v_bi));
                dst[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f3, v_sc), v_bi));
                dst += 4;
            }
        }
    }
}

static void power_up_turbo(void) {
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = FALSE;
    req.dcvs_v3.sleep_disable = FALSE;
    req.dcvs_v3.set_latency = TRUE;
    req.dcvs_v3.latency = 100;
    HAP_power_set((void *)&g_pstate, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set((void *)&g_pstate, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX;
    req.hmx.power_up = TRUE;
    HAP_power_set((void *)&g_pstate, &req);
}

int hmx_prefill_open_session(int *lock_api_used) {
    *lock_api_used = 0;
    if (g_ctx_id != 0 && g_vtcm != NULL) {
        *lock_api_used = (int)g_lkind;
        return AEE_SUCCESS;
    }

    power_up_turbo();
    g_lkind = pick_lock_api();
    *lock_api_used = (int)g_lkind;

    compute_res_attr_t res_info;
    int rc = HAP_compute_res_attr_init(&res_info);
    if (rc != AEE_SUCCESS) return rc;
    rc = HAP_compute_res_attr_set_vtcm_param(&res_info, VTCM_REQ, 1);
    if (rc != AEE_SUCCESS) return rc;
    if (g_lkind == LOCK_LEGACY) {
        rc = HAP_compute_res_attr_set_hmx_param(&res_info, 1);
        if (rc != AEE_SUCCESS) return rc;
    }

    g_ctx_id = HAP_compute_res_acquire(&res_info, 100000);
    if (g_ctx_id == 0) return AEE_ERESOURCENOTFOUND;
    g_vtcm = (uint8_t *)HAP_compute_res_attr_get_vtcm_ptr(&res_info);
    if (!g_vtcm) {
        HAP_compute_res_release(g_ctx_id);
        g_ctx_id = 0;
        return AEE_ENOMEMORY;
    }
    return AEE_SUCCESS;
}

int hmx_prefill_close_session(void) {
    if (g_ctx_id != 0) {
        HAP_compute_res_release(g_ctx_id);
        g_ctx_id = 0;
        g_vtcm = NULL;
    }
    return AEE_SUCCESS;
}

int hmx_prefill_gemm_q4(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q4, int B_q4Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N
) {
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (M <= 0 || M > 128 || K <= 0 || N <= 0 || (K % (int)K_TILE) != 0 || (N & 63)) return AEE_EBADPARM;

    uint32_t n_ktiles = (uint32_t)K / K_TILE;
    uint32_t n_mtiles = ((uint32_t)M + HMX_TILE_M - 1U) / HMX_TILE_M;
    uint32_t n_ntiles = (uint32_t)N / HMX_TILE_N;
    const size_t q4_tile_bytes = 20480U;
    size_t need_q4 = (size_t)n_ntiles * (size_t)n_ktiles * q4_tile_bytes;
    if (A_fp16Len < M * K || (size_t)B_q4Len < need_q4 || C_fp16Len < M * N) return AEE_EBADPARM;

    size_t a_tile_bytes = (size_t)HMX_TILE_M * K_TILE * sizeof(__fp16);
    size_t a_all_bytes = (size_t)n_ktiles * (size_t)n_mtiles * a_tile_bytes;
    size_t bias_off_from_b = ((size_t)K_TILE * HMX_TILE_N + (size_t)HMX_TILE_M * HMX_TILE_N) * sizeof(__fp16);
    size_t c_tile_bytes = (size_t)HMX_TILE_M * HMX_TILE_N * sizeof(__fp16);

    size_t off_a_tmp = (a_all_bytes + 4095U) & ~4095U;
    size_t off_b = off_a_tmp + a_tile_bytes;
    size_t off_bias = off_b + bias_off_from_b;
    size_t off_c_hmx = off_bias + c_tile_bytes;
    size_t off_c_tmp = off_c_hmx + c_tile_bytes;
    size_t off_acc = off_c_tmp + c_tile_bytes;
    size_t total_vtcm = off_acc + (size_t)n_mtiles * c_tile_bytes;
    if (total_vtcm > VTCM_REQ) return AEE_ENOMEMORY;

    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    memset(&hmx_mutex, 0, sizeof(hmx_mutex));
    bool locked = false;
    int rc = AEE_SUCCESS;

    if (g_lkind == LOCK_4) {
        rc = HAP_compute_res_hmx_lock4(g_ctx_id, &hmx_busy, 100000);
        if (rc == AEE_SUCCESS && hmx_busy) { *hmx_busy = 1U; locked = true; }
    } else if (g_lkind == LOCK_3) {
        rc = HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && hmx_mutex.lock) { hmx_mutex.lock(hmx_mutex.mutex); locked = true; }
    } else {
        rc = HAP_compute_res_hmx_lock(g_ctx_id);
        if (rc == AEE_SUCCESS) locked = true;
    }
    if (!locked) return rc != AEE_SUCCESS ? rc : AEE_EFAILED;

    uint8_t *vtcm_a_all = g_vtcm;
    uint8_t *vtcm_a_tmp = g_vtcm + off_a_tmp;
    uint8_t *vtcm_b     = g_vtcm + off_b;
    uint8_t *vtcm_bias  = g_vtcm + off_bias;
    uint8_t *vtcm_c_hmx = g_vtcm + off_c_hmx;
    uint8_t *vtcm_c_tmp = g_vtcm + off_c_tmp;
    uint8_t *vtcm_acc   = g_vtcm + off_acc;
    init_bias_block(vtcm_bias);

    const uint8_t *b_base = (const uint8_t *)B_q4;
    __fp16 *c_out = (__fp16 *)C_fp16;

    /* 1. Pack A[M x K] into VTCM (zero-padding rows >= M) */
    for (uint32_t kti = 0; kti < n_ktiles; kti++) {
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint8_t *dst_a = vtcm_a_all + ((size_t)kti * n_mtiles + mi) * a_tile_bytes;
            for (uint32_t r = 0; r < HMX_TILE_M; r++) {
                uint32_t row = mi * HMX_TILE_M + r;
                uint8_t *dst_row = vtcm_a_tmp + (size_t)r * K_TILE * sizeof(__fp16);
                if (row < (uint32_t)M) {
                    const uint8_t *row_src = (const uint8_t *)((const __fp16 *)A_fp16
                        + (size_t)row * (size_t)K + (size_t)kti * K_TILE);
                    hvx_copy_128(dst_row, row_src, K_TILE * sizeof(__fp16));
                } else {
                    memset(dst_row, 0, K_TILE * sizeof(__fp16));
                }
            }
            qhblas_hmx_transfer_row_ahf((__fp16 *)vtcm_a_tmp, dst_a, K_TILE);
        }
    }

    /* 2. Stream Q4 B tiles -> HVX dequant into VTCM -> HMX GEMM -> HVX accumulate */
    size_t total_btiles = (size_t)n_ntiles * (size_t)n_ktiles;
    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            size_t bt_idx = (size_t)ni * n_ktiles + kti;
            if (bt_idx + 1 < total_btiles) {
                const uint8_t *next_b = b_base + (bt_idx + 1) * q4_tile_bytes;
                Q6_l2fetch_AP((void *)next_b, ((2560ULL << 32) | (2560ULL << 16) | 8ULL) & 0xFFFFFFFFFFFFULL);
            }
            hvx_dequant_q4_tile_to_vtcm(vtcm_b, b_base + bt_idx * q4_tile_bytes);

            for (uint32_t mi = 0; mi < n_mtiles; mi++) {
                uint8_t *a_tile = vtcm_a_all + ((size_t)kti * n_mtiles + mi) * a_tile_bytes;
                uint8_t *acc_tile = vtcm_acc + (size_t)mi * c_tile_bytes;
                __fp16 *mpy_out = (kti == 0) ? (__fp16 *)acc_tile : (__fp16 *)vtcm_c_tmp;
                int32_t kr = qhblas_hmx_matrix_matrix_mpy_ahf(
                    a_tile, vtcm_b, vtcm_c_hmx, mpy_out,
                    HMX_TILE_M, K_TILE, HMX_TILE_N
                );
                if (kr != 0) { rc = AEE_EFAILED; goto cleanup; }
                if (kti > 0) {
                    hvx_add_fp16_32x64(acc_tile, vtcm_c_tmp);
                }
            }
        }
        for (uint32_t mi = 0; mi < n_mtiles; mi++) {
            uint32_t row0 = mi * HMX_TILE_M;
            uint32_t nrows = (uint32_t)M - row0;
            if (nrows > HMX_TILE_M) nrows = HMX_TILE_M;
            hvx_store_rows_strided(
                c_out + (size_t)row0 * (size_t)N + (size_t)ni * HMX_TILE_N,
                vtcm_acc + (size_t)mi * c_tile_bytes,
                (uint32_t)N, nrows
            );
        }
    }

cleanup:
    if (locked) {
        if (g_lkind == LOCK_4) {
            if (hmx_busy) *hmx_busy = 0U;
            HAP_compute_res_hmx_unlock4(g_ctx_id, hmx_busy);
        } else if (g_lkind == LOCK_3) {
            if (hmx_mutex.unlock) hmx_mutex.unlock(hmx_mutex.mutex);
            HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
        } else {
            HAP_compute_res_hmx_unlock(g_ctx_id);
        }
    }
    return rc;
}
