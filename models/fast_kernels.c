#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

/*
 * Fast C/OpenMP Matrix-Free Non-Backtracking Cavity, Exact Untruncated Official
 * Mem-GF / Turbo-CF / GF-CF / SVD-AE / LGCN-IDE Baselines & Full-Ranking Kernels.
 */

static inline void sift_down(float* val, int32_t* idx, int k, int pos) {
    while ((pos << 1) + 1 < k) {
        int left = (pos << 1) + 1;
        int right = left + 1;
        int smallest = left;
        if (right < k && (val[right] < val[left] || (val[right] == val[left] && idx[right] > idx[left]))) {
            smallest = right;
        }
        if (val[pos] < val[smallest] || (val[pos] == val[smallest] && idx[pos] > idx[smallest])) {
            break;
        }
        float tv = val[pos]; val[pos] = val[smallest]; val[smallest] = tv;
        int32_t ti = idx[pos]; idx[pos] = idx[smallest]; idx[smallest] = ti;
        pos = smallest;
    }
}

static inline void sort_int32_small(int32_t* arr, int n) {
    for (int i = 1; i < n; ++i) {
        int32_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

static inline void synth_spectral_8way(
    int N_i, int R_rank, const double* proj, const float* vt_svd, const float* w_out, float* out_row
) {
    memset(out_row, 0, sizeof(float) * N_i);
    int k = 0;
    for (; k + 8 <= R_rank; k += 8) {
        const float* v0 = vt_svd + (size_t)(k + 0) * N_i;
        const float* v1 = vt_svd + (size_t)(k + 1) * N_i;
        const float* v2 = vt_svd + (size_t)(k + 2) * N_i;
        const float* v3 = vt_svd + (size_t)(k + 3) * N_i;
        const float* v4 = vt_svd + (size_t)(k + 4) * N_i;
        const float* v5 = vt_svd + (size_t)(k + 5) * N_i;
        const float* v6 = vt_svd + (size_t)(k + 6) * N_i;
        const float* v7 = vt_svd + (size_t)(k + 7) * N_i;
        float p0 = (float)proj[k + 0], p1 = (float)proj[k + 1], p2 = (float)proj[k + 2], p3 = (float)proj[k + 3];
        float p4 = (float)proj[k + 4], p5 = (float)proj[k + 5], p6 = (float)proj[k + 6], p7 = (float)proj[k + 7];
        #pragma omp simd
        for (int i = 0; i < N_i; ++i) {
            out_row[i] += p0 * v0[i] + p1 * v1[i] + p2 * v2[i] + p3 * v3[i]
                        + p4 * v4[i] + p5 * v5[i] + p6 * v6[i] + p7 * v7[i];
        }
    }
    for (; k < R_rank; ++k) {
        const float* vk = vt_svd + (size_t)k * N_i;
        float pk = (float)proj[k];
        #pragma omp simd
        for (int i = 0; i < N_i; ++i) {
            out_row[i] += pk * vk[i];
        }
    }
    if (w_out != NULL) {
        #pragma omp simd
        for (int i = 0; i < N_i; ++i) {
            out_row[i] *= w_out[i];
        }
    }
}

static inline void dot_spectral_8way(
    int N_i, int R_rank, const float* x_row, float scale_in, const float* vt_svd, const float* spec_gains, double* proj
) {
    int k = 0;
    double sc = (double)scale_in;
    for (; k + 8 <= R_rank; k += 8) {
        const float* v0 = vt_svd + (size_t)(k + 0) * N_i;
        const float* v1 = vt_svd + (size_t)(k + 1) * N_i;
        const float* v2 = vt_svd + (size_t)(k + 2) * N_i;
        const float* v3 = vt_svd + (size_t)(k + 3) * N_i;
        const float* v4 = vt_svd + (size_t)(k + 4) * N_i;
        const float* v5 = vt_svd + (size_t)(k + 5) * N_i;
        const float* v6 = vt_svd + (size_t)(k + 6) * N_i;
        const float* v7 = vt_svd + (size_t)(k + 7) * N_i;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
        #pragma omp simd reduction(+:s0,s1,s2,s3,s4,s5,s6,s7)
        for (int i = 0; i < N_i; ++i) {
            double xi = (double)x_row[i] * sc;
            s0 += xi * (double)v0[i]; s1 += xi * (double)v1[i];
            s2 += xi * (double)v2[i]; s3 += xi * (double)v3[i];
            s4 += xi * (double)v4[i]; s5 += xi * (double)v5[i];
            s6 += xi * (double)v6[i]; s7 += xi * (double)v7[i];
        }
        proj[k + 0] = s0 * (double)spec_gains[k + 0];
        proj[k + 1] = s1 * (double)spec_gains[k + 1];
        proj[k + 2] = s2 * (double)spec_gains[k + 2];
        proj[k + 3] = s3 * (double)spec_gains[k + 3];
        proj[k + 4] = s4 * (double)spec_gains[k + 4];
        proj[k + 5] = s5 * (double)spec_gains[k + 5];
        proj[k + 6] = s6 * (double)spec_gains[k + 6];
        proj[k + 7] = s7 * (double)spec_gains[k + 7];
    }
    for (; k < R_rank; ++k) {
        const float* vk = vt_svd + (size_t)k * N_i;
        double s = 0.0;
        #pragma omp simd reduction(+:s)
        for (int i = 0; i < N_i; ++i) {
            s += ((double)x_row[i] * sc) * (double)vk[i];
        }
        proj[k] = s * (double)spec_gains[k];
    }
}

/* 1. Sparse CSR x Dense Matrix Multiplication: Y (n_rows x B) = A (n_rows x n_cols) * X (n_cols x B) */
void csr_mm_dense(
    int n_rows, int B,
    const int32_t* indptr, const int32_t* indices, const float* data,
    const float* X, float* Y
) {
    #pragma omp parallel for schedule(guided, 64)
    for (int r = 0; r < n_rows; ++r) {
        float* y_row = Y + (size_t)r * B;
        memset(y_row, 0, sizeof(float) * B);
        int start = indptr[r];
        int end = indptr[r + 1];
        for (int p = start; p < end; ++p) {
            int c = indices[p];
            float v = data[p];
            const float* x_row = X + (size_t)c * B;
            #pragma omp simd
            for (int b = 0; b < B; ++b) {
                y_row[b] += v * x_row[b];
            }
        }
    }
}

/* 1b. Exact Untruncated Gram SpMM: W_T (N_i x B) = R_bar^T * (R_bar * Q_T) */
void csr_spmm_gram_transposed(
    int N_u, int N_i, int B,
    const int32_t* r_indptr, const int32_t* r_indices, const float* r_data,
    const int32_t* rt_indptr, const int32_t* rt_indices, const float* rt_data,
    const float* Q_T,
    float* Y_T,
    float* W_T
) {
    csr_mm_dense(N_u, B, r_indptr, r_indices, r_data, Q_T, Y_T);
    csr_mm_dense(N_i, B, rt_indptr, rt_indices, rt_data, Y_T, W_T);
}

/* Cache-Blocked 32x32 Parallel 2D Transpose (Zero Cache-Line Thrashing) */
static void transpose_f32_2d(int R, int C, const float* src, float* dst) {
    const int TILE = 32;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int r0 = 0; r0 < R; r0 += TILE) {
        for (int c0 = 0; c0 < C; c0 += TILE) {
            int r_max = (r0 + TILE < R) ? (r0 + TILE) : R;
            int c_max = (c0 + TILE < C) ? (c0 + TILE) : C;
            for (int r = r0; r < r_max; ++r) {
                const float* s_row = src + (size_t)r * C;
                for (int c = c0; c < c_max; ++c) {
                    dst[(size_t)c * R + r] = s_row[c];
                }
            }
        }
    }
}

/* 2. Fused Matrix-Free Bipartite Non-Backtracking Cavity 1-Hop & Localized 2-Hop Operator */
void fast_cavity_1hop_and_2hop(
    int B, int N_u, int N_i, int M_keep,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const float* w_in,
    const int32_t* rt_indptr, const int32_t* rt_indices, const float* rt_data,
    const int32_t* r_indptr,  const int32_t* r_indices,  const float* r_data,
    const float* d_I2,        const float* d_U2,
    float* X1_raw,
    float* X2_raw_loc,
    float* X1_cav,
    float* X2_cav_loc
) {
    #pragma omp parallel
    {
        float* y1_raw = (float*)malloc(sizeof(float) * N_u);
        float* y1_cav = (float*)malloc(sizeof(float) * N_u);
        float* y2_raw = (float*)malloc(sizeof(float) * N_u);
        float* y2_cav = (float*)malloc(sizeof(float) * N_u);
        float* x0_cav_dense = (float*)calloc(N_i, sizeof(float));
        float* item_ret = (float*)malloc(sizeof(float) * M_keep);
        float* heap_v = (float*)malloc(sizeof(float) * M_keep);
        int32_t* heap_i = (int32_t*)malloc(sizeof(int32_t) * M_keep);
        float* heap_v_raw = (float*)malloc(sizeof(float) * M_keep);
        int32_t* heap_i_raw = (int32_t*)malloc(sizeof(int32_t) * M_keep);

        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            float* x1_r = X1_raw + (size_t)b * N_i;
            float* x2_r = X2_raw_loc + (size_t)b * N_i;
            float* x1_c = X1_cav + (size_t)b * N_i;
            float* x2_c = X2_cav_loc + (size_t)b * N_i;

            int s0 = x0_indptr[b];
            int e0 = x0_indptr[b + 1];

            memset(y1_raw, 0, sizeof(float) * N_u);
            memset(y1_cav, 0, sizeof(float) * N_u);
            for (int p = s0; p < e0; ++p) {
                int i = x0_indices[p];
                float v_raw = x0_data[p];
                float v_cav = v_raw * w_in[i];
                int rs = rt_indptr[i];
                int re = rt_indptr[i + 1];
                for (int q = rs; q < re; ++q) {
                    int u = rt_indices[q];
                    float w = rt_data[q];
                    y1_raw[u] += v_raw * w;
                    y1_cav[u] += v_cav * w;
                }
            }

            memset(x1_r, 0, sizeof(float) * N_i);
            memset(x1_c, 0, sizeof(float) * N_i);
            for (int u = 0; u < N_u; ++u) {
                float yr = y1_raw[u];
                float yc = y1_cav[u];
                if (yr == 0.0f && yc == 0.0f) continue;
                int rs = r_indptr[u];
                int re = r_indptr[u + 1];
                for (int q = rs; q < re; ++q) {
                    int i = r_indices[q];
                    float w = r_data[q];
                    x1_r[i] += yr * w;
                    x1_c[i] += yc * w;
                }
            }

            for (int p = s0; p < e0; ++p) {
                int i = x0_indices[p];
                float v_cav = x0_data[p] * w_in[i];
                x0_cav_dense[i] = v_cav;
                x1_c[i] -= d_I2[i] * v_cav;
            }

            for (int j = 0; j < M_keep; ++j) {
                heap_v[j] = 0.0f; heap_i[j] = -1;
                heap_v_raw[j] = 0.0f; heap_i_raw[j] = -1;
            }
            float min_c = 0.0f, min_r = 0.0f;
            for (int i = 0; i < N_i; ++i) {
                float vc = x1_c[i];
                if (__builtin_expect(vc > min_c, 0)) {
                    heap_v[0] = vc; heap_i[0] = i;
                    sift_down(heap_v, heap_i, M_keep, 0);
                    min_c = heap_v[0];
                }
                float vr = x1_r[i];
                if (__builtin_expect(vr > min_r, 0)) {
                    heap_v_raw[0] = vr; heap_i_raw[0] = i;
                    sift_down(heap_v_raw, heap_i_raw, M_keep, 0);
                    min_r = heap_v_raw[0];
                }
            }

            sort_int32_small(heap_i, M_keep);
            sort_int32_small(heap_i_raw, M_keep);

            memset(y2_raw, 0, sizeof(float) * N_u);
            memset(y2_cav, 0, sizeof(float) * N_u);
            for (int j = 0; j < M_keep; ++j) {
                int ic = heap_i[j];
                item_ret[j] = 0.0f;
                if (ic >= 0) {
                    float vc = x1_c[ic];
                    float x0c = x0_cav_dense[ic];
                    int rs = rt_indptr[ic];
                    int re = rt_indptr[ic + 1];
                    float ret_acc = 0.0f;
                    for (int q = rs; q < re; ++q) {
                        int u_idx = rt_indices[q];
                        float w = rt_data[q];
                        /* Exact Hashimoto 3rd-step non-backtracking message:
                           m_{ic -> u}^{(3)} = w * (vc - w * (y1_cav[u] - w * x0c)) */
                        float m_edge = vc - w * (y1_cav[u_idx] - w * x0c);
                        y2_cav[u_idx] += m_edge * w;
                        /* Exact Hashimoto 4th-step return echo along (u -> ic): w^2 * m_edge */
                        ret_acc += m_edge * w * w;
                    }
                    item_ret[j] = ret_acc;
                }
                int ir = heap_i_raw[j];
                if (ir >= 0) {
                    float vr = x1_r[ir];
                    int rs = rt_indptr[ir];
                    int re = rt_indptr[ir + 1];
                    for (int q = rs; q < re; ++q) {
                        y2_raw[rt_indices[q]] += vr * rt_data[q];
                    }
                }
            }

            (void)d_U2; /* Active Top-M cavity return w^2 * y1_cav[u] subtracted inline above */

            memset(x2_r, 0, sizeof(float) * N_i);
            memset(x2_c, 0, sizeof(float) * N_i);
            for (int u = 0; u < N_u; ++u) {
                float yr = y2_raw[u];
                float yc = y2_cav[u];
                if (yr == 0.0f && yc == 0.0f) continue;
                int rs = r_indptr[u];
                int re = r_indptr[u + 1];
                for (int q = rs; q < re; ++q) {
                    int i = r_indices[q];
                    float w = r_data[q];
                    x2_r[i] += yr * w;
                    x2_c[i] += yc * w;
                }
            }

            for (int j = 0; j < M_keep; ++j) {
                int ic = heap_i[j];
                if (ic >= 0) {
                    x2_c[ic] -= item_ret[j];
                }
            }
            for (int p = s0; p < e0; ++p) {
                x0_cav_dense[x0_indices[p]] = 0.0f;
            }
        }

        free(y1_raw); free(y1_cav); free(y2_raw); free(y2_cav);
        free(x0_cav_dense); free(item_ret);
        free(heap_v); free(heap_i); free(heap_v_raw); free(heap_i_raw);
    }
}

/* 2b. Fused 1-Hop & 2-Hop Cavity + Official LGCN-IDE in a Single Graph Pass */
void fast_cavity_1hop_2hop_and_lgcn(
    int B, int N_u, int N_i, int M_keep,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const float* w_in, const float* d_i_norm_pow,
    const int32_t* rt_indptr, const int32_t* rt_indices, const float* rt_data,
    const int32_t* r_indptr,  const int32_t* r_indices,  const float* r_data,
    const float* d_I2,        const float* d_U2,
    float* X1_raw,
    float* X2_raw_loc,
    float* X1_cav,
    float* X2_cav_loc,
    float* S_lgcn_out
) {
    #pragma omp parallel
    {
        float* y1_raw  = (float*)malloc(sizeof(float) * N_u);
        float* y1_cav  = (float*)malloc(sizeof(float) * N_u);
        float* y1_lgcn = (float*)malloc(sizeof(float) * N_u);
        float* y2_raw  = (float*)malloc(sizeof(float) * N_u);
        float* y2_cav  = (float*)malloc(sizeof(float) * N_u);
        float* x0_cav_dense = (float*)calloc(N_i, sizeof(float));
        float* item_ret = (float*)malloc(sizeof(float) * M_keep);
        float* heap_v = (float*)malloc(sizeof(float) * M_keep);
        int32_t* heap_i = (int32_t*)malloc(sizeof(int32_t) * M_keep);
        float* heap_v_raw = (float*)malloc(sizeof(float) * M_keep);
        int32_t* heap_i_raw = (int32_t*)malloc(sizeof(int32_t) * M_keep);

        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            float* x1_r = X1_raw + (size_t)b * N_i;
            float* x2_r = X2_raw_loc + (size_t)b * N_i;
            float* x1_c = X1_cav + (size_t)b * N_i;
            float* x2_c = X2_cav_loc + (size_t)b * N_i;
            float* s_lg = S_lgcn_out + (size_t)b * N_i;

            int s0 = x0_indptr[b];
            int e0 = x0_indptr[b + 1];

            memset(y1_raw,  0, sizeof(float) * N_u);
            memset(y1_cav,  0, sizeof(float) * N_u);
            memset(y1_lgcn, 0, sizeof(float) * N_u);
            for (int p = s0; p < e0; ++p) {
                int i = x0_indices[p];
                float v_raw  = x0_data[p];
                float v_cav  = v_raw * w_in[i];
                float v_lgcn = v_raw * d_i_norm_pow[i];
                int rs = rt_indptr[i];
                int re = rt_indptr[i + 1];
                for (int q = rs; q < re; ++q) {
                    int u = rt_indices[q];
                    float w = rt_data[q];
                    y1_raw[u]  += v_raw * w;
                    y1_cav[u]  += v_cav * w;
                    y1_lgcn[u] += v_lgcn * w;
                }
            }

            memset(x1_r, 0, sizeof(float) * N_i);
            memset(x1_c, 0, sizeof(float) * N_i);
            memset(s_lg, 0, sizeof(float) * N_i);
            for (int u = 0; u < N_u; ++u) {
                float yr = y1_raw[u];
                float yc = y1_cav[u];
                float yl = y1_lgcn[u];
                if (yr == 0.0f && yc == 0.0f && yl == 0.0f) continue;
                int rs = r_indptr[u];
                int re = r_indptr[u + 1];
                for (int q = rs; q < re; ++q) {
                    int i = r_indices[q];
                    float w = r_data[q];
                    x1_r[i] += yr * w;
                    x1_c[i] += yc * w;
                    s_lg[i] += yl * w;
                }
            }

            for (int p = s0; p < e0; ++p) {
                int i = x0_indices[p];
                float v_cav = x0_data[p] * w_in[i];
                x0_cav_dense[i] = v_cav;
                x1_c[i] -= d_I2[i] * v_cav;
            }

            for (int j = 0; j < M_keep; ++j) {
                heap_v[j] = 0.0f; heap_i[j] = -1;
                heap_v_raw[j] = 0.0f; heap_i_raw[j] = -1;
            }
            float min_c = 0.0f, min_r = 0.0f;
            for (int i = 0; i < N_i; ++i) {
                float vc = x1_c[i];
                if (__builtin_expect(vc > min_c, 0)) {
                    heap_v[0] = vc; heap_i[0] = i;
                    sift_down(heap_v, heap_i, M_keep, 0);
                    min_c = heap_v[0];
                }
                float vr = x1_r[i];
                if (__builtin_expect(vr > min_r, 0)) {
                    heap_v_raw[0] = vr; heap_i_raw[0] = i;
                    sift_down(heap_v_raw, heap_i_raw, M_keep, 0);
                    min_r = heap_v_raw[0];
                }
            }

            sort_int32_small(heap_i, M_keep);
            sort_int32_small(heap_i_raw, M_keep);

            memset(y2_raw, 0, sizeof(float) * N_u);
            memset(y2_cav, 0, sizeof(float) * N_u);
            for (int j = 0; j < M_keep; ++j) {
                int ic = heap_i[j];
                item_ret[j] = 0.0f;
                if (ic >= 0) {
                    float vc = x1_c[ic];
                    float x0c = x0_cav_dense[ic];
                    int rs = rt_indptr[ic];
                    int re = rt_indptr[ic + 1];
                    float ret_acc = 0.0f;
                    for (int q = rs; q < re; ++q) {
                        int u_idx = rt_indices[q];
                        float w = rt_data[q];
                        /* Exact Hashimoto 3rd-step non-backtracking message:
                           m_{ic -> u}^{(3)} = w * (vc - w * (y1_cav[u] - w * x0c)) */
                        float m_edge = vc - w * (y1_cav[u_idx] - w * x0c);
                        y2_cav[u_idx] += m_edge * w;
                        /* Exact Hashimoto 4th-step return echo along (u -> ic): w^2 * m_edge */
                        ret_acc += m_edge * w * w;
                    }
                    item_ret[j] = ret_acc;
                }
                int ir = heap_i_raw[j];
                if (ir >= 0) {
                    float vr = x1_r[ir];
                    int rs = rt_indptr[ir];
                    int re = rt_indptr[ir + 1];
                    for (int q = rs; q < re; ++q) {
                        y2_raw[rt_indices[q]] += vr * rt_data[q];
                    }
                }
            }

            (void)d_U2; /* Active Top-M cavity return w^2 * y1_cav[u] subtracted inline above */

            memset(x2_r, 0, sizeof(float) * N_i);
            memset(x2_c, 0, sizeof(float) * N_i);
            for (int u = 0; u < N_u; ++u) {
                float yr = y2_raw[u];
                float yc = y2_cav[u];
                if (yr == 0.0f && yc == 0.0f) continue;
                int rs = r_indptr[u];
                int re = r_indptr[u + 1];
                for (int q = rs; q < re; ++q) {
                    int i = r_indices[q];
                    float w = r_data[q];
                    x2_r[i] += yr * w;
                    x2_c[i] += yc * w;
                }
            }

            for (int j = 0; j < M_keep; ++j) {
                int ic = heap_i[j];
                if (ic >= 0) {
                    x2_c[ic] -= item_ret[j];
                }
            }
            for (int p = s0; p < e0; ++p) {
                x0_cav_dense[x0_indices[p]] = 0.0f;
            }
        }

        free(y1_raw); free(y1_cav); free(y1_lgcn); free(y2_raw); free(y2_cav);
        free(x0_cav_dense); free(item_ret);
        free(heap_v); free(heap_i); free(heap_v_raw); free(heap_i_raw);
    }
}

/* 3. Per-User Deterministic Spectral Projection (8-way Unrolled) */
void fast_per_user_spectral_projection(
    int B, int N_i, int R_rank,
    const float* X_in,
    float scale_in,
    const float* vt_svd,
    const float* spec_gains,
    const float* w_out,
    float* X_spec_out
) {
    #pragma omp parallel
    {
        double* proj = (double*)malloc(sizeof(double) * R_rank);
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            const float* x_row = X_in + (size_t)b * N_i;
            float* out_row = X_spec_out + (size_t)b * N_i;
            dot_spectral_8way(N_i, R_rank, x_row, scale_in, vt_svd, spec_gains, proj);
            synth_spectral_8way(N_i, R_rank, proj, vt_svd, w_out, out_row);
        }
        free(proj);
    }
}

/* 3b. Sparse Input Spectral Projection (8-way Unrolled) */
void fast_sparse_spectral_projection(
    int B, int N_i, int R_rank,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const float* w_in_scale,
    const float* vt_svd,
    const float* spec_gains,
    const float* w_out,
    float* X_spec_out
) {
    #pragma omp parallel
    {
        double* proj = (double*)malloc(sizeof(double) * R_rank);
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            int s0 = x0_indptr[b];
            int e0 = x0_indptr[b + 1];
            float* out_row = X_spec_out + (size_t)b * N_i;
            for (int k = 0; k < R_rank; ++k) {
                const float* v_row = vt_svd + (size_t)k * N_i;
                double sum = 0.0;
                for (int p = s0; p < e0; ++p) {
                    int i = x0_indices[p];
                    sum += (double)(x0_data[p] * w_in_scale[i]) * (double)v_row[i];
                }
                proj[k] = sum * (double)spec_gains[k];
            }
            synth_spectral_8way(N_i, R_rank, proj, vt_svd, w_out, out_row);
        }
        free(proj);
    }
}

/* Persistent workspace for fast_exact_untruncated_memgf_and_turbocf & fast_official_lgcn_gfcf_svdae */
static float* g_Q_T = NULL;
static float* g_W_T = NULL;
static float* g_Pq  = NULL;
static float* g_X1  = NULL;
static float* g_Y_T = NULL;
static size_t g_cap_NiB = 0;
static size_t g_cap_NuB = 0;

static void ensure_persistent_spmm_buffers(size_t req_NiB, size_t req_NuB) {
    if (req_NiB > g_cap_NiB) {
        free(g_Q_T); free(g_W_T); free(g_Pq); free(g_X1);
        g_Q_T = (float*)malloc(sizeof(float) * req_NiB);
        g_W_T = (float*)malloc(sizeof(float) * req_NiB);
        g_Pq  = (float*)malloc(sizeof(float) * req_NiB);
        g_X1  = (float*)malloc(sizeof(float) * req_NiB);
        g_cap_NiB = req_NiB;
    }
    if (req_NuB > g_cap_NuB) {
        free(g_Y_T);
        g_Y_T = (float*)malloc(sizeof(float) * req_NuB);
        g_cap_NuB = req_NuB;
    }
}

/* 4. Official LGCN-IDE, GF-CF & SVD-AE on s=1.0 (reuses g_X1 from step 2 and SIMD csr_spmm_gram_transposed) */
void fast_official_lgcn_gfcf_svdae(
    int B, int N_u, int N_i, int R_rank,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const float* d_i_norm_pow,
    const float* d_i_a,
    const float* d_i_inva,
    const int32_t* rt_indptr, const int32_t* rt_indices, const float* rt_data,
    const int32_t* r_indptr,  const int32_t* r_indices,  const float* r_data,
    const float* vt_svd,
    const float* s_svd,
    const float* ut_m_svdae,
    float* S_lgcn_out,
    float* B5_gfcf_out,
    float* S_svdae_out
) {
    ensure_persistent_spmm_buffers((size_t)N_i * B, (size_t)N_u * B);
    float* Q_T   = g_Q_T;
    float* W_T   = g_W_T;
    float* Y_T   = g_Y_T;
    float* X1_s1 = g_X1;

    memset(Y_T, 0, sizeof(float) * (size_t)N_u * B);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int p = x0_indptr[b]; p < x0_indptr[b + 1]; ++p) {
            int i = x0_indices[p];
            float v = x0_data[p] * d_i_norm_pow[i];
            for (int q = rt_indptr[i]; q < rt_indptr[i + 1]; ++q) {
                Y_T[(size_t)rt_indices[q] * B + b] += v * rt_data[q];
            }
        }
    }
    csr_mm_dense(N_i, B, rt_indptr, rt_indices, rt_data, Y_T, W_T);
    transpose_f32_2d(N_i, B, W_T, S_lgcn_out);

    #pragma omp parallel
    {
        double* p_gf  = (double*)malloc(sizeof(double) * R_rank);
        double* p_svd = (double*)malloc(sizeof(double) * R_rank);

        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            int s0 = x0_indptr[b];
            int e0 = x0_indptr[b + 1];
            float* b5   = B5_gfcf_out + (size_t)b * N_i;
            float* s_sv = S_svdae_out + (size_t)b * N_i;
            const float* x1_s1_row = X1_s1 + (size_t)b * N_i;

            for (int k = 0; k < R_rank; ++k) {
                const float* v_row = vt_svd + (size_t)k * N_i;
                double sum_gf = 0.0, sum_svd = 0.0;
                for (int p = s0; p < e0; ++p) {
                    int i = x0_indices[p];
                    double x_val = (double)x0_data[p];
                    double vk_i  = (double)v_row[i];
                    sum_gf  += (x_val * (double)d_i_a[i]) * vk_i;
                    sum_svd += (x_val * (double)d_i_norm_pow[i]) * vk_i;
                }
                double sk = (double)s_svd[k];
                p_gf[k]  = sum_gf * sk;
                p_svd[k] = sum_svd;
            }
            synth_spectral_8way(N_i, R_rank, p_gf, vt_svd, d_i_inva, b5);
            #pragma omp simd
            for (int i = 0; i < N_i; ++i) {
                b5[i] = x1_s1_row[i] + 0.10f * b5[i];
            }
            synth_spectral_8way(N_i, R_rank, p_svd, ut_m_svdae, NULL, s_sv);
        }
        free(p_gf); free(p_svd);
    }
}

/* 5. Project Lanczos/polynomial reference kernels; pinned official references are verified separately. */
static void eval_poly_tridiag(int K, const double* T, int n_coeffs, const double* coeffs, double* f_T_e1) {
    double T_pow[36];
    double T_next[36];
    double f_T[36];
    for (int i = 0; i < K * K; ++i) {
        T_pow[i] = T[i];
        f_T[i] = coeffs[0] * T[i];
    }
    for (int c = 1; c < n_coeffs; ++c) {
        for (int r = 0; r < K; ++r) {
            for (int col = 0; col < K; ++col) {
                double s = 0.0;
                for (int m = 0; m < K; ++m) {
                    s += T_pow[r * K + m] * T[m * K + col];
                }
                T_next[r * K + col] = s;
            }
        }
        for (int i = 0; i < K * K; ++i) {
            T_pow[i] = T_next[i];
            f_T[i] += coeffs[c] * T_pow[i];
        }
    }
    for (int r = 0; r < K; ++r) {
        f_T_e1[r] = f_T[r * K + 0];
    }
}

void fast_exact_untruncated_memgf_and_turbocf(
    int B, int N_u, int N_i,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const float* X1_raw,
    const int32_t* r_indptr,  const int32_t* r_indices,  const float* r_data,
    const int32_t* rt_indptr, const int32_t* rt_indices, const float* rt_data,
    float* X2_raw_exact,
    float* X3_raw_exact,
    float* Out_memgf2,
    float* Out_memgf3,
    float* Out_memgf5
) {
    (void)X1_raw;
    const double coeffs_2[2] = {2.0, -1.0};
    const double coeffs_3[3] = {0.7067, 0.1003, -0.0107};
    const double coeffs_5[5] = {
        7.974865109143177,
        3.1018304070759397,
        -11.201654823809385,
        6.208991135386687,
        -1.06302647725054
    };

    ensure_persistent_spmm_buffers((size_t)N_i * B, (size_t)N_u * B);
    float* Q_T    = g_Q_T;
    float* W_T    = g_W_T;
    float* Pq_BNi = g_Pq;
    float* X1_op  = g_X1;
    float* Y_T    = g_Y_T;

    /* 0. Compute exact 1-hop X1_op = x0 * rt * r using sparse-first + dense-second batch SpMM */
    memset(Y_T, 0, sizeof(float) * (size_t)N_u * B);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        for (int p = x0_indptr[b]; p < x0_indptr[b + 1]; ++p) {
            int i = x0_indices[p];
            float v = x0_data[p];
            for (int q = rt_indptr[i]; q < rt_indptr[i + 1]; ++q) {
                Y_T[(size_t)rt_indices[q] * B + b] += v * rt_data[q];
            }
        }
    }
    csr_mm_dense(N_i, B, rt_indptr, rt_indices, rt_data, Y_T, Q_T);
    transpose_f32_2d(N_i, B, Q_T, X1_op);

    /* 1. Compute exact untruncated X2_raw_exact = P * X1_op (Q_T already holds X1_op^T!) */
    csr_spmm_gram_transposed(N_u, N_i, B, r_indptr, r_indices, r_data, rt_indptr, rt_indices, rt_data, Q_T, Y_T, W_T);
    transpose_f32_2d(N_i, B, W_T, X2_raw_exact);

    /* 2. Compute exact untruncated X3_raw_exact = P * X2_raw_exact */
    csr_spmm_gram_transposed(N_u, N_i, B, r_indptr, r_indices, r_data, rt_indptr, rt_indices, rt_data, W_T, Y_T, Q_T);
    transpose_f32_2d(N_i, B, Q_T, X3_raw_exact);

    double* norm_r_arr = (double*)calloc(B, sizeof(double));
    double* alpha_all  = (double*)calloc((size_t)B * 6, sizeof(double));
    double* beta_all   = (double*)calloc((size_t)B * 6, sizeof(double));
    /* Store exact basis expansion coefficients for q1 and q2:
     * q1[i] = k11[b]*x1[i] + k10[b]*q0[i]
     * q2[i] = k22[b]*x2[i] + k21[b]*x1[i] + k20[b]*q0[i]
     * And Out_memgf2 holds q3, Out_memgf3 holds q4, Out_memgf5 holds q5!
     */
    double* k11_arr = (double*)calloc(B, sizeof(double));
    double* k10_arr = (double*)calloc(B, sizeof(double));
    double* k22_arr = (double*)calloc(B, sizeof(double));
    double* k21_arr = (double*)calloc(B, sizeof(double));
    double* k20_arr = (double*)calloc(B, sizeof(double));

    /* 3. Exact Lanczos steps j=0, 1, 2 -> store q3 in Out_memgf2 */
    #pragma omp parallel
    {
        float* q0_loc = (float*)calloc(N_i, sizeof(float));
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            int s0 = x0_indptr[b];
            int e0 = x0_indptr[b + 1];
            float* q3 = Out_memgf2 + (size_t)b * N_i;
            if (e0 <= s0) {
                memset(q3, 0, sizeof(float) * N_i);
                continue;
            }
            const float* x1 = X1_op + (size_t)b * N_i;
            const float* x2 = X2_raw_exact + (size_t)b * N_i;
            const float* x3 = X3_raw_exact + (size_t)b * N_i;

            double norm_sq = 0.0;
            for (int p = s0; p < e0; ++p) {
                double v = (double)x0_data[p];
                norm_sq += v * v;
            }
            double norm_r_u = sqrt(fmax(norm_sq, 1e-20));
            norm_r_arr[b] = norm_r_u;
            float inv_norm = (float)(1.0 / norm_r_u);

            for (int p = s0; p < e0; ++p) {
                q0_loc[x0_indices[p]] = x0_data[p] * inv_norm;
            }

            double a0 = 0.0;
            for (int p = s0; p < e0; ++p) {
                int i = x0_indices[p];
                a0 += (double)q0_loc[i] * (double)(x1[i] * inv_norm);
            }
            double norm_w0_sq = 0.0;
            #pragma omp simd reduction(+:norm_w0_sq)
            for (int i = 0; i < N_i; ++i) {
                double wi = (double)(x1[i] * inv_norm) - a0 * (double)q0_loc[i];
                norm_w0_sq += wi * wi;
            }
            double b0 = sqrt(fmax(norm_w0_sq, 1e-20));
            double k11 = 1.0 / (b0 * norm_r_u);
            double k10 = -a0 / b0;
            k11_arr[b] = k11;
            k10_arr[b] = k10;

            float c1_2 = (float)k11;
            float c1_1 = (float)(k10 / norm_r_u);
            float b0_f = (float)b0;
            float k11_f = (float)k11, k10_f = (float)k10;
            double a1 = 0.0;
            #pragma omp simd reduction(+:a1)
            for (int i = 0; i < N_i; ++i) {
                float q1_i = k11_f * x1[i] + k10_f * q0_loc[i];
                float w1_i = c1_2 * x2[i] + c1_1 * x1[i] - b0_f * q0_loc[i];
                a1 += (double)q1_i * (double)w1_i;
            }
            float a1_f = (float)a1;
            double norm_w1_sq = 0.0;
            #pragma omp simd reduction(+:norm_w1_sq)
            for (int i = 0; i < N_i; ++i) {
                float q1_i = k11_f * x1[i] + k10_f * q0_loc[i];
                float w1_i = c1_2 * x2[i] + c1_1 * x1[i] - b0_f * q0_loc[i] - a1_f * q1_i;
                norm_w1_sq += (double)w1_i * (double)w1_i;
            }
            double b1 = sqrt(fmax(norm_w1_sq, 1e-20));
            double k22 = k11 / b1;
            double k21 = (k10 / norm_r_u - a1 * k11) / b1;
            double k20 = (-b0 - a1 * k10) / b1;
            k22_arr[b] = k22;
            k21_arr[b] = k21;
            k20_arr[b] = k20;

            float c2_3 = (float)k22;
            float c2_2 = (float)k21;
            float c2_1 = (float)(k20 / norm_r_u);
            float b1_f = (float)b1;
            float k22_f = (float)k22, k21_f = (float)k21, k20_f = (float)k20;
            double a2 = 0.0;
            #pragma omp simd reduction(+:a2)
            for (int i = 0; i < N_i; ++i) {
                float q1_i = k11_f * x1[i] + k10_f * q0_loc[i];
                float q2_i = k22_f * x2[i] + k21_f * x1[i] + k20_f * q0_loc[i];
                float w2_i = c2_3 * x3[i] + c2_2 * x2[i] + c2_1 * x1[i] - b1_f * q1_i;
                a2 += (double)q2_i * (double)w2_i;
            }
            float a2_f = (float)a2;
            double norm_w2_sq = 0.0;
            #pragma omp simd reduction(+:norm_w2_sq)
            for (int i = 0; i < N_i; ++i) {
                float q1_i = k11_f * x1[i] + k10_f * q0_loc[i];
                float q2_i = k22_f * x2[i] + k21_f * x1[i] + k20_f * q0_loc[i];
                float w2_i = c2_3 * x3[i] + c2_2 * x2[i] + c2_1 * x1[i] - b1_f * q1_i - a2_f * q2_i;
                q3[i] = w2_i;
                norm_w2_sq += (double)w2_i * (double)w2_i;
            }
            double b2 = sqrt(fmax(norm_w2_sq, 1e-20));
            float inv_b2 = (float)(1.0 / b2);
            #pragma omp simd
            for (int i = 0; i < N_i; ++i) {
                q3[i] *= inv_b2;
            }

            for (int p = s0; p < e0; ++p) {
                q0_loc[x0_indices[p]] = 0.0f;
            }

            alpha_all[b * 6 + 0] = a0; alpha_all[b * 6 + 1] = a1; alpha_all[b * 6 + 2] = a2;
            beta_all[b * 6 + 0]  = b0; beta_all[b * 6 + 1]  = b1; beta_all[b * 6 + 2]  = b2;
        }
        free(q0_loc);
    }

    /* 4. Exact untruncated step j=3: P * Q3 (stored in Out_memgf2) -> store Q4 in Out_memgf3 */
    transpose_f32_2d(B, N_i, Out_memgf2, Q_T);
    csr_spmm_gram_transposed(N_u, N_i, B, r_indptr, r_indices, r_data, rt_indptr, rt_indices, rt_data, Q_T, Y_T, W_T);
    transpose_f32_2d(N_i, B, W_T, Pq_BNi);
    #pragma omp parallel
    {
        float* q0_loc = (float*)calloc(N_i, sizeof(float));
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            int s0 = x0_indptr[b];
            int e0 = x0_indptr[b + 1];
            const float* x1 = X1_op + (size_t)b * N_i;
            const float* x2 = X2_raw_exact + (size_t)b * N_i;
            const float* q3 = Out_memgf2 + (size_t)b * N_i;
            float* q4       = Out_memgf3 + (size_t)b * N_i;
            const float* pq3 = Pq_BNi + (size_t)b * N_i;
            if (e0 <= s0) {
                memset(q4, 0, sizeof(float) * N_i);
                continue;
            }
            float inv_norm = (float)(1.0 / norm_r_arr[b]);
            for (int p = s0; p < e0; ++p) {
                q0_loc[x0_indices[p]] = x0_data[p] * inv_norm;
            }
            float b2_f = (float)beta_all[b * 6 + 2];
            float k22_f = (float)k22_arr[b], k21_f = (float)k21_arr[b], k20_f = (float)k20_arr[b];
            double a3 = 0.0;
            #pragma omp simd reduction(+:a3)
            for (int i = 0; i < N_i; ++i) {
                float q2_i = k22_f * x2[i] + k21_f * x1[i] + k20_f * q0_loc[i];
                float w3_i = pq3[i] - b2_f * q2_i;
                q4[i] = w3_i;
                a3 += (double)q3[i] * (double)w3_i;
            }
            float a3_f = (float)a3;
            double norm_w3_sq = 0.0;
            #pragma omp simd reduction(+:norm_w3_sq)
            for (int i = 0; i < N_i; ++i) {
                float w3_i = q4[i] - a3_f * q3[i];
                q4[i] = w3_i;
                norm_w3_sq += (double)w3_i * (double)w3_i;
            }
            double b3 = sqrt(fmax(norm_w3_sq, 1e-20));
            float inv_b3 = (float)(1.0 / b3);
            #pragma omp simd
            for (int i = 0; i < N_i; ++i) {
                q4[i] *= inv_b3;
            }
            for (int p = s0; p < e0; ++p) {
                q0_loc[x0_indices[p]] = 0.0f;
            }
            alpha_all[b * 6 + 3] = a3;
            beta_all[b * 6 + 3]  = b3;
        }
        free(q0_loc);
    }

    /* 5. Exact untruncated step j=4: P * Q4 (stored in Out_memgf3) -> store Q5 in Out_memgf5 */
    transpose_f32_2d(B, N_i, Out_memgf3, Q_T);
    csr_spmm_gram_transposed(N_u, N_i, B, r_indptr, r_indices, r_data, rt_indptr, rt_indices, rt_data, Q_T, Y_T, W_T);
    transpose_f32_2d(N_i, B, W_T, Pq_BNi);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        int s0 = x0_indptr[b];
        int e0 = x0_indptr[b + 1];
        const float* q3 = Out_memgf2 + (size_t)b * N_i;
        const float* q4 = Out_memgf3 + (size_t)b * N_i;
        float* q5       = Out_memgf5 + (size_t)b * N_i;
        const float* pq4 = Pq_BNi + (size_t)b * N_i;
        if (e0 <= s0) {
            memset(q5, 0, sizeof(float) * N_i);
            continue;
        }
        float b3_f = (float)beta_all[b * 6 + 3];
        double a4 = 0.0;
        #pragma omp simd reduction(+:a4)
        for (int i = 0; i < N_i; ++i) {
            float w4_i = pq4[i] - b3_f * q3[i];
            q5[i] = w4_i;
            a4 += (double)q4[i] * (double)w4_i;
        }
        float a4_f = (float)a4;
        double norm_w4_sq = 0.0;
        #pragma omp simd reduction(+:norm_w4_sq)
        for (int i = 0; i < N_i; ++i) {
            float w4_i = q5[i] - a4_f * q4[i];
            q5[i] = w4_i;
            norm_w4_sq += (double)w4_i * (double)w4_i;
        }
        double b4 = sqrt(fmax(norm_w4_sq, 1e-20));
        float inv_b4 = (float)(1.0 / b4);
        #pragma omp simd
        for (int i = 0; i < N_i; ++i) {
            q5[i] *= inv_b4;
        }
        alpha_all[b * 6 + 4] = a4;
        beta_all[b * 6 + 4]  = b4;
    }

    /* 6. Exact untruncated step j=5: R_bar * Q5^T -> alpha[5], then synthesize Out_memgf2, Out_memgf3, Out_memgf5 in-place */
    transpose_f32_2d(B, N_i, Out_memgf5, Q_T);
    csr_mm_dense(N_u, B, r_indptr, r_indices, r_data, Q_T, Y_T);
    double* q5_Pq5_arr = (double*)calloc(B, sizeof(double));
    #pragma omp parallel
    {
        double* loc_sum = (double*)calloc(B, sizeof(double));
        #pragma omp for schedule(static)
        for (int u = 0; u < N_u; ++u) {
            const float* y_row = Y_T + (size_t)u * B;
            for (int b = 0; b < B; ++b) {
                double v = (double)y_row[b];
                loc_sum[b] += v * v;
            }
        }
        #pragma omp critical
        {
            for (int b = 0; b < B; ++b) q5_Pq5_arr[b] += loc_sum[b];
        }
        free(loc_sum);
    }

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        int s0 = x0_indptr[b];
        int e0 = x0_indptr[b + 1];
        const float* x1 = X1_op + (size_t)b * N_i;
        const float* x2 = X2_raw_exact + (size_t)b * N_i;
        float* out2 = Out_memgf2 + (size_t)b * N_i; /* currently holds q3 */
        float* out3 = Out_memgf3 + (size_t)b * N_i; /* currently holds q4 */
        float* out5 = Out_memgf5 + (size_t)b * N_i; /* currently holds q5 */
        if (e0 <= s0) {
            memset(out2, 0, sizeof(float) * N_i);
            memset(out3, 0, sizeof(float) * N_i);
            memset(out5, 0, sizeof(float) * N_i);
            continue;
        }
        double q5_q4 = 0.0;
        #pragma omp simd reduction(+:q5_q4)
        for (int i = 0; i < N_i; ++i) {
            q5_q4 += (double)out5[i] * (double)out3[i];
        }
        alpha_all[b * 6 + 5] = q5_Pq5_arr[b] - beta_all[b * 6 + 4] * q5_q4;

        double T3[9] = {0}, T4[16] = {0}, T6[36] = {0};
        for (int i = 0; i < 3; ++i) {
            T3[i * 3 + i] = alpha_all[b * 6 + i];
            if (i < 2) { T3[i * 3 + i + 1] = beta_all[b * 6 + i + 1]; T3[(i + 1) * 3 + i] = beta_all[b * 6 + i + 1]; }
        }
        for (int i = 0; i < 4; ++i) {
            T4[i * 4 + i] = alpha_all[b * 6 + i];
            if (i < 3) { T4[i * 4 + i + 1] = beta_all[b * 6 + i + 1]; T4[(i + 1) * 4 + i] = beta_all[b * 6 + i + 1]; }
        }
        for (int i = 0; i < 6; ++i) {
            T6[i * 6 + i] = alpha_all[b * 6 + i];
            if (i < 5) { T6[i * 6 + i + 1] = beta_all[b * 6 + i + 1]; T6[(i + 1) * 6 + i] = beta_all[b * 6 + i + 1]; }
        }

        double fT3[3] = {0}, fT4[4] = {0}, fT6[6] = {0};
        eval_poly_tridiag(3, T3, 2, coeffs_2, fT3);
        eval_poly_tridiag(4, T4, 3, coeffs_3, fT4);
        eval_poly_tridiag(6, T6, 5, coeffs_5, fT6);

        double nr = norm_r_arr[b];
        double k11 = k11_arr[b], k10 = k10_arr[b];
        double k22 = k22_arr[b], k21 = k21_arr[b], k20 = k20_arr[b];

        /* Combine w0*q0 + w1*q1 + w2*q2 into c_x1*x1 + c_x2*x2 + c_q0*q0 for each of K=3, 4, 6 */
        double w2_0 = nr * fT3[0], w2_1 = nr * fT3[1], w2_2 = nr * fT3[2];
        float m2_x1 = (float)(w2_1 * k11 + w2_2 * k21);
        float m2_x2 = (float)(w2_2 * k22);
        float m2_q0 = (float)(w2_0 + w2_1 * k10 + w2_2 * k20);

        double w3_0 = nr * fT4[0], w3_1 = nr * fT4[1], w3_2 = nr * fT4[2];
        float m3_x1 = (float)(w3_1 * k11 + w3_2 * k21);
        float m3_x2 = (float)(w3_2 * k22);
        float m3_q0 = (float)(w3_0 + w3_1 * k10 + w3_2 * k20);
        float m3_q3 = (float)(nr * fT4[3]);

        double w5_0 = nr * fT6[0], w5_1 = nr * fT6[1], w5_2 = nr * fT6[2];
        float m5_x1 = (float)(w5_1 * k11 + w5_2 * k21);
        float m5_x2 = (float)(w5_2 * k22);
        float m5_q0 = (float)(w5_0 + w5_1 * k10 + w5_2 * k20);
        float m5_q3 = (float)(nr * fT6[3]);
        float m5_q4 = (float)(nr * fT6[4]);
        float m5_q5 = (float)(nr * fT6[5]);

        float* x2_mut = X2_raw_exact + (size_t)b * N_i;
        float* x3_mut = X3_raw_exact + (size_t)b * N_i;
        #pragma omp simd
        for (int i = 0; i < N_i; ++i) {
            float q3_i = out2[i];
            float q4_i = out3[i];
            float q5_i = out5[i];
            float x1_i = x1[i];
            float x2_i = x2_mut[i];
            float x3_i = x3_mut[i];
            out2[i] = m2_x1 * x1_i + m2_x2 * x2_i;
            out3[i] = m3_x1 * x1_i + m3_x2 * x2_i + m3_q3 * q3_i;
            out5[i] = m5_x1 * x1_i + m5_x2 * x2_i + m5_q3 * q3_i + m5_q4 * q4_i + m5_q5 * q5_i;
            x2_mut[i] = 2.0f * x1_i - x2_i;
            x3_mut[i] = 0.71f * x1_i + 0.10f * x2_i - 0.01f * x3_i;
        }
        float inv_norm = (float)(1.0 / nr);
        for (int p = s0; p < e0; ++p) {
            int i = x0_indices[p];
            float q0_i = x0_data[p] * inv_norm;
            out2[i] += m2_q0 * q0_i;
            out3[i] += m3_q0 * q0_i;
            out5[i] += m5_q0 * q0_i;
        }
    }

    free(q5_Pq5_arr);
    free(norm_r_arr); free(alpha_all); free(beta_all);
    free(k11_arr); free(k10_arr); free(k22_arr); free(k21_arr); free(k20_arr);
}

static inline void eval_single_user_row(
    const float* row,
    int tr_s, int tr_e, const int32_t* tr_indices,
    int ts_s, int ts_e, const int32_t* ts_indices,
    const int32_t* tail_mask, const double* discounts,
    int n_gt, int n_tail_gt, double idcg10, double idcg20, int N_i,
    double* r10_out, double* n10_out, double* r20_out, double* n20_out, double* tr20_out
) {
    const int K = 20;
    float heap_v[20];
    int32_t heap_i[20];
    for (int j = 0; j < K; ++j) { heap_v[j] = -1e30f; heap_i[j] = -1; }
    float min_v = -1e30f;
    int cur_start = 0;

    for (int p = tr_s; p <= tr_e; ++p) {
        int cur_end = (p < tr_e) ? tr_indices[p] : N_i;
        for (int i = cur_start; i < cur_end; ++i) {
            float v = row[i];
            if (__builtin_expect(v > min_v, 0)) {
                heap_v[0] = v; heap_i[0] = i;
                sift_down(heap_v, heap_i, K, 0);
                min_v = heap_v[0];
            }
        }
        cur_start = cur_end + 1;
    }

    int32_t top20[20];
    for (int j = K - 1; j >= 0; --j) {
        top20[j] = heap_i[0];
        heap_v[0] = heap_v[j];
        heap_i[0] = heap_i[j];
        sift_down(heap_v, heap_i, j, 0);
    }

    double hits10 = 0.0, dcg10 = 0.0, hits20 = 0.0, dcg20 = 0.0, tail_hits20 = 0.0;
    for (int j = 0; j < K; ++j) {
        int item = top20[j];
        int lo = ts_s, hi = ts_e - 1, hit = 0;
        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            int v_mid = ts_indices[mid];
            if (v_mid == item) { hit = 1; break; }
            else if (v_mid < item) lo = mid + 1;
            else hi = mid - 1;
        }
        if (hit) {
            if (j < 10) { hits10 += 1.0; dcg10 += discounts[j]; }
            hits20 += 1.0; dcg20 += discounts[j];
            if (tail_mask[item]) tail_hits20 += 1.0;
        }
    }
    *r10_out = hits10 / n_gt;
    *n10_out = dcg10 / idcg10;
    *r20_out = hits20 / n_gt;
    *n20_out = dcg20 / idcg20;
    *tr20_out = (n_tail_gt > 0) ? (tail_hits20 / n_tail_gt) : -1.0;
}

/* 6. Exact Full-Ranking Top-20 Evaluator for Single Model (with Tail-R@20) */
void eval_batch_top20_with_tail(
    const float* scores,
    const int32_t* tr_indptr, const int32_t* tr_indices,
    const int32_t* ts_indptr, const int32_t* ts_indices,
    const int32_t* tail_mask,
    int B, int N_i,
    double* out_r10, double* out_n10, double* out_r20, double* out_n20, double* out_tail_r20
) {
    const int K = 20;
    double discounts[20];
    for (int j = 0; j < K; ++j) discounts[j] = 1.0 / log2((double)(j + 2));

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        int ts_s = ts_indptr[b];
        int ts_e = ts_indptr[b + 1];
        int n_gt = ts_e - ts_s;
        if (n_gt <= 0) {
            out_r10[b] = 0.0; out_n10[b] = 0.0; out_r20[b] = 0.0; out_n20[b] = 0.0; out_tail_r20[b] = -1.0;
            continue;
        }
        int n_tail_gt = 0;
        for (int p = ts_s; p < ts_e; ++p) {
            if (tail_mask[ts_indices[p]]) n_tail_gt++;
        }
        double idcg10 = 0.0, idcg20 = 0.0;
        int m10 = (n_gt < 10) ? n_gt : 10;
        int m20 = (n_gt < 20) ? n_gt : 20;
        for (int j = 0; j < m10; ++j) idcg10 += discounts[j];
        for (int j = 0; j < m20; ++j) idcg20 += discounts[j];

        const float* row = scores + (size_t)b * N_i;
        eval_single_user_row(
            row, tr_indptr[b], tr_indptr[b + 1], tr_indices,
            ts_s, ts_e, ts_indices, tail_mask, discounts,
            n_gt, n_tail_gt, idcg10, idcg20, N_i,
            &out_r10[b], &out_n10[b], &out_r20[b], &out_n20[b], &out_tail_r20[b]
        );
    }
}

void eval_batch_top20(
    const float* scores,
    const int32_t* tr_indptr, const int32_t* tr_indices,
    const int32_t* ts_indptr, const int32_t* ts_indices,
    int B, int N_i,
    double* out_r10, double* out_n10, double* out_r20, double* out_n20
) {
    int32_t* dummy_tail = (int32_t*)calloc(N_i, sizeof(int32_t));
    double* dummy_tr20 = (double*)malloc(sizeof(double) * B);
    eval_batch_top20_with_tail(scores, tr_indptr, tr_indices, ts_indptr, ts_indices, dummy_tail, B, N_i, out_r10, out_n10, out_r20, out_n20, dummy_tr20);
    free(dummy_tail);
    free(dummy_tr20);
}

/* 7. Multi-Model Simultaneous Exact Full-Ranking Top-20 Evaluator */
void eval_multi_models_top20(
    const float* B0, const float* B1, const float* B2,
    const float* B3, const float* B4, const float* B5,
    const float* W_u,
    const float* Col_scale,
    const int32_t* tr_indptr, const int32_t* tr_indices,
    const int32_t* ts_indptr, const int32_t* ts_indices,
    const int32_t* tail_mask,
    int M, int B, int N_i,
    double* out_r10, double* out_n10, double* out_r20, double* out_n20, double* out_tail_r20
) {
    const int K = 20;
    double discounts[20];
    for (int j = 0; j < K; ++j) discounts[j] = 1.0 / log2((double)(j + 2));

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        int ts_s = ts_indptr[b];
        int ts_e = ts_indptr[b + 1];
        int n_gt = ts_e - ts_s;
        if (n_gt <= 0) {
            for (int m = 0; m < M; ++m) {
                size_t idx = (size_t)m * B + b;
                out_r10[idx] = 0.0; out_n10[idx] = 0.0;
                out_r20[idx] = 0.0; out_n20[idx] = 0.0; out_tail_r20[idx] = -1.0;
            }
            continue;
        }
        int n_tail_gt = 0;
        for (int p = ts_s; p < ts_e; ++p) {
            if (tail_mask[ts_indices[p]]) n_tail_gt++;
        }

        const float* r0 = B0 + (size_t)b * N_i;
        const float* r1 = B1 + (size_t)b * N_i;
        const float* r2 = B2 + (size_t)b * N_i;
        const float* r3 = B3 + (size_t)b * N_i;
        const float* r4 = B4 + (size_t)b * N_i;
        const float* r5 = B5 + (size_t)b * N_i;
        int tr_s = tr_indptr[b];
        int tr_e = tr_indptr[b + 1];

        double idcg10 = 0.0, idcg20 = 0.0;
        int m10 = (n_gt < 10) ? n_gt : 10;
        int m20 = (n_gt < 20) ? n_gt : 20;
        for (int j = 0; j < m10; ++j) idcg10 += discounts[j];
        for (int j = 0; j < m20; ++j) idcg20 += discounts[j];

        for (int m = 0; m < M; ++m) {
            const float* w = W_u + ((size_t)m * B + b) * 6;
            const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5];
            const float* cs = Col_scale + (size_t)m * N_i;

            float heap_v[20];
            int32_t heap_i[20];
            for (int j = 0; j < K; ++j) { heap_v[j] = -1e30f; heap_i[j] = -1; }
            float min_v = -1e30f;
            int cur_start = 0;

            for (int p = tr_s; p <= tr_e; ++p) {
                int cur_end = (p < tr_e) ? tr_indices[p] : N_i;
                for (int i = cur_start; i < cur_end; ++i) {
                    float v = (w0 * r0[i] + w1 * r1[i] + w2 * r2[i] + w3 * r3[i] + w4 * r4[i] + w5 * r5[i]) * cs[i];
                    if (__builtin_expect(v > min_v, 0)) {
                        heap_v[0] = v; heap_i[0] = i;
                        sift_down(heap_v, heap_i, K, 0);
                        min_v = heap_v[0];
                    }
                }
                cur_start = cur_end + 1;
            }

            int32_t top20[20];
            for (int j = K - 1; j >= 0; --j) {
                top20[j] = heap_i[0];
                heap_v[0] = heap_v[j];
                heap_i[0] = heap_i[j];
                sift_down(heap_v, heap_i, j, 0);
            }

            double hits10 = 0.0, dcg10 = 0.0, hits20 = 0.0, dcg20 = 0.0, tail_hits20 = 0.0;
            for (int j = 0; j < K; ++j) {
                int item = top20[j];
                int lo = ts_s, hi = ts_e - 1, hit = 0;
                while (lo <= hi) {
                    int mid = (lo + hi) >> 1;
                    int v_mid = ts_indices[mid];
                    if (v_mid == item) { hit = 1; break; }
                    else if (v_mid < item) lo = mid + 1;
                    else hi = mid - 1;
                }
                if (hit) {
                    if (j < 10) { hits10 += 1.0; dcg10 += discounts[j]; }
                    hits20 += 1.0; dcg20 += discounts[j];
                    if (tail_mask[item]) tail_hits20 += 1.0;
                }
            }
            size_t idx = (size_t)m * B + b;
            out_r10[idx] = hits10 / n_gt;
            out_n10[idx] = dcg10 / idcg10;
            out_r20[idx] = hits20 / n_gt;
            out_n20[idx] = dcg20 / idcg20;
            out_tail_r20[idx] = (n_tail_gt > 0) ? (tail_hits20 / n_tail_gt) : -1.0;
        }
    }
}

/* 8. Register-Only Authentic 17-Model OpenMP Evaluator */
void eval_17models_official_top20(
    const float* X1_raw, const float* X2_raw_loc,
    const float* X2_raw_exact, const float* X3_raw_exact,
    const float* B2, const float* B3, const float* B4,
    const float* S_lgcn, const float* B5_gfcf, const float* S_svdae,
    const float* S_memgf2, const float* S_memgf3, const float* S_memgf5,
    const float* alpha_u,
    float s_morozov, float w2_loc, float w2_spec,
    const int32_t* tr_indptr, const int32_t* tr_indices,
    const int32_t* ts_indptr, const int32_t* ts_indices,
    const int32_t* tail_mask,
    int B, int N_i,
    double* out_r10, double* out_n10, double* out_r20, double* out_n20, double* out_tail_r20
) {
    const int M = 17;
    const int K = 20;
    double discounts[20];
    for (int j = 0; j < K; ++j) discounts[j] = 1.0 / log2((double)(j + 2));
    const float inv_s_mor = 1.0f / s_morozov;

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        int ts_s = ts_indptr[b];
        int ts_e = ts_indptr[b + 1];
        int n_gt = ts_e - ts_s;
        if (n_gt <= 0) {
            for (int m = 0; m < M; ++m) {
                size_t idx = (size_t)m * B + b;
                out_r10[idx] = 0.0; out_n10[idx] = 0.0;
                out_r20[idx] = 0.0; out_n20[idx] = 0.0; out_tail_r20[idx] = -1.0;
            }
            continue;
        }
        int n_tail_gt = 0;
        for (int p = ts_s; p < ts_e; ++p) {
            if (tail_mask[ts_indices[p]]) n_tail_gt++;
        }

        const float* x1     = X1_raw + (size_t)b * N_i;
        const float* x2_loc = X2_raw_loc + (size_t)b * N_i;
        const float* x2_ex  = X2_raw_exact + (size_t)b * N_i;
        const float* x3_ex  = X3_raw_exact + (size_t)b * N_i;
        const float* b2     = B2 + (size_t)b * N_i;
        const float* b3     = B3 + (size_t)b * N_i;
        const float* b4     = B4 + (size_t)b * N_i;
        const float* s_lg   = S_lgcn + (size_t)b * N_i;
        const float* b5     = B5_gfcf + (size_t)b * N_i;
        const float* s_sv   = S_svdae + (size_t)b * N_i;
        const float* s_mg2  = S_memgf2 + (size_t)b * N_i;
        const float* s_mg3  = S_memgf3 + (size_t)b * N_i;
        const float* s_mg5  = S_memgf5 + (size_t)b * N_i;

        const float au = alpha_u[b];
        const float w2l_au = w2_loc * au;
        const float w2s_au = w2_spec * au;
        const float w2l_raw_au = (w2_loc * inv_s_mor) * au;

        int tr_s = tr_indptr[b];
        int tr_e = tr_indptr[b + 1];

        double idcg10 = 0.0, idcg20 = 0.0;
        int m10 = (n_gt < 10) ? n_gt : 10;
        int m20 = (n_gt < 20) ? n_gt : 20;
        for (int j = 0; j < m10; ++j) idcg10 += discounts[j];
        for (int j = 0; j < m20; ++j) idcg20 += discounts[j];

        #define RUN_MODEL_HEAP(m_idx, EXPR) do { \
            float _hv[20]; int32_t _hi[20]; \
            for (int _j = 0; _j < K; ++_j) { _hv[_j] = -1e30f; _hi[_j] = -1; } \
            float _mv = -1e30f; int _cs = 0; \
            for (int _p = tr_s; _p <= tr_e; ++_p) { \
                int _ce = (_p < tr_e) ? tr_indices[_p] : N_i; \
                for (int i = _cs; i < _ce; ++i) { \
                    float _v = (EXPR); \
                    if (__builtin_expect(_v > _mv, 0)) { \
                        _hv[0] = _v; _hi[0] = i; \
                        sift_down(_hv, _hi, K, 0); \
                        _mv = _hv[0]; \
                    } \
                } \
                _cs = _ce + 1; \
            } \
            int32_t _top20[20]; \
            for (int _j = K - 1; _j >= 0; --_j) { \
                _top20[_j] = _hi[0]; _hv[0] = _hv[_j]; _hi[0] = _hi[_j]; \
                sift_down(_hv, _hi, _j, 0); \
            } \
            double _h10 = 0.0, _d10 = 0.0, _h20 = 0.0, _d20 = 0.0, _th20 = 0.0; \
            for (int _j = 0; _j < K; ++_j) { \
                int _it = _top20[_j]; int _lo = ts_s, _hi_b = ts_e - 1, _hit = 0; \
                while (_lo <= _hi_b) { \
                    int _mid = (_lo + _hi_b) >> 1; int _vm = ts_indices[_mid]; \
                    if (_vm == _it) { _hit = 1; break; } \
                    else if (_vm < _it) _lo = _mid + 1; \
                    else _hi_b = _mid - 1; \
                } \
                if (_hit) { \
                    if (_j < 10) { _h10 += 1.0; _d10 += discounts[_j]; } \
                    _h20 += 1.0; _d20 += discounts[_j]; \
                    if (tail_mask[_it]) _th20 += 1.0; \
                } \
            } \
            size_t _idx = (size_t)(m_idx) * B + b; \
            out_r10[_idx] = _h10 / n_gt; out_n10[_idx] = _d10 / idcg10; \
            out_r20[_idx] = _h20 / n_gt; out_n20[_idx] = _d20 / idcg20; \
            out_tail_r20[_idx] = (n_tail_gt > 0) ? (_th20 / n_tail_gt) : -1.0; \
        } while(0)

        RUN_MODEL_HEAP(0,  s_lg[i]);
        RUN_MODEL_HEAP(1,  s_sv[i]);
        RUN_MODEL_HEAP(2,  b5[i]);
        RUN_MODEL_HEAP(3,  x1[i]);
        RUN_MODEL_HEAP(4,  x2_ex[i]);
        RUN_MODEL_HEAP(5,  x3_ex[i]);
        RUN_MODEL_HEAP(6,  s_mg2[i]);
        RUN_MODEL_HEAP(7,  s_mg3[i]);
        RUN_MODEL_HEAP(8,  s_mg5[i]);
        {
            size_t i3 = (size_t)3 * B + b, i9 = (size_t)9 * B + b;
            out_r10[i9] = out_r10[i3]; out_n10[i9] = out_n10[i3];
            out_r20[i9] = out_r20[i3]; out_n20[i9] = out_n20[i3];
            out_tail_r20[i9] = out_tail_r20[i3];
        }
        RUN_MODEL_HEAP(10, b2[i]);
        RUN_MODEL_HEAP(11, b2[i] - w2_loc * b3[i]);
        RUN_MODEL_HEAP(12, b2[i] - w2l_au * b3[i]);
        RUN_MODEL_HEAP(13, b2[i] - w2l_au * b3[i] - w2s_au * b4[i]);
        RUN_MODEL_HEAP(14, x1[i] - w2l_raw_au * x2_loc[i] - w2s_au * b4[i]);
        RUN_MODEL_HEAP(15, b2[i] - w2_loc * b3[i] - w2_spec * b4[i]);
        {
            size_t i12 = (size_t)12 * B + b, i16 = (size_t)16 * B + b;
            out_r10[i16] = out_r10[i12]; out_n10[i16] = out_n10[i12];
            out_r20[i16] = out_r20[i12]; out_n20[i16] = out_n20[i12];
            out_tail_r20[i16] = out_tail_r20[i12];
        }

        #undef RUN_MODEL_HEAP
    }
}

/* 9. Fused OpenMP B2, B3, B4 and heuristic damping (legacy ABI names retained). */
void fast_cm_gegencf_bases_and_sure(
    int B, int N_i, int R_rank,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const float* w_in, const float* d_I2, const float* s_svd,
    const float* X1_cav, const float* X2_cav_loc,
    float inv_s_mor, float inv_s_mor_sq,
    const float* vt_svd, const float* spec_gains, const float* w_out,
    const float* d_u_eval, float mean_rho_fit, float mean_log_du_fit,
    float clip_min, float clip_max,
    float* B2_out, float* B3_out, float* B4_out, float* alpha_u_out
) {
    #pragma omp parallel
    {
        double* proj = (double*)malloc(sizeof(double) * R_rank);
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            int s0 = x0_indptr[b];
            int e0 = x0_indptr[b + 1];
            const float* x1c = X1_cav + (size_t)b * N_i;
            const float* x2c = X2_cav_loc + (size_t)b * N_i;
            float* b2 = B2_out + (size_t)b * N_i;
            float* b3 = B3_out + (size_t)b * N_i;
            float* b4 = B4_out + (size_t)b * N_i;

            for (int k = 0; k < R_rank; ++k) {
                const float* v_row = vt_svd + (size_t)k * N_i;
                double sk_sq = (double)s_svd[k] * (double)s_svd[k];
                double sum = 0.0;
                for (int p = s0; p < e0; ++p) {
                    int i = x0_indices[p];
                    double r_cav_i = (double)x0_data[p] * (double)w_in[i];
                    sum += r_cav_i * (sk_sq - (double)d_I2[i]) * (double)v_row[i];
                }
                proj[k] = (sum * (double)inv_s_mor) * (double)spec_gains[k];
            }
            synth_spectral_8way(N_i, R_rank, proj, vt_svd, w_out, b4);

            double norm1_sq = 0.0, norm2_sq = 0.0;
            #pragma omp simd reduction(+:norm1_sq,norm2_sq)
            for (int i = 0; i < N_i; ++i) {
                float wo = w_out[i];
                float v2 = (x1c[i] * inv_s_mor) * wo;
                float v3 = (x2c[i] * inv_s_mor_sq) * wo;
                float v4 = b4[i];
                b2[i] = v2;
                b3[i] = v3;
                double dv2 = (double)v2;
                double dv34 = (double)(v3 + v4);
                norm1_sq += dv2 * dv2;
                norm2_sq += dv34 * dv34;
            }

            double norm1 = sqrt(norm1_sq) + 1e-10;
            double norm2 = sqrt(norm2_sq) + 1e-10;
            double rho_u = norm2 / norm1;
            double du = (double)d_u_eval[b];
            if (du < 1.0) du = 1.0;
            double log_du = log1p(du);
            double au = pow(rho_u / (double)mean_rho_fit, 0.5) * pow(log_du / (double)mean_log_du_fit, 0.15);
            if (au < (double)clip_min) au = (double)clip_min;
            if (au > (double)clip_max) au = (double)clip_max;
            alpha_u_out[b] = (float)au;
        }
        free(proj);
    }
}


/* 5b. Fast Exact Untruncated Official Mem-GF-2 (K=3 Lanczos Only, 1 Dense SpMM) */
void fast_exact_memgf2_only(
    int B, int N_u, int N_i,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const int32_t* r_indptr,  const int32_t* r_indices,  const float* r_data,
    const int32_t* rt_indptr, const int32_t* rt_indices, const float* rt_data,
    float* Out_memgf2
) {
    const double coeffs_2[2] = {2.0, -1.0};
    ensure_persistent_spmm_buffers((size_t)N_i * B, (size_t)N_u * B);
    float* Q_T   = g_Q_T;
    float* W_T   = g_W_T;
    float* X2_op = g_Pq;
    float* X1_op = g_X1;
    float* Y_T   = g_Y_T;

    #pragma omp parallel
    {
        float* y1_loc = (float*)malloc(sizeof(float) * N_u);
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            int s0 = x0_indptr[b], e0 = x0_indptr[b + 1];
            float* x1_row = X1_op + (size_t)b * N_i;
            memset(y1_loc, 0, sizeof(float) * N_u);
            for (int p = s0; p < e0; ++p) {
                int i = x0_indices[p];
                float v = x0_data[p];
                for (int q = rt_indptr[i]; q < rt_indptr[i + 1]; ++q) {
                    y1_loc[rt_indices[q]] += v * rt_data[q];
                }
            }
            memset(x1_row, 0, sizeof(float) * N_i);
            for (int u = 0; u < N_u; ++u) {
                float yu = y1_loc[u];
                if (yu == 0.0f) continue;
                for (int q = r_indptr[u]; q < r_indptr[u + 1]; ++q) {
                    x1_row[r_indices[q]] += yu * r_data[q];
                }
            }
        }
        free(y1_loc);
    }

    transpose_f32_2d(B, N_i, X1_op, Q_T);
    csr_spmm_gram_transposed(N_u, N_i, B, r_indptr, r_indices, r_data, rt_indptr, rt_indices, rt_data, Q_T, Y_T, W_T);
    transpose_f32_2d(N_i, B, W_T, X2_op);

    #pragma omp parallel
    {
        float* q0_loc = (float*)calloc(N_i, sizeof(float));
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            int s0 = x0_indptr[b], e0 = x0_indptr[b + 1];
            float* out2 = Out_memgf2 + (size_t)b * N_i;
            if (e0 <= s0) {
                memset(out2, 0, sizeof(float) * N_i);
                continue;
            }
            const float* x1 = X1_op + (size_t)b * N_i;
            const float* x2 = X2_op + (size_t)b * N_i;
            double norm_sq = 0.0;
            for (int p = s0; p < e0; ++p) {
                double v = (double)x0_data[p];
                norm_sq += v * v;
            }
            double nr = sqrt(fmax(norm_sq, 1e-20));
            float inv_norm = (float)(1.0 / nr);
            for (int p = s0; p < e0; ++p) q0_loc[x0_indices[p]] = x0_data[p] * inv_norm;

            double a0 = 0.0;
            for (int p = s0; p < e0; ++p) {
                int i = x0_indices[p];
                a0 += (double)q0_loc[i] * (double)(x1[i] * inv_norm);
            }
            double norm_w0_sq = 0.0;
            #pragma omp simd reduction(+:norm_w0_sq)
            for (int i = 0; i < N_i; ++i) {
                double wi = (double)(x1[i] * inv_norm) - a0 * (double)q0_loc[i];
                norm_w0_sq += wi * wi;
            }
            double b0 = sqrt(fmax(norm_w0_sq, 1e-20));
            double k11 = 1.0 / (b0 * nr), k10 = -a0 / b0;
            float c1_2 = (float)k11, c1_1 = (float)(k10 / nr), b0_f = (float)b0;
            float k11_f = (float)k11, k10_f = (float)k10;
            double a1 = 0.0;
            #pragma omp simd reduction(+:a1)
            for (int i = 0; i < N_i; ++i) {
                float q1_i = k11_f * x1[i] + k10_f * q0_loc[i];
                float w1_i = c1_2 * x2[i] + c1_1 * x1[i] - b0_f * q0_loc[i];
                a1 += (double)q1_i * (double)w1_i;
            }
            float a1_f = (float)a1;
            double norm_w1_sq = 0.0;
            #pragma omp simd reduction(+:norm_w1_sq)
            for (int i = 0; i < N_i; ++i) {
                float q1_i = k11_f * x1[i] + k10_f * q0_loc[i];
                float w1_i = c1_2 * x2[i] + c1_1 * x1[i] - b0_f * q0_loc[i] - a1_f * q1_i;
                norm_w1_sq += (double)w1_i * (double)w1_i;
            }
            double b1 = sqrt(fmax(norm_w1_sq, 1e-20));
            double k22 = k11 / b1, k21 = (k10 / nr - a1 * k11) / b1, k20 = (-b0 - a1 * k10) / b1;

            double T3[9] = {a0, b0, 0.0, b0, a1, b1, 0.0, b1, a1};
            double fT3[3] = {0};
            eval_poly_tridiag(3, T3, 2, coeffs_2, fT3);
            double w2_0 = nr * fT3[0], w2_1 = nr * fT3[1], w2_2 = nr * fT3[2];
            float m2_x1 = (float)(w2_1 * k11 + w2_2 * k21);
            float m2_x2 = (float)(w2_2 * k22);
            float m2_q0 = (float)(w2_0 + w2_1 * k10 + w2_2 * k20);
            #pragma omp simd
            for (int i = 0; i < N_i; ++i) {
                out2[i] = m2_x1 * x1[i] + m2_x2 * x2[i];
            }
            for (int p = s0; p < e0; ++p) {
                int i = x0_indices[p];
                out2[i] += m2_q0 * q0_loc[i];
                q0_loc[i] = 0.0f;
            }
        }
        free(q0_loc);
    }
}

/* Standalone single-order Lanczos Mem-GF kernel for authentic per-order timing & RSS measurement */
void fast_exact_memgf_single_order(
    int B, int N_u, int N_i, int K_order,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const int32_t* r_indptr,  const int32_t* r_indices,  const float* r_data,
    const int32_t* rt_indptr, const int32_t* rt_indices, const float* rt_data,
    int n_coeffs, const double* coeffs,
    float* S_out
) {
    if (K_order < 2 || K_order > 6) return;
    ensure_persistent_spmm_buffers((size_t)N_i * B, (size_t)N_u * B);
    float* Y_T = g_Y_T;
    float* W_T = g_W_T;
    float* Q_all = (float*)malloc(sizeof(float) * (size_t)K_order * N_i * B);
    double* norms = (double*)malloc(sizeof(double) * B);
    double* alphas = (double*)calloc((size_t)B * K_order, sizeof(double));
    double* betas = (double*)calloc((size_t)B * K_order, sizeof(double));

    float* Q0 = Q_all;
    memset(Q0, 0, sizeof(float) * (size_t)N_i * B);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        double nrm2 = 0.0;
        for (int p = x0_indptr[b]; p < x0_indptr[b + 1]; ++p) {
            double v = (double)x0_data[p];
            nrm2 += v * v;
        }
        double nrm = sqrt(nrm2);
        if (nrm < 1e-10) nrm = 1e-10;
        norms[b] = nrm;
        float inv_n = (float)(1.0 / nrm);
        for (int p = x0_indptr[b]; p < x0_indptr[b + 1]; ++p) {
            Q0[(size_t)x0_indices[p] * B + b] = x0_data[p] * inv_n;
        }
    }

    int n_threads = omp_get_max_threads();
    double* thr_buf = (double*)malloc(sizeof(double) * (size_t)n_threads * B);

    for (int k = 0; k < K_order; ++k) {
        float* Qk = Q_all + (size_t)k * N_i * B;
        csr_spmm_gram_transposed(N_u, N_i, B, r_indptr, r_indices, r_data, rt_indptr, rt_indices, rt_data, Qk, Y_T, W_T);
        if (k > 0) {
            float* Qprev = Q_all + (size_t)(k - 1) * N_i * B;
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N_i; ++i) {
                float* w_row = W_T + (size_t)i * B;
                const float* qp_row = Qprev + (size_t)i * B;
                for (int b = 0; b < B; ++b) {
                    w_row[b] -= (float)betas[b * K_order + (k - 1)] * qp_row[b];
                }
            }
        }
        /* Cache-friendly contiguous dot product for alphas */
        memset(thr_buf, 0, sizeof(double) * (size_t)n_threads * B);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double* loc = thr_buf + (size_t)tid * B;
            #pragma omp for schedule(static)
            for (int i = 0; i < N_i; ++i) {
                const float* qk_row = Qk + (size_t)i * B;
                const float* w_row = W_T + (size_t)i * B;
                for (int b = 0; b < B; ++b) {
                    loc[b] += (double)qk_row[b] * (double)w_row[b];
                }
            }
        }
        for (int b = 0; b < B; ++b) {
            double s = 0.0;
            for (int t = 0; t < n_threads; ++t) s += thr_buf[(size_t)t * B + b];
            alphas[b * K_order + k] = s;
        }
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N_i; ++i) {
            float* w_row = W_T + (size_t)i * B;
            const float* qk_row = Qk + (size_t)i * B;
            for (int b = 0; b < B; ++b) {
                w_row[b] -= (float)alphas[b * K_order + k] * qk_row[b];
            }
        }
        memset(thr_buf, 0, sizeof(double) * (size_t)n_threads * B);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double* loc = thr_buf + (size_t)tid * B;
            #pragma omp for schedule(static)
            for (int i = 0; i < N_i; ++i) {
                const float* w_row = W_T + (size_t)i * B;
                for (int b = 0; b < B; ++b) {
                    double v = (double)w_row[b];
                    loc[b] += v * v;
                }
            }
        }
        for (int b = 0; b < B; ++b) {
            double n2 = 0.0;
            for (int t = 0; t < n_threads; ++t) n2 += thr_buf[(size_t)t * B + b];
            double bt = sqrt(fmax(n2, 1e-20));
            betas[b * K_order + k] = bt;
        }
        if (k + 1 < K_order) {
            float* Qnext = Q_all + (size_t)(k + 1) * N_i * B;
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N_i; ++i) {
                const float* w_row = W_T + (size_t)i * B;
                float* qn_row = Qnext + (size_t)i * B;
                for (int b = 0; b < B; ++b) {
                    qn_row[b] = w_row[b] / (float)betas[b * K_order + k];
                }
            }
        }
    }

    double* f_e1_all = (double*)malloc(sizeof(double) * (size_t)B * K_order);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        double T[36];
        double f_e1[6];
        memset(T, 0, sizeof(T));
        for (int k = 0; k < K_order; ++k) {
            T[k * K_order + k] = alphas[b * K_order + k];
            if (k + 1 < K_order) {
                T[k * K_order + (k + 1)] = betas[b * K_order + k + 1];
                T[(k + 1) * K_order + k] = betas[b * K_order + k + 1];
            }
        }
        eval_poly_tridiag(K_order, T, n_coeffs, coeffs, f_e1);
        double nrm = norms[b];
        for (int k = 0; k < K_order; ++k) {
            f_e1_all[(size_t)k * B + b] = nrm * f_e1[k];
        }
    }

    /* Cache-friendly reconstruction into W_T (N_i x B), then transpose to S_out (B x N_i) */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_i; ++i) {
        float* out_row = W_T + (size_t)i * B;
        const float* q0_row = Q_all + (size_t)i * B;
        const double* c0 = f_e1_all;
        for (int b = 0; b < B; ++b) {
            out_row[b] = (float)(c0[b] * (double)q0_row[b]);
        }
        for (int k = 1; k < K_order; ++k) {
            const float* qk_row = Q_all + ((size_t)k * N_i + i) * B;
            const double* ck = f_e1_all + (size_t)k * B;
            for (int b = 0; b < B; ++b) {
                out_row[b] += (float)(ck[b] * (double)qk_row[b]);
            }
        }
    }
    transpose_f32_2d(N_i, B, W_T, S_out);

    free(thr_buf); free(f_e1_all);
    free(Q_all); free(norms); free(alphas); free(betas);
}

/* General C/OpenMP 1-hop sparse-to-dense Gram pass: S_out[b] = (x0[b] * scale_in) @ R_T @ R */
void fast_sparse_1hop_gram(
    int B, int N_u, int N_i,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const float* scale_in,
    const int32_t* rt_indptr, const int32_t* rt_indices, const float* rt_data,
    const int32_t* r_indptr,  const int32_t* r_indices,  const float* r_data,
    float* S_out
) {
    #pragma omp parallel
    {
        float* y1 = (float*)malloc(sizeof(float) * N_u);
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            float* s_row = S_out + (size_t)b * N_i;
            memset(y1, 0, sizeof(float) * N_u);
            for (int p = x0_indptr[b]; p < x0_indptr[b + 1]; ++p) {
                int i = x0_indices[p];
                float v = scale_in ? (x0_data[p] * scale_in[i]) : x0_data[p];
                int rs = rt_indptr[i];
                int re = rt_indptr[i + 1];
                for (int q = rs; q < re; ++q) {
                    y1[rt_indices[q]] += v * rt_data[q];
                }
            }
            memset(s_row, 0, sizeof(float) * N_i);
            for (int u = 0; u < N_u; ++u) {
                float yu = y1[u];
                if (yu == 0.0f) continue;
                int rs = r_indptr[u];
                int re = r_indptr[u + 1];
                for (int q = rs; q < re; ++q) {
                    s_row[r_indices[q]] += yu * r_data[q];
                }
            }
        }
        free(y1);
    }
}

/*
 * Low-rank residual correction: O(d_u*r_res) projection coefficients,
 * followed by O(N_i*r_res) full-item reconstruction:
 *   S_out[b, i] += w_out[i] * sum_{k=0}^{r_res-1} (dg_res[k] * sum_{j in N_b} (x0[b,j]*w_in[j]) * V_res[k, j]) * V_res[k, i]
 * Note: V_res is stored row-major as (r_res, N_i) contiguous float32 (i.e., Vt_res).
 */
void fast_woodbury_resolvent_add(
    int B, int N_i, int r_res,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const float* w_in,
    const float* Vt_res,
    const float* dg_res,
    const float* w_out,
    float* S_out
) {
    #pragma omp parallel
    {
        float* coeffs = (float*)malloc(sizeof(float) * (size_t)r_res);
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            int rs = x0_indptr[b];
            int re = x0_indptr[b + 1];
            for (int k = 0; k < r_res; ++k) {
                const float* vk = Vt_res + (size_t)k * N_i;
                float acc = 0.0f;
                for (int p = rs; p < re; ++p) {
                    int j = x0_indices[p];
                    acc += (x0_data[p] * w_in[j]) * vk[j];
                }
                coeffs[k] = acc * dg_res[k];
            }
            float* s_row = S_out + (size_t)b * N_i;
            for (int k = 0; k < r_res; ++k) {
                float ck = coeffs[k];
                if (ck == 0.0f) continue;
                const float* vk = Vt_res + (size_t)k * N_i;
                for (int i = 0; i < N_i; ++i) {
                    s_row[i] += ck * vk[i] * w_out[i];
                }
            }
        }
        free(coeffs);
    }
}

void fast_woodbury_sparse_proj(
    int B, int N_i, int r_res,
    const int32_t* x0_indptr, const int32_t* x0_indices, const float* x0_data,
    const float* w_in,
    const float* Vt_res,
    const float* dg_res,
    float* C_out
) {
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        int rs = x0_indptr[b];
        int re = x0_indptr[b + 1];
        float* c_row = C_out + (size_t)b * r_res;
        for (int k = 0; k < r_res; ++k) {
            const float* vk = Vt_res + (size_t)k * N_i;
            float acc = 0.0f;
            for (int p = rs; p < re; ++p) {
                int j = x0_indices[p];
                acc += (x0_data[p] * w_in[j]) * vk[j];
            }
            c_row[k] = acc * dg_res[k];
        }
    }
}
