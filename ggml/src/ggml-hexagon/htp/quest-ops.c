#include <HAP_farf.h>
#include <math.h>
#include <string.h>

#include "hvx-utils.h"
#include "hvx-base.h"
#include "hvx-reduce.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "quest-ops.h"
#include "work-queue.h"

#if __HVX_ARCH__ < 79
#define QUEST_ADD(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#define QUEST_MUL(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
#else
#define QUEST_ADD(a, b) Q6_Vsf_vadd_VsfVsf(a, b)
#define QUEST_MUL(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#endif

struct htp_quest_context {
    struct htp_ops_context * octx;
    const struct htp_quest_kernel_params * params;
    uint32_t start;
    uint32_t count;
};

static void quest_update_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_quest_context * c = data;
    struct htp_ops_context * octx = c->octx;
    const struct htp_tensor * k = octx->src[0];
    const struct htp_tensor * pages = octx->src[1];
    const struct htp_tensor * dst = octx->dst;
    const uint32_t dim = k->ne[0];
    const uint32_t n_pages = dst->ne[1];
    struct htp_quest_update_layout l;
    htp_quest_update_layout_build(&l, dim, pages->ne[1]);
    uint8_t * base = octx->ctx->vtcm_base + ith * c->params->per_thread;
    uint8_t * keys = base + l.off_k;
    uint8_t * bounds = base + l.off_bounds;
    int32_t * updates = (int32_t *) (base + l.off_pages);
    dma_queue * dma = th->dma_q;
    dma_queue_push(dma, dma_make_data(updates, pages->data), pages->size, pages->size, pages->size, 1);
    dma_queue_pop(dma);

    for (uint32_t task = c->start + ith; task < c->start + c->count; task += nth) {
        const uint32_t update = task / k->ne[2];
        const uint32_t head = task % k->ne[2];
        const int32_t id = updates[2 * update];
        if (id < 0) {
            continue;
        }
        if ((uint32_t) id >= (uint64_t) n_pages * k->ne[3]) {
            htp_ops_context_set_status(octx, HTP_STATUS_INVAL_PARAMS);
            return;
        }
        const uint32_t stream = (uint32_t) id / n_pages;
        const uint32_t page = (uint32_t) id % n_pages;
        const uint32_t first = page * HTP_QUEST_PAGE_SIZE;
        const uint32_t rows = MIN(HTP_QUEST_PAGE_SIZE, k->ne[1] - first);
        const uint32_t valid = (uint32_t) updates[2 * update + 1] & ((1u << rows) - 1);
        memset(bounds, 0, dim * 4);
        if (valid) {
            const dma_addr_t src = k->data + (size_t) stream * k->nb[3] + (size_t) head * k->nb[2] + (size_t) first * k->nb[1];
            dma_queue_push(dma, dma_make_data(keys, src), l.row_bytes, k->nb[1], dim * 2, rows);
            dma_queue_pop(dma);
            for (uint32_t d = 0; d < dim; d += 64) {
                HVX_Vector lower = Q6_Vh_vsplat_R(0x7c00);
                HVX_Vector upper = Q6_Vh_vsplat_R(0xfc00);
                for (uint32_t row = 0; row < rows; ++row) {
                    if (valid & (1u << row)) {
                        const HVX_Vector v = *(const HVX_Vector *) (keys + row * l.row_bytes + d * 2);
                        lower = Q6_Vhf_vmin_VhfVhf(lower, v);
                        upper = Q6_Vhf_vmax_VhfVhf(upper, v);
                    }
                }
                const uint32_t bytes = MIN(64u, dim - d) * 2;
                hvx_vec_store_u(bounds + d * 2, bytes, lower);
                hvx_vec_store_u(bounds + (dim + d) * 2, bytes, upper);
            }
        }
        const dma_addr_t out = dst->data + (size_t) stream * dst->nb[3] + (size_t) head * dst->nb[2] + (size_t) page * dst->nb[1];
        dma_queue_push(dma, dma_make_data(out, bounds), dim * 4, dim * 4, dim * 4, 1);
        dma_queue_pop(dma);
    }
}

static float quest_bound(const uint8_t * q, size_t q_stride, const uint8_t * bounds, size_t bound_bytes,
                         uint32_t dim, uint32_t group) {
    float best = -INFINITY;
    for (uint32_t h = 0; h < group; ++h) {
        HVX_Vector sum0 = Q6_V_vzero();
        HVX_Vector sum1 = Q6_V_vzero();
        for (uint32_t d = 0; d < dim; d += 64) {
            const HVX_VectorPair lo = hvx_vec_f16_to_f32(*(const HVX_Vector *) (bounds + d * 2));
            const HVX_VectorPair hi = hvx_vec_f16_to_f32(*(const HVX_Vector *) (bounds + bound_bytes + d * 2));
            const HVX_Vector a = *(const HVX_Vector *) (q + h * q_stride + d * 4);
            const HVX_Vector b = *(const HVX_Vector *) (q + h * q_stride + d * 4 + 128);
            const HVX_Vector x = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(a, Q6_V_vzero()), Q6_V_lo_W(hi), Q6_V_lo_W(lo));
            const HVX_Vector y = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(b, Q6_V_vzero()), Q6_V_hi_W(hi), Q6_V_hi_W(lo));
            sum0 = QUEST_ADD(sum0, QUEST_MUL(a, x));
            sum1 = QUEST_ADD(sum1, QUEST_MUL(b, y));
        }
        const HVX_Vector sum = hvx_vec_reduce_sum_f32(QUEST_ADD(sum0, sum1));
        union { int32_t i; float f; } score = { .i = Q6_R_vextract_VR(sum, 0) };
        best = fmaxf(best, score.f);
    }
    return best;
}

static int32_t quest_score_key(float score) {
    union { float f; int32_t i; } value = { .f = score };
    if ((value.i & INT32_MAX) == 0) return 0;
    return value.i < 0 ? value.i ^ INT32_MAX : value.i;
}

static int32_t quest_best_page(const int32_t * keys, const int32_t * counts, uint32_t padded_pages, uint32_t remaining) {
    static const int32_t ramp[32] __attribute__((aligned(128))) = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    };
    const HVX_Vector pad = Q6_V_vsplat_R(INT32_MIN);
    const HVX_Vector limit = Q6_V_vsplat_R(remaining);
    const HVX_Vector step = Q6_V_vsplat_R(32);
    HVX_Vector index = *(const HVX_Vector *) ramp;
    HVX_Vector best_key = pad;
    HVX_Vector best_index = index;
    for (uint32_t page = 0; page < padded_pages; page += 32) {
        const HVX_Vector sizes = *(const HVX_Vector *) (counts + page);
        const HVX_VectorPred fits = Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(sizes, limit));
        const HVX_Vector key = Q6_V_vmux_QVV(fits, *(const HVX_Vector *) (keys + page), pad);
        const HVX_VectorPred better = Q6_Q_vcmp_gt_VwVw(key, best_key);
        best_key = Q6_V_vmux_QVV(better, key, best_key);
        best_index = Q6_V_vmux_QVV(better, index, best_index);
        index = Q6_Vw_vadd_VwVw(index, step);
    }
    #pragma clang loop unroll(full)
    for (int shift = 64; shift >= 4; shift >>= 1) {
        const HVX_Vector key = Q6_V_vror_VR(best_key, shift);
        const HVX_Vector index = Q6_V_vror_VR(best_index, shift);
        const HVX_VectorPred greater = Q6_Q_vcmp_gt_VwVw(key, best_key);
        const HVX_VectorPred equal = Q6_Q_vcmp_eq_VwVw(key, best_key);
        const HVX_VectorPred earlier = Q6_Q_vcmp_gt_VwVw(best_index, index);
        const HVX_VectorPred better = Q6_Q_or_QQ(greater, Q6_Q_and_QQ(equal, earlier));
        best_key = Q6_V_vmux_QVV(better, key, best_key);
        best_index = Q6_V_vmux_QVV(better, index, best_index);
    }
    return Q6_R_vextract_VR(best_key, 0) == INT32_MIN ? -1 : Q6_R_vextract_VR(best_index, 0);
}

static uint32_t quest_visibility(const uint16_t * values, uint32_t n_kv, uint16_t * page_rows) {
    static const uint16_t weights[64] __attribute__((aligned(128))) = {
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
    };
    const HVX_Vector exponent = Q6_Vh_vsplat_R(0x7c00);
    const HVX_Vector bits = *(const HVX_Vector *) weights;
    const uint32_t n_pages = (n_kv + HTP_QUEST_PAGE_SIZE - 1) / HTP_QUEST_PAGE_SIZE;
    uint32_t count = 0;
    for (uint32_t page = 0; page < n_pages; page += 4) {
        const HVX_Vector mask = *(const HVX_Vector *) (values + page * HTP_QUEST_PAGE_SIZE);
        const HVX_VectorPred finite = Q6_Q_not_Q(Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(mask, exponent), exponent));
        HVX_Vector rows = Q6_V_vmux_QVV(finite, bits, Q6_V_vzero());
        // Sum bit weights within each 16-token page.
        for (uint32_t shift = 2; shift <= 16; shift *= 2) {
            rows = Q6_Vh_vadd_VhVh(rows, Q6_V_vror_VR(rows, shift));
        }
        for (uint32_t i = 0; i < 4 && page + i < n_pages; ++i) {
            const uint32_t visible = (uint32_t) Q6_R_vextract_VR(rows, i * 32) & 0xffffu;
            page_rows[page + i] = (uint16_t) visible;
            count += __builtin_popcount(visible);
        }
    }
    return count;
}

static uint32_t quest_emit_page(int32_t * output, uint32_t used, uint32_t page, uint32_t rows) {
    while (rows) {
        const uint32_t row = __builtin_ctz(rows);
        output[used++] = (int32_t) (page * HTP_QUEST_PAGE_SIZE + row);
        rows &= rows - 1;
    }
    return used;
}

static void quest_emit_rows(int32_t * output, const uint16_t * selected, uint32_t n_pages) {
    uint32_t used = 0;
    for (uint32_t page = 0; page < n_pages; ++page) {
        used = quest_emit_page(output, used, page, selected[page]);
    }
}

static void quest_select_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_quest_context * c = data;
    struct htp_ops_context * octx = c->octx;
    const struct htp_tensor * q = octx->src[0];
    const struct htp_tensor * envelope = octx->src[1];
    const struct htp_tensor * mask = octx->src[2];
    const struct htp_tensor * forced = octx->src[3];
    const struct htp_tensor * dst = octx->dst;
    const uint32_t group = c->params->group_size;
    const uint32_t budget = dst->ne[0];
    const uint32_t dim = q->ne[0];
    const uint32_t n_pages = (mask->ne[0] + HTP_QUEST_PAGE_SIZE - 1) / HTP_QUEST_PAGE_SIZE;
    const uint32_t heads_per_kv = q->ne[2] / envelope->ne[2];
    struct htp_quest_select_layout l;
    htp_quest_select_layout_build(&l, dim, mask->ne[0], group, forced->ne[0], budget);
    uint8_t * base = octx->ctx->vtcm_base + ith * c->params->per_thread;
    const uint32_t padded_pages = (n_pages + 31) / 32 * 32;
    int32_t * keys = (void *) (base + l.off_keys);
    int32_t * counts = (void *) (base + l.off_counts);
    uint16_t * page_rows = (void *) (base + l.off_page_rows);
    uint16_t * forced_mask = (void *) (base + l.off_forced_mask);
    uint16_t * values = (void *) (base + l.off_mask);
    uint8_t * queries = base + l.off_q;
    uint8_t * bounds = base + l.off_bounds;
    int32_t * mandatory = (void *) (base + l.off_forced);
    int32_t * output = (void *) (base + l.off_output);
    dma_queue * dma = th->dma_q;

    for (uint32_t task = c->start + ith; task < c->start + c->count; task += nth) {
        const uint32_t query = task % q->ne[1];
        const uint32_t g = task / q->ne[1] % dst->ne[1];
        const uint32_t stream = task / q->ne[1] / dst->ne[1];
        const uint32_t kv_head = g * group / heads_per_kv;
        memset(forced_mask, 0, n_pages * sizeof(*forced_mask));
        memset(queries, 0, group * l.query_row_bytes);
        memset(bounds, 0, HTP_QUEST_TILE_PAGES * l.bound_bytes * 2);
        memset(output, 0xff, budget * sizeof(*output));
        for (uint32_t page = 0; page < padded_pages; page += 32) {
            *(HVX_Vector *) (keys + page) = Q6_V_vsplat_R(INT32_MIN);
            *(HVX_Vector *) (counts + page) = Q6_V_vzero();
        }
        const dma_addr_t mp = mask->data + (size_t) query * mask->nb[1] + (size_t) stream * mask->nb[3];
        const dma_addr_t fp = forced->data + (size_t) query * forced->nb[1] + (size_t) stream * forced->nb[3];
        const dma_addr_t qp = q->data + (size_t) query * q->nb[1] + (size_t) g * group * q->nb[2] + (size_t) stream * q->nb[3];
        if (mask->ne[0] % 64) {
            *(HVX_Vector *) (values + mask->ne[0] / 64 * 64) = Q6_Vh_vsplat_R(0x7c00);
        }
        dma_queue_push(dma, dma_make_data(values, mp), mask->ne[0] * 2, mask->ne[0] * 2, mask->ne[0] * 2, 1);
        if (forced->ne[0]) {
            dma_queue_push(dma, dma_make_data(mandatory, fp), forced->ne[0] * 4, forced->ne[0] * 4, forced->ne[0] * 4, 1);
        }
        dma_queue_push(dma, dma_make_data(queries, qp), l.query_row_bytes, q->nb[2], dim * (q->type == HTP_TYPE_F32 ? 4 : 2), group);
        dma_queue_flush(dma);
        if (q->type == HTP_TYPE_F16) {
            for (uint32_t h = 0; h < group; ++h) {
                uint8_t * row = queries + h * l.query_row_bytes;
                for (uint32_t d = dim; d-- > 0;) {
                    ((float *) row)[d] = (float) ((__fp16 *) row)[d];
                }
            }
        }
        const uint32_t visible_count = quest_visibility(values, mask->ne[0], page_rows);
        uint32_t used = 0;
        for (uint32_t i = 0; i < forced->ne[0]; ++i) {
            const int32_t row = mandatory[i];
            if (row < 0) continue;
            if ((uint32_t) row >= mask->ne[0]) {
                htp_ops_context_set_status(octx, HTP_STATUS_INVAL_PARAMS);
                return;
            }
            const uint32_t p = (uint32_t) row / HTP_QUEST_PAGE_SIZE;
            const uint16_t bit = (uint16_t) (1u << ((uint32_t) row % HTP_QUEST_PAGE_SIZE));
            if ((page_rows[p] & bit) && !(forced_mask[p] & bit)) {
                if (used == budget) {
                    htp_ops_context_set_status(octx, HTP_STATUS_INVAL_PARAMS);
                    return;
                }
                forced_mask[p] |= bit;
                ++used;
            }
        }
        if (visible_count <= budget || used == budget) {
            if (visible_count <= budget) {
                quest_emit_rows(output, page_rows, n_pages);
            } else {
                quest_emit_rows(output, forced_mask, n_pages);
            }
            const dma_addr_t out = dst->data + (size_t) g * dst->nb[1] + (size_t) query * dst->nb[2] + (size_t) stream * dst->nb[3];
            dma_queue_push(dma, dma_make_data(out, output), budget * 4, budget * 4, budget * 4, 1);
            dma_queue_pop(dma);
            continue;
        }
        for (uint32_t p0 = 0; p0 < n_pages; p0 += HTP_QUEST_TILE_PAGES) {
            const uint32_t count = MIN(HTP_QUEST_TILE_PAGES, n_pages - p0);
            const dma_addr_t src = envelope->data + (size_t) p0 * envelope->nb[1] + (size_t) kv_head * envelope->nb[2] + (size_t) stream * envelope->nb[3];
            dma_queue_push(dma, dma_make_data(bounds, src), l.bound_bytes * 2, envelope->nb[1], dim * 2, count);
            dma_queue_push(dma, dma_make_data(bounds + l.bound_bytes, src + dim * 2), l.bound_bytes * 2, envelope->nb[1], dim * 2, count);
            dma_queue_flush(dma);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t page = p0 + i;
                const uint32_t rows = page_rows[page] & ~forced_mask[page];
                page_rows[page] = (uint16_t) rows;
                if (rows) {
                    keys[page] = quest_score_key(quest_bound(queries, l.query_row_bytes,
                        bounds + i * l.bound_bytes * 2, l.bound_bytes, dim, group));
                    counts[page] = __builtin_popcount(rows);
                }
            }
        }
        while (used < budget) {
            const int32_t page = quest_best_page(keys, counts, padded_pages, budget - used);
            if (page < 0) break;
            forced_mask[page] |= page_rows[page];
            used += (uint32_t) counts[page];
            keys[page] = INT32_MIN;
        }
        quest_emit_rows(output, forced_mask, n_pages);
        const dma_addr_t out = dst->data + (size_t) g * dst->nb[1] + (size_t) query * dst->nb[2] + (size_t) stream * dst->nb[3];
        dma_queue_push(dma, dma_make_data(out, output), budget * 4, budget * 4, budget * 4, 1);
        dma_queue_pop(dma);
    }
}

static int quest_run(struct htp_ops_context * octx, work_queue_func_t worker) {
    const struct htp_quest_kernel_params * params = (const void *) octx->kernel_params;
    const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(params->total_rows, 1,
        octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
    if (!range.count) return HTP_STATUS_OK;
    if (!htp_ops_context_set_n_hvx(octx, MIN(params->n_hvx, range.count))) return HTP_STATUS_INVAL_PARAMS;
    if ((size_t) params->per_thread * octx->n_hvx > octx->ctx->vtcm_size) return HTP_STATUS_VTCM_TOO_SMALL;
    struct htp_quest_context c = { .octx = octx, .params = params, .start = range.start, .count = range.count };
    octx->status = HTP_STATUS_OK;
    work_queue_run(octx->ctx->hvx_queue, worker, &c, octx->n_hvx);
    return octx->status;
}

int op_kv_page_update(struct htp_ops_context * octx) {
    return quest_run(octx, quest_update_thread);
}

int op_quest_select(struct htp_ops_context * octx) {
    return quest_run(octx, quest_select_thread);
}
