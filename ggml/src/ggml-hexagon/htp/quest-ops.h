#ifndef HTP_QUEST_OPS_H
#define HTP_QUEST_OPS_H

#include <stddef.h>
#include <stdint.h>
#include "hex-common.h"

#define HTP_QUEST_PAGE_SIZE 16
#define HTP_QUEST_TILE_PAGES 32
#define HTP_QUEST_MAX_GROUP 8

struct htp_quest_kernel_params {
    uint32_t n_hvx;
    uint32_t vtcm_size;
    uint32_t per_thread;
    uint32_t total_rows;
    uint32_t group_size;
    uint32_t budget;
};

struct htp_quest_update_layout {
    size_t off_k;
    size_t off_bounds;
    size_t off_pages;
    size_t row_bytes;
    size_t total_bytes;
};

static inline void htp_quest_update_layout_build(struct htp_quest_update_layout * l, uint32_t dim, uint32_t updates) {
    l->row_bytes = hex_round_up((size_t) dim * 2, 128);
    l->off_k = 0;
    l->off_bounds = HTP_QUEST_PAGE_SIZE * l->row_bytes;
    l->off_pages = l->off_bounds + hex_round_up((size_t) dim * 4, 128);
    l->total_bytes = l->off_pages + hex_round_up((size_t) updates * 8, 128);
}

struct htp_quest_select_layout {
    size_t off_keys;
    size_t off_counts;
    size_t off_page_rows;
    size_t off_forced_mask;
    size_t off_mask;
    size_t off_q;
    size_t off_bounds;
    size_t off_forced;
    size_t off_output;
    size_t query_row_bytes;
    size_t bound_bytes;
    size_t total_bytes;
};

static inline void htp_quest_select_layout_build(struct htp_quest_select_layout * l, uint32_t dim, uint32_t n_kv,
                                                uint32_t group, uint32_t forced, uint32_t budget) {
    const size_t pages = ((size_t) n_kv + HTP_QUEST_PAGE_SIZE - 1) / HTP_QUEST_PAGE_SIZE;
    l->query_row_bytes = hex_round_up((size_t) dim, 64) * 4;
    l->bound_bytes = hex_round_up((size_t) dim * 2, 128);
    l->off_keys = 0;
    l->off_counts = hex_round_up(pages * sizeof(int32_t), 128);
    l->off_page_rows = l->off_counts + hex_round_up(pages * sizeof(int32_t), 128);
    l->off_forced_mask = l->off_page_rows + hex_round_up(pages * sizeof(uint16_t), 128);
    l->off_mask = l->off_forced_mask + hex_round_up(pages * sizeof(uint16_t), 128);
    l->off_q = l->off_mask + hex_round_up((size_t) n_kv * 2, 128);
    l->off_bounds = l->off_q + group * l->query_row_bytes;
    l->off_forced = l->off_bounds + HTP_QUEST_TILE_PAGES * l->bound_bytes * 2;
    l->off_output = l->off_forced + hex_round_up((size_t) forced * 4, 128);
    l->total_bytes = l->off_output + hex_round_up((size_t) budget * 4, 128);
}

#endif
