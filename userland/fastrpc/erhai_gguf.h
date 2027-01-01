/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * Clean-room minimal GGUF v2/v3 read-only parser (zero external dependencies).
 * Supports inspecting Llama-family hyperparameters and locating Q4_0 / Q8_0 /
 * F32 tensors in a mapped/read GGUF file buffer.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ERHAI_GGUF_MAGIC 0x46554747u /* "GGUF" little-endian */
#define ERHAI_GGUF_DEFAULT_ALIGNMENT 32u

enum {
    ERHAI_GGUF_TYPE_UINT8   = 0u,
    ERHAI_GGUF_TYPE_INT8    = 1u,
    ERHAI_GGUF_TYPE_UINT16  = 2u,
    ERHAI_GGUF_TYPE_INT16   = 3u,
    ERHAI_GGUF_TYPE_UINT32  = 4u,
    ERHAI_GGUF_TYPE_INT32   = 5u,
    ERHAI_GGUF_TYPE_FLOAT32 = 6u,
    ERHAI_GGUF_TYPE_BOOL    = 7u,
    ERHAI_GGUF_TYPE_STRING  = 8u,
    ERHAI_GGUF_TYPE_ARRAY   = 9u,
    ERHAI_GGUF_TYPE_UINT64  = 10u,
    ERHAI_GGUF_TYPE_INT64   = 11u,
    ERHAI_GGUF_TYPE_FLOAT64 = 12u,
};

typedef struct {
    char     name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint64_t offset; /* byte offset relative to data_offset */
} erhai_gguf_tensor_t;

typedef struct {
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
    uint32_t alignment;
    uint64_t data_offset;

    /* Parsed model hyperparameters (0 if absent) */
    char     arch[32];
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t max_seq_len;
    float    rope_theta;
    float    rms_eps;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
    uint32_t has_bos;
    uint32_t has_eos;

    /* Byte offsets of tokenizer string arrays in the GGUF buffer (0 if absent) */
    size_t   tokens_array_off;
    uint64_t tokens_count;
    size_t   merges_array_off;
    uint64_t merges_count;

    erhai_gguf_tensor_t *tensors;
    uint32_t             tensors_cap;
} erhai_gguf_t;

static inline int erhai_gguf_read_bytes(const uint8_t *buf, size_t len, size_t *pos,
                                        void *dst, size_t n) {
    if (*pos > len || n > len - *pos) return -1;
    if (dst && n > 0) memcpy(dst, buf + *pos, n);
    *pos += n;
    return 0;
}

static inline int erhai_gguf_read_u32(const uint8_t *buf, size_t len, size_t *pos, uint32_t *out) {
    return erhai_gguf_read_bytes(buf, len, pos, out, 4u);
}

static inline int erhai_gguf_read_u64(const uint8_t *buf, size_t len, size_t *pos, uint64_t *out) {
    return erhai_gguf_read_bytes(buf, len, pos, out, 8u);
}

static inline int erhai_gguf_read_f32(const uint8_t *buf, size_t len, size_t *pos, float *out) {
    return erhai_gguf_read_bytes(buf, len, pos, out, 4u);
}

static inline int erhai_gguf_read_str(const uint8_t *buf, size_t len, size_t *pos,
                                      char *out, size_t out_cap) {
    uint64_t slen = 0;
    if (erhai_gguf_read_u64(buf, len, pos, &slen) != 0) return -1;
    if (slen > len - *pos) return -1;
    if (out && out_cap > 0) {
        size_t copy = (slen < out_cap - 1u) ? (size_t)slen : (out_cap - 1u);
        if (copy > 0) memcpy(out, buf + *pos, copy);
        out[copy] = '\0';
    }
    *pos += (size_t)slen;
    return 0;
}

static inline int erhai_gguf_skip_value(const uint8_t *buf, size_t len, size_t *pos,
                                        uint32_t vtype, int depth) {
    if (depth > 8) return -1;
    switch (vtype) {
    case ERHAI_GGUF_TYPE_UINT8:
    case ERHAI_GGUF_TYPE_INT8:
    case ERHAI_GGUF_TYPE_BOOL:
        return erhai_gguf_read_bytes(buf, len, pos, NULL, 1u);
    case ERHAI_GGUF_TYPE_UINT16:
    case ERHAI_GGUF_TYPE_INT16:
        return erhai_gguf_read_bytes(buf, len, pos, NULL, 2u);
    case ERHAI_GGUF_TYPE_UINT32:
    case ERHAI_GGUF_TYPE_INT32:
    case ERHAI_GGUF_TYPE_FLOAT32:
        return erhai_gguf_read_bytes(buf, len, pos, NULL, 4u);
    case ERHAI_GGUF_TYPE_UINT64:
    case ERHAI_GGUF_TYPE_INT64:
    case ERHAI_GGUF_TYPE_FLOAT64:
        return erhai_gguf_read_bytes(buf, len, pos, NULL, 8u);
    case ERHAI_GGUF_TYPE_STRING:
        return erhai_gguf_read_str(buf, len, pos, NULL, 0u);
    case ERHAI_GGUF_TYPE_ARRAY: {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (erhai_gguf_read_u32(buf, len, pos, &elem_type) != 0) return -1;
        if (erhai_gguf_read_u64(buf, len, pos, &count) != 0) return -1;
        if (count > 16u * 1024u * 1024u) return -1;
        for (uint64_t i = 0; i < count; ++i) {
            if (erhai_gguf_skip_value(buf, len, pos, elem_type, depth + 1) != 0) return -1;
        }
        return 0;
    }
    default:
        return -1;
    }
}

static inline void erhai_gguf_free(erhai_gguf_t *g) {
    if (!g) return;
    free(g->tensors);
    memset(g, 0, sizeof(*g));
}

static inline int erhai_gguf_parse(const uint8_t *buf, size_t len, erhai_gguf_t *out) {
    if (!buf || !out || len < 24u) return -1;
    memset(out, 0, sizeof(*out));
    out->alignment = ERHAI_GGUF_DEFAULT_ALIGNMENT;
    out->rope_theta = 500000.0f;
    out->rms_eps = 1e-5f;

    size_t pos = 0;
    uint32_t magic = 0;
    if (erhai_gguf_read_u32(buf, len, &pos, &magic) != 0 || magic != ERHAI_GGUF_MAGIC) return -1;
    if (erhai_gguf_read_u32(buf, len, &pos, &out->version) != 0) return -1;
    if (out->version < 2u || out->version > 3u) return -1;
    if (erhai_gguf_read_u64(buf, len, &pos, &out->tensor_count) != 0) return -1;
    if (erhai_gguf_read_u64(buf, len, &pos, &out->kv_count) != 0) return -1;
    if (out->tensor_count > 65536u || out->kv_count > 65536u) return -1;

    for (uint64_t i = 0; i < out->kv_count; ++i) {
        char key[128];
        uint32_t vtype = 0;
        if (erhai_gguf_read_str(buf, len, &pos, key, sizeof(key)) != 0) return -1;
        if (erhai_gguf_read_u32(buf, len, &pos, &vtype) != 0) return -1;

        int handled = 0;
        if (vtype == ERHAI_GGUF_TYPE_UINT32) {
            uint32_t val = 0;
            if (erhai_gguf_read_u32(buf, len, &pos, &val) != 0) return -1;
            handled = 1;
            if (strcmp(key, "general.alignment") == 0 && val >= 1u && (val & (val - 1u)) == 0u) {
                out->alignment = val;
            } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
                out->bos_token_id = val;
                out->has_bos = 1u;
            } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
                out->eos_token_id = val;
                out->has_eos = 1u;
            } else if (strstr(key, ".embedding_length")) {
                out->dim = val;
            } else if (strstr(key, ".feed_forward_length")) {
                out->hidden_dim = val;
            } else if (strstr(key, ".block_count")) {
                out->n_layers = val;
            } else if (strstr(key, ".attention.head_count_kv")) {
                out->n_kv_heads = val;
            } else if (strstr(key, ".attention.head_count")) {
                out->n_heads = val;
            } else if (strstr(key, ".context_length")) {
                out->max_seq_len = val;
            }
        } else if (vtype == ERHAI_GGUF_TYPE_FLOAT32) {
            float val = 0.0f;
            if (erhai_gguf_read_f32(buf, len, &pos, &val) != 0) return -1;
            handled = 1;
            if (strstr(key, ".rope.freq_base")) {
                out->rope_theta = val;
            } else if (strstr(key, ".attention.layer_norm_rms_epsilon")) {
                out->rms_eps = val;
            }
        } else if (vtype == ERHAI_GGUF_TYPE_STRING && strcmp(key, "general.architecture") == 0) {
            if (erhai_gguf_read_str(buf, len, &pos, out->arch, sizeof(out->arch)) != 0) return -1;
            handled = 1;
        } else if (vtype == ERHAI_GGUF_TYPE_ARRAY &&
                   (strcmp(key, "tokenizer.ggml.tokens") == 0 ||
                    strcmp(key, "tokenizer.ggml.merges") == 0)) {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (erhai_gguf_read_u32(buf, len, &pos, &elem_type) != 0) return -1;
            if (erhai_gguf_read_u64(buf, len, &pos, &count) != 0) return -1;
            if (elem_type == ERHAI_GGUF_TYPE_STRING && count <= 1024u * 1024u) {
                if (strcmp(key, "tokenizer.ggml.tokens") == 0) {
                    out->tokens_array_off = pos;
                    out->tokens_count = count;
                } else {
                    out->merges_array_off = pos;
                    out->merges_count = count;
                }
            }
            for (uint64_t ai = 0; ai < count; ++ai) {
                if (erhai_gguf_skip_value(buf, len, &pos, elem_type, 1) != 0) return -1;
            }
            handled = 1;
        }
        if (!handled) {
            if (erhai_gguf_skip_value(buf, len, &pos, vtype, 0) != 0) return -1;
        }
    }

    if (out->tensor_count > 0u) {
        out->tensors = (erhai_gguf_tensor_t *)calloc((size_t)out->tensor_count, sizeof(erhai_gguf_tensor_t));
        if (!out->tensors) return -1;
        out->tensors_cap = (uint32_t)out->tensor_count;
    }

    for (uint64_t i = 0; i < out->tensor_count; ++i) {
        erhai_gguf_tensor_t *t = &out->tensors[i];
        if (erhai_gguf_read_str(buf, len, &pos, t->name, sizeof(t->name)) != 0) goto fail;
        if (erhai_gguf_read_u32(buf, len, &pos, &t->n_dims) != 0 || t->n_dims > 4u) goto fail;
        for (uint32_t d = 0; d < t->n_dims; ++d) {
            if (erhai_gguf_read_u64(buf, len, &pos, &t->dims[d]) != 0) goto fail;
        }
        if (erhai_gguf_read_u32(buf, len, &pos, &t->ggml_type) != 0) goto fail;
        if (erhai_gguf_read_u64(buf, len, &pos, &t->offset) != 0) goto fail;
    }

    uint64_t align = out->alignment ? out->alignment : ERHAI_GGUF_DEFAULT_ALIGNMENT;
    out->data_offset = ((uint64_t)pos + align - 1u) & ~(align - 1u);
    if (out->data_offset > len) goto fail;
    return 0;

fail:
    erhai_gguf_free(out);
    return -1;
}

static inline const erhai_gguf_tensor_t *erhai_gguf_find_tensor(const erhai_gguf_t *g,
                                                                 const char *name) {
    if (!g || !name || !g->tensors) return NULL;
    for (uint64_t i = 0; i < g->tensor_count; ++i) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

/* ---- Minimal GPT-2 / Qwen2 Byte-Level BPE Tokenizer (from GGUF metadata) ---- */
typedef struct {
    const char *ptr;
    uint32_t    len;
} erhai_bpe_str_t;

typedef struct {
    uint64_t hash;
    uint32_t idx;
    uint32_t used;
} erhai_bpe_ht_entry_t;

typedef struct {
    char                *tok_arena;
    erhai_bpe_str_t     *tokens;
    uint32_t             vocab_size;
    char                *merge_arena;
    erhai_bpe_str_t     *merges;
    uint32_t             n_merges;
    erhai_bpe_ht_entry_t *tok_ht;
    uint32_t             tok_ht_mask;
    erhai_bpe_ht_entry_t *merge_ht;
    uint32_t             merge_ht_mask;
    uint32_t             byte2cp[256];
    int16_t              cp2byte[324];
    int32_t              im_start_id;
    int32_t              im_end_id;
    int32_t              eot_id;
} erhai_gguf_bpe_t;

static inline uint64_t erhai_bpe_fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline uint64_t erhai_bpe_fnv1a_pair(const char *a, size_t la, const char *b, size_t lb) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < la; ++i) { h ^= (uint8_t)a[i]; h *= 1099511628211ULL; }
    h ^= (uint8_t)' '; h *= 1099511628211ULL;
    for (size_t i = 0; i < lb; ++i) { h ^= (uint8_t)b[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

static inline void erhai_gguf_bpe_free(erhai_gguf_bpe_t *bpe) {
    if (!bpe) return;
    free(bpe->tok_arena);
    free(bpe->tokens);
    free(bpe->merge_arena);
    free(bpe->merges);
    free(bpe->tok_ht);
    free(bpe->merge_ht);
    memset(bpe, 0, sizeof(*bpe));
}

static inline int32_t erhai_gguf_bpe_find_token(const erhai_gguf_bpe_t *bpe,
                                                const char *s, size_t len) {
    if (!bpe || !bpe->tok_ht || !s) return -1;
    uint64_t h = erhai_bpe_fnv1a(s, len);
    uint32_t slot = (uint32_t)h & bpe->tok_ht_mask;
    while (bpe->tok_ht[slot].used) {
        if (bpe->tok_ht[slot].hash == h) {
            uint32_t idx = bpe->tok_ht[slot].idx;
            if (bpe->tokens[idx].len == len && memcmp(bpe->tokens[idx].ptr, s, len) == 0) {
                return (int32_t)idx;
            }
        }
        slot = (slot + 1u) & bpe->tok_ht_mask;
    }
    return -1;
}

static inline int32_t erhai_gguf_bpe_find_merge(const erhai_gguf_bpe_t *bpe,
                                                const char *a, size_t la,
                                                const char *b, size_t lb) {
    if (!bpe || !bpe->merge_ht) return -1;
    uint64_t h = erhai_bpe_fnv1a_pair(a, la, b, lb);
    uint32_t slot = (uint32_t)h & bpe->merge_ht_mask;
    size_t tot = la + 1u + lb;
    while (bpe->merge_ht[slot].used) {
        if (bpe->merge_ht[slot].hash == h) {
            uint32_t idx = bpe->merge_ht[slot].idx;
            const erhai_bpe_str_t *m = &bpe->merges[idx];
            if (m->len == tot && m->ptr[la] == ' ' &&
                memcmp(m->ptr, a, la) == 0 && memcmp(m->ptr + la + 1u, b, lb) == 0) {
                return (int32_t)idx;
            }
        }
        slot = (slot + 1u) & bpe->merge_ht_mask;
    }
    return -1;
}

static inline int erhai_gguf_bpe_load(const uint8_t *buf, size_t len,
                                      const erhai_gguf_t *g, erhai_gguf_bpe_t *out) {
    if (!buf || !g || !out || !g->tokens_array_off || g->tokens_count == 0u) return -1;
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0; i < 324u; ++i) out->cp2byte[i] = -1;
    uint32_t extra = 0u;
    for (uint32_t b = 0; b < 256u; ++b) {
        if ((b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) || (b >= 174u)) {
            out->byte2cp[b] = b;
        } else {
            out->byte2cp[b] = 256u + extra++;
        }
        out->cp2byte[out->byte2cp[b]] = (int16_t)b;
    }

    /* Pass 1: measure token arena size */
    size_t pos = g->tokens_array_off;
    size_t tok_bytes = 0u;
    for (uint64_t i = 0; i < g->tokens_count; ++i) {
        uint64_t slen = 0u;
        if (erhai_gguf_read_u64(buf, len, &pos, &slen) != 0 || slen > len - pos) goto fail;
        tok_bytes += (size_t)slen + 1u;
        pos += (size_t)slen;
    }
    out->vocab_size = (uint32_t)g->tokens_count;
    out->tok_arena = (char *)malloc(tok_bytes + 1u);
    out->tokens = (erhai_bpe_str_t *)calloc(out->vocab_size, sizeof(erhai_bpe_str_t));
    if (!out->tok_arena || !out->tokens) goto fail;

    uint32_t ht_cap = 1u;
    while (ht_cap < out->vocab_size * 2u) ht_cap <<= 1;
    out->tok_ht = (erhai_bpe_ht_entry_t *)calloc(ht_cap, sizeof(erhai_bpe_ht_entry_t));
    if (!out->tok_ht) goto fail;
    out->tok_ht_mask = ht_cap - 1u;

    pos = g->tokens_array_off;
    size_t off = 0u;
    for (uint32_t i = 0; i < out->vocab_size; ++i) {
        uint64_t slen = 0u;
        (void)erhai_gguf_read_u64(buf, len, &pos, &slen);
        char *dst = out->tok_arena + off;
        if (slen > 0u) memcpy(dst, buf + pos, (size_t)slen);
        dst[slen] = '\0';
        out->tokens[i].ptr = dst;
        out->tokens[i].len = (uint32_t)slen;
        pos += (size_t)slen;
        off += (size_t)slen + 1u;

        uint64_t h = erhai_bpe_fnv1a(dst, (size_t)slen);
        uint32_t slot = (uint32_t)h & out->tok_ht_mask;
        while (out->tok_ht[slot].used) slot = (slot + 1u) & out->tok_ht_mask;
        out->tok_ht[slot].hash = h;
        out->tok_ht[slot].idx = i;
        out->tok_ht[slot].used = 1u;
    }

    if (g->merges_array_off && g->merges_count > 0u) {
        pos = g->merges_array_off;
        size_t merge_bytes = 0u;
        for (uint64_t i = 0; i < g->merges_count; ++i) {
            uint64_t slen = 0u;
            if (erhai_gguf_read_u64(buf, len, &pos, &slen) != 0 || slen > len - pos) goto fail;
            merge_bytes += (size_t)slen + 1u;
            pos += (size_t)slen;
        }
        out->n_merges = (uint32_t)g->merges_count;
        out->merge_arena = (char *)malloc(merge_bytes + 1u);
        out->merges = (erhai_bpe_str_t *)calloc(out->n_merges, sizeof(erhai_bpe_str_t));
        if (!out->merge_arena || !out->merges) goto fail;

        uint32_t mcap = 1u;
        while (mcap < out->n_merges * 2u) mcap <<= 1;
        out->merge_ht = (erhai_bpe_ht_entry_t *)calloc(mcap, sizeof(erhai_bpe_ht_entry_t));
        if (!out->merge_ht) goto fail;
        out->merge_ht_mask = mcap - 1u;

        pos = g->merges_array_off;
        off = 0u;
        for (uint32_t i = 0; i < out->n_merges; ++i) {
            uint64_t slen = 0u;
            (void)erhai_gguf_read_u64(buf, len, &pos, &slen);
            char *dst = out->merge_arena + off;
            if (slen > 0u) memcpy(dst, buf + pos, (size_t)slen);
            dst[slen] = '\0';
            out->merges[i].ptr = dst;
            out->merges[i].len = (uint32_t)slen;
            pos += (size_t)slen;
            off += (size_t)slen + 1u;

            uint64_t h = erhai_bpe_fnv1a(dst, (size_t)slen);
            uint32_t slot = (uint32_t)h & out->merge_ht_mask;
            while (out->merge_ht[slot].used) slot = (slot + 1u) & out->merge_ht_mask;
            out->merge_ht[slot].hash = h;
            out->merge_ht[slot].idx = i;
            out->merge_ht[slot].used = 1u;
        }
    }

    out->im_start_id = erhai_gguf_bpe_find_token(out, "<|im_start|>", 12u);
    out->im_end_id   = erhai_gguf_bpe_find_token(out, "<|im_end|>", 10u);
    out->eot_id      = erhai_gguf_bpe_find_token(out, "<|endoftext|>", 13u);
    return 0;

fail:
    erhai_gguf_bpe_free(out);
    return -1;
}

static inline size_t erhai_bpe_utf8_encode_cp(uint32_t cp, char *out) {
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1u;
    }
    out[0] = (char)(0xC0u | (cp >> 6));
    out[1] = (char)(0x80u | (cp & 0x3Fu));
    return 2u;
}

static inline uint32_t erhai_gguf_bpe_encode_chunk(const erhai_gguf_bpe_t *bpe,
                                                   const char *chunk, size_t clen,
                                                   uint32_t *out_ids, uint32_t max_ids) {
    if (clen == 0u || max_ids == 0u) return 0u;
    /* Map each byte to its GPT-2 unicode UTF-8 string (1..2 bytes each) */
    char *sym_buf = (char *)malloc(clen * 2u + 1u);
    size_t *sym_off = (size_t *)malloc((clen + 1u) * sizeof(size_t));
    size_t *sym_len = (size_t *)malloc((clen + 1u) * sizeof(size_t));
    if (!sym_buf || !sym_off || !sym_len) {
        free(sym_buf); free(sym_off); free(sym_len);
        return 0u;
    }
    size_t pos = 0u;
    for (size_t i = 0; i < clen; ++i) {
        sym_off[i] = pos;
        size_t n = erhai_bpe_utf8_encode_cp(bpe->byte2cp[(uint8_t)chunk[i]], sym_buf + pos);
        sym_len[i] = n;
        pos += n;
    }
    sym_buf[pos] = '\0';
    size_t n_sym = clen;

    /* Greedy BPE merge loop */
    while (n_sym > 1u) {
        int32_t best_rank = -1;
        size_t best_i = 0u;
        for (size_t i = 0; i + 1u < n_sym; ++i) {
            int32_t r = erhai_gguf_bpe_find_merge(
                bpe, sym_buf + sym_off[i], sym_len[i],
                sym_buf + sym_off[i + 1u], sym_len[i + 1u]);
            if (r >= 0 && (best_rank < 0 || r < best_rank)) {
                best_rank = r;
                best_i = i;
            }
        }
        if (best_rank < 0) break;
        /* Merge best_i and best_i+1 (adjacent in sym_buf!) */
        sym_len[best_i] += sym_len[best_i + 1u];
        for (size_t i = best_i + 1u; i + 1u < n_sym; ++i) {
            sym_off[i] = sym_off[i + 1u];
            sym_len[i] = sym_len[i + 1u];
        }
        n_sym--;
    }

    uint32_t out_n = 0u;
    for (size_t i = 0; i < n_sym && out_n < max_ids; ++i) {
        int32_t tid = erhai_gguf_bpe_find_token(bpe, sym_buf + sym_off[i], sym_len[i]);
        if (tid >= 0) out_ids[out_n++] = (uint32_t)tid;
    }
    free(sym_buf); free(sym_off); free(sym_len);
    return out_n;
}

static inline uint32_t erhai_gguf_bpe_encode(const erhai_gguf_bpe_t *bpe,
                                             const char *text,
                                             uint32_t *out_ids, uint32_t max_ids) {
    if (!bpe || !text || !out_ids || max_ids == 0u) return 0u;
    const char *specials[3] = { "<|im_start|>", "<|im_end|>", "<|endoftext|>" };
    const size_t slens[3]   = { 12u, 10u, 13u };
    const int32_t sids[3]   = { bpe->im_start_id, bpe->im_end_id, bpe->eot_id };

    uint32_t out_n = 0u;
    size_t len = strlen(text);
    size_t cur = 0u;
    while (cur < len && out_n < max_ids) {
        /* Find nearest special token */
        size_t next_sp = len;
        int sp_idx = -1;
        for (int s = 0; s < 3; ++s) {
            if (sids[s] < 0) continue;
            const char *f = strstr(text + cur, specials[s]);
            if (f) {
                size_t off = (size_t)(f - text);
                if (off < next_sp) {
                    next_sp = off;
                    sp_idx = s;
                }
            }
        }
        /* Split normal text into short word/punctuation chunks so BPE doesn't cross spaces/newlines */
        size_t seg_end = next_sp;
        size_t p = cur;
        while (p < seg_end && out_n < max_ids) {
            size_t q = p + 1u;
            if ((uint8_t)text[p] == '\n' || (uint8_t)text[p] == '\r') {
                while (q < seg_end && (text[q] == '\n' || text[q] == '\r')) q++;
            } else if ((uint8_t)text[p] == ' ') {
                while (q < seg_end && (uint8_t)text[q] >= 0x21u && (uint8_t)text[q] < 0x80u &&
                       ((text[q] >= 'A' && text[q] <= 'Z') || (text[q] >= 'a' && text[q] <= 'z') || text[q] == '\'')) {
                    q++;
                }
                if (q == p + 1u) {
                    while (q < seg_end && text[q] == ' ') q++;
                }
            } else if ((text[p] >= 'A' && text[p] <= 'Z') || (text[p] >= 'a' && text[p] <= 'z')) {
                while (q < seg_end && ((text[q] >= 'A' && text[q] <= 'Z') ||
                       (text[q] >= 'a' && text[q] <= 'z') || text[q] == '\'')) {
                    q++;
                }
            } else if (text[p] >= '0' && text[p] <= '9') {
                /* Qwen2 splits single digits */
                q = p + 1u;
            } else if ((uint8_t)text[p] >= 0x80u) {
                /* UTF-8 multi-byte run (CJK etc.), cap chunk at 24 bytes for fast BPE */
                while (q < seg_end && (uint8_t)text[q] >= 0x80u && (q - p) < 24u) q++;
            }
            out_n += erhai_gguf_bpe_encode_chunk(bpe, text + p, q - p,
                                                 out_ids + out_n, max_ids - out_n);
            p = q;
        }
        if (sp_idx >= 0 && out_n < max_ids) {
            out_ids[out_n++] = (uint32_t)sids[sp_idx];
            cur = next_sp + slens[sp_idx];
        } else {
            cur = seg_end;
        }
    }
    return out_n;
}

static inline size_t erhai_gguf_bpe_decode_token(const erhai_gguf_bpe_t *bpe,
                                                 uint32_t id, uint8_t *out, size_t cap) {
    if (!bpe || id >= bpe->vocab_size || !out || cap == 0u) return 0u;
    const char *s = bpe->tokens[id].ptr;
    size_t len = bpe->tokens[id].len;
    size_t out_n = 0u;
    size_t i = 0u;
    while (i < len && out_n < cap) {
        uint8_t c = (uint8_t)s[i];
        uint32_t cp = 0u;
        if (c < 0x80u) {
            cp = c;
            i += 1u;
        } else if ((c & 0xE0u) == 0xC0u && i + 1u < len) {
            cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)((uint8_t)s[i + 1u] & 0x3Fu);
            i += 2u;
        } else {
            out[out_n++] = c;
            i += 1u;
            continue;
        }
        if (cp < 324u && bpe->cp2byte[cp] >= 0) {
            out[out_n++] = (uint8_t)bpe->cp2byte[cp];
        } else if (cp < 0x80u) {
            out[out_n++] = (uint8_t)cp;
        }
    }
    return out_n;
}

#ifdef __cplusplus
}
#endif
