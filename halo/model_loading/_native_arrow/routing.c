/* Qwen's audited raw-text guard. Arrow string spans are valid UTF-8. */
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static int requires_stock(const uint8_t *text, size_t index, size_t length, const uint8_t *blocked) {
    const uint8_t byte = text[index];
    if (byte == '<') {
        if (length - index < 2) return 0;
        const uint8_t next = text[index + 1];
        return next == '|' || next == 't' || (next == '/' && length - index > 2 && text[index + 2] == 't');
    }
    /* ASCII is safe and UTF-8 continuation bytes are classified with their lead. */
    if (byte < 0xc0) return 0;
    unsigned codepoint;
    if ((byte & 0xe0) == 0xc0 && length - index >= 2) {
        codepoint = (byte & 31u) << 6 | (text[index + 1] & 63u);
    } else if ((byte & 0xf0) == 0xe0 && length - index >= 3) {
        codepoint = (byte & 15u) << 12 | (text[index + 1] & 63u) << 6 | (text[index + 2] & 63u);
    } else {
        /* The guard routes all supplementary-plane codepoints to stock. */
        return 1;
    }
    return (blocked[codepoint >> 3] >> (codepoint & 7u)) & 1u;
}

__attribute__((target("avx2")))
static size_t first_hazard(const uint8_t *text, size_t length, const uint8_t *blocked) {
    const __m256i marker = _mm256_set1_epi8('<');
    size_t index = 0;
    for (; length - index >= 32; index += 32) {
        const __m256i block = _mm256_loadu_si256((const __m256i *)(text + index));
        const __m256i markers = _mm256_cmpeq_epi8(block, marker);
        /* The sign bits identify UTF-8 bytes or the start of an added-token marker. */
        uint32_t candidates = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(block, markers));
        while (candidates) {
            const unsigned bit = (unsigned)__builtin_ctz(candidates);
            if (requires_stock(text, index + bit, length, blocked)) return index + bit + 1;
            candidates &= candidates - 1;
        }
    }
    for (; index < length; index++) {
        if (requires_stock(text, index, length, blocked)) return index + 1;
    }
    return 0;
}

int halo_route_qwen(const uint8_t *source, size_t length, const int64_t *offsets, size_t rows,
                    const uint8_t *blocked, uint8_t *out) {
    if (!__builtin_cpu_supports("avx2")) return 0;
    for (size_t row = 0; row < rows; row++) {
        const size_t left = (size_t)offsets[row];
        const size_t right = (size_t)offsets[row + 1];
        if (right > length || left > right) return 0;
        out[row] = (uint8_t)(first_hazard(source + left, right - left, blocked) != 0);
    }
    return 1;
}

int halo_route_qwen_spans(const uint8_t *source, size_t length, const int64_t *bounds,
                          size_t rows, const uint8_t *blocked, uint8_t *out) {
    if (!__builtin_cpu_supports("avx2")) return 0;
    for (size_t row = 0; row < rows; row++) {
        const int64_t left = bounds[2 * row];
        const int64_t right = bounds[2 * row + 1];
        if (left < 0 || right < left || (uint64_t)right > length) return 0;
        out[row] = (uint8_t)(first_hazard(source + left, (size_t)(right - left), blocked) != 0);
    }
    return 1;
}

int halo_route_qwen_span_hazards(const uint8_t *source, size_t length, const int64_t *bounds,
                                 size_t rows, const uint8_t *blocked, int64_t *out) {
    if (!__builtin_cpu_supports("avx2")) return 0;
    for (size_t row = 0; row < rows; ++row) {
        const int64_t left = bounds[2 * row];
        const int64_t right = bounds[2 * row + 1];
        if (left < 0 || right < left || (uint64_t)right > length) return 0;
        out[row] = (int64_t)first_hazard(source + left, (size_t)(right - left), blocked);
    }
    return 1;
}

int halo_copy_qwen_spans(const uint8_t *source, size_t source_size,
                           const int64_t *bounds, size_t rows,
                           uint8_t *destination, size_t capacity,
                           int32_t *offsets, size_t *used, const uint8_t *blocked, uint8_t *route) {
    const int has_avx2 = __builtin_cpu_supports("avx2");
    size_t cursor = *used;
    if (cursor > capacity) return 0;
    for (size_t i = 0; i < rows; ++i) {
        const int64_t left = bounds[2 * i];
        const int64_t right = bounds[2 * i + 1];
        if (left < 0 || right < left || (uint64_t)right > source_size) return 0;
        const size_t width = (size_t)(right - left);
        if (width > capacity - cursor || cursor > INT32_MAX) return 0;
        offsets[i] = (int32_t)cursor;
        memcpy(destination + cursor, source + left, width);
        if (has_avx2) route[i] = (uint8_t)(first_hazard(source + left, width, blocked) != 0);
        cursor += width;
    }
    if (cursor > INT32_MAX) return 0;
    *used = cursor;
    return has_avx2 ? 1 : 2;
}
