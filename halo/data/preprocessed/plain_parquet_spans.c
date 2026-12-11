#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern int snappy_uncompress(const char *, size_t, char *, size_t *);

#ifdef HALO_USE_AOCL_SNAPPY
extern int halo_generic_snappy_uncompress(const char *, size_t, char *, size_t *);
#endif

static int uncompress_page(const char *compressed, size_t compressed_size,
                           char *uncompressed, size_t *output_size) {
#ifdef HALO_USE_AOCL_SNAPPY
    if (__builtin_cpu_supports("x86-64-v3")) {
        size_t expanded = *output_size;
        if (!snappy_uncompress(compressed, compressed_size, uncompressed, &expanded)) {
            *output_size = expanded;
            return 0;
        }
    }
    return halo_generic_snappy_uncompress(compressed, compressed_size, uncompressed, output_size);
#else
    return snappy_uncompress(compressed, compressed_size, uncompressed, output_size);
#endif
}

static int read_varint(const uint8_t *data, size_t end, size_t *at, size_t *out) {
    size_t val = 0;
    for (size_t shift = 0; shift + 7 < 8 * sizeof(size_t); shift += 7) {
        if (*at >= end) return 0;
        uint8_t byte = data[(*at)++];
        val |= (size_t)(byte & 127) << shift;
        if (byte < 128) {
            *out = val;
            return 1;
        }
    }
    return 0;
}

static size_t read_le32(const uint8_t *ptr) {
    return (size_t)ptr[0] | (size_t)ptr[1] << 8 | (size_t)ptr[2] << 16 | (size_t)ptr[3] << 24;
}

// Supports data page v1 with PLAIN strings and either no definition level
// stream or a valid present run. Return zero on unsupported pages.
int halo_plain_string_spans(const uint8_t *compressed, size_t compressed_size,
                            uint8_t *uncompressed, size_t uncompressed_size,
                            size_t rows, int optional, int64_t *bounds) {
    size_t output = uncompressed_size;
    if (uncompress_page((const char *)compressed, compressed_size, (char *)uncompressed, &output)
        || output != uncompressed_size) {
        return 0;
    }
    size_t cursor = 0;
    if (optional) {
        if (output < 4) return 0;
        const size_t definition_size = read_le32(uncompressed);
        if (definition_size > output - 4) return 0;
        cursor = 4;
        const size_t end = cursor + definition_size;
        size_t present = 0;
        while (cursor < end) {
            size_t run = 0;
            if (!read_varint(uncompressed, end, &cursor, &run) || (run & 1) || !(run >> 1)
                || cursor >= end || uncompressed[cursor++] != 1 || (run >> 1) > rows - present) {
                return 0;
            }
            present += run >> 1;
        }
        if (present != rows) return 0;
    }
    for (size_t i = 0; i < rows; ++i) {
        if (cursor > output || output - cursor < 4) return 0;
        const size_t size = read_le32(uncompressed + cursor);
        cursor += 4;
        if (size > output - cursor) return 0;
        bounds[2 * i] = (int64_t)cursor;
        cursor += size;
        bounds[2 * i + 1] = (int64_t)cursor;
    }
    return cursor == output;
}
