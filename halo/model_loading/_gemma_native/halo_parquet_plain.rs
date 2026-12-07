//! Decode values in flat, Snappy-compressed Parquet V1 PLAIN text pages.
//!
//! The caller verifies the page and column encodings. Flat columns have no
//! repetition-level stream. A nullable column has RLE/bit-packed definition
//! levels of width one, followed by the length-prefixed non-null values.

use std::ops::Range;
use std::str::{self, Utf8Error};

use eyre::{Result, ensure, eyre};
use snap::raw::{Decoder, decompress_len};

/// Larger pages use the ordinary Parquet reader instead of allocating
/// unbounded decompression buffers in the native path.
const MAX_PAGE_BYTES: usize = 128 * 1024 * 1024;

fn take<'a>(bytes: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    let (head, tail) = bytes
        .split_at_checked(count)
        .ok_or_else(|| eyre!("truncated PLAIN page"))?;
    *bytes = tail;
    Ok(head)
}

fn read_u32(bytes: &mut &[u8]) -> Result<usize> {
    let (value, tail) = bytes
        .split_first_chunk::<4>()
        .ok_or_else(|| eyre!("truncated PLAIN length"))?;
    *bytes = tail;
    Ok(u32::from_le_bytes(*value) as usize)
}

fn read_varint(bytes: &mut &[u8]) -> Result<usize> {
    let mut value = 0usize;
    for shift in (0..usize::BITS).step_by(7) {
        let (&byte, tail) = bytes
            .split_first()
            .ok_or_else(|| eyre!("truncated definition run"))?;
        *bytes = tail;
        let low = usize::from(byte & 0x7f);
        ensure!(low <= usize::MAX >> shift, "definition run overflow");
        value |= low << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err(eyre!("definition run overflow"))
}

fn present_count(mut levels: &[u8], rows: usize) -> Result<usize> {
    let mut remaining = rows;
    let mut present = 0usize;
    while remaining != 0 {
        let header = read_varint(&mut levels)?;
        let count = header >> 1;
        ensure!(count != 0, "empty Parquet definition run");
        if header & 1 == 0 {
            ensure!(count <= remaining, "definition run exceeds page row count");
            let level = take(&mut levels, 1)?[0];
            ensure!(level <= 1, "invalid definition level for a flat text column");
            present += count * usize::from(level);
            remaining -= count;
        } else {
            // A one-bit definition level occupies one byte per group of
            // eight rows. Ignore padding bits in the last group.
            ensure!(
                count <= remaining.div_ceil(8),
                "packed definition run exceeds page row count"
            );
            let groups = take(&mut levels, count)?;
            let covered = count
                .checked_mul(8)
                .ok_or_else(|| eyre!("packed definition run overflow"))?
                .min(remaining);
            let (whole, tail) = (covered / 8, covered % 8);
            present += groups[..whole]
                .iter()
                .map(|byte| byte.count_ones() as usize)
                .sum::<usize>();
            if tail != 0 {
                let mask = (1u8 << tail) - 1;
                present += (groups[whole] & mask).count_ones() as usize;
            }
            remaining -= covered;
        }
    }
    ensure!(levels.is_empty(), "extra bytes in Parquet definition stream");
    Ok(present)
}

fn decompress(
    compressed: &[u8],
    uncompressed: usize,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    ensure!(uncompressed <= MAX_PAGE_BYTES, "PLAIN page exceeds the native size limit");
    ensure!(
        decompress_len(compressed)? == uncompressed,
        "Snappy size disagrees with the Parquet page header"
    );
    scratch.try_reserve_exact(uncompressed.saturating_sub(scratch.len()))?;
    scratch.resize(uncompressed, 0);
    ensure!(
        Decoder::new().decompress(compressed, scratch)? == uncompressed,
        "incomplete Snappy page"
    );
    Ok(())
}

fn value_layout(
    data: &[u8],
    rows: usize,
    nullable: bool,
) -> Result<(&[u8], usize)> {
    let mut values = data;
    let present = if nullable {
        let definition_bytes = read_u32(&mut values)?;
        present_count(take(&mut values, definition_bytes)?, rows)?
    } else {
        rows
    };
    ensure!(present <= values.len() / 4, "missing PLAIN values");
    Ok((values, present))
}

fn walk_values(
    mut values: &[u8],
    present: usize,
    mut offset: usize,
    mut visit: impl FnMut(Range<usize>, &[u8]) -> Result<()>,
) -> Result<()> {
    for _ in 0..present {
        let length = read_u32(&mut values)?;
        offset += 4;
        let text = take(&mut values, length)?;
        visit(offset..offset + length, text)?;
        offset += length;
    }
    ensure!(values.is_empty(), "extra bytes after PLAIN text values");
    Ok(())
}

/// Decode and visit non-null values in row order. Empty strings are visited.
/// The caller discards any partial output if a malformed page returns an error.
pub fn visit_page(
    compressed: &[u8],
    rows: usize,
    nullable: bool,
    uncompressed: usize,
    scratch: &mut Vec<u8>,
    mut visit: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    decompress(compressed, uncompressed, scratch)?;
    let (values, present) = value_layout(scratch, rows, nullable)?;
    walk_values(values, present, scratch.len() - values.len(), |_, value| {
        visit(str::from_utf8(value)?)
    })
}

/// Decompressed bytes and checked bounds for each non-null value.
pub struct DecodedPage {
    bytes: Vec<u8>,
    bounds: Vec<Range<usize>>,
}

impl DecodedPage {
    /// Validate UTF-8 as each borrowed value is consumed, without copying.
    pub fn strings(&self) -> impl ExactSizeIterator<Item = Result<&str, Utf8Error>> + '_ {
        self.bounds
            .iter()
            .map(|bounds| str::from_utf8(&self.bytes[bounds.clone()]))
    }

    pub fn visit(&self, mut visit: impl FnMut(&str) -> Result<()>) -> Result<()> {
        for text in self.strings() {
            visit(text?)?;
        }
        Ok(())
    }
}

/// Decode a page for use by an encoder that will consume the values later.
pub fn decode_page(
    compressed: &[u8],
    rows: usize,
    nullable: bool,
    uncompressed: usize,
) -> Result<DecodedPage> {
    let mut bytes = Vec::new();
    decompress(compressed, uncompressed, &mut bytes)?;
    let (values, present) = value_layout(&bytes, rows, nullable)?;
    let mut bounds = Vec::new();
    bounds.try_reserve_exact(present)?;
    walk_values(values, present, bytes.len() - values.len(), |range, _| {
        bounds.push(range);
        Ok(())
    })?;
    Ok(DecodedPage { bytes, bounds })
}

#[cfg(test)]
mod tests {
    use super::*;
    use snap::raw::Encoder;

    fn page(levels: Option<&[u8]>, values: &[&[u8]]) -> (Vec<u8>, usize) {
        let mut payload = Vec::new();
        if let Some(levels) = levels {
            payload.extend_from_slice(&(levels.len() as u32).to_le_bytes());
            payload.extend_from_slice(levels);
        }
        for value in values {
            payload.extend_from_slice(&(value.len() as u32).to_le_bytes());
            payload.extend_from_slice(value);
        }
        let compressed = Encoder::new().compress_vec(&payload).unwrap();
        (compressed, payload.len())
    }

    #[test]
    fn preserves_physical_values_and_skips_rle_nulls() {
        let (bytes, size) = page(
            Some(&[4, 0, 4, 1, 2, 0, 2, 1]),
            &[b"", "brûlé".as_bytes(), b"end"],
        );
        let mut scratch = Vec::new();
        let mut actual = Vec::new();
        visit_page(&bytes, 6, true, size, &mut scratch, |value| {
            actual.push(value.to_owned());
            Ok(())
        })
        .unwrap();
        assert_eq!(actual, ["", "brûlé", "end"]);
    }

    #[test]
    fn counts_packed_levels_and_ignores_tail_padding() {
        let (bytes, size) = page(Some(&[5, 0b1010_0000, 0b1000_0001]), &[b"a", b"b", b"c"]);
        let decoded = decode_page(&bytes, 9, true, size).unwrap();
        let actual: Vec<_> = decoded.strings().collect::<Result<_, _>>().unwrap();
        assert_eq!(actual, ["a", "b", "c"]);
    }

    #[test]
    fn rejects_invalid_bounds_lengths_and_levels() {
        let (bytes, size) = page(None, &[b"a", b"b"]);
        assert!(decode_page(&bytes, 1, false, size).is_err());
        assert!(decode_page(&bytes, 2, false, size + 1).is_err());
        for malformed in [&[4, 2][..], &[7, 0, 0, 0], &[2, 1, 2, 1, 2, 1], &[128]] {
            let (bytes, size) = page(Some(malformed), &[b"a", b"b"]);
            assert!(decode_page(&bytes, 2, true, size).is_err());
        }
    }

    #[test]
    fn detects_invalid_utf8_before_visiting() {
        let (bytes, size) = page(None, &[b"\xff"]);
        let decoded = decode_page(&bytes, 1, false, size).unwrap();
        let mut called = false;
        assert!(decoded.visit(|_| {
            called = true;
            Ok(())
        }).is_err());
        assert!(!called);
    }
}
