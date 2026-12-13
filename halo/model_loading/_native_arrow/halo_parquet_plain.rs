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
// A row may straddle any literal, copy, or tile boundary. Keep incomplete
// rows and the Snappy history alive until their last consumer is finished.
// Per-opcode descriptions for the short hot path. A zero length takes
// the general reader, which also validates long and overlapping copies.
#[repr(C)]
#[derive(Copy, Clone)]
struct Op { step: u8, len: u8, high: u16, mask: u16, literal: bool }
const OPS:[Op;256] = {
    let mut a=[Op{step:0,len:0,high:0,mask:0,literal:false};256];
    let mut i=0;
    while i<256 {
        let t=i as u8;
        let n=1+(t>>2);
        if t&3==0 && n<=16 {
            a[i]=Op{step:n+1,len:n,high:0,mask:0,literal:true};
        } else if t&3==1 {
            a[i]=Op{step:2,len:4+((t>>2)&7),high:((t as u16)&224)<<3,mask:255,literal:false};
        } else if t&3==2 && n<=16 {
            a[i]=Op{step:3,len:n,high:0,mask:65535,literal:false};
        }
        i+=1;
    }
    a
};

const HISTORY: usize = 65536;
const TILE: usize = 32768;
const WINDOW: usize = 4 * HISTORY;

#[inline]
fn snappy_number(input: &mut &[u8], width: usize) -> Result<usize> {
    let mut word = [0u8; 4];
    word[..width].copy_from_slice(take(input, width)?);
    Ok(u32::from_le_bytes(word) as usize)
}

// Stop only between tags. The caller bounds the expansion and provides
// slack for a full copy tag. A long literal can grow the scratch area.
#[inline]
fn expand_tile(src: &mut &[u8], scratch: &mut Vec<u8>, mut pos: usize,
               goal: usize, limit: usize) -> Result<usize> {
    let bytes = *src;
    let mut i = 0;
    'tile: while pos < goal {
        // A run of short Snappy operations. Tag position depends only
        // on the previous tag, independently of copy distance or output.
        if bytes.len() - i >= 134 && goal - pos >= 64 {
            // SAFETY: the last iteration starts at most 51 bytes later,
            // and even an unsupported tag looks ahead at most 65 bytes.
            // Reading that word needs another four bytes. Each accepted
            // operation writes 16 initialized bytes and advances by 1..16.
            unsafe {
                let base=scratch.as_mut_ptr();
                let data=bytes.as_ptr();
                let mut word=u32::from_le(data.add(i).cast::<u32>().read_unaligned());
                'group: {
                    for _ in 0..4 {
                        let tag=word as u8;
                        let kind=tag & 3;
                        let literal=kind==0;
                        let k=i+2+((tag>>2) as usize);
                        let l=i+1+(kind as usize);
                        let j=if literal {k} else {l};
                        let a=data.add(k).cast::<u32>().read_unaligned();
                        let b=data.add(l).cast::<u32>().read_unaligned();
                        let next=u32::from_le(if literal {a} else {b});
                        let op=OPS[tag as usize];
                        let n=op.len as usize;
                        let d=((((word>>8) as u16)&op.mask)|op.high) as usize;
                        if (n==0) | ((!literal) & ((d<n) | (d>pos))) { break 'group; }
                        let src=if literal {data.add(i+1)} else {base.add(pos-d).cast_const()};
                        std::ptr::copy(src,base.add(pos),16);
                        pos+=n;
                        i=j;
                        word=next;
                    }
                    continue 'tile;
                }
            }
        }
        if bytes.len() - i >= 17 && scratch.len() - pos >= 16 {
            let word=u32::from_le_bytes(bytes[i..i+4].try_into().unwrap());
            let op=OPS[(word as u8) as usize];
            let n=op.len as usize;
            let d=((((word>>8) as u16)&op.mask)|op.high) as usize;
            if (n!=0) & (((d>=n)&(d<=pos)) | op.literal) {
                // SAFETY: the direct literal source has 16 readable bytes, and
                // on a copy the source is at or before pos with at least 16
                // initialized bytes. Destination has 16 bytes of writable space.
                // ptr::copy allows overlap. The real match itself is at most d.
                unsafe {
                    let base=scratch.as_mut_ptr();
                    let src=if op.literal {bytes.as_ptr().add(i+1)} else {base.add(pos-d).cast_const()};
                    std::ptr::copy(src,base.add(pos),16);
                }
                pos+=n;
                i+=op.step as usize;
                continue;
            }
        }
        let tag = *bytes.get(i).ok_or_else(|| eyre!("incomplete Snappy stream"))? as usize;
        i += 1;
        let kind = tag & 3;
        if kind == 0 {
            let mut n = (tag >> 2) + 1;
            if n <= 16 && i + 16 <= bytes.len() && pos + 16 <= scratch.len() {
                scratch[pos..pos + 16].copy_from_slice(&bytes[i..i + 16]);
            } else {
                if n > 60 {
                    let width = n - 60;
                    n = snappy_number(&mut &bytes[i..], width)? + 1;
                    i += width;
                }
                ensure!(n <= limit - pos && n <= bytes.len() - i, "invalid Snappy literal");
                if pos + n > scratch.len() {
                    scratch.resize(pos + n, 0);
                }
                scratch[pos..pos+n].copy_from_slice(&bytes[i..i+n]);
            }
            pos += n;
            i += n;
        } else {
            let (distance, n) = match kind {
                1 => {
                    let low = *bytes.get(i).ok_or_else(|| eyre!("short Snappy tag"))?;
                    i += 1;
                    (((tag & 224) << 3) | low as usize, 4 + ((tag >> 2) & 7))
                }
                2 => {
                    let pair = bytes.get(i..i+2).ok_or_else(|| eyre!("short Snappy offset"))?;
                    i += 2;
                    (u16::from_le_bytes([pair[0],pair[1]]) as usize, 1 + (tag >> 2))
                }
                _ => {
                    let off = snappy_number(&mut &bytes[i..], 4)?;
                    i += 4;
                    (off, 1 + (tag >> 2))
                }
            };
            // A legal copy beyond our retained history declines this page.
            // The caller discards the frame and takes the full decoder path.
            ensure!(distance.wrapping_sub(1) < pos, "unavailable Snappy history");
            let from = pos - distance;
            if distance >= 16 && n <= 16 && pos + 16 <= scratch.len() {
                scratch.copy_within(from..from+16, pos);
            } else {
                ensure!(pos + n <= scratch.len(), "invalid Snappy copy");
                if distance >= n {
                    scratch.copy_within(from..from+n, pos);
                } else {
                    // Forward copies repeat the already written period.
                    let mut made = 0;
                    while made < n {
                        let k = (distance + made).min(n - made);
                        scratch.copy_within(from..from+k, pos+made);
                        made += k;
                    }
                }
            }
            pos += n;
        }
    }
    ensure!(pos <= limit, "Snappy stream exceeds declared length");
    *src = &bytes[i..];
    Ok(pos)
}

/// Emit each complete non-null string as it becomes available. The consumer
/// must keep output provisional until this returns successfully.
pub fn stream_page(
    mut input: &[u8], rows: usize, nullable: bool, expanded: usize,
    scratch: &mut Vec<u8>, mut visit: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    ensure!(expanded <= MAX_PAGE_BYTES && decompress_len(input)? == expanded,
            "invalid page length");
    ensure!(read_varint(&mut input)? == expanded, "invalid Snappy length");
    let mut present = (!nullable).then_some(rows);
    let (mut base, mut end, mut cursor) = (0usize, 0usize, 0usize);
    while base + end < expanded {
        if end + TILE + 64 > WINDOW && cursor > 0 {
            let drop = cursor.min(end.saturating_sub(HISTORY));
            scratch.copy_within(drop..end, 0);
            base += drop;
            cursor -= drop;
            end -= drop;
        }
        let limit = expanded - base;
        let goal = (end + TILE).min(limit);
        let want = WINDOW.min(expanded + 64).max(goal + 64);
        if scratch.len() < want {
            scratch.resize(want, 0);
        }
        end = expand_tile(&mut input, scratch, end, goal, limit)?;
        if present.is_none() {
            if end < 4 { continue; }
            let len = read_u32(&mut &scratch[..end])?;
            ensure!(len <= expanded - 4, "invalid definition length");
            if end < 4 + len { continue; }
            cursor = 4 + len;
            present = Some(present_count(&scratch[4..cursor], rows)?);
        }
        let remaining = present.as_mut().expect("definition stream consumed");
        while *remaining != 0 && end - cursor >= 4 {
            let n = read_u32(&mut &scratch[cursor..end])?;
            if n > end - cursor - 4 { break; }
            cursor += 4;
            visit(str::from_utf8(&scratch[cursor..cursor+n])?)?;
            cursor += n;
            *remaining -= 1;
        }
    }
    ensure!(input.is_empty() && cursor == end && present == Some(0), "invalid page trailer");
    Ok(())
}
