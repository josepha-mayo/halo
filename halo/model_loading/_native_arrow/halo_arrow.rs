//! Direct Arrow buffer entry point used by Halo's audited Qwen raw-text path.

use crate::bpe::{ByteRemapping, Tokenizer};
use crate::pretokenize::{Pretoken, PretokenizerType, SpanIter};
use crate::token::TokenId;
use eyre::{Result, ensure};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use aho_corasick::{AhoCorasick, MatchKind};
use onig::Regex;
use unicode_normalization_alignments::UnicodeNormalization;

const QWEN_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const FRAGMENT_WINDOW_BYTES: usize = 256;

fn added_token_prefix(bytes: &[u8]) -> bool {
    bytes.starts_with(b"<|") || bytes.starts_with(b"<t") || bytes.starts_with(b"</t")
}

fn stock_hazard(text: &str, index: usize, ch: char, blocked: &[u8; 8192]) -> bool {
    let cp = ch as usize;
    if ch.is_ascii() {
        ch == '<' && added_token_prefix(&text.as_bytes()[index..])
    } else {
        cp >= 0x10000 || blocked[cp >> 3] & (1 << (cp & 7)) != 0
    }
}

fn next_stock_hazard(text: &str, from: usize, blocked: &[u8; 8192]) -> Option<usize> {
    text[from..].char_indices().find_map(|(offset, ch)| {
        let index = from + offset;
        stock_hazard(text, index, ch, blocked).then_some(index)
    })
}

fn stock_cut(bytes: &[u8], index: usize) -> bool {
    // The space is on the right. The preceding ASCII alphanumeric cannot
    // consume it, and the right lexical state can resume at that space.
    index > 0
        && index + 1 < bytes.len()
        && bytes[index] == b' '
        && bytes[index - 1].is_ascii_alphanumeric()
        && bytes[index + 1].is_ascii_alphanumeric()
}

#[pyclass]
struct StockRules {
    found_tokens: AhoCorasick,
    ids: Vec<u32>,
    split: Regex,
    can_split_fragments: bool,
}

#[pymethods]
impl StockRules {
    #[new]
    fn new(pattern: &str, added: Vec<(String, u32)>) -> PyResult<Self> {
        let (tokens, ids): (Vec<_>, Vec<_>) = added.into_iter().unzip();
        if tokens.is_empty() || tokens.iter().any(String::is_empty) {
            return Err(PyValueError::new_err("Added token lists must be nonempty"));
        }
        let can_split_fragments = pattern == QWEN_SPLIT && tokens.iter().all(|token| {
            token.is_ascii() && added_token_prefix(token.as_bytes()) && !token.contains(' ')
        });
        let found_tokens = AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest)
            .build(&tokens).map_err(|error| PyValueError::new_err(error.to_string()))?;
        let split = Regex::new(pattern).map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { found_tokens, ids, split, can_split_fragments })
    }
}

impl StockRules {
    fn encode_piece(
        &self, tokenizer: &mut Tokenizer, source: &str, output: &mut Vec<u32>, limit: usize
    ) {
        if source.is_empty() || output.len() >= limit {
            return;
        }
        // Stock NFC exposes alignment operations as part of its iterator.
        // Only the normalized scalar is needed for token IDs.
        let normalized = if source.is_ascii() {
            Cow::Borrowed(source)
        } else {
            Cow::Owned(source.nfc().map(|(c, _)| c).collect::<String>())
        };
        // We visit every isolated match and the gap before it. The final
        // sentinel includes the trailing gap after the last match.
        let spans = self.split.find_iter(&normalized).chain(std::iter::once((normalized.len(), normalized.len())));
        let pieces = spans.scan(0, |cursor, (left, right)| {
            let pair = [&normalized.as_bytes()[*cursor..left], &normalized.as_bytes()[left..right]];
            *cursor = right;
            Some(pair)
        }).flatten().filter(|piece| !piece.is_empty()).map(Pretoken);
        tokenizer.halo_stock_pieces(SpanIter(pieces), output, limit);
    }

    fn encode(&self, tokenizer: &mut Tokenizer, text: &str, output: &mut Vec<u32>, limit: usize) {
        let mut cursor = 0;
        for hit in self.found_tokens.find_iter(text) {
            self.encode_piece(tokenizer, &text[cursor..hit.start()], output, limit);
            if output.len() >= limit {
                return;
            }
            output.push(self.ids[hit.pattern().as_usize()]);
            cursor = hit.end();
        }
        self.encode_piece(tokenizer, &text[cursor..], output, limit);
    }

    fn encode_fragments(
        &self, tokenizer: &mut Tokenizer, text: &str, first: usize,
        blocked: &[u8; 8192], output: &mut Vec<u32>, end: usize,
    ) {
        // The producer checked all bytes before first using the same guard.
        // An unavailable or incompatible offset falls back to stock.
        if !self.can_split_fragments
            || !text.get(first..).and_then(|tail| tail.chars().next())
                .is_some_and(|ch| stock_hazard(text, first, ch, blocked))
        {
            self.encode(tokenizer, text, output, end);
            return;
        }
        let bytes = text.as_bytes();
        let mut cursor = 0;
        let mut next = Some(first);
        while let Some(hazard) = next {
            let floor = cursor.max(hazard.saturating_sub(FRAGMENT_WINDOW_BYTES));
            let ceiling = bytes.len().min(hazard.saturating_add(FRAGMENT_WINDOW_BYTES + 1));
            let left = (floor..hazard).rev().find(|&point| stock_cut(bytes, point)).unwrap_or(cursor);
            let right = (hazard + 1..ceiling).find(|&point| stock_cut(bytes, point)).unwrap_or(bytes.len());
            if left > cursor {
                tokenizer.encode_halo_qwen_prefix(&bytes[cursor..left], output, end.saturating_sub(output.len()));
                if output.len() >= end { return; }
            }
            // Every added token was audited as having no ASCII space.
            // These boundaries cannot split a literal or a stock pretoken.
            self.encode(tokenizer, &text[left..right], output, end);
            if output.len() >= end { return; }
            cursor = right;
            next = next_stock_hazard(text, cursor, blocked);
        }
        if cursor < bytes.len() {
            tokenizer.encode_halo_qwen_prefix(&bytes[cursor..], output, end.saturating_sub(output.len()));
        }
    }
}

#[derive(Deserialize)]
struct File<'a> {
    #[serde(borrow)]
    model: ByteLevelModel<'a>,
}

#[derive(Deserialize, Eq, Hash, PartialEq)]
struct TokenText<'a>(#[serde(borrow)] Cow<'a, str>);

#[derive(Deserialize)]
struct ByteLevelModel<'a> {
    #[serde(borrow)]
    vocab: FxHashMap<TokenText<'a>, u32>,
    #[serde(borrow)]
    merges: Vec<[TokenText<'a>; 2]>,
}

fn byte_alphabet() -> [u8; 324] {
    let mut inverse = [0; 324];
    let mut extended = 256;
    for b in 0..=u8::MAX {
        let i = if matches!(b, 33..=126 | 161..=172 | 174..=255) {
            usize::from(b)
        } else {
            let i = extended;
            extended += 1;
            i
        };
        inverse[i] = b;
    }
    inverse
}

fn parse_model(source: &[u8], parallel: bool) -> Result<ByteLevelModel<'_>> {
    if parallel {
        use memchr::memmem::{find, rfind};
        let vocab_pattern = b"\"vocab\": ";
        let merge_pattern = b",\n    \"merges\": ";
        if let (Some(vocab), Some(merges), Some(end)) = (
            find(source, vocab_pattern), find(source, merge_pattern), rfind(source, b"\n  }"),
        ) {
            let vocab_start = vocab + vocab_pattern.len();
            let merge_start = merges + merge_pattern.len();
            if vocab_start < merges && merge_start < end {
                return std::thread::scope(|scope| {
                    let merge_thread = scope.spawn(|| sonic_rs::from_slice(&source[merge_start..end]));
                    let vocab = sonic_rs::from_slice(&source[vocab_start..merges])?;
                    let merges = merge_thread.join().expect("merge JSON thread")?;
                    Ok(ByteLevelModel { vocab, merges })
                });
            }
        }
    }
    Ok(sonic_rs::from_slice::<File>(source)?.model)
}

fn load_raw_qwen(source: &[u8], audited_reachable: bool, parallel: bool) -> Result<Tokenizer> {
    // Halo enables this backend only after verifying the full asset hash.
    // Use the explicit merge pairs rather than reconstructing them by
    // running BPE at every rank. IDs 0..255 are the underlying byte tokens.
    let model = parse_model(source, parallel)?;
    ensure!(model.vocab.len() == 256 + model.merges.len(), "unexpected vocabulary and merge counts");
    let mut by_id = vec![""; model.vocab.len()];
    for (key, id) in &model.vocab {
        let item = by_id.get_mut(*id as usize).ok_or_else(|| eyre::eyre!("invalid token id"))?;
        ensure!(item.is_empty() && !key.0.is_empty(), "invalid token id");
        *item = key.0.as_ref();
    }
    let decode = || -> Result<Vec<Arc<[u8]>>> {
        let inverse = byte_alphabet();
        let mut vocab = Vec::with_capacity(by_id.len());
        let mut scratch = Vec::new();
        for key in &by_id {
            ensure!(!key.is_empty(), "missing token id");
            if key.as_bytes().iter().all(|b| (33..=126).contains(b)) {
                vocab.push(Arc::from(key.as_bytes()));
                continue;
            }
            scratch.clear();
            for c in key.chars() {
                let byte = inverse.get(c as usize).ok_or_else(|| eyre::eyre!("invalid byte alphabet"))?;
                scratch.push(*byte);
            }
            vocab.push(Arc::from(scratch.as_slice()));
        }
        Ok(vocab)
    };
    let merge = || -> Result<FxHashMap<(TokenId, TokenId), TokenId>> {
        let mut merges = FxHashMap::with_capacity_and_hasher(model.merges.len(), Default::default());
        for (rank, [left, right]) in model.merges.iter().enumerate() {
            let id = rank + 256;
            let a = model.vocab.get(left).copied().ok_or_else(|| eyre::eyre!("unknown left merge token"))?;
            let b = model.vocab.get(right).copied().ok_or_else(|| eyre::eyre!("unknown right merge token"))?;
            let (first, second) = (by_id[a as usize], by_id[b as usize]);
            // The byte alphabet preserves concatenation, so validation can
            // run before and independently of the decoding into bytes.
            ensure!(a < id as u32 && b < id as u32 && by_id[id].strip_prefix(first) == Some(second), "invalid merge order");
            ensure!(merges.insert((TokenId(a), TokenId(b)), TokenId(id as u32)).is_none(), "duplicate merge");
        }
        Ok(merges)
    };
    let (vocab, merges) = if parallel {
        std::thread::scope(|scope| {
            let worker = scope.spawn(merge);
            let vocab = decode();
            let merges = worker.join().expect("model merge table thread");
            Ok::<_, eyre::Report>((vocab?, merges?))
        })?
    } else {
        (decode()?, merge()?)
    };
    let mut tokenizer = Tokenizer::from_halo_tables(merges, vocab, audited_reachable, parallel)?;
    tokenizer.set_pretokenizer_type(PretokenizerType::Qwen2);
    Ok(tokenizer)
}

#[pyclass]
struct ArrowTokenizer {
    tokenizer: Tokenizer,
    audit_keys: Option<Arc<Vec<u128>>>,
    plain_scratch: Vec<u8>,
}

#[pymethods]
impl ArrowTokenizer {
    #[new]
    #[pyo3(signature=(source, audited_reachable=false, parallel=false))]
    fn new(py: Python<'_>, source: PyBackedBytes, audited_reachable: bool, parallel: bool) -> PyResult<Self> {
        Ok(Self { audit_keys: None, plain_scratch: Vec::new(), tokenizer: py.detach(|| load_raw_qwen(&source, audited_reachable, parallel)).map_err(|error| PyValueError::new_err(error.to_string()))? })
    }

    #[staticmethod]
    fn _from_rank_edges(py: Python<'_>, edges: PyBackedBytes) -> PyResult<Self> {
        let (tokenizer, keys) = py.detach(|| Tokenizer::from_rank_edges(&edges))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { tokenizer, audit_keys: Some(Arc::new(keys)), plain_scratch: Vec::new() })
    }

    fn copy_worker(&self, py: Python<'_>) -> Self {
        Self { audit_keys: self.audit_keys.clone(), plain_scratch: Vec::new(), tokenizer: py.detach(|| self.tokenizer.halo_worker_clone()) }
    }

    /// A PLAIN page needs neither an intermediate Arrow text column nor a bounds table.
    /// A declined page releases its provisional outputs before Arrow retries the page.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(source, rows, nullable, expanded, rules, eos, blocked, capacity=None))]
    fn encode_fused<'py>(
        &mut self, py: Python<'py>, source: PyBackedBytes, rows: usize, nullable: bool,
        expanded: usize, rules: &StockRules, eos: u32, blocked: PyBackedBytes, capacity: Option<usize>,
    ) -> PyResult<Option<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<u32>>)>> {
        let guard: &[u8; 8192] = blocked.as_ref().try_into()
            .map_err(|_| PyValueError::new_err("Invalid eligibility bitmap"))?;
        if capacity == Some(0) || rows > 1_000_000 || expanded > 32 * 1024 * 1024 || i32::try_from(eos).is_err() {
            return Ok(None);
        }
        let page = py.detach(|| -> Result<_> {
            let mut offsets = Vec::with_capacity(rows + 1);
            let mut ids = Vec::with_capacity(expanded / 4);
            offsets.push(0);
            let tokenizer = &mut self.tokenizer;
            crate::halo_parquet_plain::stream_page(
                &source, rows, nullable, expanded, &mut self.plain_scratch, |text| {
                    if text.is_empty() { return Ok(()); }
                    let bytes = text.as_bytes();
                    let span = [0i64, bytes.len() as i64];
                    let mut hazard = 0i64;
                    // SAFETY: the routing call reads a validated UTF-8 slice, one
                    // two-coordinate span, and a full BMP bitmap. It writes one flag.
                    let routed = unsafe {
                        halo_route_qwen_span_hazards(
                            bytes.as_ptr(), bytes.len(), span.as_ptr(), 1, guard.as_ptr(), &mut hazard,
                        )
                    };
                    let room = capacity.unwrap_or(usize::MAX);
                    let end = ids.len().saturating_add(room);
                    if routed == 0 {
                        rules.encode(tokenizer, text, &mut ids, end);
                    } else if hazard != 0 {
                        rules.encode_fragments(tokenizer, text, hazard as usize - 1, guard, &mut ids, end);
                    } else {
                        tokenizer.encode_halo_qwen_prefix(bytes, &mut ids, room);
                    }
                    if ids.len() < end { ids.push(eos); }
                    offsets.push(i32::try_from(ids.len())?);
                    Ok(())
                },
            )?;
            Ok((offsets, ids))
        });
        Ok(page.ok().map(|(offsets, ids)| (offsets.into_pyarray(py), ids.into_pyarray(py))))
    }

    fn seed_equivalent(&self) -> bool {
        match &self.audit_keys {
            Some(keys) => self.tokenizer.check_rank_keys(keys),
            None => self.tokenizer.halo_first_rank_seed_equivalent(),
        }
    }

    fn encode<'py>(&mut self, py: Python<'py>, text: &[u8]) -> Bound<'py, PyArray1<u32>> {
        let mut ids = Vec::new();
        self.tokenizer.encode_halo_qwen_prefix(text, &mut ids, usize::MAX);
        ids.into_pyarray(py)
    }

    #[pyo3(signature = (text, offsets, selected, limit, /))]
    fn encode_arrow<'py>(
        &mut self,
        py: Python<'py>,
        text: PyReadonlyArray1<'py, u8>,
        offsets: PyReadonlyArray1<'py, i64>,
        selected: Option<PyReadonlyArray1<'py, i64>>,
        limit: Option<usize>,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<u32>>)> {
        let text = text.as_slice()?;
        let offsets = offsets.as_slice()?;
        let selected = selected.as_ref().map(|values| values.as_slice()).transpose()?;
        let count = selected.map_or(offsets.len().saturating_sub(1), |rows| rows.len());
        let mut result_offsets = Vec::with_capacity(count + 1);
        result_offsets.push(0);
        let mut ids = Vec::new();
        for i in 0..count {
            let row = selected.map_or(i, |rows| rows[i] as usize);
            let [left, right] = *offsets
                .get(row..)
                .and_then(|remaining| remaining.first_chunk::<2>())
                .ok_or_else(|| PyValueError::new_err("Arrow row is outside the offsets"))?;
            let doc = text
                .get(left as usize..right as usize)
                .ok_or_else(|| PyValueError::new_err("Arrow text span is outside the buffer"))?;
            self.tokenizer.encode_halo_qwen_prefix(doc, &mut ids, limit.unwrap_or(usize::MAX));
            result_offsets.push(ids.len() as i64);
        }
        Ok((result_offsets.into_pyarray(py), ids.into_pyarray(py)))
    }
    // The shared source holds Parquet framing between document byte ranges.
    #[pyo3(signature = (text, bounds, selected, /))]
    fn encode_arrow_spans<'py>(
        &mut self,
        py: Python<'py>,
        text: PyReadonlyArray1<'py, u8>,
        bounds: PyReadonlyArray1<'py, i64>,
        selected: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<u32>>)> {
        let text = text.as_slice()?;
        let bounds = bounds.as_slice()?;
        let selected = selected.as_ref().map(|values| values.as_slice()).transpose()?;
        if bounds.len() % 2 != 0 {
            return Err(PyValueError::new_err("Document bounds must have two coordinates per row"));
        }
        let count = selected.map_or(bounds.len() / 2, |rows| rows.len());
        let mut offsets = Vec::with_capacity(count + 1);
        let mut ids = Vec::new();
        offsets.push(0);
        for index in 0..count {
            let row = selected.map_or(index, |rows| rows[index] as usize);
            let [left, right] = *row.checked_mul(2)
                .and_then(|start| bounds.get(start..))
                .and_then(|rest| rest.first_chunk::<2>())
                .ok_or_else(|| PyValueError::new_err("Document row is outside the bounds"))?;
            let doc = text.get(left as usize..right as usize)
                .ok_or_else(|| PyValueError::new_err("Document span is outside the text buffer"))?;
            self.tokenizer.encode_halo_qwen_prefix(doc, &mut ids, usize::MAX);
            offsets.push(ids.len() as i64);
        }
        Ok((offsets.into_pyarray(py), ids.into_pyarray(py)))
    }

    #[pyo3(signature = (text, rules, limit=None))]
    fn encode_exact_stock(&mut self, text: &str, rules: &StockRules, limit: Option<usize>) -> Vec<u32> {
        let mut output = Vec::new();
        rules.encode(&mut self.tokenizer, text, &mut output, limit.unwrap_or(usize::MAX));
        output
    }

    /// Encode the producer's guarded rows with its certified first-match offset per row.
    /// The input bitmap and offsets describe this exact source and original eligibility rule.
    #[pyo3(signature = (text, bounds, selected, hazards, eos, rules, blocked, /))]
    fn encode_stock_fragments<'py>(
        &mut self,
        py: Python<'py>,
        text: PyReadonlyArray1<'py, u8>,
        bounds: PyReadonlyArray1<'py, i64>,
        selected: PyReadonlyArray1<'py, i64>,
        hazards: Vec<usize>,
        eos: u32,
        rules: &StockRules,
        blocked: &[u8],
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<u32>>)> {
        let text = text.as_slice()?;
        let bounds = bounds.as_slice()?;
        let selected = selected.as_slice()?;
        let blocked: &[u8; 8192] = blocked.try_into()
            .map_err(|_| PyValueError::new_err("Expected the audited BMP eligibility bitmap"))?;
        if bounds.len() % 2 != 0 || selected.len() != hazards.len() || i32::try_from(eos).is_err() {
            return Err(PyValueError::new_err("Invalid document bounds, hazard count or EOS ID"));
        }
        let mut offsets = Vec::with_capacity(selected.len() + 1);
        let mut ids = Vec::new();
        offsets.push(0);
        for (&row, hazard) in selected.iter().zip(hazards) {
            let [left, right] = *usize::try_from(row).ok()
                .and_then(|i| i.checked_mul(2))
                .and_then(|i| bounds.get(i..))
                .and_then(|rest| rest.first_chunk::<2>())
                .ok_or_else(|| PyValueError::new_err("Stock document row is outside the bounds"))?;
            let doc = text.get(left as usize..right as usize)
                .ok_or_else(|| PyValueError::new_err("Stock document span is outside the source"))?;
            let doc = std::str::from_utf8(doc)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            rules.encode_fragments(&mut self.tokenizer, doc, hazard, blocked, &mut ids, usize::MAX);
            ids.push(eos);
            offsets.push(i32::try_from(ids.len())
                .map_err(|_| PyValueError::new_err("Stock tokens exceed the Arrow list offset range"))?);
        }
        Ok((offsets.into_pyarray(py), ids.into_pyarray(py)))
    }

    /// Run the existing BPE merges over pieces produced by the stock HF pretokenizer.
    fn encode_pieces<'py>(
        &mut self,
        py: Python<'py>,
        pieces: Vec<PyBackedBytes>,
    ) -> Bound<'py, PyArray1<u32>> {
        let spans = SpanIter(
            pieces.iter().map(|piece| piece.as_ref()).filter(|piece| !piece.is_empty()).map(Pretoken)
        );
        let mut ids = Vec::new();
        self.tokenizer.memoized_encode_flat(spans, &mut ids);
        ids.into_pyarray(py)
    }

    /// Stable best-fit-decreasing layout with FIFO bins for equal free capacities.
    #[staticmethod]
    fn layout<'py>(
        py: Python<'py>,
        input: PyReadonlyArray1<'py, i32>,
        capacity: i32,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>,
    )> {
        let lengths = input.as_slice()?;
        let (ordered, row_lengths, row_offsets, bin_offsets) = bfd_layout(lengths, capacity)?;
        Ok((ordered.into_pyarray(py), row_lengths.into_pyarray(py), row_offsets.into_pyarray(py), bin_offsets.into_pyarray(py)))
    }

    /// Write complete BFD groups straight from immutable private worker buffers.
    /// The schema is the Arrow IPC message for two list<int32> fields.
    #[staticmethod]
    fn write_packed_shard<'py>(
        py: Python<'py>, path: std::path::PathBuf, schema: PyBackedBytes,
        groups: Vec<Vec<(PyReadonlyArray1<'py, i32>, PyReadonlyArray1<'py, u32>, usize, usize)>>,
        capacity: i32,
    ) -> PyResult<usize> {
        use std::io::Write;
        if !cfg!(target_endian = "little") || groups.is_empty() || capacity <= 0 {
            return Err(PyValueError::new_err("invalid packed shard parameters"));
        }
        let mut work = Vec::with_capacity(groups.len());
        for pieces in &groups {
            let mut docs = Vec::new();
            let mut lengths = Vec::new();
            for (bounds, values, first, last) in pieces {
                let ids = values.as_slice()?;
                let offsets = bounds.as_slice()?.get(*first..=*last).filter(|_| first<=last)
                    .ok_or_else(|| PyValueError::new_err("invalid packed row range"))?;
                for pair in offsets.windows(2) {
                    let doc = ids.get(pair[0] as usize..pair[1] as usize)
                        .ok_or_else(|| PyValueError::new_err("invalid packed token offsets"))?;
                    lengths.push(pair[1] - pair[0]);
                    docs.push(doc);
                }
            }
            if docs.is_empty() {
                return Err(PyValueError::new_err("empty packed group"));
            }
            work.push((docs, lengths));
        }
        // groups retains the NumPy borrows throughout the detached writes.
        py.detach(move || -> PyResult<usize> {
            let mut file = std::fs::File::create_new(path)?;
            file.write_all(&schema)?;
            let mut accepted = 0;
            for (docs, lengths) in work {
                let (order, lens, offsets, bins) = bfd_layout(&lengths, capacity)?;
                let indices: Vec<i32> = bins.iter().map(|&i| offsets[i as usize]).collect();
                let count = *indices.last().unwrap() as usize;
                let header = list_batch_message(bins.len() - 1, count, order.len());
                let mut chunks = Vec::with_capacity(order.len() + 10);
                use std::io::IoSlice;
                chunks.push(IoSlice::new(&header));
                chunks.push(IoSlice::new(int_bytes(&indices)));
                append_padding(&mut chunks, indices.len());
                for &i in &order {
                    let doc = docs[i as usize];
                    if !doc.is_empty() {
                        chunks.push(IoSlice::new(id_bytes(doc)));
                    }
                }
                append_padding(&mut chunks, count);
                chunks.push(IoSlice::new(int_bytes(&bins)));
                append_padding(&mut chunks, bins.len());
                chunks.push(IoSlice::new(int_bytes(&lens)));
                append_padding(&mut chunks, lens.len());
                let mut remaining = &mut chunks[..];
                while !remaining.is_empty() {
                    match file.write_vectored(remaining) {
                        Ok(0) => return Err(std::io::Error::from(std::io::ErrorKind::WriteZero).into()),
                        Ok(n) => IoSlice::advance_slices(&mut remaining, n),
                        Err(e) if e.kind()==std::io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e.into()),
                    }
                }
                accepted += order.len();
            }
            file.write_all(&[255,255,255,255,0,0,0,0])?;
            Ok(accepted)
        })
    }

    /// Gather one logical packing group from slices of any number of physical pages.
    /// The source arrays live until the detached copy finishes. No page concatenation.
    #[staticmethod]
    fn pack_pages<'py>(
        py: Python<'py>,
        pieces: Vec<(PyReadonlyArray1<'py, i32>, PyReadonlyArray1<'py, u32>, usize, usize)>,
        capacity: i32,
    ) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<i32>>,
                   Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>)> {
        let mut docs = Vec::new();
        let mut lengths = Vec::new();
        for (bounds, values, start, stop) in &pieces {
            let flat = values.as_slice()?;
            let offsets = bounds.as_slice()?.get(*start..=*stop)
                .filter(|_| start <= stop)
                .ok_or_else(|| PyValueError::new_err("Invalid source row range"))?;
            for win in offsets.windows(2) {
                let span = flat.get(win[0] as usize..win[1] as usize)
                    .ok_or_else(|| PyValueError::new_err("Invalid token offsets"))?;
                docs.push(span);
                lengths.push(win[1] - win[0]);
            }
        }
        let (values, lengths, offsets, bins) = py.detach(move || -> PyResult<_> {
            let (order, lengths, offsets, bins) = bfd_layout(&lengths, capacity)?;
            let mut values = Vec::with_capacity(*offsets.last().unwrap() as usize);
            for index in order {
                values.extend_from_slice(docs[index as usize]);
            }
            Ok((values, lengths, offsets, bins))
        })?;
        Ok((values.into_pyarray(py), lengths.into_pyarray(py),
            offsets.into_pyarray(py), bins.into_pyarray(py)))
    }

    /// Scatter flat IDs into the final independently computed packing order.
    fn scatter<'py>(
        &self,
        offsets: PyReadonlyArray1<'py, i64>,
        ids: PyReadonlyArray1<'py, u32>,
        starts: PyReadonlyArray1<'py, i32>,
        mut output: PyReadwriteArray1<'py, u32>,
    ) -> PyResult<()> {
        let offsets = offsets.as_slice()?;
        let ids = ids.as_slice()?;
        let starts = starts.as_slice()?;
        let output = output.as_slice_mut()?;
        if offsets.len() != starts.len() + 1 {
            return Err(PyValueError::new_err("offset and destination counts differ"));
        }
        for (&start, window) in starts.iter().zip(offsets.windows(2)) {
            let source = ids.get(window[0] as usize..window[1] as usize)
                .ok_or_else(|| PyValueError::new_err("invalid source offsets"))?;
            let start = start as usize;
            let target = output.get_mut(start..start.saturating_add(source.len()))
                .ok_or_else(|| PyValueError::new_err("invalid destination offset"))?;
            target.copy_from_slice(source);
        }
        Ok(())
    }

}

unsafe extern "C" {
    fn halo_route_qwen_span_hazards(src: *const u8, size: usize, bounds: *const i64,
                                    rows: usize, blocked: *const u8, out: *mut i64) -> i32;
}

#[pymodule]
fn _halo_gigatoken(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ArrowTokenizer>()?;
    module.add_class::<StockRules>()?;
    Ok(())
}


fn bfd_layout(lengths: &[i32], capacity: i32)
    -> PyResult<(Vec<i64>, Vec<i32>, Vec<i32>, Vec<i32>)> {
        if capacity < 1 || lengths.len() > i32::MAX as usize || lengths.iter().any(|&n| n < 0 || n > capacity) {
            return Err(PyValueError::new_err("invalid document length or packing capacity"));
        }
        let mut documents: Vec<usize> = (0..lengths.len()).collect();
        documents.sort_by_key(|&doc| std::cmp::Reverse(lengths[doc]));
        // Each bin links documents in insertion order. This avoids a heap
        // allocation for each small bin in the encoded group.
        let mut bins: Vec<(usize, usize)> = Vec::new();
        let mut next = vec![usize::MAX; lengths.len()];
        let mut open: BTreeMap<i32, VecDeque<usize>> = BTreeMap::new();
        for doc in documents {
            let width = lengths[doc];
            let fitting = open.range(width..).next().map(|(&space, _)| space);
            let (space, bin) = match fitting {
                Some(space) => {
                    let queue = open.get_mut(&space).expect("fitting bin exists");
                    let bin = queue.pop_front().expect("open bin queue is nonempty");
                    if queue.is_empty() {
                        open.remove(&space);
                    }
                    let tail = &mut bins[bin].1;
                    next[*tail] = doc;
                    *tail = doc;
                    (space, bin)
                }
                None => {
                    let bin = bins.len();
                    bins.push((doc, doc));
                    (capacity, bin)
                }
            };
            let remaining = space - width;
            if remaining > 0 && remaining < capacity {
                open.entry(remaining).or_default().push_back(bin);
            }
        }
        let mut ordered = Vec::with_capacity(lengths.len());
        let mut row_lengths = Vec::with_capacity(lengths.len());
        let mut row_offsets = Vec::with_capacity(lengths.len() + 1);
        let mut bin_offsets = Vec::with_capacity(bins.len() + 1);
        row_offsets.push(0i32);
        bin_offsets.push(0i32);
        let mut cursor = 0i32;
        for (mut doc, _) in bins {
            while doc != usize::MAX {
                let width = lengths[doc];
                cursor = cursor.checked_add(width)
                    .ok_or_else(|| PyValueError::new_err("packed group exceeds 32-bit Arrow offsets"))?;
                ordered.push(doc as i64);
                row_lengths.push(width);
                row_offsets.push(cursor);
                doc = next[doc];
            }
            bin_offsets.push(ordered.len() as i32);
        }
        Ok((ordered, row_lengths, row_offsets, bin_offsets))
}

fn int_bytes(x: &[i32]) -> &[u8] {
    // SAFETY: initialized i32s contain no padding. The shared byte view
    // is bounded by the original slice and inherits its lifetime.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}

fn id_bytes(x: &[u32]) -> &[u8] {
    // SAFETY: initialized u32s contain no padding and remain borrowed.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}

fn append_padding(chunks: &mut Vec<std::io::IoSlice<'_>>, words: usize) {
    if words % 2 == 1 {
        chunks.push(std::io::IoSlice::new(&[0;4]));
    }
}

/// Arrow IPC V5, two non-null list<int32> columns, no compression.
/// Each list and its child have an empty validity buffer. Each data
/// buffer starts on an 8-byte boundary. Padding is excluded from length.
fn list_batch_message(rows: usize, tokens: usize, docs: usize) -> Vec<u8> {
    use arrow_ipc::{Buffer, FieldNode, RecordBatchBuilder, MessageBuilder, MessageHeader, MetadataVersion};
    let mut fbb = flatbuffers::FlatBufferBuilder::with_capacity(512);
    let nodes = [rows, tokens, rows, docs].map(|n| FieldNode::new(n as i64,0));
    let mut body = 0i64;
    let buffers = [0,rows+1,0,tokens,0,rows+1,0,docs].map(|n| {
        let bytes = (n as i64)*4;
        let buf = Buffer::new(body,bytes);
        body += (bytes+7)&!7;
        buf
    });
    let fields = fbb.create_vector(&nodes);
    let desc = fbb.create_vector(&buffers);
    let mut batch = RecordBatchBuilder::new(&mut fbb);
    batch.add_length(rows as i64);
    batch.add_nodes(fields);
    batch.add_buffers(desc);
    let union = batch.finish().as_union_value();
    let mut msg = MessageBuilder::new(&mut fbb);
    msg.add_version(MetadataVersion::V5);
    msg.add_header_type(MessageHeader::RecordBatch);
    msg.add_bodyLength(body);
    msg.add_header(union);
    let root = msg.finish();
    fbb.finish(root,None);
    let bytes = fbb.finished_data();
    let n = (bytes.len()+7)&!7;
    let mut header = Vec::with_capacity(8+n);
    header.extend_from_slice(&u32::MAX.to_le_bytes());
    header.extend_from_slice(&(n as u32).to_le_bytes());
    header.extend_from_slice(bytes);
    header.resize(n+8,0);
    header
}
