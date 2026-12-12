//! Halo's native Arrow output for the audited Nemotron-3.5 tokenizer.

use crate::bpe::halo_dense_cache::{DenseCache, MAX_KEY_BYTES};
use crate::bpe::{ByteRemapping, Tokenizer};
use crate::halo_parquet_plain::{DecodedPage, decode_page};
use crate::pretokenize::{Pretoken, PretokenizerType, SpanIter};
use crate::token::TokenId;
use aho_corasick::{AhoCorasick, MatchKind};
use eyre::{ensure, Result};
use numpy::{IntoPyArray, PyArray1};
use onig::Regex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::borrow::Cow;
use std::sync::Arc;

#[derive(Deserialize)]
struct RulesFile {
    added_tokens: Vec<AddedToken>,
    pre_tokenizer: PreTokenizer,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
    id: u32,
}

#[derive(Deserialize)]
struct PreTokenizer {
    pretokenizers: Vec<Split>,
}

#[derive(Deserialize)]
struct Split {
    pattern: Option<Pattern>,
}

#[derive(Deserialize)]
enum Pattern {
    Regex(String),
}

fn load_nemotron(source: &[u8], expected_bytes: Option<usize>, model_index: Option<&[u8]>) -> Result<NemotronTokenizer> {
    // The Python caller verified the complete tokenizer asset, including
    // ByteLevel settings, no normalization, and the literal added-token flags.
    std::thread::scope(|scope| {
        let bpe = scope.spawn(|| match model_index {
            Some(index) => indexed(source,index,expected_bytes),
            None => load_raw_nemotron(source,expected_bytes),
        });
        let config: RulesFile = sonic_rs::from_slice(source)?;
        let Some(Split { pattern: Some(Pattern::Regex(pattern)) }) = config.pre_tokenizer.pretokenizers.first()
        else {
            eyre::bail!("expected a Nemotron split regex");
        };
        let (words, added_ids): (Vec<_>, Vec<_>) = config.added_tokens.into_iter()
            .map(|entry| (entry.content, entry.id))
            .unzip();
        ensure!(words.iter().all(|text| text.starts_with(['<', '['])), "unexpected added-token prefix");
        let added = AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(words)?;
        let split = Regex::new(pattern)?;
        // Build the independent character-class checks while the BPE loader runs.
        let fast_chars = (pattern == NEMOTRON_SPLIT).then(|| &**UNICODE_PARITY);
        let (tokenizer, dense) = bpe.join().expect("Nemotron BPE loader")?;
        Ok(NemotronTokenizer {
            tokenizer,
            dense,
            added: Arc::new(added),
            added_ids: added_ids.into(),
            split: Arc::new(split),
            fast_chars,
            pristine: true,
        })
    })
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

#[inline]
fn resolve_merge(
    vocab: &FxHashMap<TokenText<'_>, u32>,
    [first, second]: &[TokenText<'_>; 2],
    spelling: &mut String,
) -> Result<(u64, TokenId)> {
    use crate::bpe::ranked_merge_key;

    let a = *vocab
        .get(first)
        .ok_or_else(|| eyre::eyre!("unknown left merge token"))?;
    let b = *vocab
        .get(second)
        .ok_or_else(|| eyre::eyre!("unknown right merge token"))?;
    spelling.clear();
    spelling.push_str(&first.0);
    spelling.push_str(&second.0);
    // The serialized byte alphabet preserves concatenation exactly.
    let merged = *vocab
        .get(&TokenText(Cow::Borrowed(spelling)))
        .ok_or_else(|| eyre::eyre!("unknown merge result"))?;
    Ok((ranked_merge_key(TokenId(a), TokenId(b)), TokenId(merged)))
}

fn resolve_parallel_merges(model: &ByteLevelModel<'_>, workers: usize) -> Option<Vec<(u64, TokenId)>> {
    let mut ordered = vec![(0, TokenId(0)); model.merges.len()];
    let window = ordered.len().div_ceil(workers);
    let resolved = std::thread::scope(|scope| {
        let tasks: Vec<_> = ordered.chunks_mut(window).zip(model.merges.chunks(window))
            .map(|(output, merges)| scope.spawn(move || {
                let mut spelling = String::new();
                for (value, pair) in output.iter_mut().zip(merges) {
                    *value = resolve_merge(&model.vocab, pair, &mut spelling)?;
                }
                Ok::<_, eyre::Report>(())
            }))
            .collect();
        let mut all_ok = true;
        for task in tasks {
            all_ok &= task.join().expect("Nemotron merge lookup").is_ok();
        }
        all_ok
    });
    resolved.then_some(ordered)
}

fn build_ranked_merges(model: &ByteLevelModel<'_>) -> Result<crate::bpe::tiktoken::RankedMerges> {
    use crate::bpe::tiktoken::RankedMerges;

    let mut ranked = RankedMerges::with_capacity_and_hasher(model.merges.len(), Default::default());
    // Leave one thread for decoding the byte vocabulary. Small inputs use the
    // direct loop because they cannot amortize the temporary ordered array.
    let workers = std::thread::available_parallelism().map_or(1, |cpus| cpus.get())
        .saturating_sub(1).clamp(1, 4)
        .min((model.merges.len() / 32_768).max(1));

    if workers > 1
        && let Some(entries) = resolve_parallel_merges(model, workers)
    {
        // The input order defines the rank and duplicate checks. Scatter
        // concurrent lookup results only after restoring that order.
        for (rank, (key, merged)) in entries.into_iter().enumerate() {
            ensure!(ranked.insert(key, (merged, rank as u32)).is_none(), "duplicate merge");
        }
    } else {
        // Reproduce the sequential error order when any parallel lookup fails.
        let mut spelling = String::new();
        for (rank, pair) in model.merges.iter().enumerate() {
            let (key, merged) = resolve_merge(&model.vocab, pair, &mut spelling)?;
            ensure!(ranked.insert(key, (merged, rank as u32)).is_none(), "duplicate merge");
        }
    }
    Ok(ranked)
}

fn load_raw_nemotron(
    source: &[u8],
    expected_bytes: Option<usize>,
) -> Result<(Tokenizer, Option<DenseCache>)> {
    let model = parse_model(source, true)?;
    let (ranked, (vocab, dense)) = std::thread::scope(|scope| {
        let vocab = scope.spawn(|| {
            let inverse = byte_alphabet();
            let mut vocab = vec![Arc::<[u8]>::from([]); model.vocab.len()];
            for (spelling, &id) in &model.vocab {
                let dest = vocab.get_mut(id as usize).ok_or_else(|| eyre::eyre!("invalid token id"))?;
                ensure!(dest.is_empty() && !spelling.0.is_empty(), "invalid vocabulary");
                let bytes = spelling.0.chars().map(|c| {
                    inverse.get(c as usize).copied().ok_or_else(|| eyre::eyre!("invalid byte alphabet"))
                }).collect::<Result<Vec<_>>>()?;
                *dest = bytes.into();
            }
            let dense = Tokenizer::dense_seed(&vocab, expected_bytes);
            Ok::<_, eyre::Report>((vocab, dense))
        });
        let ranked = build_ranked_merges(&model)?;
        Ok::<_, eyre::Report>((ranked, vocab.join().expect("Nemotron vocabulary loader")?))
    })?;
    // Most short misses now populate the dense cache. The ordinary
    // table handles longer spans and grows normally if it needs space.
    let fallback_bytes = if dense.is_some() {
        expected_bytes.map(|bytes| bytes / 8)
    } else {
        expected_bytes
    };
    let first_wide_key = if dense.is_some() { MAX_KEY_BYTES + 1 } else { 1 };
    let mut tokenizer = Tokenizer::from_halo_ranked_tables(ranked, vocab, fallback_bytes, first_wide_key)?;
    tokenizer.set_pretokenizer_type(PretokenizerType::Nemotron);
    Ok((tokenizer, dense))
}

// Match the parser's Unicode properties against the exact Oniguruma build.
// Character classes that differ are sent through the stock regex.
static UNICODE_PARITY: std::sync::LazyLock<Box<[bool]>> = std::sync::LazyLock::new(|| {
    use crate::pretokenize::unicode::{O200kCharClass, o200k_class_of};

    let mut class = vec![O200kCharClass::Other; 0x10000];
    let alphabet: String = (0x80..0x10000).filter_map(char::from_u32).collect();
    for (pattern, category) in [
        (r"[\p{Lu}\p{Lt}]", O200kCharClass::Upper),
        (r"\p{Ll}", O200kCharClass::Lower),
        (r"[\p{Lm}\p{Lo}]", O200kCharClass::Caseless),
        (r"\p{M}", O200kCharClass::Mark),
        (r"\p{N}", O200kCharClass::Number),
        (r"\s", O200kCharClass::Whitespace),
    ] {
        let pattern = Regex::new(pattern).expect("stock tokenizer property");
        for (left, right) in pattern.find_iter(&alphabet) {
            let scalar = alphabet[left..right].chars().next().expect("Unicode property match");
            class[scalar as usize] = category;
        }
    }
    class.iter().enumerate().map(|(cp, &kind)| {
        (cp < 0x80 || char::from_u32(cp as u32).is_some()) && (cp < 0x80 || o200k_class_of(cp as u32) == kind)
    }).collect()
});

const NEMOTRON_SPLIT: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

#[inline]
fn fast_unicode(text: &str, allowed: &[bool]) -> bool {
    // Skip ASCII at SIMD width and classify only non-ASCII lead bytes.
    let data = text.as_bytes();
    let (chunks, tail) = data.as_chunks::<16>();
    for (index, chunk) in chunks.iter().enumerate() {
        #[cfg(target_arch = "x86_64")]
        let mut mask = unsafe {
            use std::arch::x86_64::{_mm_loadu_si128, _mm_movemask_epi8};
            // SSE2 is baseline on x86-64 and chunk has exactly 16 live bytes.
            _mm_movemask_epi8(_mm_loadu_si128(chunk.as_ptr().cast())) as u32
        };
        #[cfg(not(target_arch = "x86_64"))]
        let mut mask = chunk.iter().enumerate().fold(0u32, |acc, (i, &b)| acc | (u32::from(b >= 0x80) << i));
        while mask != 0 {
            let byte = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let lead = chunk[byte];
            if lead < 0xC0 {
                continue;
            }
            // A UTF-8 lead byte is always on a character boundary.
            let cp = text[index * 16 + byte..].chars().next().expect("UTF-8 leading byte") as usize;
            if !allowed.get(cp).copied().unwrap_or(false) {
                return false;
            }
        }
    }
    for (byte, &lead) in tail.iter().enumerate() {
        if lead >= 0xC0 {
            let cp = text[chunks.len() * 16 + byte..].chars().next().expect("UTF-8 leading byte") as usize;
            if !allowed.get(cp).copied().unwrap_or(false) {
                return false;
            }
        }
    }
    true
}

#[pyclass]
struct NemotronTokenizer {
    tokenizer: Tokenizer,
    dense: Option<DenseCache>,
    added: Arc<AhoCorasick>,
    added_ids: Arc<[u32]>,
    split: Arc<Regex>,
    fast_chars: Option<&'static [bool]>,
    pristine: bool,
}

impl NemotronTokenizer {
    fn encode_piece(&mut self, text: &str, ids: &mut Vec<u32>) {
        use crate::pretokenize::fast::FastNemotronPretokenizer;

        if self.fast_chars.map_or_else(|| text.is_ascii(), |allowed| fast_unicode(text, allowed)) {
            let spans = FastNemotronPretokenizer::new(text.as_bytes());
            if let Some(dense) = &mut self.dense {
                self.tokenizer.memoized_encode_dense(dense, spans, ids);
            } else {
                self.tokenizer.memoized_encode_first(spans, ids);
            }
            return;
        }
        let spans = self.split.find_iter(text).chain(std::iter::once((text.len(), text.len())));
        let pieces = spans.scan(0, |cursor, (left, right)| {
            let pair = [&text.as_bytes()[*cursor..left], &text.as_bytes()[left..right]];
            *cursor = right;
            Some(pair)
        }).flatten().filter(|piece| !piece.is_empty()).map(Pretoken);
        if let Some(dense) = &mut self.dense {
            self.tokenizer.memoized_encode_dense(dense, SpanIter(pieces), ids);
        } else {
            self.tokenizer.memoized_encode_first(SpanIter(pieces), ids);
        }
    }

    fn encode_text(&mut self, text: &str, ids: &mut Vec<u32>) {
        self.pristine = false;
        if memchr::memchr2(b'<', b'[', text.as_bytes()).is_none() {
            self.encode_piece(text, ids);
            return;
        }
        let matches: Vec<_> = self.added.find_iter(text)
            .map(|hit| (hit.start(), hit.end(), self.added_ids[hit.pattern().as_usize()]))
            .collect();
        let mut cursor = 0;
        for (start, end, id) in matches {
            self.encode_piece(&text[cursor..start], ids);
            ids.push(id);
            cursor = end;
        }
        self.encode_piece(&text[cursor..], ids);
    }
}

#[pymethods]
impl NemotronTokenizer {
    #[new]
    #[pyo3(signature = (source, expected_bytes=None, *, model_index=None))]
    fn new(py: Python<'_>, source: PyBackedBytes, expected_bytes: Option<usize>, model_index: Option<PyBackedBytes>) -> PyResult<Self> {
        py.detach(|| load_nemotron(source.as_ref(), expected_bytes, model_index.as_deref()))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Workers share the immutable model and own their mutable encoding caches.
    fn fork_worker(&self, py: Python<'_>, bytes_per_worker: usize) -> Self {
        py.detach(|| Self {
            tokenizer: self.tokenizer.fork_sized(bytes_per_worker),
            dense: Tokenizer::dense_seed(&self.tokenizer.vocab, Some(bytes_per_worker)),
            added: Arc::clone(&self.added),
            added_ids: Arc::clone(&self.added_ids),
            split: Arc::clone(&self.split),
            fast_chars: self.fast_chars,
            pristine: true,
        })
    }

    fn copy_worker(&self, py: Python<'_>) -> PyResult<Self> {
        if !self.pristine {
            return Err(PyValueError::new_err("Cannot copy a worker after it has encoded text"));
        }
        Ok(py.detach(|| Self {
            tokenizer: self.tokenizer.clone_pristine_worker(),
            dense: self.dense.clone(),
            added: Arc::clone(&self.added),
            added_ids: Arc::clone(&self.added_ids),
            split: Arc::clone(&self.split),
            fast_chars: self.fast_chars,
            pristine: true,
        }))
    }

    #[pyo3(signature = (decoded, cap=None, eos=None))]
    fn encode_plain<'py>(
        &mut self,
        py: Python<'py>,
        decoded: &PlainTextFrame,
        cap: Option<usize>,
        eos: Option<u32>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<u32>>)> {
        let (offsets, ids) = py.detach(|| {
            let mut ids = Vec::with_capacity(decoded.expanded / 4);
            let mut offsets = Vec::with_capacity(decoded.rows + 1);
            offsets.push(0);
            for page in &decoded.pages {
                for row in page.strings() {
                    let row = row.map_err(|error| PyValueError::new_err(error.to_string()))?;
                    if row.is_empty() {
                        continue;
                    }
                    let start = ids.len();
                    self.encode_text(row, &mut ids);
                    if let Some(limit) = cap {
                        ids.truncate(start.saturating_add(limit));
                    }
                    ids.extend(eos);
                    if start != ids.len() {
                        offsets.push(i32::try_from(ids.len())
                            .map_err(|_| PyValueError::new_err("Arrow offset overflow"))?);
                    }
                }
            }
            Ok::<_, PyErr>((offsets, ids))
        })?;
        Ok((offsets.into_pyarray(py), ids.into_pyarray(py)))
    }

    /// Read immutable Arrow text bytes without constructing Python strings.
    #[pyo3(signature = (text, bounds, cap=None, eos=None))]
    fn encode_arrow<'py>(
        &mut self,
        py: Python<'py>,
        text: PyBackedBytes,
        bounds: Vec<i32>,
        cap: Option<usize>,
        eos: Option<u32>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<u32>>)> {
        let (offsets, ids) = py.detach(|| {
            let bytes = text.as_ref();
            let source = std::str::from_utf8(bytes)
                .map_err(|_| PyValueError::new_err("Invalid UTF-8 in Arrow text"))?;
            let mut ids = Vec::with_capacity(bytes.len() / 4);
            let mut offsets = Vec::with_capacity(bounds.len());
            offsets.push(0);
            for pair in bounds.windows(2) {
                let row = source.get(pair[0] as usize..pair[1] as usize)
                    .ok_or_else(|| PyValueError::new_err("Invalid Arrow text bounds"))?;
                if row.is_empty() {
                    continue;
                }
                let start = ids.len();
                self.encode_text(row, &mut ids);
                if let Some(limit) = cap {
                    ids.truncate(start.saturating_add(limit));
                }
                ids.extend(eos);
                if start != ids.len() {
                    offsets.push(i32::try_from(ids.len())
                        .map_err(|_| PyValueError::new_err("Arrow offset overflow"))?);
                }
            }
            Ok::<_, PyErr>((offsets, ids))
        })?;
        Ok((offsets.into_pyarray(py), ids.into_pyarray(py)))
    }

    #[pyo3(signature = (texts, cap=None, eos=None))]
    fn encode_batch<'py>(
        &mut self,
        py: Python<'py>,
        texts: Vec<String>,
        cap: Option<usize>,
        eos: Option<u32>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<u32>>)> {
        let mut offsets = Vec::with_capacity(texts.len() + 1);
        let mut ids = Vec::new();
        offsets.push(0);
        for text in texts {
            let start = ids.len();
            self.encode_text(&text, &mut ids);
            if let Some(limit) = cap {
                ids.truncate(start.saturating_add(limit));
            }
            ids.extend(eos);
            if start != ids.len() {
                offsets.push(i32::try_from(ids.len()).map_err(|_| PyValueError::new_err("Arrow offset overflow"))?);
            }
        }
        Ok((offsets.into_pyarray(py), ids.into_pyarray(py)))
    }
}

#[pyclass]
struct PlainTextFrame {
    pages: Vec<DecodedPage>,
    rows: usize,
    expanded: usize,
}

#[pyfunction]
fn unpack_plain_pages(
    py: Python<'_>,
    text: PyBackedBytes,
    ranges: Vec<(usize, usize, usize, usize)>,
    nullable: bool,
) -> PyResult<PlainTextFrame> {
    py.detach(|| {
        let mut pages = Vec::with_capacity(ranges.len());
        let mut rows = 0usize;
        let mut expanded = 0usize;
        for (start, end, nrows, size) in ranges {
            let compressed = text.as_ref().get(start..end)
                .ok_or_else(|| PyValueError::new_err("Plain page is outside the frame"))?;
            rows = rows.checked_add(nrows)
                .ok_or_else(|| PyValueError::new_err("Plain frame row count overflow"))?;
            expanded = expanded.checked_add(size)
                .ok_or_else(|| PyValueError::new_err("Plain frame size overflow"))?;
            let page = decode_page(compressed, nrows, nullable, size)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            pages.push(page);
        }
        Ok(PlainTextFrame { pages, rows, expanded })
    })
}

#[pymodule]
fn _halo_gigatoken(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NemotronTokenizer>()?;
    module.add_class::<PlainTextFrame>()?;
    module.add_function(wrap_pyfunction!(unpack_plain_pages, module)?)?;
    Ok(())
}

// The authenticated side index contains only offsets into the original
// tokenizer and numeric rule triples. Spelling bytes always come from source.
const VOCABULARY: usize = 131072;
const RULES: usize = 269443;
fn lane(row: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(row[i..i+4].try_into().unwrap())
}
fn split_index<'a>(source: &[u8], index: &'a [u8]) -> Result<(&'a [u8], &'a [u8])> {
    ensure!(source.len()==17077484 && index.len()==VOCABULARY*8+RULES*12, "invalid model index lengths");
    Ok(index.split_at(VOCABULARY*8))
}
fn read_index_vocab(source: &[u8], offsets: &[u8]) -> Result<Vec<Arc<[u8]>>> {
    let inverse = byte_alphabet();
    let mut vocab = Vec::with_capacity(VOCABULARY);
    let mut rough = Vec::new();
    for entry in offsets.chunks_exact(8) {
        let quoted = source.get(lane(entry,0) as usize..lane(entry,4) as usize)
            .ok_or_else(|| eyre::eyre!("invalid indexed vocabulary offset"))?;
        let body=quoted.strip_prefix(b"\"").and_then(|x|x.strip_suffix(b"\""))
            .ok_or_else(|| eyre::eyre!("not a JSON string"))?;
        ensure!(!body.is_empty(), "empty token");
        if body.iter().all(|&x| (33..=126).contains(&x) && x!=b'\\') {
            vocab.push(Arc::from(body));
            continue;
        }
        let decoded: Cow<'_,str>=if memchr::memchr(b'\\',body).is_some() {
            Cow::Owned(sonic_rs::from_slice::<String>(quoted)?)
        } else { Cow::Borrowed(std::str::from_utf8(body)?) };
        rough.clear();
        for ch in decoded.chars() {
            rough.push(*inverse.get(ch as usize).ok_or_else(|| eyre::eyre!("invalid byte alphabet"))?);
        }
        vocab.push(Arc::from(rough.as_slice()));
    }
    Ok(vocab)
}

fn indexed(source: &[u8], index: &[u8], expected_bytes: Option<usize>) -> Result<(Tokenizer, Option<DenseCache>)> {
    use crate::bpe::{ranked_merge_key, tiktoken::RankedMerges};
    let (offsets,rules)=split_index(source,index)?;
    let (ranked,(vocab,dense))=std::thread::scope(|scope| {
        let task=scope.spawn(|| {
            let vocab=read_index_vocab(source,offsets)?;
            let dense=Tokenizer::dense_seed(&vocab,expected_bytes);
            Ok::<_,eyre::Report>((vocab,dense))
        });
        let mut ranked=RankedMerges::with_capacity_and_hasher(RULES,Default::default());
        for (rank,row) in rules.chunks_exact(12).enumerate() {
            let (a,b,c)=(lane(row,0),lane(row,4),lane(row,8));
            ensure!((a|b|c)<VOCABULARY as u32,"invalid Nemotron edge");
            let key=ranked_merge_key(TokenId(a),TokenId(b));
            ensure!(ranked.insert(key,(TokenId(c),rank as u32)).is_none(),"duplicate edge");
        }
        Ok::<_,eyre::Report>((ranked,task.join().expect("byte vocabulary")?))
    })?;
    let fallback_bytes=if dense.is_some(){expected_bytes.map(|n|n/8)}else{expected_bytes};
    let min=if dense.is_some(){MAX_KEY_BYTES+1}else{1};
    let mut tokenizer=Tokenizer::from_halo_ranked_tables(ranked,vocab,fallback_bytes,min)?;
    tokenizer.set_pretokenizer_type(PretokenizerType::Nemotron);
    Ok((tokenizer,dense))
}
