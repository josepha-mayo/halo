//! Halo's native Arrow output for the audited Nemotron-3.5 tokenizer.

use crate::bpe::{ByteRemapping, Tokenizer};
use crate::pretokenize::{Pretoken, PretokenizerType, SpanIter};
use crate::token::TokenId;
use aho_corasick::{AhoCorasick, MatchKind};
use eyre::{ensure, Result};
use numpy::{IntoPyArray, PyArray1};
use onig::Regex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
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

fn load_nemotron(source: &[u8]) -> Result<NemotronTokenizer> {
    // The Python caller verified the complete tokenizer asset, including
    // ByteLevel settings, no normalization, and the literal added-token flags.
    std::thread::scope(|scope| {
        let bpe = scope.spawn(|| load_raw_nemotron(source));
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
        let tokenizer = bpe.join().expect("Nemotron BPE loader")?;
        Ok(NemotronTokenizer { tokenizer, added, added_ids, split })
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

fn load_raw_nemotron(source: &[u8]) -> Result<Tokenizer> {
    use crate::bpe::{ranked_merge_key, tiktoken::RankedMerges};

    let model = parse_model(source, true)?;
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
    let mut ranked = RankedMerges::with_capacity_and_hasher(model.merges.len(), Default::default());
    let mut spelling = String::new();
    for (rank, [first, second]) in model.merges.iter().enumerate() {
        let a = *model.vocab.get(first).ok_or_else(|| eyre::eyre!("unknown left merge token"))?;
        let b = *model.vocab.get(second).ok_or_else(|| eyre::eyre!("unknown right merge token"))?;
        spelling.clear();
        spelling.push_str(&first.0);
        spelling.push_str(&second.0);
        // The serialized byte alphabet preserves concatenation exactly.
        let merged = *model.vocab.get(&TokenText(Cow::Borrowed(&spelling)))
            .ok_or_else(|| eyre::eyre!("unknown merge result"))?;
        let key = ranked_merge_key(TokenId(a), TokenId(b));
        ensure!(ranked.insert(key, (TokenId(merged), rank as u32)).is_none(), "duplicate merge");
    }
    let mut tokenizer = Tokenizer::from_halo_ranked_tables(ranked, vocab)?;
    tokenizer.set_pretokenizer_type(PretokenizerType::Nemotron);
    Ok(tokenizer)
}

#[pyclass]
struct NemotronTokenizer {
    tokenizer: Tokenizer,
    added: AhoCorasick,
    added_ids: Vec<u32>,
    split: Regex,
}

impl NemotronTokenizer {
    fn encode_piece(&mut self, text: &str, ids: &mut Vec<u32>) {
        use crate::pretokenize::fast::FastNemotronPretokenizer;

        if text.is_ascii() {
            self.tokenizer.memoized_encode_flat(FastNemotronPretokenizer::new(text.as_bytes()), ids);
            return;
        }
        let spans = self.split.find_iter(text).chain(std::iter::once((text.len(), text.len())));
        let pieces = spans.scan(0, |cursor, (left, right)| {
            let pair = [&text.as_bytes()[*cursor..left], &text.as_bytes()[left..right]];
            *cursor = right;
            Some(pair)
        }).flatten().filter(|piece| !piece.is_empty()).map(Pretoken);
        self.tokenizer.memoized_encode_flat(SpanIter(pieces), ids);
    }

    fn encode_text(&mut self, text: &str, ids: &mut Vec<u32>) {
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
    fn new(source: &[u8]) -> PyResult<Self> {
        load_nemotron(source).map_err(|error| PyValueError::new_err(error.to_string()))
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

#[pymodule]
fn _halo_gigatoken(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NemotronTokenizer>()?;
    Ok(())
}
