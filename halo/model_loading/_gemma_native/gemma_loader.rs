//! Build Gemma's runtime tokenizer directly from its public JSON asset.

use crate::bpe::sentencepiece::{AddedTokenSpec, NUM_SPLIT_BYTES, NormOp, ScannerVocabulary, WordSplit};
use crate::bpe::{SentencePieceBPE, ranked_merge_key};
use crate::load_tokenizer::hf::{HfTokenizer, load_hf_slice};
use crate::token::TokenId;
use crate::bpe::rank_frontier::RankGraph;
use eyre::{Result, ensure, eyre};
use memchr::memmem::{find, rfind};
use rustc_hash::{FxBuildHasher, FxHashMap};
use serde::Deserialize;
use std::borrow::Cow;
use std::sync::Arc;

#[derive(Deserialize, Eq, Hash, PartialEq)]
struct Spelling<'a>(#[serde(borrow)] Cow<'a, str>);

#[derive(Deserialize)]
struct Rule {
    #[serde(rename = "type")]
    kind: String,
    pattern: Pattern,
    content: Option<String>,
    behavior: Option<String>,
    invert: Option<bool>,
}

#[derive(Deserialize)]
enum Pattern {
    String(String),
}

#[derive(Deserialize)]
struct Added {
    content: String,
    id: u32,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
}

#[derive(Deserialize)]
struct Rules {
    normalizer: Rule,
    pre_tokenizer: Rule,
    added_tokens: Vec<Added>,
}

#[derive(Deserialize)]
struct ModelHeader {
    #[serde(rename = "type")]
    kind: String,
    unk_token: String,
    dropout: Option<f32>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    fuse_unk: bool,
    byte_fallback: bool,
    ignore_merges: bool,
}

type Vocabulary<'a> = FxHashMap<Spelling<'a>, u32>;
type Ranked = FxHashMap<u64, (TokenId, u32)>;

pub(super) fn load_gemma(source: &[u8]) -> Result<SentencePieceBPE> {
    if let Ok(model) = load_pretty_gemma(source) {
        return Ok(model);
    }
    match load_hf_slice(source)? {
        HfTokenizer::SentencePiece(model) => Ok(model),
        _ => Err(eyre!("Expected Gemma's SentencePiece BPE asset")),
    }
}

fn json_prefix(bytes: &[u8]) -> Vec<u8> {
    let mut closed = bytes.to_vec();
    closed.push(b'}');
    closed
}

fn split_asset(source: &[u8]) -> Result<(Rules, Vocabulary<'_>, &[u8])> {
    const MODEL: &[u8] = b",\n  \"model\": ";
    const VOCAB: &[u8] = b",\n    \"vocab\": ";
    const MERGES: &[u8] = b",\n    \"merges\": ";
    let model = find(source, MODEL).ok_or_else(|| eyre!("Gemma model section"))?;
    let header = model + MODEL.len();
    let vocab = find(&source[header..], VOCAB).ok_or_else(|| eyre!("Gemma vocabulary section"))? + header;
    let vocab_start = vocab + VOCAB.len();
    let merges = find(&source[vocab_start..], MERGES).ok_or_else(|| eyre!("Gemma merges section"))? + vocab_start;
    let merges_start = merges + MERGES.len();
    let end = rfind(source, b"\n  }").ok_or_else(|| eyre!("Gemma model terminator"))?;
    ensure!(merges_start < end, "Gemma model sections are out of order");
    let head: ModelHeader = sonic_rs::from_slice(&json_prefix(&source[header..vocab]))?;
    ensure!(
        head.kind == "BPE" && head.unk_token == "<unk>" && head.dropout.is_none()
            && head.continuing_subword_prefix.is_none() && head.end_of_word_suffix.is_none()
            && head.fuse_unk && head.byte_fallback && !head.ignore_merges,
        "Unexpected Gemma BPE options",
    );
    let rules: Rules = sonic_rs::from_slice(&json_prefix(&source[..model]))?;
    let Pattern::String(replaced) = &rules.normalizer.pattern;
    let Pattern::String(split) = &rules.pre_tokenizer.pattern;
    ensure!(
        rules.normalizer.kind == "Replace" && replaced == " "
            && rules.normalizer.content.as_deref() == Some("▁")
            && rules.pre_tokenizer.kind == "Split" && split == " "
            && rules.pre_tokenizer.behavior.as_deref() == Some("MergedWithPrevious")
            && rules.pre_tokenizer.invert == Some(false)
            && rules.added_tokens.iter().all(|token| {
                !token.single_word && !token.lstrip && !token.rstrip && !token.normalized
                    && token.content.starts_with('<')
            }),
        "Unexpected Gemma split, normalization or added tokens",
    );
    let vocab = sonic_rs::from_slice(&source[vocab_start..merges])?;
    Ok((rules, vocab, &source[merges_start..end]))
}

fn byte_token(spelling: &str) -> Option<u8> {
    if spelling.len() == 6 {
        let digits = spelling.strip_prefix("<0x")?.strip_suffix('>')?;
        u8::from_str_radix(digits, 16).ok()
    } else {
        None
    }
}

// The private Arrow encoder cannot decode. Derive scanner safety from
// every spelling, but retain only initial Unicode symbols. This avoids
// building and then destroying a reference-counted string per BPE token.
fn compile_initials(
    original: &Vocabulary<'_>,
) -> Result<(Vec<u32>, FxHashMap<Arc<[u8]>, TokenId>, [Option<TokenId>; 256], ScannerVocabulary)> {
    let mut seen = vec![false; original.len()];
    let mut scalar = vec![0u32; 0x110000];
    let mut inverse = FxHashMap::with_hasher(FxBuildHasher);
    let mut fallback = [None; 256];
    for (spelling, &id) in original {
        let text = spelling.0.as_ref();
        let used = seen.get_mut(id as usize).ok_or_else(|| eyre!("invalid Gemma token id"))?;
        ensure!(!*used && !text.is_empty(), "invalid Gemma vocabulary");
        *used = true;
        if let Some(byte) = byte_token(text) {
            fallback[byte as usize] = Some(TokenId(id));
        } else if let Some(ch) = text.chars().next() && ch.len_utf8() == text.len() {
            scalar[ch as usize] = id.checked_add(1).ok_or_else(|| eyre!("id overflow"))?;
            if ch.is_ascii() || ch == '▁' {
                inverse.insert(Arc::from(text.as_bytes()), TokenId(id));
            }
        }
    }
    let pieces = original.keys().filter_map(|spelling| {
        let text = spelling.0.as_ref();
        byte_token(text).is_none().then_some(text.as_bytes())
    });
    let scanner = ScannerVocabulary::build(pieces, false);
    Ok((scalar, inverse, fallback, scanner))
}

// The pretty format has one JSON string per line. All escaped strings
// use the real JSON parser. Unsupported layouts fall back to load_hf_slice.
fn merge_piece<'a>(slice: &mut &'a [u8], comma: bool) -> Result<Spelling<'a>> {
    let line = slice.strip_prefix(b"        ").ok_or_else(|| eyre!("merge indent"))?;
    let end = memchr::memchr(b'\n', line).ok_or_else(|| eyre!("merge newline"))?;
    *slice = &line[end + 1..];
    let line = if comma {
        line[..end].strip_suffix(b",").ok_or_else(|| eyre!("merge comma"))?
    } else { &line[..end] };
    let inner = line.strip_prefix(b"\"").and_then(|s| s.strip_suffix(b"\""))
        .ok_or_else(|| eyre!("merge quotes"))?;
    if inner.iter().all(|&ch| ch >= 32 && ch != b'\\' && ch != b'"') {
        Ok(Spelling(Cow::Borrowed(std::str::from_utf8(inner)?)))
    } else {
        Ok(Spelling(Cow::Owned(sonic_rs::from_slice::<String>(line)?)))
    }
}

fn resolve_shard(vocab: &Vocabulary<'_>, mut bytes: &[u8]) -> Result<Vec<(u64, TokenId)>> {
    let mut edges = Vec::with_capacity(bytes.len() / 50);
    let mut spelling = String::new();
    loop {
        bytes = bytes.strip_prefix(b"\n      [\n").ok_or_else(|| eyre!("merge start"))?;
        let first = merge_piece(&mut bytes, true)?;
        let second = merge_piece(&mut bytes, false)?;
        bytes = bytes.strip_prefix(b"      ]").ok_or_else(|| eyre!("merge end"))?;
        let prev = vocab.get(&first).ok_or_else(|| eyre!("unknown first Gemma merge token"))?;
        let next = vocab.get(&second).ok_or_else(|| eyre!("unknown second Gemma merge token"))?;
        spelling.clear();
        spelling.push_str(&first.0);
        spelling.push_str(&second.0);
        ensure!(
            byte_token(&first.0).is_none()
                && byte_token(&second.0).is_none()
                && byte_token(&spelling).is_none(),
            "Gemma merge mentions a fallback spelling",
        );
        // Cow::Borrowed is temporary, and the map can shorten the
        // borrow lifetime for the lookup.
        let combined = vocab.get(&Spelling(Cow::Borrowed(&spelling)))
            .ok_or_else(|| eyre!("unknown Gemma merge result"))?;
        edges.push((ranked_merge_key(TokenId(*prev), TokenId(*next)), TokenId(*combined)));
        if bytes.is_empty() { break; }
        bytes = bytes.strip_prefix(b",").ok_or_else(|| eyre!("merge delimiter"))?;
    }
    Ok(edges)
}

fn rank_merges(vocab: &Vocabulary<'_>, json: &[u8]) -> Result<(Ranked, Option<RankGraph>)> {
    let body = json.strip_prefix(b"[").and_then(|s| s.strip_suffix(b"\n    ]"))
        .ok_or_else(|| eyre!("merge array"))?;
    let workers = std::thread::available_parallelism().map_or(1, usize::from)
        .saturating_sub(1).clamp(1, 8).min(1 + body.len() / 1_000_000);
    let shards = std::thread::scope(|scope| {
        let mut start = 0;
        let mut tasks = Vec::new();
        for lane in 1..workers {
            let target = (body.len() / workers * lane).max(start);
            let Some(n) = find(&body[target..], b",\n      [\n") else { break };
            let comma = target + n;
            let part = &body[start..comma];
            tasks.push(scope.spawn(move || resolve_shard(vocab, part)));
            start = comma + 1;
        }
        let tail = resolve_shard(vocab, &body[start..])?;
        let mut parts = Vec::with_capacity(workers);
        for task in tasks {
            parts.push(task.join().expect("merge shard")?);
        }
        parts.push(tail);
        Ok::<_, eyre::Report>(parts)
    })?;
    let mut ordered = Vec::with_capacity(shards.iter().map(Vec::len).sum());
    for mut part in shards { ordered.append(&mut part); }
    // Build the short-span graph and general fallback from the same
    // source-ordered edges. Both include the first rank of duplicate pairs.
    std::thread::scope(|scope| {
        let graph = scope.spawn(|| RankGraph::build(vocab.len(), &ordered));
        let mut ranked = Ranked::with_capacity_and_hasher(ordered.len(), FxBuildHasher);
        for (rank, &(key, merged)) in ordered.iter().enumerate() {
            ranked.entry(key).or_insert((merged, u32::try_from(rank)?));
        }
        Ok((ranked, graph.join().expect("rank graph")))
    })
}

fn load_pretty_gemma(source: &[u8]) -> Result<SentencePieceBPE> {
    let (rules, vocabulary, merges) = split_asset(source)?;
    let ((ranked, graph), (scalar_ids, vocab_inv, byte_fallback_ids, scanner)) = std::thread::scope(|scope| {
        let decoded = scope.spawn(|| compile_initials(&vocabulary));
        let ranked = rank_merges(&vocabulary, merges)?;
        Ok::<_, eyre::Report>((ranked, decoded.join().expect("Gemma vocabulary decoder")?))
    })?;
    let mut model = SentencePieceBPE {
        merges: ranked,
        graph,
        scalar_ids,
        vocab: Vec::new(),
        vocab_inv,
        byte_fallback_ids,
        added_tokens: rules.added_tokens.into_iter().map(|token| AddedTokenSpec {
            content: token.content,
            id: TokenId(token.id),
            lstrip: false,
            rstrip: false,
        }).collect(),
        norm_added_tokens: Vec::new(),
        norm_ops: vec![NormOp::Replace { pattern: " ".into(), content: "▁".into() }],
        metaspace: None,
        word_split: WordSplit::None,
        raw_prepend: None,
        space_init: Vec::new(),
        ascii_init: [None; 128],
        added_matcher: None,
        split_bytes: [0; NUM_SPLIT_BYTES],
        split_safe: Vec::new(),
        cross_pieces: Vec::new(),
        cross_prev: [0; 4],
    };
    model.install_scanner_vocabulary(scanner);
    Ok(model)
}
