//! Build Gemma's runtime tokenizer directly from its public JSON asset.

use crate::bpe::sentencepiece::{AddedTokenSpec, NUM_SPLIT_BYTES, NormOp, WordSplit};
use crate::bpe::{SentencePieceBPE, ranked_merge_key};
use crate::load_tokenizer::hf::{HfTokenizer, load_hf_slice};
use crate::token::TokenId;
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
type Merges<'a> = Vec<[Spelling<'a>; 2]>;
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

fn split_asset(source: &[u8]) -> Result<(Rules, Vocabulary<'_>, Merges<'_>)> {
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
    std::thread::scope(|scope| {
        let vocab = scope.spawn(|| sonic_rs::from_slice(&source[vocab_start..merges]));
        let merges = sonic_rs::from_slice(&source[merges_start..end])?;
        Ok((rules, vocab.join().expect("Gemma vocabulary parser")?, merges))
    })
}

fn byte_token(spelling: &str) -> Option<u8> {
    if spelling.len() == 6 {
        let digits = spelling.strip_prefix("<0x")?.strip_suffix('>')?;
        u8::from_str_radix(digits, 16).ok()
    } else {
        None
    }
}

fn build_vocab(
    original: &Vocabulary<'_>,
) -> Result<(Vec<Arc<[u8]>>, FxHashMap<Arc<[u8]>, TokenId>, [Option<TokenId>; 256])> {
    let mut vocab = vec![Arc::<[u8]>::from([]); original.len()];
    let mut inverse = FxHashMap::with_capacity_and_hasher(original.len(), FxBuildHasher);
    let mut fallback = [None; 256];
    for (spelling, &id) in original {
        if let Some(byte) = byte_token(&spelling.0) {
            let bytes = Arc::<[u8]>::from([byte]);
            let entry = vocab.get_mut(id as usize).ok_or_else(|| eyre!("invalid Gemma byte token id"))?;
            ensure!(entry.is_empty(), "duplicate Gemma byte token");
            *entry = Arc::clone(&bytes);
            inverse.insert(bytes, TokenId(id));
            fallback[byte as usize] = Some(TokenId(id));
        }
    }
    for (spelling, &id) in original {
        if byte_token(&spelling.0).is_none() {
            let entry = vocab.get_mut(id as usize).ok_or_else(|| eyre!("invalid Gemma token id"))?;
            ensure!(entry.is_empty() && !spelling.0.is_empty(), "invalid Gemma vocabulary");
            let bytes = Arc::<[u8]>::from(spelling.0.as_bytes());
            *entry = Arc::clone(&bytes);
            // A literal character takes precedence over a fallback spelling
            // with the same raw bytes, as in Gigatoken's stock SP loader.
            inverse.insert(bytes, TokenId(id));
        }
    }
    Ok((vocab, inverse, fallback))
}

fn rank_merges<'a>(vocab: &Vocabulary<'a>, merges: &Merges<'a>) -> Result<Ranked> {
    fn resolve<'a>(
        vocab: &Vocabulary<'a>,
        output: &mut [(u64, TokenId)],
        merges: &[[Spelling<'a>; 2]],
    ) -> Result<()> {
        let mut spelling = String::new();
        for (out, [first, second]) in output.iter_mut().zip(merges) {
            let prev = vocab.get(first).ok_or_else(|| eyre!("unknown first Gemma merge token"))?;
            let next = vocab.get(second).ok_or_else(|| eyre!("unknown second Gemma merge token"))?;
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
            *out = (ranked_merge_key(TokenId(*prev), TokenId(*next)), TokenId(*combined));
        }
        Ok(())
    }

    ensure!(!merges.is_empty(), "missing Gemma merge table");
    let workers = std::thread::available_parallelism().map_or(1, |cpus| cpus.get())
        .saturating_sub(1).clamp(1, 4);
    let size = merges.len().div_ceil(workers);
    let mut ordered = vec![(0, TokenId(0)); merges.len()];
    if workers == 1 {
        resolve(vocab, &mut ordered, merges)?;
    } else {
        std::thread::scope(|scope| {
            let tasks: Vec<_> = ordered.chunks_mut(size).zip(merges.chunks(size))
                .map(|(output, merges)| scope.spawn(move || resolve(vocab, output, merges)))
                .collect();
            for task in tasks {
                task.join().expect("Gemma merge resolver")?;
            }
            Ok::<_, eyre::Report>(())
        })?;
    }
    let mut ranked = Ranked::with_capacity_and_hasher(merges.len(), FxBuildHasher);
    for (rank, (key, merged)) in ordered.into_iter().enumerate() {
        ranked.entry(key).or_insert((merged, rank as u32));
    }
    Ok(ranked)
}

fn load_pretty_gemma(source: &[u8]) -> Result<SentencePieceBPE> {
    let (rules, vocabulary, merges) = split_asset(source)?;
    let (ranked, (vocab, vocab_inv, byte_fallback_ids)) = std::thread::scope(|scope| {
        let decoded = scope.spawn(|| build_vocab(&vocabulary));
        let ranked = rank_merges(&vocabulary, &merges)?;
        Ok::<_, eyre::Report>((ranked, decoded.join().expect("Gemma vocabulary decoder")?))
    })?;
    let mut model = SentencePieceBPE {
        merges: ranked,
        vocab,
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
    model.finalize_speed_paths();
    Ok(model)
}
