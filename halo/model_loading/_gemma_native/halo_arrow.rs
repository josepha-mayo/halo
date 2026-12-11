//! Native Arrow output for the audited Gemma 4 tokenizer.

mod gemma_loader;

use crate::bpe::sentencepiece::{AsciiRanked, EncodeState};
use crate::halo_parquet_plain::{DecodedPage, decode_page};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use std::sync::Arc;

#[pyclass]
struct GemmaTokenizer {
    model: Arc<crate::bpe::SentencePieceBPE>,
    state: crate::bpe::sentencepiece::EncodeState,
    angle_tokens_only: bool,
}

impl GemmaTokenizer {
    fn encode_rows<'a>(
        &mut self,
        rows: impl IntoIterator<Item = PyResult<&'a str>>,
        rows_hint: usize,
        bytes_hint: usize,
        cap: Option<usize>,
        eos: Option<u32>,
    ) -> PyResult<(Vec<i32>, Vec<u32>)> {
        let mut offsets = Vec::with_capacity(rows_hint + 1);
        let mut ids = Vec::with_capacity(bytes_hint / 4);
        offsets.push(0);
        for row in rows {
            let row = row?;
            if row.is_empty() {
                continue;
            }
            let start = ids.len();
            let mut emit = |tokens: &[crate::token::TokenId]| {
                // TokenId is repr(transparent) over u32. The IDs and
                // the converted slice share the same lifetime.
                let lanes = unsafe {
                    std::slice::from_raw_parts(tokens.as_ptr().cast::<u32>(), tokens.len())
                };
                ids.extend_from_slice(lanes);
            };
            if self.angle_tokens_only && memchr::memchr(b'<', row.as_bytes()).is_none() {
                self.model.encode_without_literal_tokens(&mut self.state, row, &mut emit);
            } else {
                self.model.encode_raw_cb(&mut self.state, row, &mut emit);
            }
            if let Some(limit) = cap {
                ids.truncate(start.saturating_add(limit));
            }
            ids.extend(eos);
            if start != ids.len() {
                offsets.push(
                    i32::try_from(ids.len())
                        .map_err(|_| PyValueError::new_err("Arrow offset overflow"))?,
                );
            }
        }
        Ok((offsets, ids))
    }
}

#[pymethods]
impl GemmaTokenizer {
    #[new]
    #[pyo3(signature = (source, probe_batch=true, aligned_front=true, cut_masks=true, fused_ascii=true))]
    fn new(
        py: Python<'_>,
        source: PyBackedBytes,
        probe_batch: bool,
        aligned_front: bool,
        cut_masks: bool,
        fused_ascii: bool,
    ) -> PyResult<Self> {
        py.detach(|| {
            let model = gemma_loader::load_gemma(source.as_ref())
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let angle_tokens_only = model.added_tokens.iter().all(|token| token.content.starts_with('<'));
            let mut state = EncodeState::with_front_layout(probe_batch, aligned_front, cut_masks);
            if fused_ascii {
                state.ascii_ranked = AsciiRanked::build(&model).map(Arc::new);
            }
            Ok(Self {
                model: Arc::new(model),
                state,
                angle_tokens_only,
            })
        })
    }

    fn probe_batch_enabled(&self) -> bool {
        self.state.probe_batch_enabled()
    }

    fn aligned_front_enabled(&self) -> bool {
        self.state.aligned_front_enabled()
    }

    fn cut_masks_enabled(&self) -> bool {
        self.state.cut_masks_enabled()
    }

    fn fused_ascii_enabled(&self) -> bool {
        self.state.ascii_ranked.is_some()
    }

    // Release large worker allocations outside the GIL. This is synchronous
    // and the pool joins every worker before returning the Arrow tables.
    fn release_worker(&mut self, py: Python<'_>) {
        py.detach(|| self.state.release_buffers());
    }

    fn copy_worker(&self, py: Python<'_>) -> Self {
        py.detach(|| {
            let mut state = EncodeState::with_front_layout(
                self.state.probe_batch_enabled(),
                self.state.aligned_front_enabled(),
                self.state.cut_masks_enabled(),
            );
            state.ascii_ranked = self.state.ascii_ranked.clone();
            Self { model: Arc::clone(&self.model), state, angle_tokens_only: self.angle_tokens_only }
        })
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
            let rows = decoded.pages.iter().flat_map(|page| {
                page.strings().map(|row| row.map_err(|error| PyValueError::new_err(error.to_string())))
            });
            self.encode_rows(rows, decoded.rows, decoded.expanded, cap, eos)
        })?;
        Ok((offsets.into_pyarray(py), ids.into_pyarray(py)))
    }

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
            let source = std::str::from_utf8(text.as_ref())
                .map_err(|_| PyValueError::new_err("Invalid UTF-8 in Arrow text"))?;
            let rows = bounds.windows(2).map(|pair| {
                source.get(pair[0] as usize..pair[1] as usize)
                    .ok_or_else(|| PyValueError::new_err("Invalid Arrow text bounds"))
            });
            self.encode_rows(rows, bounds.len().saturating_sub(1), source.len(), cap, eos)
        })?;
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
    module.add_class::<GemmaTokenizer>()?;
    module.add_class::<PlainTextFrame>()?;
    module.add_function(wrap_pyfunction!(unpack_plain_pages, module)?)?;
    Ok(())
}
