use super::libimg_exec::{build_bench_opchain, finalize_decoded_libimg_outcome};
use super::{AdapterKind, WorkloadOutcome};
use anyhow::{Context, Result};
use libimg_bench_schema::{InputSpec, TestSpec, TransportProfile};
use std::fs;
use std::hint::black_box;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

/// Shared predicate gating zero-preload `T_stream` execution across `worker` and `adapters`.
pub fn supports_zero_preload_tstream(
    adapter: &AdapterKind,
    input: &InputSpec,
    test: &TestSpec,
) -> bool {
    matches!(adapter, AdapterKind::LibimgSafe | AdapterKind::LibimgSimd)
        && input.transport.profile == TransportProfile::TStream
        && input.bomb_class.is_none()
        && test.multi_rep.is_none()
        && input
            .assets
            .first()
            .is_some_and(|a| matches!(a.format_family.as_str(), "png" | "pnm" | "qoi" | "tiff"))
        && test.operation.nodes.iter().all(|n| {
            matches!(
                n.op.as_str(),
                "decode" | "opchain" | "stream_opchain" | "sink_memory"
            )
        })
}

struct NonSeekableChunkReader<R> {
    inner: R,
    chunk_bytes: usize,
}

impl<R: Read> Read for NonSeekableChunkReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let cap = buf.len().min(self.chunk_bytes.max(1));
        self.inner.read(&mut buf[..cap])
    }
}

enum StreamBenchSink {
    Counting {
        dst_bytes: u64,
    },
    Oracle {
        spec: Option<libimg::ImageSpec>,
        raw_bytes: Vec<u8>,
    },
}

impl libimg::StreamSink for StreamBenchSink {
    fn begin(
        &mut self,
        output_spec: &libimg::ImageSpec,
        _budget: &libimg::ResourceBudget,
    ) -> libimg::ImgResult<()> {
        if let Self::Oracle { spec, raw_bytes } = self {
            *spec = Some(output_spec.clone());
            let total = output_spec
                .row_bytes()?
                .saturating_mul(output_spec.height as usize);
            raw_bytes.clear();
            raw_bytes.reserve(total);
        }
        Ok(())
    }

    fn write_row(&mut self, _y: u32, row: &[u8]) -> libimg::ImgResult<()> {
        match self {
            Self::Counting { dst_bytes } => {
                black_box(row);
                *dst_bytes = dst_bytes.saturating_add(row.len() as u64);
            }
            Self::Oracle { raw_bytes, .. } => {
                raw_bytes.extend_from_slice(row);
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> libimg::ImgResult<()> {
        Ok(())
    }
}

pub(super) fn execute_libimg_stream(
    asset_path: &Path,
    input_bytes: &[u8],
    input: &InputSpec,
    test: &TestSpec,
    lib_budget: &libimg::ResourceBudget,
    simd_enabled: bool,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let mut pipeline =
        libimg::StreamPipeline::new(lib_budget.clone())?.with_simd_enabled(simd_enabled);
    if test
        .operation
        .nodes
        .iter()
        .any(|n| n.op == "opchain" || n.op == "stream_opchain")
    {
        pipeline = pipeline.with_opchain(build_bench_opchain());
    }
    let chunk = usize::try_from(input.transport.chunk_bytes.unwrap_or(65_536)).unwrap_or(65_536);
    let mut sink = if produce_oracle_output {
        StreamBenchSink::Oracle {
            spec: None,
            raw_bytes: Vec::new(),
        }
    } else {
        StreamBenchSink::Counting { dst_bytes: 0 }
    };
    let report = if input_bytes.is_empty() {
        let file = fs::File::open(asset_path)
            .with_context(|| format!("opening streaming asset {}", asset_path.display()))?;
        let buf = BufReader::with_capacity(chunk, file);
        if input.assets[0].format_family == "tiff" {
            pipeline.execute_seekable(buf, &mut sink)?
        } else {
            let reader = NonSeekableChunkReader {
                inner: buf,
                chunk_bytes: chunk,
            };
            pipeline.execute_reader(reader, &mut sink)?
        }
    } else if input.assets[0].format_family == "tiff" {
        pipeline.execute_seekable(Cursor::new(input_bytes), &mut sink)?
    } else {
        let reader = NonSeekableChunkReader {
            inner: Cursor::new(input_bytes),
            chunk_bytes: chunk,
        };
        pipeline.execute_reader(reader, &mut sink)?
    };

    let src_pixels =
        u64::from(report.input_spec.width).saturating_mul(u64::from(report.input_spec.height));
    let dst_pixels =
        u64::from(report.output_spec.width).saturating_mul(u64::from(report.output_spec.height));
    let (dst_bytes, output_image) = match sink {
        StreamBenchSink::Counting { dst_bytes } => (dst_bytes, None),
        StreamBenchSink::Oracle { spec, raw_bytes } => {
            let out_spec = spec.unwrap_or_else(|| report.output_spec.clone());
            let decoded = libimg::DecodedImage::new(
                out_spec,
                libimg::DecodeCapabilities::default(),
                raw_bytes,
            )?;
            let outcome = finalize_decoded_libimg_outcome(
                decoded,
                src_pixels,
                report.bytes_read,
                matches!(input.assets[0].format_family.as_str(), "exr" | "hdr"),
                true,
                None,
                None,
            )?;
            return Ok(WorkloadOutcome {
                temp_disk_bytes: report.temp_disk_bytes,
                ..outcome
            });
        }
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: Some(report.bytes_read.min(65_536)),
        src_pixels,
        dst_pixels,
        src_bytes: report.bytes_read,
        dst_bytes,
        temp_disk_bytes: report.temp_disk_bytes,
        fusion_speedup: None,
        dram_amplification: None,
    })
}
