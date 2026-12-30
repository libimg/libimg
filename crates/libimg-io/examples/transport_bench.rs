//! Standalone `#![forbid(unsafe_code)]` microbenchmark for `libimg-io`
//! fast-transport primitives (`SlabPool`, `MultiSink`,
//! `stream_header_then_tee`, `copy_file_fast`, `StripedReader`, `RateLimiter`).
//!
//! Run:
//! ```text
//! cargo run --release -p libimg-io --example transport_bench -- --mib 64 --runs 5
//! ```

#![forbid(unsafe_code)]

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    native::run()
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::fs::{self, File};
    use std::hint::black_box;
    use std::path::PathBuf;
    use std::time::Instant;

    use libimg_core::ResourceBudget;
    use libimg_io::{
        ByteRange, ByteSink, FileSource, HeaderTeeAction, HeaderTeeConfig, HeaderTeeOutcome,
        IoBudget, IoMeter, MAX_TRANSPORT_WORKERS, MultiSink, RangeCoalescer, RateLimiter, SlabPool,
        SlabPriority, StripedOptions, StripedReader, TeeErrorPolicy, TeeFanout, TeeOptions,
        TransportContext, WriterSink, copy_file_fast, default_transport_workers,
        stream_header_then_tee,
    };

    struct Config {
        dir: Option<PathBuf>,
        mib: usize,
        chunk_kib: usize,
        runs: usize,
        workers: usize,
    }

    fn parse_args() -> Result<Config, String> {
        let mut cfg = Config {
            dir: None,
            mib: 64,
            chunk_kib: 256,
            runs: 5,
            workers: default_transport_workers(),
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let val = |flag: &str, it: &mut std::iter::Skip<std::env::Args>| {
                it.next().ok_or_else(|| format!("missing value for {flag}"))
            };
            match arg.as_str() {
                "--dir" => cfg.dir = Some(PathBuf::from(val("--dir", &mut args)?)),
                "--mib" => {
                    cfg.mib = val("--mib", &mut args)?
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --mib: {e}"))?;
                }
                "--chunk-kib" => {
                    cfg.chunk_kib = val("--chunk-kib", &mut args)?
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --chunk-kib: {e}"))?;
                }
                "--runs" => {
                    cfg.runs = val("--runs", &mut args)?
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --runs: {e}"))?;
                }
                "--workers" => {
                    cfg.workers = val("--workers", &mut args)?
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --workers: {e}"))?;
                }
                other => return Err(format!("unknown flag: {other}")),
            }
        }
        if cfg.mib == 0 || cfg.chunk_kib == 0 || cfg.runs == 0 {
            return Err("--mib, --chunk-kib, and --runs must be >= 1".to_owned());
        }
        if cfg.workers == 0 || cfg.workers > MAX_TRANSPORT_WORKERS {
            return Err(format!("--workers must be in 1..={MAX_TRANSPORT_WORKERS}"));
        }
        Ok(cfg)
    }

    fn median_ns<F>(runs: usize, mut f: F) -> Result<u128, Box<dyn std::error::Error>>
    where
        F: FnMut() -> Result<(), Box<dyn std::error::Error>>,
    {
        // One warmup iteration.
        f()?;
        let mut samples = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            f()?;
            samples.push(t0.elapsed().as_nanos().max(1));
        }
        samples.sort_unstable();
        Ok(samples[samples.len() / 2])
    }

    fn gib_per_s(bytes: u64, ns: u128) -> f64 {
        let secs = (ns as f64) / 1e9;
        let gib = (1024u64 * 1024 * 1024) as f64;
        (bytes as f64) / gib / secs
    }

    fn print_row(name: &str, ns: u128, read_bytes: u64, write_bytes: u64, note: &str) {
        let ms = (ns as f64) / 1e6;
        let r_gibs = gib_per_s(read_bytes, ns);
        let w_gibs = gib_per_s(write_bytes, ns);
        println!(
            "{name:<34} {ms:>8.2} ms  read={r_gibs:>6.2} GiB/s  write={w_gibs:>6.2} GiB/s  {note}"
        );
    }

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = parse_args()?;
        let tmp = match &cfg.dir {
            Some(d) => tempfile::tempdir_in(d)?,
            None => tempfile::tempdir()?,
        };
        let total_bytes = cfg
            .mib
            .checked_mul(1024 * 1024)
            .ok_or("--mib overflows usize")?;
        let chunk_bytes = cfg
            .chunk_kib
            .checked_mul(1024)
            .ok_or("--chunk-kib overflows usize")?;
        let budget = ResourceBudget {
            max_bytes_read: (total_bytes as u64)
                .saturating_mul(16)
                .max(2 * 1024 * 1024 * 1024),
            max_range_requests: 1_000_000,
            ..ResourceBudget::default()
        };

        let mut payload = vec![0u8; total_bytes];
        for (i, chunk) in payload.chunks_mut(8).enumerate() {
            let v = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        let src_path = tmp.path().join("src0.bin");
        fs::write(&src_path, &payload)?;
        let mut src4 = Vec::with_capacity(4);
        let mut dst4 = Vec::with_capacity(4);
        for i in 0..4 {
            let s = tmp.path().join(format!("src_{i}.bin"));
            let d = tmp.path().join(format!("dst_{i}.bin"));
            fs::write(&s, &payload)?;
            src4.push(s);
            dst4.push(d);
        }
        let dst_a = tmp.path().join("dst_a.bin");
        let dst_b = tmp.path().join("dst_b.bin");

        let pool = SlabPool::with_budget(chunk_bytes, cfg.workers.max(8) * 2 + 2, 2, &budget)?;
        let n = total_bytes as u64;
        println!(
            "libimg-io transport_bench: dir={} mib={} chunk_kib={} runs={} workers={} (default={})",
            tmp.path().display(),
            cfg.mib,
            cfg.chunk_kib,
            cfg.runs,
            cfg.workers,
            default_transport_workers()
        );

        // 1->1 copy_file_fast
        let mut last_method = String::new();
        let ns = median_ns(cfg.runs, || {
            let rep = copy_file_fast(&src_path, &dst_a, &budget, &TransportContext::new())?;
            if rep.bytes_copied != n {
                return Err("copy_file_fast byte mismatch".into());
            }
            last_method = format!("{:?}", rep.method);
            Ok(())
        })?;
        print_row("1->1 copy_file_fast", ns, n, n, &last_method);

        // 1->1 MultiSink pooled vs unpooled
        let seq_tee = MultiSink::new(TeeOptions {
            chunk_bytes,
            fanout: TeeFanout::Sequential,
            in_flight_chunks: 2,
            error_policy: TeeErrorPolicy::FailFast,
        });
        for (label, use_pool) in [
            ("1->1 multisink seq (unpooled)", false),
            ("1->1 multisink seq (pooled)", true),
        ] {
            let ns = median_ns(cfg.runs, || {
                let mut r = File::open(&src_path)?;
                let mut s = WriterSink::new("a", File::create(&dst_a)?);
                let mut sinks: [&mut dyn ByteSink; 1] = [&mut s];
                let ctx = TransportContext {
                    pool: use_pool.then_some(&pool),
                    ..TransportContext::new()
                };
                let rep = seq_tee
                    .pump_reader_with_transport(None, &mut r, &mut sinks, &budget, &ctx, None)?;
                if rep.total_bytes != n {
                    return Err("1->1 byte mismatch".into());
                }
                Ok(())
            })?;
            print_row(label, ns, n, n, "");
        }

        // 1->2 MultiSink seq vs parallel pooled + stream_header_then_tee
        let par_opts = TeeOptions {
            chunk_bytes,
            fanout: TeeFanout::Parallel,
            in_flight_chunks: 4,
            error_policy: TeeErrorPolicy::FailFast,
        };
        let par_tee = MultiSink::new(par_opts);
        for (label, tee) in [
            ("1->2 multisink seq (pooled)", &seq_tee),
            ("1->2 multisink par (pooled)", &par_tee),
        ] {
            let ns = median_ns(cfg.runs, || {
                let mut r = File::open(&src_path)?;
                let mut sa = WriterSink::new("a", File::create(&dst_a)?);
                let mut sb = WriterSink::new("b", File::create(&dst_b)?);
                let mut sinks: [&mut dyn ByteSink; 2] = [&mut sa, &mut sb];
                let ctx = TransportContext {
                    pool: Some(&pool),
                    ..TransportContext::new()
                };
                let rep =
                    tee.pump_reader_with_transport(None, &mut r, &mut sinks, &budget, &ctx, None)?;
                if rep.total_bytes != n {
                    return Err("1->2 byte mismatch".into());
                }
                Ok(())
            })?;
            print_row(label, ns, n, n * 2, "");
        }

        let ns = median_ns(cfg.runs, || {
            let mut r = File::open(&src_path)?;
            let hcfg = HeaderTeeConfig {
                header_bytes: 64 * 1024,
                tee: par_opts,
                transport: TransportContext {
                    pool: Some(&pool),
                    ..TransportContext::new()
                },
            };
            let out = stream_header_then_tee(
                &mut r,
                &hcfg,
                &budget,
                |hdr| {
                    black_box(hdr.len());
                    Ok(HeaderTeeAction::Tee {
                        sinks: vec![
                            WriterSink::new("a", File::create(&dst_a)?),
                            WriterSink::new("b", File::create(&dst_b)?),
                        ],
                        range_taps: Vec::new(),
                    })
                },
                None,
            )?;
            match out {
                HeaderTeeOutcome::Streamed { report, .. } if report.total_bytes == n => Ok(()),
                _ => Err("stream_header_then_tee mismatch".into()),
            }
        })?;
        print_row("1->2 header_then_tee par (64KiB)", ns, n, n * 2, "");

        // 4->4 concurrent MultiSink sharing SlabPool (with 2 reserved priority slabs)
        let ns = median_ns(cfg.runs, || {
            let results = std::thread::scope(|scope| {
                let mut hs = Vec::with_capacity(4);
                for i in 0..4 {
                    let sp = &src4[i];
                    let dp = &dst4[i];
                    let pool_ref = &pool;
                    let budget_ref = &budget;
                    let tee_ref = &seq_tee;
                    hs.push(scope.spawn(move || -> Result<u64, String> {
                        let mut r = File::open(sp).map_err(|e| e.to_string())?;
                        let mut s =
                            WriterSink::new("d", File::create(dp).map_err(|e| e.to_string())?);
                        let mut sinks: [&mut dyn ByteSink; 1] = [&mut s];
                        let ctx = TransportContext {
                            pool: Some(pool_ref),
                            priority: SlabPriority::Bulk,
                            ..TransportContext::new()
                        };
                        let rep = tee_ref
                            .pump_reader_with_transport(
                                None, &mut r, &mut sinks, budget_ref, &ctx, None,
                            )
                            .map_err(|e| e.to_string())?;
                        Ok(rep.total_bytes)
                    }));
                }
                hs.into_iter().map(|h| h.join()).collect::<Vec<_>>()
            });
            for r in results {
                match r {
                    Ok(Ok(got)) if got == n => {}
                    other => return Err(format!("4->4 worker failed: {other:?}").into()),
                }
            }
            Ok(())
        })?;
        print_row(
            "4->4 multisink shared SlabPool",
            ns,
            n * 4,
            n * 4,
            "reserved=2",
        );

        // StripedReader stream_range & read_into worker sweep
        let fsrc = FileSource::open(&src_path)?;
        let full = ByteRange::new(0, n)?;
        let sweep = [1usize, 4, 8, 12, 16];
        for w in sweep {
            let reader = StripedReader::new(StripedOptions {
                stripe_bytes: chunk_bytes,
                workers: Some(w),
                max_in_flight: (w * 2).max(2),
                ..StripedOptions::default()
            });
            let wpool = SlabPool::with_budget(chunk_bytes, (w * 2).max(2) + 2, 2, &budget)?;
            let ns = median_ns(cfg.runs, || {
                let mut acc = 0u64;
                let rep = reader.stream_range(
                    &fsrc,
                    full,
                    &budget,
                    &TransportContext {
                        pool: Some(&wpool),
                        ..TransportContext::new()
                    },
                    |_, c| {
                        acc = acc.wrapping_add(u64::from(c[0]));
                        Ok(())
                    },
                )?;
                black_box(acc);
                if rep.bytes_read != n {
                    return Err("stream_range byte mismatch".into());
                }
                Ok(())
            })?;
            print_row(&format!("striped stream_range ({w}T)"), ns, n, 0, "pooled");
        }

        let mut dst_buf = vec![0u8; total_bytes];
        for w in [1usize, cfg.workers] {
            let reader = StripedReader::new(StripedOptions {
                stripe_bytes: chunk_bytes,
                workers: Some(w),
                max_in_flight: (w * 2).max(2),
                ..StripedOptions::default()
            });
            let ns = median_ns(cfg.runs, || {
                let rep =
                    reader.read_into(&fsrc, 0, &mut dst_buf, &budget, &TransportContext::new())?;
                if rep.bytes_read != n {
                    return Err("read_into byte mismatch".into());
                }
                Ok(())
            })?;
            print_row(&format!("striped read_into ({w}T)"), ns, n, 0, "direct");
        }

        // Coalesced vs uncoalesced read_ranges (4 KiB tiles separated by 1 KiB gaps)
        let mut ranges = Vec::new();
        let mut useful = 0u64;
        let stride = 5 * 1024u64;
        let count = (n / stride).min(2048);
        for i in 0..count {
            ranges.push(ByteRange::new(i * stride, 4096)?);
            useful += 4096;
        }
        for (label, coalescer) in [
            ("read_ranges uncoalesced", RangeCoalescer::zero_copy()),
            ("read_ranges coalesced (16KiB)", RangeCoalescer::default()),
        ] {
            let reader = StripedReader::new(StripedOptions {
                workers: Some(cfg.workers),
                max_in_flight: cfg.workers * 2,
                coalescer,
                ..StripedOptions::default()
            });
            let mut spans = 0u64;
            let mut phys = 0u64;
            let ns = median_ns(cfg.runs, || {
                let meter = IoMeter::new();
                let out = reader.read_ranges(
                    &fsrc,
                    &ranges,
                    &budget,
                    &TransportContext {
                        meter: Some(&meter),
                        ..TransportContext::new()
                    },
                )?;
                black_box(out.len());
                spans = meter.coalesced_spans();
                phys = meter.bytes_read();
                Ok(())
            })?;
            let useful_gibs = gib_per_s(useful, ns);
            print_row(
                label,
                ns,
                phys,
                0,
                &format!(
                    "ranges={} spans={spans} useful={useful} ({useful_gibs:.2} GiB/s) phys={phys}",
                    ranges.len()
                ),
            );
        }

        // RateLimiter unlimited fast path vs paced (16 MiB slice at 128 MiB/s)
        let unlim = RateLimiter::new(IoBudget::unlimited())?;
        let ns = median_ns(cfg.runs, || {
            let mut r = File::open(&src_path)?;
            let mut s = WriterSink::new("a", File::create(&dst_a)?);
            let mut sinks: [&mut dyn ByteSink; 1] = [&mut s];
            let ctx = TransportContext {
                pool: Some(&pool),
                limiter: Some(&unlim),
                ..TransportContext::new()
            };
            let _ = seq_tee
                .pump_reader_with_transport(None, &mut r, &mut sinks, &budget, &ctx, None)?;
            Ok(())
        })?;
        print_row("1->1 multisink + unlim limiter", ns, n, n, "");

        let pace_bytes = (16 * 1024 * 1024u64).min(n);
        let pace_range = ByteRange::new(0, pace_bytes)?;
        let pace_reader = StripedReader::new(StripedOptions {
            stripe_bytes: chunk_bytes,
            workers: Some(1),
            max_in_flight: 1,
            ..StripedOptions::default()
        });
        let ns = median_ns(cfg.runs.min(3), || {
            let lim = RateLimiter::new(IoBudget {
                max_bytes_per_sec: Some(128 * 1024 * 1024),
                burst_bytes: Some(chunk_bytes as u64),
                ..IoBudget::default()
            })?;
            let _ = pace_reader.stream_range(
                &fsrc,
                pace_range,
                &budget,
                &TransportContext {
                    pool: Some(&pool),
                    limiter: Some(&lim),
                    ..TransportContext::new()
                },
                |_, c| {
                    black_box(c.len());
                    Ok(())
                },
            )?;
            Ok(())
        })?;
        print_row("striped paced (128 MiB/s cap)", ns, pace_bytes, 0, "1T");

        let st = pool.stats();
        println!(
            "shared pool stats: total_slabs={} reserved={} available={} peak={} acquires={} releases={}",
            st.total_slabs,
            st.reserved_priority_slabs,
            st.available,
            st.peak_in_use,
            st.acquires_bulk + st.acquires_priority,
            st.releases
        );
        Ok(())
    }
}
