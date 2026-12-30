use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use libimg::SimulationTarget;
#[cfg(feature = "ai")]
use libimg_bench::ai_bench::{
    AiBenchFormat, AiBenchOptions, AiBenchProfile, DEFAULT_AI_BENCH_SEED, render_ai_bench,
    run_ai_bench,
};
use libimg_bench::dashboard::{
    DashboardExportOptions, export_dashboard_bundle, serve_dashboard_blocking,
};
use libimg_bench::doctor::{
    CalibrationMode, DEFAULT_BUNDLE_PREFIX, DoctorOptions, default_host_map_path,
    load_host_map_from, resolve_host_map_entry, run_doctor,
};
use libimg_bench::ingest::ingest_paths;
use libimg_bench::procure::{SliceFilter, procure_baselines, procure_corpus, sync_corpus};
use libimg_bench::report::{
    ReportFormat, ReportOptions, ReportView, generate_report, render_report_views,
};
use libimg_bench::runner::{RunOptions, execute_run};
use libimg_bench::simulate::{
    SimulateFormat, SimulateOptions, render_simulation, render_target_catalog, run_simulation,
};
use libimg_bench::sota::{SotaGpuBackend, SotaRunOptions, execute_sota};
use libimg_bench::worker::{exec_isolated_memory_trial_stdio, run_worker_stdio};
use libimg_bench_schema::{BenchTier, SotaCategory};
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "libimg-bench",
    version,
    about = "Declarative benchmark harness CLI (doctor, procure, sync, run, worker, ingest, report) for libimg"
)]
struct Cli {
    #[command(subcommand)]
    command: TopCommand,
}

#[derive(Subcommand, Debug)]
enum TopCommand {
    /// Alias group allowing `libimg-bench bench <subcmd>`
    Bench {
        #[command(subcommand)]
        command: BenchCommand,
    },
    /// Probe local or remote SSH hosts, calibrate timer/bandwidth proxies, and discover tools
    Doctor(DoctorArgs),
    /// Materialize/verify corpus assets or probe/build declarative baseline binaries
    Procure(ProcureArgs),
    /// Push CAS-verified corpus assets (and optional bundles) to local or SSH worker NVMe dirs
    Sync(SyncArgs),
    /// Transactionally ingest JSONL/JSON/TOML BenchRecords into data/benchmarks.sqlite
    Ingest(IngestArgs),
    /// Query SQLite views, enforce tier/mode/host separation, and grade H1-H11 gates
    Report(ReportArgs),
    /// Expand and execute declarative TrialSpec matrices across 4 passes & transports
    Run(RunArgs),
    /// Export static dashboard bundle (`data.json`, `index.html`, `styles.css`, `app.js`) and optionally serve on 127.0.0.1
    Dashboard(DashboardArgs),
    /// Run offline analytical roofline, crossover, thread-scaling, and workgroup simulation
    Simulate(SimulateArgs),
    /// Run unified M20 SOTA comparative benchmarks (codecs, JXL, 37-RAW, color science, wgpu, burst HDR)
    Sota(SotaArgs),
    /// Run deterministic stateless `libimg-ai` micro-benchmarks (no SQLite writes)
    #[cfg(feature = "ai")]
    Ai(AiArgs),
    /// Headless stdio worker endpoint invoked over SSH
    Worker(WorkerArgs),
}

#[derive(Subcommand, Debug)]
enum BenchCommand {
    Doctor(DoctorArgs),
    Procure(ProcureArgs),
    Sync(SyncArgs),
    Ingest(IngestArgs),
    Report(ReportArgs),
    Run(RunArgs),
    Dashboard(DashboardArgs),
    Simulate(SimulateArgs),
    Sota(SotaArgs),
    #[cfg(feature = "ai")]
    Ai(AiArgs),
    Worker(WorkerArgs),
}

#[derive(Args, Debug)]
struct DoctorArgs {
    /// Comma-separated targets (`local` or `[ssh://]user@host`)
    #[arg(long = "hosts", alias = "host", value_delimiter = ',')]
    hosts: Vec<String>,
    /// Optional competitor bundle prefix to scan
    #[arg(long, default_value = DEFAULT_BUNDLE_PREFIX)]
    bundle: PathBuf,
    /// Run quick calibration proxy (default)
    #[arg(long)]
    quick: bool,
    /// Run full >LLC calibration proxy
    #[arg(long)]
    calibrate: bool,
    /// Skip micro-calibration completely
    #[arg(long)]
    no_calibrate: bool,
    /// Baseline manifest TOML files or directories to verify against discovered binaries
    #[arg(long = "baselines")]
    baselines: Vec<PathBuf>,
    /// Output format (`json` or `toml`)
    #[arg(long, default_value = "json")]
    format: String,
    /// Write output to a file instead of stdout
    #[arg(long)]
    out: Option<PathBuf>,
    /// Print the local sanitized_id -> raw_hostname map JSON and exit
    #[arg(long, conflicts_with = "map_host")]
    show_host_map: bool,
    /// Look up a sanitized machine_id or raw hostname in the local host map and exit
    #[arg(long, value_name = "ID_OR_HOST")]
    map_host: Option<String>,
}

#[derive(Args, Debug)]
struct ProcureArgs {
    /// Corpus manifest TOML (`configs/bench/corpus.lock.toml`)
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Corpus slice filter (`all`, `ci_fast`, `full`, `adversarial`, `synthetic_and_bombs`)
    #[arg(long, default_value = "synthetic_and_bombs")]
    slice: String,
    /// Local CAS & materialized corpus cache directory (URL assets also check
    /// `LIBIMG_CORPUS_DIR` and gitignored `data/corpus/` before fetching, and
    /// mirror newly fetched verified assets into `LIBIMG_CORPUS_DIR` when set)
    #[arg(long, default_value = "data/corpus_cache")]
    cache_dir: PathBuf,
    /// Restrict procurement to specific asset IDs
    #[arg(long = "asset", value_delimiter = ',')]
    assets: Vec<String>,
    /// Emit validated InputSpec JSONL sidecar for procured corpus assets
    #[arg(long)]
    emit_inputs: Option<PathBuf>,
    /// Declarative baseline recipe TOML files or directories (`configs/bench/baselines`)
    #[arg(long = "baselines")]
    baselines: Vec<PathBuf>,
    /// Actually run `cargo_build`/`git_cmake`/`tarball_sha256` builds instead of probe/plan only
    #[arg(long)]
    build: bool,
    /// Build scratch directory for procured source builds
    #[arg(long, default_value = "baselines")]
    work_dir: PathBuf,
    /// Write JSON report to file instead of stdout
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct SyncArgs {
    /// Corpus manifest TOML
    #[arg(long, default_value = "configs/bench/corpus.lock.toml")]
    manifest: PathBuf,
    /// Corpus slice filter (`all`, `ci_fast`, `full`, `adversarial`, `synthetic_and_bombs`)
    #[arg(long, default_value = "synthetic_and_bombs")]
    slice: String,
    /// Local CAS cache directory
    #[arg(long, default_value = "data/corpus_cache")]
    cache_dir: PathBuf,
    /// Target hosts (`local` or `[ssh://]user@host`, comma-separated)
    #[arg(long = "hosts", alias = "host", value_delimiter = ',')]
    hosts: Vec<String>,
    /// Destination NVMe corpus directory on target hosts
    #[arg(long, default_value = "/opt/libimg-bench/corpus")]
    remote_dir: PathBuf,
    /// Optional local bundle directory to sync alongside corpus
    #[arg(long)]
    bundle: Option<PathBuf>,
    /// Verify local CAS and print sync plan without executing SSH/rsync
    #[arg(long)]
    dry_run: bool,
}

#[derive(Args, Debug)]
struct IngestArgs {
    /// Input JSONL/JSON/TOML files or directories
    #[arg(long = "in", required = true)]
    inputs: Vec<PathBuf>,
    /// Target SQLite telemetry database (`journal_mode=DELETE`)
    #[arg(long, default_value = "data/benchmarks.sqlite")]
    db: PathBuf,
    /// Optional run_id filter
    #[arg(long)]
    run_id: Option<String>,
}

#[derive(Args, Debug)]
struct ReportArgs {
    /// SQLite telemetry database path
    #[arg(long, default_value = "data/benchmarks.sqlite")]
    db: PathBuf,
    /// Optional JSONL/JSON/TOML inputs to ingest into an ephemeral in-memory DB instead of `--db`
    #[arg(long = "in")]
    inputs: Vec<PathBuf>,
    /// View to render (`leaderboard`, `corpus_rates`, `pareto`, `regression`, `wasm`, `safety`, `all`)
    #[arg(long, default_value = "leaderboard")]
    view: String,
    /// Output format (`md`, `json`, `csv`)
    #[arg(long, default_value = "md")]
    format: String,
    /// Filter to a single tier (`micro_kernel`, `pipeline`, `e2e_serving`)
    #[arg(long)]
    tier: Option<String>,
    /// Filter to a single comparison mode (`bit_exact`, `kernel_equivalent`, `task_equivalent`)
    #[arg(long)]
    comparison_mode: Option<String>,
    /// Filter to a single host machine_id
    #[arg(long)]
    host_id: Option<String>,
    /// Baseline binary_id for within-stratum ratio calculation
    #[arg(long)]
    baseline: Option<String>,
    /// Evaluate H1-H11 falsification hypothesis gates
    #[arg(long)]
    check_hypotheses: bool,
    /// Fail when any hypothesis gate is INSUFFICIENT_DATA as well as FAIL
    #[arg(long)]
    require_all_gates: bool,
    /// Fail if results span more than one (tier, comparison_mode, host_id) stratum without filters
    #[arg(long)]
    strict_single_stratum: bool,
    /// Optional output file
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct RunArgs {
    /// Declarative suite TOML or TrialSpec JSON/JSONL file
    #[arg(long)]
    trials: PathBuf,
    /// Comma-separated target hosts (`local` or `ssh://user@host`)
    #[arg(long = "host", alias = "hosts", value_delimiter = ',')]
    hosts: Vec<String>,
    /// Orthogonal passes to run (`timing,memory,pmu_energy,oracle`)
    #[arg(long = "passes", value_delimiter = ',')]
    passes: Vec<String>,
    /// Baseline manifest TOML files or directories (`configs/bench/baselines`)
    #[arg(long = "baselines")]
    baselines: Vec<PathBuf>,
    /// Local CAS & materialized corpus cache directory
    #[arg(long, default_value = "data/corpus_cache")]
    cache_dir: PathBuf,
    /// Local scratch directory for worker lock and adapter artifacts
    #[arg(long, default_value = "data/worker_tmp")]
    work_dir: PathBuf,
    /// Remote NVMe scratch directory for SSH `worker --stdio`
    #[arg(long, default_value = "/opt/libimg-bench/corpus")]
    remote_work_dir: PathBuf,
    /// Optional tier filter (`micro_kernel`, `pipeline`, `e2e_serving`)
    #[arg(long)]
    tier: Option<String>,
    /// Optional `*`-wildcard glob filter over trial IDs
    #[arg(long)]
    filter: Option<String>,
    /// Skip binaries in matrix whose adapters are not yet present on the host
    #[arg(long)]
    allow_missing: bool,
    /// Output JSONL path for validated BenchRecord telemetry
    #[arg(long)]
    out: Option<PathBuf>,
    /// Optional SQLite telemetry database to ingest results into atomically
    #[arg(long)]
    db: Option<PathBuf>,
    /// Deterministic PRNG seed for bootstrap CI & interleaved A/B ordering
    #[arg(long)]
    seed: Option<u64>,
}

#[derive(Args, Debug)]
struct DashboardArgs {
    /// SQLite telemetry database path (opened strictly read-only)
    #[arg(long, default_value = "data/benchmarks.sqlite")]
    db: PathBuf,
    /// Output directory for static dashboard bundle (`index.html`, `styles.css`, `app.js`, `data.json`)
    #[arg(long, default_value = "target/dashboard")]
    out: PathBuf,
    /// Start local 127.0.0.1 HTTP server after exporting dashboard bundle
    #[arg(long)]
    serve: bool,
    /// TCP port for `--serve` (bound strictly to 127.0.0.1)
    #[arg(long, default_value_t = 8787)]
    port: u16,
}

#[derive(Args, Debug)]
struct SimulateArgs {
    /// Explicit offline target preset (`m1`..`m6`, `m2-max-30c`, `m2-max-38c`, `m6-max-placeholder`, or `all`; see `--list-targets`)
    #[arg(long, default_value = "m2-max-38c")]
    target: String,
    /// List all built-in offline `SimulationTarget` presets and exit
    #[arg(long)]
    list_targets: bool,
    /// Reference frame width in pixels (1..=65536)
    #[arg(long, default_value_t = 4096)]
    width: u32,
    /// Reference frame height in pixels (1..=65536)
    #[arg(long, default_value_t = 2160)]
    height: u32,
    /// Output format (`text`, `json`, or `md`)
    #[arg(long, default_value = "text")]
    format: String,
    /// Write output to a file instead of stdout
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct SotaArgs {
    /// Declarative SOTA suite TOML (`configs/bench/suites/m20_sota.toml`)
    #[arg(long, default_value = "configs/bench/suites/m20_sota.toml")]
    config: PathBuf,
    /// Materialized corpus cache directory (from `libimg-bench procure --slice all`)
    #[arg(long, default_value = "data/corpus_cache")]
    cache_dir: PathBuf,
    /// Comma-separated categories (`codecs,jxl,raw,color_science,wgpu_tiled,burst_hdr`, plus opt-in `wasm_simd128`; default: first 6)
    #[arg(long, value_delimiter = ',')]
    categories: Vec<String>,
    /// Optional explicit run_id (so companion external black-box JSONL shares one run)
    #[arg(long)]
    run_id: Option<String>,
    /// Optional explicit git_sha override (defaults to `git rev-parse --short=12 HEAD`)
    #[arg(long)]
    git_sha: Option<String>,
    /// Optional existing HostEnvSpec / DoctorReport / BenchRecord JSON to reuse exact `host_env_sha256`
    #[arg(long)]
    host_env_json: Option<PathBuf>,
    /// Optional path to black-box `djxl` binary (falls back to PATH lookup)
    #[arg(long)]
    djxl: Option<PathBuf>,
    /// Optional path to black-box `cjxl` binary (falls back to PATH lookup)
    #[arg(long)]
    cjxl: Option<PathBuf>,
    /// Optional directory to export deterministic synthetic color-science DNG charts & ground truth
    #[arg(long)]
    export_charts_dir: Option<PathBuf>,
    /// Output JSONL path for validated BenchRecord (`HostEnv`, `Run`, `SotaResult`) telemetry
    #[arg(long)]
    out: Option<PathBuf>,
    /// Optional SQLite telemetry database to ingest results into atomically
    #[arg(long)]
    db: Option<PathBuf>,
    /// Override timed runs across all selected categories (also disables min_sample_ms)
    #[arg(long)]
    runs: Option<u32>,
    /// Override warmup iterations across all selected categories
    #[arg(long)]
    warmup: Option<u32>,
    /// Override multi-threaded worker count (default from config, 8)
    #[arg(long)]
    mt_threads: Option<u32>,
    /// Skip `real_*` corpus assets and large 3 MP burst (fast offline synthetic smoke)
    #[arg(long)]
    skip_real_assets: bool,
    /// Skip corpus assets not yet present in `--cache-dir` instead of aborting
    #[arg(long)]
    allow_missing: bool,
    /// Preferred wgpu backend (`auto` = Metal on macOS else Primary, `primary`, `metal`, `vulkan`)
    #[arg(long, default_value = "auto")]
    gpu_backend: String,
    /// Optional output JSON path for the probed `TargetCapabilities` / `UnifiedMemory` snapshot
    #[arg(long)]
    caps_out: Option<PathBuf>,
    /// Optional run provenance notes stored in `runs.notes`
    #[arg(long)]
    notes: Option<String>,
}

#[cfg(feature = "ai")]
#[derive(Args, Debug)]
struct AiArgs {
    /// Workload size profile (`full` or `smoke`)
    #[arg(long, default_value = "full")]
    profile: String,
    /// Timed iterations per benchmark row (`>= 1`)
    #[arg(long, default_value_t = 3)]
    runs: usize,
    /// Warmup iterations before timing each row
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    /// Multi-threaded CPU worker count (`1..=12`)
    #[arg(long, default_value_t = 12)]
    mt_threads: usize,
    /// Deterministic PRNG seed for synthetic inputs and weights
    #[arg(long, default_value_t = DEFAULT_AI_BENCH_SEED)]
    seed: u64,
    /// Output format (`both`, `json`, or `md`)
    #[arg(long, default_value = "both")]
    format: String,
    /// Skip `wgpu` benchmark rows even when compiled with `feature = "wgpu"`
    #[arg(long)]
    skip_wgpu: bool,
    /// Optional substring filter applied to workload names
    #[arg(long)]
    filter: Option<String>,
    /// Write rendered output to a file instead of stdout
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct WorkerArgs {
    /// Run newline-delimited JSONL WorkerRequest/WorkerEvent protocol over stdin/stdout
    #[arg(long)]
    stdio: bool,
    /// Exclusive lock and scratch directory on local NVMe
    #[arg(long, default_value = "data/worker_tmp")]
    work_dir: PathBuf,
    /// Optional materialized corpus root directory (defaults to work_dir)
    #[arg(long)]
    corpus_dir: Option<PathBuf>,
    /// Internal isolated child-process memory probe mode (reads MemChildRequest from stdin)
    #[arg(long, hide = true)]
    exec_mem_trial: bool,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    let cmd = match cli.command {
        TopCommand::Bench { command } => command,
        TopCommand::Doctor(a) => BenchCommand::Doctor(a),
        TopCommand::Procure(a) => BenchCommand::Procure(a),
        TopCommand::Sync(a) => BenchCommand::Sync(a),
        TopCommand::Ingest(a) => BenchCommand::Ingest(a),
        TopCommand::Report(a) => BenchCommand::Report(a),
        TopCommand::Run(a) => BenchCommand::Run(a),
        TopCommand::Dashboard(a) => BenchCommand::Dashboard(a),
        TopCommand::Simulate(a) => BenchCommand::Simulate(a),
        TopCommand::Sota(a) => BenchCommand::Sota(a),
        #[cfg(feature = "ai")]
        TopCommand::Ai(a) => BenchCommand::Ai(a),
        TopCommand::Worker(a) => BenchCommand::Worker(a),
    };

    match cmd {
        BenchCommand::Doctor(args) => {
            if args.show_host_map || args.map_host.is_some() {
                let map_path = default_host_map_path()?;
                let map = load_host_map_from(&map_path)?;
                let rendered = if let Some(ref query) = args.map_host {
                    let Some((sanitized_id, raw_hostname)) = resolve_host_map_entry(&map, query)
                    else {
                        bail!(
                            "host map {} has no entry matching '{}'",
                            map_path.display(),
                            query.trim()
                        );
                    };
                    let entry = serde_json::json!({
                        "sanitized_id": sanitized_id,
                        "raw_hostname": raw_hostname,
                    });
                    match args.format.as_str() {
                        "json" => serde_json::to_string_pretty(&entry)?,
                        "toml" => toml::to_string_pretty(&entry)?,
                        other => {
                            bail!("unsupported doctor --format '{other}' (expected json or toml)")
                        }
                    }
                } else {
                    match args.format.as_str() {
                        "json" => serde_json::to_string_pretty(&map)?,
                        "toml" => toml::to_string_pretty(&map)?,
                        other => {
                            bail!("unsupported doctor --format '{other}' (expected json or toml)")
                        }
                    }
                };
                emit_output(&rendered, args.out.as_deref())?;
                return Ok(ExitCode::SUCCESS);
            }
            let calibration = if args.no_calibrate {
                CalibrationMode::None
            } else if args.calibrate {
                CalibrationMode::Full
            } else {
                CalibrationMode::Quick
            };
            let opts = DoctorOptions {
                hosts: args.hosts,
                bundle_prefix: args.bundle,
                calibration,
                baseline_paths: args.baselines,
            };
            let report = run_doctor(&opts)?;
            let rendered = match args.format.as_str() {
                "json" => serde_json::to_string_pretty(&report)?,
                "toml" => toml::to_string_pretty(&report)?,
                other => bail!("unsupported doctor --format '{other}' (expected json or toml)"),
            };
            emit_output(&rendered, args.out.as_deref())?;
            Ok(ExitCode::SUCCESS)
        }
        BenchCommand::Procure(args) => {
            let slice = SliceFilter::parse(&args.slice)?;
            let manifest_path = if args.manifest.is_some() || args.baselines.is_empty() {
                Some(
                    args.manifest
                        .unwrap_or_else(|| PathBuf::from("configs/bench/corpus.lock.toml")),
                )
            } else {
                None
            };

            let corpus = if let Some(ref mp) = manifest_path {
                Some(procure_corpus(
                    mp,
                    &args.cache_dir,
                    slice,
                    &args.assets,
                    args.emit_inputs.as_deref(),
                )?)
            } else {
                None
            };

            let baselines = if !args.baselines.is_empty() {
                Some(procure_baselines(
                    &args.baselines,
                    args.build,
                    &args.work_dir,
                )?)
            } else {
                None
            };

            let combined = serde_json::json!({
                "corpus": corpus,
                "baselines": baselines,
            });
            emit_output(
                &serde_json::to_string_pretty(&combined)?,
                args.out.as_deref(),
            )?;
            Ok(ExitCode::SUCCESS)
        }
        BenchCommand::Sync(args) => {
            let slice = SliceFilter::parse(&args.slice)?;
            let rep = sync_corpus(
                &args.manifest,
                &args.cache_dir,
                slice,
                &args.hosts,
                &args.remote_dir,
                args.bundle.as_deref(),
                args.dry_run,
            )?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(ExitCode::SUCCESS)
        }
        BenchCommand::Ingest(args) => {
            let summary = ingest_paths(&args.inputs, &args.db, args.run_id.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(ExitCode::SUCCESS)
        }
        BenchCommand::Report(args) => {
            let views = ReportView::parse_list(&args.view)?;
            let format = ReportFormat::parse(&args.format)?;
            let primary_view = if views.len() == 1 {
                views[0]
            } else {
                ReportView::All
            };
            let opts = ReportOptions {
                db_path: args.inputs.is_empty().then_some(args.db),
                jsonl_inputs: args.inputs,
                view: primary_view,
                format,
                tier: args.tier,
                comparison_mode: args.comparison_mode,
                host_id: args.host_id,
                baseline: args.baseline,
                check_hypotheses: args.check_hypotheses,
                require_all_gates: args.require_all_gates,
                strict_single_stratum: args.strict_single_stratum,
            };
            let output = generate_report(&opts)?;
            let rendered = render_report_views(&output, &views, format)?;
            emit_output(&rendered, args.out.as_deref())?;
            if output.any_gate_failed {
                Ok(ExitCode::from(2))
            } else {
                Ok(ExitCode::SUCCESS)
            }
        }
        BenchCommand::Run(args) => {
            let tier_filter = match args.tier.as_deref() {
                None => None,
                Some("micro_kernel") => Some(BenchTier::MicroKernel),
                Some("pipeline") => Some(BenchTier::Pipeline),
                Some("e2e_serving") => Some(BenchTier::E2eServing),
                Some(other) => bail!("unsupported --tier '{other}'"),
            };
            let rep = execute_run(&RunOptions {
                trials_path: args.trials,
                hosts: args.hosts,
                passes: args.passes,
                baselines_paths: args.baselines,
                cache_dir: args.cache_dir,
                work_dir: args.work_dir,
                remote_work_dir: args.remote_work_dir,
                tier_filter,
                filter_glob: args.filter,
                allow_missing_binaries: args.allow_missing,
                out_path: args.out,
                db_path: args.db,
                seed: args.seed,
            })?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(ExitCode::SUCCESS)
        }
        BenchCommand::Dashboard(args) => {
            let summary = export_dashboard_bundle(&DashboardExportOptions {
                db_path: args.db,
                out_dir: args.out.clone(),
            })?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            if args.serve {
                serve_dashboard_blocking(&args.out, args.port)?;
            }
            Ok(ExitCode::SUCCESS)
        }
        BenchCommand::Simulate(args) => {
            let format = SimulateFormat::parse(&args.format)?;
            let rendered = if args.list_targets {
                render_target_catalog(format)?
            } else if args.target.trim().eq_ignore_ascii_case("all") {
                let reports: Vec<_> = SimulationTarget::ALL
                    .into_iter()
                    .map(|target| {
                        run_simulation(SimulateOptions {
                            target,
                            width: args.width,
                            height: args.height,
                        })
                    })
                    .collect::<Result<_>>()?;
                if format == SimulateFormat::Json {
                    serde_json::to_string_pretty(&reports)?
                } else {
                    let parts: Vec<_> = reports
                        .iter()
                        .map(|r| render_simulation(r, format))
                        .collect::<Result<_>>()?;
                    parts.join("\n\n")
                }
            } else {
                let target = SimulationTarget::from_id(&args.target)?;
                let report = run_simulation(SimulateOptions {
                    target,
                    width: args.width,
                    height: args.height,
                })?;
                render_simulation(&report, format)?
            };
            emit_output(&rendered, args.out.as_deref())?;
            Ok(ExitCode::SUCCESS)
        }
        BenchCommand::Sota(args) => {
            let categories = args
                .categories
                .iter()
                .map(|s| {
                    SotaCategory::from_id(s.trim())
                        .with_context(|| format!("unsupported SOTA category '{s}'"))
                })
                .collect::<Result<Vec<_>>>()?;
            let gpu_backend = SotaGpuBackend::from_id(args.gpu_backend.trim())?;
            let summary = execute_sota(&SotaRunOptions {
                config_path: args.config,
                cache_dir: args.cache_dir,
                categories,
                run_id: args.run_id,
                git_sha: args.git_sha,
                host_env_json: args.host_env_json,
                djxl_path: args.djxl,
                cjxl_path: args.cjxl,
                export_charts_dir: args.export_charts_dir,
                out_path: args.out,
                db_path: args.db,
                runs_override: args.runs,
                warmup_override: args.warmup,
                mt_threads_override: args.mt_threads,
                skip_real_assets: args.skip_real_assets,
                allow_missing: args.allow_missing,
                gpu_backend,
                caps_out_path: args.caps_out,
                notes: args.notes,
            })?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(ExitCode::SUCCESS)
        }
        #[cfg(feature = "ai")]
        BenchCommand::Ai(args) => {
            let profile = AiBenchProfile::parse(&args.profile)?;
            let format = AiBenchFormat::parse(&args.format)?;
            let report = run_ai_bench(&AiBenchOptions {
                profile,
                runs: args.runs,
                warmup: args.warmup,
                mt_threads: args.mt_threads,
                seed: args.seed,
                skip_wgpu: args.skip_wgpu,
                filter: args.filter,
            })?;
            let rendered = render_ai_bench(&report, format)?;
            emit_output(&rendered, args.out.as_deref())?;
            Ok(ExitCode::SUCCESS)
        }
        BenchCommand::Worker(args) => {
            if args.exec_mem_trial {
                exec_isolated_memory_trial_stdio()?;
                return Ok(ExitCode::SUCCESS);
            }
            if !args.stdio {
                bail!("libimg-bench worker requires --stdio");
            }
            run_worker_stdio(&args.work_dir, args.corpus_dir.as_deref())?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn emit_output(content: &str, out_path: Option<&std::path::Path>) -> Result<()> {
    if let Some(p) = out_path {
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, format!("{content}\n")).with_context(|| format!("writing {}", p.display()))?;
    } else {
        println!("{content}");
    }
    Ok(())
}
