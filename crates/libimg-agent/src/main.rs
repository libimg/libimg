#![forbid(unsafe_code)]

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, error::ErrorKind};
use libimg_agent::{
    AgentContext, AgentError, AgentResult, BudgetOverrides, DagDocument, MAX_DAG_FILE_BYTES,
    convert_path, diff_paths, dry_run_path, preview_path, probe_path, run_dag_path, run_mcp_stdio,
    schema::{build_ops_catalog, build_registry_json_schema},
};
use libimg_core::BudgetKind;
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "libimg",
    version,
    about = "Budget-enforced, deterministic image inspection and pipeline CLI + MCP server"
)]
struct Cli {
    /// Emit structured JSON output (default: json; pass `--format human` for concise text)
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    /// Output format: json or human
    #[arg(long, global = true, value_enum)]
    format: Option<CliFormat>,

    /// Path(s) to TOML/JSON camera, format, or bundle config files or directories
    #[arg(long = "config", global = true)]
    configs: Vec<PathBuf>,

    /// Override ResourceBudget maximum image width
    #[arg(long, global = true)]
    max_width: Option<u32>,

    /// Override ResourceBudget maximum image height
    #[arg(long, global = true)]
    max_height: Option<u32>,

    /// Override ResourceBudget maximum live memory bytes (supports K/M/G suffixes, e.g. 256M)
    #[arg(long = "max-mem", global = true)]
    max_mem: Option<String>,

    /// Override ResourceBudget maximum source read bytes (supports K/M/G suffixes)
    #[arg(long, global = true)]
    max_bytes_read: Option<String>,

    /// Override ResourceBudget wall-clock timeout in milliseconds
    #[arg(long, global = true)]
    timeout_ms: Option<u64>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum CliFormat {
    Json,
    Human,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Zero-pixel header probe (format, dimensions, capabilities, streaming traps)
    Probe { path: PathBuf },
    /// List available DAG operators, codecs, camera profiles, and JSON schemas
    Ops {
        /// Optional category filter (e.g. point, stencil, spatial, compose)
        #[arg(long)]
        kind: Option<String>,
        /// Print full Draft 2020-12 JSON schema bundle for ops, codecs, DAG, and errors
        #[arg(long = "json-schema", alias = "schema", default_value_t = false)]
        json_schema: bool,
    },
    /// Zero-pixel dry-run planner: validates DAG, computes fusion stages, content hash, and ResourceBudget verdict
    Plan {
        /// Path to `libimg.dag@v1` JSON file (or `-` for stdin)
        dag: PathBuf,
        /// Optional input image path (overrides `dag.source.path`)
        #[arg(long)]
        input: Option<PathBuf>,
        /// Explicit zero-pixel dry-run flag (`plan` is always zero-pixel dry-run)
        #[arg(long = "dry-run", default_value_t = false)]
        dry_run: bool,
    },
    /// Execute a `libimg.dag@v1` pipeline under ResourceBudget (runs dry-run preflight first)
    Run {
        /// Path to `libimg.dag@v1` JSON file (or `-` for stdin)
        dag: PathBuf,
        /// Optional input image path (overrides `dag.source.path`)
        #[arg(long)]
        input: Option<PathBuf>,
        /// Output image path (overrides `dag.sink.path`)
        #[arg(long, short = 'o')]
        output: Option<PathBuf>,
        /// Output codec format (png, qoi, pnm, tiff, webp, exr, gif)
        #[arg(long = "out-format")]
        out_format: Option<String>,
    },
    /// Convert an image file between formats under ResourceBudget
    Convert {
        input: PathBuf,
        output: PathBuf,
        /// Output codec format override (inferred from extension if omitted)
        #[arg(long = "out-format")]
        out_format: Option<String>,
    },
    /// Produce a bounded downscaled preview (inline base64 strictly capped at 64 KiB)
    Preview {
        input: PathBuf,
        /// Optional file path to write the encoded preview
        #[arg(long, short = 'o')]
        output: Option<PathBuf>,
        /// Maximum preview edge in pixels (1..=1024)
        #[arg(long, default_value_t = 256)]
        max_edge: u32,
        /// Preview codec format (png, qoi, webp, pnm, tiff)
        #[arg(long = "out-format")]
        out_format: Option<String>,
        /// Include base64-encoded payload inline (capped at 64 KiB)
        #[arg(long, default_value_t = false)]
        inline_base64: bool,
    },
    /// Quantitative RGBA pixel comparison between two images
    Diff {
        left: PathBuf,
        right: PathBuf,
        /// Absolute channel tolerance for mismatch count
        #[arg(long, default_value_t = 0.0)]
        abs_tol: f64,
    },
    /// Run JSON-RPC 2.0 MCP stdio server exposing probe, ops, plan, run, convert, preview, and diff
    Mcp,
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(err) => {
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) {
                let _ = err.print();
                return ExitCode::SUCCESS;
            }
            let _ = err.print();
            return ExitCode::from(3);
        }
    };
    let format = resolve_output_format(&cli);
    match run_cli(cli, format) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            emit_error(&err, format);
            ExitCode::from(err.exit_code())
        }
    }
}

fn resolve_output_format(cli: &Cli) -> CliFormat {
    if cli.json {
        return CliFormat::Json;
    }
    if let Some(fmt) = cli.format {
        return fmt;
    }
    match std::env::var("LIBIMG_FORMAT").as_deref() {
        Ok("human") => CliFormat::Human,
        _ => CliFormat::Json,
    }
}

fn env_u32(name: &str) -> AgentResult<Option<u32>> {
    match std::env::var(name) {
        Ok(raw) if !raw.trim().is_empty() => {
            raw.trim().parse::<u32>().map(Some).map_err(|e| {
                AgentError::invalid_input(format!("invalid {name} `{raw}`: {e}"), None)
            })
        }
        _ => Ok(None),
    }
}

fn env_u64(name: &str) -> AgentResult<Option<u64>> {
    match std::env::var(name) {
        Ok(raw) if !raw.trim().is_empty() => {
            raw.trim().parse::<u64>().map(Some).map_err(|e| {
                AgentError::invalid_input(format!("invalid {name} `{raw}`: {e}"), None)
            })
        }
        _ => Ok(None),
    }
}

fn run_cli(cli: Cli, out_fmt: CliFormat) -> AgentResult<u8> {
    let max_mem_raw = cli.max_mem.clone().or_else(|| {
        std::env::var("LIBIMG_MAX_MEM")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    let max_bytes_raw = cli.max_bytes_read.clone().or_else(|| {
        std::env::var("LIBIMG_MAX_BYTES_READ")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    let overrides = BudgetOverrides {
        max_mem: max_mem_raw.as_deref().map(parse_byte_size).transpose()?,
        max_bytes_read: max_bytes_raw.as_deref().map(parse_byte_size).transpose()?,
        max_width: match cli.max_width {
            Some(v) => Some(v),
            None => env_u32("LIBIMG_MAX_WIDTH")?,
        },
        max_height: match cli.max_height {
            Some(v) => Some(v),
            None => env_u32("LIBIMG_MAX_HEIGHT")?,
        },
        timeout_ms: match cli.timeout_ms {
            Some(v) => Some(v),
            None => env_u64("LIBIMG_TIMEOUT_MS")?,
        },
    };
    let mut configs = cli.configs.clone();
    if configs.is_empty()
        && let Ok(env_cfg) = std::env::var("LIBIMG_CONFIG")
        && !env_cfg.trim().is_empty()
    {
        for item in env_cfg.split(',') {
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                configs.push(PathBuf::from(trimmed));
            }
        }
    }
    let ctx = AgentContext::from_overrides_and_configs(&overrides, &configs)?;

    match cli.command {
        Commands::Probe { path } => {
            let report = probe_path(&path, &ctx)?;
            emit_report(&report, out_fmt, || {
                format!(
                    "{}: container={}, format={:?}, dims={}x{}, est_live={} B, traps={}",
                    path.display(),
                    report.container,
                    report.format_id,
                    report.width.unwrap_or(0),
                    report.height.unwrap_or(0),
                    report.estimated_live_bytes,
                    report.streaming_traps.len(),
                )
            })?;
            Ok(0)
        }
        Commands::Ops { kind, json_schema } => {
            if json_schema {
                let s = build_registry_json_schema(&ctx);
                emit_report(&s, CliFormat::Json, || s.to_string())?;
                return Ok(0);
            }
            let report = build_ops_catalog(&ctx, kind.as_deref());
            emit_report(&report, out_fmt, || {
                let mut lines = vec![format!(
                    "libimg ops ({} ops, {} codecs, {} cameras):",
                    report.ops.len(),
                    report.codecs.len(),
                    report.camera_profiles.len(),
                )];
                for op in &report.ops {
                    lines.push(format!("  [{}] {}: {}", op.category, op.id, op.description));
                }
                lines.join("\n")
            })?;
            Ok(0)
        }
        Commands::Plan {
            dag,
            input,
            dry_run: _,
        } => {
            let doc = load_dag(&dag)?;
            let report = dry_run_path(&doc, input.as_deref(), &ctx)?;
            let failed = !report.verdict.is_pass();
            emit_report(&report, out_fmt, || {
                format!(
                    "plan {}: {}x{} -> {}x{}, raw_ops={}, fused_stages={}, pass={}",
                    report.content_hash,
                    report.input_spec.width,
                    report.input_spec.height,
                    report.output_spec.width,
                    report.output_spec.height,
                    report.fusion_plan.raw_op_count,
                    report.fusion_plan.fused_stage_count,
                    report.verdict.is_pass(),
                )
            })?;
            Ok(if failed { 2 } else { 0 })
        }
        Commands::Run {
            dag,
            input,
            output,
            out_format,
        } => {
            let doc = load_dag(&dag)?;
            let report = run_dag_path(
                &doc,
                input.as_deref(),
                output.as_deref(),
                out_format.as_deref(),
                &ctx,
            )?;
            emit_report(&report, out_fmt, || {
                format!(
                    "ran {} ({}x{} -> {}x{} {}) in {} ms, bytes={}, sha256={}",
                    report.content_hash,
                    report.input_spec.width,
                    report.input_spec.height,
                    report.output_spec.width,
                    report.output_spec.height,
                    report.output_format,
                    report.elapsed_ms,
                    report.output_bytes,
                    report.output_sha256,
                )
            })?;
            Ok(0)
        }
        Commands::Convert {
            input,
            output,
            out_format,
        } => {
            let report = convert_path(&input, &output, out_format.as_deref(), &ctx)?;
            emit_report(&report, out_fmt, || {
                format!(
                    "converted {}x{} -> {} ({} bytes, {} ms)",
                    report.output_spec.width,
                    report.output_spec.height,
                    report.output_path,
                    report.output_bytes,
                    report.elapsed_ms,
                )
            })?;
            Ok(0)
        }
        Commands::Preview {
            input,
            output,
            max_edge,
            out_format,
            inline_base64,
        } => {
            let report = preview_path(
                &input,
                output.as_deref(),
                max_edge,
                out_format.as_deref(),
                inline_base64,
                None,
                &ctx,
            )?;
            emit_report(&report, out_fmt, || {
                format!(
                    "preview {}x{} {} ({} bytes, truncated={})",
                    report.preview_width,
                    report.preview_height,
                    report.format,
                    report.encoded_bytes,
                    report.truncated,
                )
            })?;
            Ok(0)
        }
        Commands::Diff {
            left,
            right,
            abs_tol,
        } => {
            let report = diff_paths(&left, &right, abs_tol, &ctx)?;
            emit_report(&report, out_fmt, || {
                format!(
                    "diff {}x{}: exact={}, max_abs={:.6}, rmse={:.6}, mismatches={}",
                    report.width,
                    report.height,
                    report.exact_match,
                    report.max_abs,
                    report.rmse,
                    report.mismatches,
                )
            })?;
            Ok(0)
        }
        Commands::Mcp => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            run_mcp_stdio(&ctx, stdin.lock(), stdout.lock())?;
            Ok(0)
        }
    }
}

fn load_dag(path: &Path) -> AgentResult<DagDocument> {
    if path == Path::new("-") {
        let mut buf = String::new();
        io::stdin()
            .take(MAX_DAG_FILE_BYTES.saturating_add(1))
            .read_to_string(&mut buf)
            .map_err(|e| AgentError::io(format!("failed to read DAG from stdin: {e}"), false))?;
        if (buf.len() as u64) > MAX_DAG_FILE_BYTES {
            return Err(AgentError::budget_exceeded(
                BudgetKind::BytesRead,
                MAX_DAG_FILE_BYTES,
                buf.len() as u64,
                None,
                format!("stdin DAG exceeds max read cap {MAX_DAG_FILE_BYTES} B"),
            ));
        }
        DagDocument::from_str_auto(&buf)
    } else {
        DagDocument::from_path(path)
    }
}

fn parse_byte_size(raw: &str) -> AgentResult<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(AgentError::invalid_input("byte size cannot be empty", None));
    }
    let (num_part, mult) = if let Some(prefix) = s.strip_suffix(['K', 'k']) {
        (prefix, 1024u64)
    } else if let Some(prefix) = s.strip_suffix(['M', 'm']) {
        (prefix, 1024u64 * 1024)
    } else if let Some(prefix) = s.strip_suffix(['G', 'g']) {
        (prefix, 1024u64 * 1024 * 1024)
    } else {
        (s, 1u64)
    };
    let n: u64 = num_part.trim().parse().map_err(|err| {
        AgentError::invalid_input(
            format!("invalid byte size `{raw}`: {err}"),
            Some("Use integer bytes or K/M/G suffix, e.g. `64M`.".to_owned()),
        )
    })?;
    n.checked_mul(mult)
        .ok_or_else(|| AgentError::invalid_input(format!("byte size `{raw}` overflows u64"), None))
}

fn emit_report<T: Serialize>(
    report: &T,
    fmt: CliFormat,
    human_fn: impl FnOnce() -> String,
) -> AgentResult<()> {
    match fmt {
        CliFormat::Json => {
            let line = serde_json::to_string_pretty(report)
                .map_err(|e| AgentError::internal(format!("JSON serialization failed: {e}")))?;
            println!("{line}");
        }
        CliFormat::Human => {
            println!("{}", human_fn());
        }
    }
    Ok(())
}

fn emit_error(err: &AgentError, fmt: CliFormat) {
    match fmt {
        CliFormat::Json => {
            eprintln!("{}", err.to_json_pretty());
        }
        CliFormat::Human => {
            eprintln!("error [{}]: {}", err.code, err.message);
            if let Some(ref hint) = err.remediation {
                eprintln!("hint: {hint}");
            }
        }
    }
}
