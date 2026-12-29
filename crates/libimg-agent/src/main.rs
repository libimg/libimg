#![forbid(unsafe_code)]

use std::io::{self, IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{ArgAction, Args, Parser, Subcommand, error::ErrorKind};
use libimg_agent::{
    AgentContext, AgentError, AgentProbeOptions, AgentResult, ApplyModeArg, ApplyStyleRequest,
    BudgetOverrides, DEFAULT_BRACKET_MIN_EV_SPAN, DEFAULT_BURST_MAX_GAP_S,
    DEFAULT_BURST_MAX_HAMMING, DEFAULT_CULL_TARGET_EDGE, DagDocument, DagMetadataPolicy,
    DagSrcsetSpec, ExportColorSpace, ExportManifest, FitStylePair, FitStyleRequest,
    GeometryBorderArg, GeometryFilterArg, GeometrySpec, MAX_DAG_FILE_BYTES, ProbeOptions,
    StyleOverrides, StyleProfileFormat, apply_style_path, convert_path, diff_paths, dry_run_path,
    export_srcset_path, fit_style_paths, geometry_path, parse_anchor_cli, parse_crop_cli,
    parse_homography_cli, parse_output_size_cli, parse_pair_f64_cli, preview_path,
    probe_path_with_options, run_dag_path, run_mcp_stdio,
    schema::{build_ops_catalog, build_registry_json_schema},
    stream_agent_probe_paths,
};
use libimg_core::BudgetKind;
use libimg_ops::DEFAULT_FIT_LUT_SIZE;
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

    /// Emit compact, ANSI-free, schema-bound agent JSON/NDJSON (also enabled by `LIBIMG_AGENT=1`)
    #[arg(long, global = true, default_value_t = false)]
    agent: bool,

    /// Output format: json, ndjson, or human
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
    Ndjson,
    Human,
}

#[derive(Debug, Clone, Copy)]
struct OutputMode {
    format: CliFormat,
    agent: bool,
    compact: bool,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Zero-pixel header probe (format, dimensions, capabilities, optional EXIF/ICC/XMP/previews, or `--agent` NDJSON)
    Probe {
        /// One or more image paths (sorted deterministically for multi-file and `--agent` output)
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Extract structured EXIF capture metadata
        #[arg(long, default_value_t = false)]
        exif: bool,
        /// Extract ICC profile summary (description, primaries, transfer) and CICP
        #[arg(long, default_value_t = false)]
        icc: bool,
        /// Extract XMP summary (Rating, Label, dc:subject, lr:hierarchicalSubject, crs:, hdrgm:)
        #[arg(long, default_value_t = false)]
        xmp: bool,
        /// List embedded RAW/DNG/TIFF preview byte spans
        #[arg(long, default_value_t = false)]
        previews: bool,
        /// Skip preview/proxy cull telemetry and pHash/dHash in `--agent` mode
        #[arg(long = "no-cull", default_value_t = false)]
        no_cull: bool,
        /// Include flat-patch MAD noise estimate in `--agent` cull telemetry
        #[arg(long, default_value_t = false)]
        noise: bool,
        /// Skip burst/bracket clustering in `--agent` mode (streams each line immediately)
        #[arg(long = "no-cluster", default_value_t = false)]
        no_cluster: bool,
        /// Target long edge (px) for preview selection / JPEG DCT shrink-on-load in `--agent` mode
        #[arg(long = "cull-edge", default_value_t = DEFAULT_CULL_TARGET_EDGE)]
        cull_edge: u32,
        /// Maximum pHash Hamming distance (0..=64) for burst clustering in `--agent` mode
        #[arg(long = "burst-hamming", default_value_t = DEFAULT_BURST_MAX_HAMMING)]
        burst_hamming: u32,
        /// Maximum capture-time gap (seconds) for burst clustering in `--agent` mode
        #[arg(long = "burst-gap-s", default_value_t = DEFAULT_BURST_MAX_GAP_S)]
        burst_gap_s: f64,
        /// Minimum EV span (stops) to mark a burst as an exposure bracket in `--agent` mode
        #[arg(long = "bracket-ev", default_value_t = DEFAULT_BRACKET_MIN_EV_SPAN)]
        bracket_ev: f64,
    },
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
        /// Output codec format (png, jpeg, webp, avif, jxl, qoi, pnm, tiff, exr, gif)
        #[arg(long = "out-format")]
        out_format: Option<String>,
        /// Optional path to write the multi-branch export manifest (JSON, or NDJSON with `--ndjson`)
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Emit multi-branch export manifest entries as NDJSON (one object per line)
        #[arg(long, default_value_t = false)]
        ndjson: bool,
    },
    /// Single-decode responsive `srcset` multi-branch export with deterministic JSON/NDJSON manifest
    Export {
        /// Input image path
        input: PathBuf,
        /// Destination directory for `{stem}-{width}w-{color_space}.{ext}` artifacts
        #[arg(long = "out-dir", short = 'o')]
        out_dir: Option<PathBuf>,
        /// Optional output filename stem (defaults to input stem)
        #[arg(long)]
        stem: Option<String>,
        /// Comma-separated target widths in pixels (e.g. `640,1280,2048,3840`)
        #[arg(long, value_delimiter = ',', required = true)]
        widths: Vec<u32>,
        /// Comma-separated output formats (e.g. `jxl,avif,webp,jpeg`)
        #[arg(long, value_delimiter = ',', required = true)]
        formats: Vec<String>,
        /// Comma-separated color spaces (`source,srgb,display-p3,ultrahdr,ultrahdr-p3`)
        #[arg(long = "color-spaces", value_delimiter = ',')]
        color_spaces: Vec<String>,
        /// Metadata redaction policy (`keep-all`, `web-safe`, `strip-all-except-color`)
        #[arg(long, default_value = "web-safe")]
        metadata: String,
        /// Override ICC profile embedding (`true` or `false`)
        #[arg(long = "embed-icc")]
        embed_icc: Option<bool>,
        /// Allow upscaling above the source width (default: clamp & deduplicate)
        #[arg(long = "allow-upscale", default_value_t = false)]
        allow_upscale: bool,
        /// Emit 3-channel RGB gain maps when synthesizing UltraHDR outputs (default: single-channel)
        #[arg(long = "multichannel-gain-map", default_value_t = false)]
        multichannel_gain_map: bool,
        /// Optional path to write the export manifest (JSON, or NDJSON with `--ndjson`)
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Emit export manifest entries as NDJSON (one object per line)
        #[arg(long, default_value_t = false)]
        ndjson: bool,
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
    /// Fit a pure-image 6-stage StyleProfile (TOML/JSON) and optional residual `.cube` 3D LUT from 1..=64 aligned (RAW, target) pairs
    #[command(name = "fit-style")]
    FitStyle(Box<FitStyleCliArgs>),
    /// Apply an optional StyleProfile (TOML/JSON), `.cube` LUT, editorial overrides, and geometry/crop to one RAW or decoded image
    #[command(name = "apply-style")]
    ApplyStyle(Box<ApplyStyleCliArgs>),
    /// Apply a single-pass composed radial distortion, keystone, homography, rotate, scale, auto-crop, and crop transform to one image
    Geometry(Box<GeometryCmdArgs>),
    /// Run JSON-RPC 2.0 MCP stdio server exposing probe, ops, plan, run, convert, preview, diff, fit_style, apply_style, and geometry
    Mcp,
}

#[derive(Debug, Args)]
struct FitStyleCliArgs {
    /// Aligned `(RAW, target)` exemplar pair; repeat for multi-pair fits (1..=64 pairs)
    #[arg(
        long = "pair",
        num_args = 2,
        value_names = ["RAW", "TARGET"],
        action = ArgAction::Append,
        required = true
    )]
    pairs: Vec<PathBuf>,
    /// Output StyleProfile path (`.toml` or `.json`)
    #[arg(long, short = 'o')]
    output: PathBuf,
    /// Explicit StyleProfile serialization format (inferred from `--output` extension if omitted)
    #[arg(long = "profile-format", value_enum)]
    profile_format: Option<StyleProfileFormat>,
    /// Optional output path for the SHA-256-linked Stage 4 residual 3D `.cube` LUT
    #[arg(long)]
    cube: Option<PathBuf>,
    /// Optional Stage 1 binary Adobe `.dcp` sensor profile to apply and embed
    #[arg(long)]
    dcp: Option<PathBuf>,
    /// Optional registered camera profile ID override
    #[arg(long = "camera-profile")]
    camera_profile: Option<String>,
    /// Optional human-readable profile name
    #[arg(long)]
    name: Option<String>,
    /// Residual 3D LUT axis size (17..=65)
    #[arg(long = "lut-size", default_value_t = DEFAULT_FIT_LUT_SIZE)]
    lut_size: usize,
    /// Skip fitting Stages 3, 5, and 6 (vignette, halation, clarity, sharpen, grain)
    #[arg(long = "no-spatial", default_value_t = false)]
    no_spatial: bool,
    /// Deterministic PRNG seed recorded on a fitted Stage 6 grain stage
    #[arg(long = "grain-seed", default_value_t = 0)]
    grain_seed: u32,
    /// Override default Stage 2 adaptation mode (default: scene-adaptive for 1 pair, static for 2+)
    #[arg(long, value_enum)]
    mode: Option<ApplyModeArg>,
}

#[derive(Debug, Args)]
struct ApplyStyleCliArgs {
    /// Input RAW/DNG or decoded image path
    input: PathBuf,
    /// Output image path (must be distinct from input)
    #[arg(long, short = 'o')]
    output: PathBuf,
    /// Output codec format override (inferred from `--output` extension if omitted)
    #[arg(long = "out-format")]
    out_format: Option<String>,
    /// Optional `.toml` or `.json` StyleProfile path (omit for standalone edits)
    #[arg(long)]
    profile: Option<PathBuf>,
    /// Optional explicit `.cube` 3D LUT path (overrides `profile.residual_lut_path`)
    #[arg(long)]
    cube: Option<PathBuf>,
    /// Optional Stage 1 binary `.dcp` sensor profile override (RAW/DNG inputs only)
    #[arg(long)]
    dcp: Option<PathBuf>,
    /// Optional registered camera profile ID override (RAW/DNG inputs only)
    #[arg(long = "camera-profile")]
    camera_profile: Option<String>,
    /// Override Stage 2 adaptation mode (`static`, `highlights-only`, `scene-adaptive`)
    #[arg(long, value_enum)]
    mode: Option<ApplyModeArg>,
    /// Additive exposure adjustment in stops (`[-16, 16]`)
    #[arg(long, allow_negative_numbers = true)]
    ev: Option<f32>,
    /// Additive white-balance temperature shift in Kelvin (`[-8000, 8000]`; positive warms)
    #[arg(long = "wb-temp", allow_negative_numbers = true)]
    wb_temp: Option<f32>,
    /// Additive white-balance green-magenta tint shift (`[-250, 250]`; positive shifts magenta)
    #[arg(long = "wb-tint", allow_negative_numbers = true)]
    wb_tint: Option<f32>,
    /// Stage 3a radial vignette `k2` override (`[-2, 2]`; negative darkens corners, `0` disables)
    #[arg(long, allow_negative_numbers = true)]
    vignette: Option<f32>,
    /// Stage 3b halation strength override (`[0, 2]`; `0` disables bloom & halation)
    #[arg(long, allow_negative_numbers = true)]
    halation: Option<f32>,
    /// Stage 5a edge-preserving clarity amount override (`[-1, 2]`; `0` disables)
    #[arg(long, allow_negative_numbers = true)]
    clarity: Option<f32>,
    /// Stage 5b sharpening/acutance amount override (`[-1, 3]`; `0` disables)
    #[arg(long, allow_negative_numbers = true)]
    sharpen: Option<f32>,
    /// Stage 6 deterministic film-grain strength override (`[0, 1]`; `0` disables)
    #[arg(long, allow_negative_numbers = true)]
    grain: Option<f32>,
    /// Deterministic Stage 6 film-grain PRNG seed override
    #[arg(long = "grain-seed")]
    grain_seed: Option<u32>,
    #[command(flatten)]
    geometry: GeometryCliArgs,
}

#[derive(Debug, Args)]
struct GeometryCmdArgs {
    /// Input image path
    input: PathBuf,
    /// Output image path (must be distinct from input)
    #[arg(long, short = 'o')]
    output: PathBuf,
    /// Output codec format override (inferred from `--output` extension if omitted)
    #[arg(long = "out-format")]
    out_format: Option<String>,
    #[command(flatten)]
    geometry: GeometryCliArgs,
}

#[derive(Debug, Args)]
struct GeometryCliArgs {
    /// Vertical keystone tilt correction in degrees (`[-60, 60]`)
    #[arg(long = "keystone-v", allow_negative_numbers = true)]
    keystone_v: Option<f64>,
    /// Horizontal keystone tilt correction in degrees (`[-60, 60]`)
    #[arg(long = "keystone-h", allow_negative_numbers = true)]
    keystone_h: Option<f64>,
    /// Normalized keystone focal length (`[0.25, 16]`, default `1.0`)
    #[arg(long, allow_negative_numbers = true)]
    focal: Option<f64>,
    /// Row-major 3x3 forward homography (`h00,h01,h02,h10,h11,h12,h20,h21,h22`)
    #[arg(long, allow_hyphen_values = true)]
    homography: Option<String>,
    /// Clockwise straighten/rotation angle in degrees (`[-360, 360]`)
    #[arg(long, allow_negative_numbers = true)]
    rotate: Option<f64>,
    /// Uniform zoom factor around canvas center (`[0.05, 20]`, default `1.0`)
    #[arg(long, allow_negative_numbers = true)]
    scale: Option<f64>,
    /// Brown-Conrady radial distortion coefficient `k1` (`[-2, 2]`)
    #[arg(long, allow_negative_numbers = true)]
    k1: Option<f64>,
    /// Brown-Conrady radial distortion coefficient `k2` (`[-2, 2]`)
    #[arg(long, allow_negative_numbers = true)]
    k2: Option<f64>,
    /// Normalized radial distortion center `cx,cy` in `[0, 1]` (default `0.5,0.5`)
    #[arg(long = "distortion-center", allow_hyphen_values = true)]
    distortion_center: Option<String>,
    /// Destination canvas size `WxH` in pixels before cropping
    #[arg(long = "output-size")]
    output_size: Option<String>,
    /// Automatically crop to an inscribed rectangle containing only valid source pixels
    #[arg(long = "auto-crop", default_value_t = false)]
    auto_crop: bool,
    /// Editorial crop: pixel `x,y,w,h` or normalized `norm:x,y,w,h` (mutually exclusive with `--aspect`)
    #[arg(long, allow_hyphen_values = true)]
    crop: Option<String>,
    /// Aspect-ratio crop `W:H` (e.g. `4:5`, `16:9`; mutually exclusive with `--crop`)
    #[arg(long)]
    aspect: Option<String>,
    /// Aspect-crop anchor: `ax,ay` in `[0, 1]` or `center|top|bottom|left|right|top-left|top-right|bottom-left|bottom-right`
    #[arg(long, allow_hyphen_values = true)]
    anchor: Option<String>,
    /// Aspect-crop frame-fraction offset `ox,oy` in `[-1, 1]` (requires `--aspect`)
    #[arg(long, allow_hyphen_values = true)]
    offset: Option<String>,
    /// Resampling kernel (default: `bicubic`)
    #[arg(long, value_enum)]
    filter: Option<GeometryFilterArg>,
    /// Boundary fill policy (default: `zero`)
    #[arg(long, value_enum)]
    border: Option<GeometryBorderArg>,
}

impl GeometryCliArgs {
    fn into_spec(self) -> AgentResult<GeometrySpec> {
        Ok(GeometrySpec {
            keystone_v: self.keystone_v,
            keystone_h: self.keystone_h,
            focal: self.focal,
            homography: self
                .homography
                .as_deref()
                .map(parse_homography_cli)
                .transpose()?,
            rotate_deg: self.rotate,
            scale: self.scale,
            k1: self.k1,
            k2: self.k2,
            distortion_center: self
                .distortion_center
                .as_deref()
                .map(|s| parse_pair_f64_cli(s, "distortion-center"))
                .transpose()?,
            output_size: self
                .output_size
                .as_deref()
                .map(parse_output_size_cli)
                .transpose()?,
            auto_crop: self.auto_crop,
            crop: self.crop.as_deref().map(parse_crop_cli).transpose()?,
            aspect: self.aspect,
            anchor: self.anchor.as_deref().map(parse_anchor_cli).transpose()?,
            offset: self
                .offset
                .as_deref()
                .map(|s| parse_pair_f64_cli(s, "offset"))
                .transpose()?,
            filter: self.filter,
            border: self.border,
        })
    }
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
    let mode = resolve_output_mode(&cli);
    match run_cli(cli, mode) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            emit_error(&err, mode);
            ExitCode::from(err.exit_code())
        }
    }
}

fn env_agent_enabled() -> bool {
    std::env::var("LIBIMG_AGENT").is_ok_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    })
}

fn resolve_output_mode(cli: &Cli) -> OutputMode {
    let agent = cli.agent || env_agent_enabled();
    let format = if cli.json {
        CliFormat::Json
    } else if let Some(fmt) = cli.format {
        fmt
    } else if agent {
        CliFormat::Json
    } else {
        match std::env::var("LIBIMG_FORMAT").as_deref() {
            Ok("human") => CliFormat::Human,
            Ok("ndjson") => CliFormat::Ndjson,
            _ => CliFormat::Json,
        }
    };
    let compact = agent || format == CliFormat::Ndjson || !io::stdout().is_terminal();
    OutputMode {
        format,
        agent,
        compact,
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

fn run_cli(cli: Cli, out_fmt: OutputMode) -> AgentResult<u8> {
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
        Commands::Probe {
            paths,
            exif,
            icc,
            xmp,
            previews,
            no_cull,
            noise,
            no_cluster,
            cull_edge,
            burst_hamming,
            burst_gap_s,
            bracket_ev,
        } => {
            if (out_fmt.agent && out_fmt.format != CliFormat::Human)
                || out_fmt.format == CliFormat::Ndjson
            {
                let opts = AgentProbeOptions {
                    include_icc: icc,
                    include_xmp: xmp,
                    compute_cull: !no_cull,
                    compute_noise: noise,
                    cluster: !no_cluster,
                    cull_target_edge: cull_edge,
                    burst_max_hamming: burst_hamming,
                    burst_max_gap_s: burst_gap_s,
                    bracket_min_ev_span: bracket_ev,
                    ..AgentProbeOptions::default()
                };
                let stdout = io::stdout();
                let mut handle = stdout.lock();
                let failed = stream_agent_probe_paths(&paths, &opts, &ctx, &mut handle)?;
                return Ok(if failed > 0 { 1 } else { 0 });
            }
            let opts = ProbeOptions {
                exif,
                icc,
                xmp,
                previews,
            };
            if paths.len() == 1 {
                let path = &paths[0];
                let report = probe_path_with_options(path, opts, &ctx)?;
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
            } else {
                let mut ordered = paths;
                ordered.sort_by(|a, b| {
                    a.to_string_lossy()
                        .cmp(&b.to_string_lossy())
                        .then_with(|| a.cmp(b))
                });
                let mut reports = Vec::with_capacity(ordered.len());
                for p in &ordered {
                    reports.push(probe_path_with_options(p, opts, &ctx)?);
                }
                emit_report(&reports, out_fmt, || {
                    ordered
                        .iter()
                        .zip(&reports)
                        .map(|(p, r)| {
                            format!(
                                "{}: container={}, format={:?}, dims={}x{}, est_live={} B, traps={}",
                                p.display(),
                                r.container,
                                r.format_id,
                                r.width.unwrap_or(0),
                                r.height.unwrap_or(0),
                                r.estimated_live_bytes,
                                r.streaming_traps.len(),
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                })?;
            }
            Ok(0)
        }
        Commands::Ops { kind, json_schema } => {
            if json_schema {
                let s = build_registry_json_schema(&ctx);
                let json_mode = OutputMode {
                    format: CliFormat::Json,
                    ..out_fmt
                };
                emit_report(&s, json_mode, || s.to_string())?;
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
            manifest,
            ndjson,
        } => {
            let doc = load_dag(&dag)?;
            if manifest.is_some() && doc.sinks.is_empty() && doc.srcset.is_none() {
                return Err(AgentError::invalid_input(
                    "`--manifest` requires a DAG with `sinks` or `srcset`",
                    Some("Add `sinks` or `srcset` to the DAG, or use `libimg export`.".to_owned()),
                ));
            }
            let report = run_dag_path(
                &doc,
                input.as_deref(),
                output.as_deref(),
                out_format.as_deref(),
                &ctx,
            )?;
            let want_ndjson = ndjson || out_fmt.format == CliFormat::Ndjson;
            if let Some(ref mpath) = manifest {
                let Some(ref m) = report.manifest else {
                    return Err(AgentError::invalid_input(
                        "`--manifest` requires a DAG with `sinks` or `srcset`",
                        Some(
                            "Add `sinks` or `srcset` to the DAG, or use `libimg export`."
                                .to_owned(),
                        ),
                    ));
                };
                write_manifest_file(m, mpath, want_ndjson, out_fmt.compact)?;
            }
            if want_ndjson && let Some(ref m) = report.manifest {
                let stdout = io::stdout();
                m.write_ndjson(&mut stdout.lock())?;
                return Ok(0);
            }
            emit_report(&report, out_fmt, || {
                if let Some(ref m) = report.manifest {
                    format!(
                        "ran {} ({}x{} -> {} outputs, {} bytes total, decodes={}) in {} ms",
                        report.content_hash,
                        report.input_spec.width,
                        report.input_spec.height,
                        m.outputs.len(),
                        m.total_bytes,
                        m.decode_count,
                        report.elapsed_ms,
                    )
                } else {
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
                }
            })?;
            Ok(0)
        }
        Commands::Export {
            input,
            out_dir,
            stem,
            widths,
            formats,
            color_spaces,
            metadata,
            embed_icc,
            allow_upscale,
            multichannel_gain_map,
            manifest,
            ndjson,
        } => {
            let parsed_cs = color_spaces
                .iter()
                .map(|s| ExportColorSpace::from_cli_str(s))
                .collect::<AgentResult<Vec<_>>>()?;
            let metadata_policy = DagMetadataPolicy::from_cli_str(&metadata)?;
            let spec = DagSrcsetSpec {
                from: None,
                out_dir: out_dir.map(|d| d.display().to_string()),
                stem,
                widths,
                formats,
                color_spaces: parsed_cs,
                metadata_policy,
                embed_icc,
                allow_upscale,
                multichannel_gain_map,
            };
            let result = export_srcset_path(&input, spec, &ctx)?;
            let want_ndjson = ndjson || out_fmt.format == CliFormat::Ndjson;
            if let Some(ref mpath) = manifest {
                write_manifest_file(&result, mpath, want_ndjson, out_fmt.compact)?;
            }
            if want_ndjson {
                let stdout = io::stdout();
                result.write_ndjson(&mut stdout.lock())?;
                return Ok(0);
            }
            emit_report(&result, out_fmt, || {
                format!(
                    "exported {} ({}x{} -> {} outputs, {} bytes total, decodes={})",
                    input.display(),
                    result.input_width,
                    result.input_height,
                    result.outputs.len(),
                    result.total_bytes,
                    result.decode_count,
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
        Commands::FitStyle(args) => {
            if !args.pairs.len().is_multiple_of(2) {
                return Err(AgentError::invalid_input(
                    "each `--pair` requires exactly two paths: `<RAW> <TARGET>`",
                    None,
                ));
            }
            let mut pairs = Vec::new();
            let mut iter = args.pairs.into_iter();
            while let (Some(raw), Some(target)) = (iter.next(), iter.next()) {
                pairs.push(FitStylePair { raw, target });
            }
            let req = FitStyleRequest {
                pairs,
                output: args.output,
                profile_format: args.profile_format,
                cube: args.cube,
                dcp: args.dcp,
                camera_profile: args.camera_profile,
                name: args.name,
                lut_size: args.lut_size,
                fit_spatial: !args.no_spatial,
                grain_seed: args.grain_seed,
                mode: args.mode,
            };
            let report = fit_style_paths(&req, &ctx)?;
            emit_report(&report, out_fmt, || {
                format!(
                    "fit-style ({} pair(s)) -> {} (mean_de2000={:.4}, p95={:.4}, psnr={:?}, ev={:+.3}, {} ms)",
                    report.pair_count,
                    report.profile_path,
                    report.mean_de2000,
                    report.p95_de2000,
                    report.psnr_db,
                    report.learned_ev_delta,
                    report.elapsed_ms,
                )
            })?;
            Ok(0)
        }
        Commands::ApplyStyle(args) => {
            let geometry = args.geometry.into_spec()?;
            let req = ApplyStyleRequest {
                input: args.input,
                output: args.output,
                out_format: args.out_format,
                profile: args.profile,
                cube: args.cube,
                dcp: args.dcp,
                camera_profile: args.camera_profile,
                mode: args.mode,
                overrides: StyleOverrides {
                    ev: args.ev,
                    wb_temp: args.wb_temp,
                    wb_tint: args.wb_tint,
                    vignette: args.vignette,
                    halation: args.halation,
                    clarity: args.clarity,
                    sharpen: args.sharpen,
                    grain: args.grain,
                    grain_seed: args.grain_seed,
                },
                geometry,
            };
            let report = apply_style_path(&req, &ctx)?;
            emit_report(&report, out_fmt, || {
                format!(
                    "apply-style {}x{} -> {}x{} {} ({}) -> {} ({} bytes, ev={:+.3}, {} ms)",
                    report.input_width,
                    report.input_height,
                    report.output_width,
                    report.output_height,
                    report.output_format,
                    report.output_transfer,
                    report.output_path,
                    report.output_bytes,
                    report.applied_ev_delta,
                    report.elapsed_ms,
                )
            })?;
            Ok(0)
        }
        Commands::Geometry(args) => {
            let spec = args.geometry.into_spec()?;
            let report = geometry_path(
                &args.input,
                &args.output,
                args.out_format.as_deref(),
                &spec,
                &ctx,
            )?;
            emit_report(&report, out_fmt, || {
                format!(
                    "geometry {}x{} -> {}x{} {} -> {} ({} bytes, identity_warp={}, {} ms)",
                    report.input_spec.width,
                    report.input_spec.height,
                    report.output_spec.width,
                    report.output_spec.height,
                    report.output_format,
                    report.output_path,
                    report.output_bytes,
                    report.plan.is_identity_warp,
                    report.elapsed_ms,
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

fn write_manifest_file(
    manifest: &ExportManifest,
    path: &Path,
    ndjson: bool,
    compact: bool,
) -> AgentResult<()> {
    let text = if ndjson {
        manifest.to_ndjson()?
    } else if compact {
        let mut s = serde_json::to_string(manifest)
            .map_err(|e| AgentError::internal(format!("manifest serialization failed: {e}")))?;
        s.push('\n');
        s
    } else {
        let mut s = serde_json::to_string_pretty(manifest)
            .map_err(|e| AgentError::internal(format!("manifest serialization failed: {e}")))?;
        s.push('\n');
        s
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            AgentError::io(
                format!(
                    "failed to create manifest directory `{}`: {e}",
                    parent.display()
                ),
                false,
            )
        })?;
    }
    std::fs::write(path, text.as_bytes())
        .map_err(|e| AgentError::io(format!("failed to write `{}`: {e}", path.display()), false))
}

fn emit_report<T: Serialize>(
    report: &T,
    mode: OutputMode,
    human_fn: impl FnOnce() -> String,
) -> AgentResult<()> {
    match mode.format {
        CliFormat::Json | CliFormat::Ndjson => {
            let line = if mode.compact {
                serde_json::to_string(report)
            } else {
                serde_json::to_string_pretty(report)
            }
            .map_err(|e| AgentError::internal(format!("JSON serialization failed: {e}")))?;
            println!("{line}");
        }
        CliFormat::Human => {
            println!("{}", human_fn());
        }
    }
    Ok(())
}

fn emit_error(err: &AgentError, mode: OutputMode) {
    match mode.format {
        CliFormat::Json | CliFormat::Ndjson => {
            if mode.compact {
                let line = serde_json::to_string(err).unwrap_or_else(|_| err.to_json_pretty());
                eprintln!("{line}");
            } else {
                eprintln!("{}", err.to_json_pretty());
            }
        }
        CliFormat::Human => {
            eprintln!("error [{}]: {}", err.code, err.message);
            if let Some(ref hint) = err.remediation {
                eprintln!("hint: {hint}");
            }
        }
    }
}
