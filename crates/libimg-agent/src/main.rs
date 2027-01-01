#![forbid(unsafe_code)]

mod human;
mod upgrade;

use std::env::VarError;
use std::ffi::OsString;
use std::io::{self, IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{
    ArgAction, Args, ColorChoice, CommandFactory, FromArgMatches, Parser, Subcommand,
    error::ErrorKind,
};
use human::Style;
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

pub(crate) const CLI_VERSION: &str = match option_env!("LIBIMG_BUILD_VERSION") {
    Some(v) if !v.is_empty() => v,
    _ => env!("CARGO_PKG_VERSION"),
};

const ROOT_HELP_TEMPLATE: &str = "\
{name} {version} — {about}

{usage-heading} {usage}

Inspect:
  probe, info   Zero-pixel header probe (dims, EXIF/ICC/XMP, previews, budget)
  diff          Quantitative RGBA pixel comparison between two images
  ops           List operators, codecs, camera profiles, and JSON schemas

Transform:
  convert       Convert an image between formats under ResourceBudget
  preview       Produce a bounded downscaled preview (<= 1024 px edge)
  geometry      Single-pass distortion, keystone, rotate, scale, and crop
  export        Single-decode responsive srcset export with manifest

Style:
  fit-style     Fit a 6-stage StyleProfile and optional .cube LUT from pairs
  apply-style   Apply a StyleProfile, .cube LUT, edits, and geometry

Pipeline & Agent:
  plan          Zero-pixel DAG dry-run (fusion, content hash, budget verdict)
  run           Execute a libimg.dag@v1 pipeline under ResourceBudget
  mcp           Run the JSON-RPC 2.0 MCP server over stdio

Maintenance:
  upgrade       Check, install, or roll back the img CLI

Options:
{options}

Examples:
  img info photo.dng --exif --icc --previews
  img convert hero.png hero.webp
  img export hero.png -o dist --widths 640,1280,2048 --formats webp,avif,jpeg
  img diff before.png after.png --abs-tol 1e-3
  img --agent probe shots/*.dng

Environment:
  IMG_AGENT=1, IMG_FORMAT, IMG_CONFIG, IMG_MAX_MEM, IMG_MAX_BYTES_READ,
  IMG_MAX_WIDTH, IMG_MAX_HEIGHT, IMG_TIMEOUT_MS (LIBIMG_* aliases supported),
  NO_COLOR.

Run `img <command> --help` for command-specific options.
";

#[derive(Debug, Parser)]
#[command(
    name = "img",
    version = CLI_VERSION,
    about = "Fast, deterministic, budget-enforced image CLI & MCP server",
    help_template = ROOT_HELP_TEMPLATE
)]
struct Cli {
    /// Emit structured, ANSI-free JSON output (default is human-readable text)
    #[arg(long, global = true, default_value_t = false, help_heading = "Output")]
    json: bool,

    /// Emit compact, ANSI-free NDJSON output (one JSON object per line)
    #[arg(long, global = true, default_value_t = false, help_heading = "Output")]
    ndjson: bool,

    /// Emit compact, ANSI-free, schema-bound agent JSON/NDJSON (`IMG_AGENT=1` or `LIBIMG_AGENT=1`)
    #[arg(long, global = true, default_value_t = false, help_heading = "Output")]
    agent: bool,

    /// Output format: human (default), json, or ndjson
    #[arg(
        long,
        global = true,
        value_enum,
        value_name = "FMT",
        help_heading = "Output"
    )]
    format: Option<CliFormat>,

    /// Disable ANSI color output (also honored via `NO_COLOR` and non-TTY streams)
    #[arg(
        long = "no-color",
        global = true,
        default_value_t = false,
        help_heading = "Output"
    )]
    no_color: bool,

    /// Path(s) to TOML/JSON camera, format, or bundle config files or directories
    #[arg(
        long = "config",
        global = true,
        value_name = "PATH",
        help_heading = "Budget & Config"
    )]
    configs: Vec<PathBuf>,

    /// Override ResourceBudget maximum image width
    #[arg(
        long,
        global = true,
        value_name = "PX",
        help_heading = "Budget & Config"
    )]
    max_width: Option<u32>,

    /// Override ResourceBudget maximum image height
    #[arg(
        long,
        global = true,
        value_name = "PX",
        help_heading = "Budget & Config"
    )]
    max_height: Option<u32>,

    /// Override ResourceBudget maximum live memory bytes (K/M/G suffix, e.g. 256M)
    #[arg(
        long = "max-mem",
        global = true,
        value_name = "BYTES",
        help_heading = "Budget & Config"
    )]
    max_mem: Option<String>,

    /// Override ResourceBudget maximum source read bytes (K/M/G suffix)
    #[arg(
        long,
        global = true,
        value_name = "BYTES",
        help_heading = "Budget & Config"
    )]
    max_bytes_read: Option<String>,

    /// Override ResourceBudget wall-clock timeout in milliseconds
    #[arg(
        long,
        global = true,
        value_name = "MS",
        help_heading = "Budget & Config"
    )]
    timeout_ms: Option<u64>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum CliFormat {
    Human,
    Json,
    Ndjson,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OutputMode {
    pub(crate) format: CliFormat,
    agent: bool,
    compact: bool,
    pub(crate) stdout_style: Style,
    pub(crate) stderr_style: Style,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Zero-pixel header probe (format, dimensions, capabilities, optional EXIF/ICC/XMP/previews, or `--agent` NDJSON)
    #[command(visible_alias = "info")]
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
    /// Check for updates, upgrade from GitHub Releases or git HEAD, inspect status, or roll back `img`
    Upgrade(Box<UpgradeArgs>),
}

const UPGRADE_EXAMPLES: &str = "\
Examples:
  img upgrade --check
  img upgrade --release
  img upgrade --version v0.1.202
  img upgrade --head
  img upgrade --status --json
  img upgrade --rollback
  curl -fsSL https://raw.githubusercontent.com/libimg/libimg/main/install.sh | sh";

#[derive(Debug, Clone, Default, Args)]
#[command(after_help = UPGRADE_EXAMPLES)]
pub(crate) struct UpgradeArgs {
    /// Upgrade from GitHub Releases (libimg/libimg; default when no channel is recorded)
    #[arg(long, conflicts_with = "head")]
    pub(crate) release: bool,
    /// Upgrade from source (git clone/fast-forward + cargo build --locked --release -p libimg-agent --bin img)
    #[arg(long, conflicts_with = "release")]
    pub(crate) head: bool,
    /// Install a specific release tag (e.g. v0.1.202 or 0.1.202) or "latest"
    #[arg(
        long,
        value_name = "TAG",
        conflicts_with_all = ["head", "check", "status", "rollback"]
    )]
    pub(crate) version: Option<String>,
    /// Check whether an update is available without downloading or building
    #[arg(long, conflicts_with_all = ["rollback", "status"])]
    pub(crate) check: bool,
    /// Show active binary, install receipt (install.json), LKG backup, and source dir
    #[arg(long, conflicts_with_all = ["check", "rollback"])]
    pub(crate) status: bool,
    /// Restore .img.lkg backup atomically onto the active img binary
    #[arg(long, conflicts_with_all = ["check", "status"])]
    pub(crate) rollback: bool,
    /// Preview planned upgrade or rollback actions without modifying files
    #[arg(long)]
    pub(crate) dry_run: bool,
    /// Reinstall or rebuild even when already on the target version or commit
    #[arg(long)]
    pub(crate) force: bool,
    /// Override install directory for the img binary (defaults to current executable dir or ~/.local/bin)
    #[arg(long = "dir", alias = "install-dir", value_name = "PATH")]
    pub(crate) dir: Option<PathBuf>,
    /// Override managed git checkout directory for --head (defaults to $XDG_STATE_HOME/libimg/src)
    #[arg(long = "src-dir", value_name = "PATH")]
    pub(crate) src_dir: Option<PathBuf>,
    /// Override GitHub Releases base URL (or $LIBIMG_RELEASE_BASE_URL)
    #[arg(long = "release-base-url", value_name = "URL")]
    pub(crate) release_base_url: Option<String>,
    /// Override git remote URL for --head (or $LIBIMG_GIT_URL)
    #[arg(long = "git-url", value_name = "URL")]
    pub(crate) git_url: Option<String>,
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

#[derive(Debug, Clone, Copy, Default)]
struct OutputFlags {
    json: bool,
    ndjson: bool,
    agent: bool,
    format: Option<CliFormat>,
    no_color: bool,
    is_mcp: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct OutputEnv<'a> {
    agent: Option<&'a str>,
    format: Option<(&'static str, &'a str)>,
    no_color: bool,
    term_dumb: bool,
    stdout_tty: bool,
    stderr_tty: bool,
}

fn main() -> ExitCode {
    let raw_args: Vec<OsString> = std::env::args_os().collect();
    let raw_flags = scan_raw_output_flags(&raw_args);
    let no_color_env = env_no_color();
    let term_dumb = env_term_dumb();
    let stdout_tty = io::stdout().is_terminal();
    let stderr_tty = io::stderr().is_terminal();
    let agent_env_raw = env_with_fallback("IMG_AGENT", "LIBIMG_AGENT");
    let format_env_raw = env_with_fallback("IMG_FORMAT", "LIBIMG_FORMAT");
    let agent_env_hint = agent_env_raw
        .as_ref()
        .ok()
        .and_then(Option::as_ref)
        .map(|(_, v)| v.as_str());
    let format_env_hint = format_env_raw
        .as_ref()
        .ok()
        .and_then(Option::as_ref)
        .map(|(k, v)| (*k, v.as_str()));
    let pre_env = OutputEnv {
        agent: agent_env_hint,
        format: format_env_hint,
        no_color: no_color_env,
        term_dumb,
        stdout_tty,
        stderr_tty,
    };
    let pre_mode = resolve_output_mode_from(raw_flags, pre_env).unwrap_or_else(|_| {
        fallback_output_mode(raw_flags, no_color_env, term_dumb, stdout_tty, stderr_tty)
    });
    let disable_clap_color = raw_flags.no_color
        || no_color_env
        || term_dumb
        || pre_mode.agent
        || pre_mode.format != CliFormat::Human;
    let cmd = Cli::command().color(if disable_clap_color {
        ColorChoice::Never
    } else {
        ColorChoice::Auto
    });

    let cli = match cmd
        .try_get_matches_from(&raw_args)
        .and_then(|m| Cli::from_arg_matches(&m))
    {
        Ok(c) => c,
        Err(err) => {
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) {
                let _ = err.print();
                return ExitCode::SUCCESS;
            }
            if pre_mode.format != CliFormat::Human {
                let rendered = err.render().to_string();
                let block: Vec<&str> = rendered
                    .lines()
                    .map(str::trim)
                    .skip_while(|line| line.is_empty())
                    .take_while(|line| {
                        !line.is_empty()
                            && !line.starts_with("Usage:")
                            && !line.starts_with("For more information")
                    })
                    .collect();
                let msg = match block.as_slice() {
                    [] => "invalid command-line arguments".to_owned(),
                    [head] => head.strip_prefix("error: ").unwrap_or(head).to_owned(),
                    [head, rest @ ..] => format!(
                        "{} {}",
                        head.strip_prefix("error: ").unwrap_or(head),
                        rest.join(", ")
                    ),
                };
                let agent_err = AgentError::invalid_input(
                    msg,
                    Some("Run `img --help` (or `img <command> --help`) for usage.".to_owned()),
                );
                emit_error(&agent_err, pre_mode);
            } else {
                let _ = err.print();
            }
            return ExitCode::from(3);
        }
    };

    let flags = OutputFlags {
        json: cli.json,
        ndjson: cli.ndjson,
        agent: cli.agent,
        format: cli.format,
        no_color: cli.no_color,
        is_mcp: matches!(cli.command, Commands::Mcp),
    };
    let mode = match resolve_output_mode(
        flags,
        agent_env_raw,
        format_env_raw,
        no_color_env,
        term_dumb,
        stdout_tty,
        stderr_tty,
    ) {
        Ok(m) => m,
        Err(err) => {
            let fb = fallback_output_mode(flags, no_color_env, term_dumb, stdout_tty, stderr_tty);
            emit_error(&err, fb);
            return ExitCode::from(err.exit_code());
        }
    };
    match run_cli(cli, mode) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            emit_error(&err, mode);
            ExitCode::from(err.exit_code())
        }
    }
}

fn scan_raw_output_flags(args: &[OsString]) -> OutputFlags {
    let mut flags = OutputFlags::default();
    let mut seen_subcommand = false;
    let mut iter = args.iter().skip(1).peekable();
    while let Some(arg) = iter.next() {
        let Some(s) = arg.to_str() else {
            seen_subcommand = true;
            continue;
        };
        if s == "--" {
            break;
        }
        match s {
            "--json" => flags.json = true,
            "--ndjson" => flags.ndjson = true,
            "--agent" => flags.agent = true,
            "--no-color" => flags.no_color = true,
            "--format" => {
                if let Some(val) = iter.peek().and_then(|v| v.to_str())
                    && !val.starts_with('-')
                {
                    flags.format = parse_format_value(val);
                    let _ = iter.next();
                }
            }
            "--config" | "--max-width" | "--max-height" | "--max-mem" | "--max-bytes-read"
            | "--timeout-ms" => {
                if iter
                    .peek()
                    .is_some_and(|v| !v.to_str().is_some_and(|t| t.starts_with('-')))
                {
                    let _ = iter.next();
                }
            }
            _ => {
                if let Some(val) = s.strip_prefix("--format=") {
                    flags.format = parse_format_value(val);
                } else if !s.starts_with('-') && !seen_subcommand {
                    seen_subcommand = true;
                    if s == "mcp" {
                        flags.is_mcp = true;
                    }
                }
            }
        }
    }
    flags
}

fn env_no_color() -> bool {
    std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty())
}

fn env_term_dumb() -> bool {
    std::env::var("TERM").is_ok_and(|v| v.trim().eq_ignore_ascii_case("dumb"))
}

fn parse_agent_flag(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes"
    )
}

fn parse_format_value(raw: &str) -> Option<CliFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "human" => Some(CliFormat::Human),
        "json" => Some(CliFormat::Json),
        "ndjson" => Some(CliFormat::Ndjson),
        _ => None,
    }
}

fn pick_env_fallback(
    primary_name: &'static str,
    primary: Result<String, VarError>,
    legacy_name: &'static str,
    legacy: Result<String, VarError>,
) -> AgentResult<Option<(&'static str, String)>> {
    for (name, res) in [(primary_name, primary), (legacy_name, legacy)] {
        match res {
            Ok(raw) if !raw.trim().is_empty() => return Ok(Some((name, raw))),
            Ok(_) | Err(VarError::NotPresent) => {}
            Err(VarError::NotUnicode(_)) => {
                return Err(AgentError::invalid_input(
                    format!("environment variable {name} is not valid UTF-8"),
                    None,
                ));
            }
        }
    }
    Ok(None)
}

fn env_with_fallback(
    primary: &'static str,
    legacy: &'static str,
) -> AgentResult<Option<(&'static str, String)>> {
    pick_env_fallback(
        primary,
        std::env::var(primary),
        legacy,
        std::env::var(legacy),
    )
}

fn resolve_output_mode_from(flags: OutputFlags, env: OutputEnv<'_>) -> AgentResult<OutputMode> {
    let agent = flags.agent || env.agent.is_some_and(parse_agent_flag);
    let format = if flags.is_mcp {
        CliFormat::Json
    } else if flags.ndjson {
        CliFormat::Ndjson
    } else if flags.json {
        CliFormat::Json
    } else if let Some(fmt) = flags.format {
        fmt
    } else if agent {
        CliFormat::Json
    } else if let Some((name, raw)) = env.format {
        parse_format_value(raw).ok_or_else(|| {
            AgentError::invalid_input(
                format!("invalid {name} `{raw}`"),
                Some("Use `human`, `json`, or `ndjson`.".to_owned()),
            )
        })?
    } else {
        CliFormat::Human
    };
    let compact = agent || flags.is_mcp || format == CliFormat::Ndjson || !env.stdout_tty;
    let allow_color = format == CliFormat::Human
        && !agent
        && !flags.is_mcp
        && !flags.no_color
        && !env.no_color
        && !env.term_dumb;
    Ok(OutputMode {
        format,
        agent,
        compact,
        stdout_style: Style::new(allow_color && env.stdout_tty),
        stderr_style: Style::new(allow_color && env.stderr_tty),
    })
}

fn fallback_output_mode(
    flags: OutputFlags,
    no_color: bool,
    term_dumb: bool,
    stdout_tty: bool,
    stderr_tty: bool,
) -> OutputMode {
    let env = OutputEnv {
        agent: None,
        format: None,
        no_color,
        term_dumb,
        stdout_tty,
        stderr_tty,
    };
    resolve_output_mode_from(flags, env).unwrap_or(OutputMode {
        format: CliFormat::Human,
        agent: false,
        compact: !stdout_tty,
        stdout_style: Style::new(false),
        stderr_style: Style::new(false),
    })
}

fn resolve_output_mode(
    flags: OutputFlags,
    agent_env: AgentResult<Option<(&'static str, String)>>,
    format_env: AgentResult<Option<(&'static str, String)>>,
    no_color: bool,
    term_dumb: bool,
    stdout_tty: bool,
    stderr_tty: bool,
) -> AgentResult<OutputMode> {
    let agent_pair = agent_env?;
    let format_pair = if flags.is_mcp
        || flags.ndjson
        || flags.json
        || flags.format.is_some()
        || flags.agent
        || agent_pair
            .as_ref()
            .is_some_and(|(_, v)| parse_agent_flag(v))
    {
        None
    } else {
        format_env?
    };
    resolve_output_mode_from(
        flags,
        OutputEnv {
            agent: agent_pair.as_ref().map(|(_, v)| v.as_str()),
            format: format_pair.as_ref().map(|(k, v)| (*k, v.as_str())),
            no_color,
            term_dumb,
            stdout_tty,
            stderr_tty,
        },
    )
}

fn env_u32(primary: &'static str, legacy: &'static str) -> AgentResult<Option<u32>> {
    match env_with_fallback(primary, legacy)? {
        Some((name, raw)) => {
            raw.trim().parse::<u32>().map(Some).map_err(|e| {
                AgentError::invalid_input(format!("invalid {name} `{raw}`: {e}"), None)
            })
        }
        None => Ok(None),
    }
}

fn env_u64(primary: &'static str, legacy: &'static str) -> AgentResult<Option<u64>> {
    match env_with_fallback(primary, legacy)? {
        Some((name, raw)) => {
            raw.trim().parse::<u64>().map(Some).map_err(|e| {
                AgentError::invalid_input(format!("invalid {name} `{raw}`: {e}"), None)
            })
        }
        None => Ok(None),
    }
}

fn env_byte_size(primary: &'static str, legacy: &'static str) -> AgentResult<Option<u64>> {
    match env_with_fallback(primary, legacy)? {
        Some((name, raw)) => parse_byte_size(&raw).map(Some).map_err(|e| {
            AgentError::invalid_input(
                format!("invalid {name}: {}", e.message),
                e.remediation.map(|r| r.into_string()),
            )
        }),
        None => Ok(None),
    }
}

fn input_file_len(path: &Path, mode: OutputMode) -> Option<u64> {
    if mode.format != CliFormat::Human {
        return None;
    }
    std::fs::metadata(path).ok().map(|m| m.len())
}

fn run_cli(cli: Cli, out_fmt: OutputMode) -> AgentResult<u8> {
    if let Commands::Upgrade(args) = &cli.command {
        upgrade::cmd_upgrade(args, out_fmt)?;
        return Ok(0);
    }
    let overrides = BudgetOverrides {
        max_mem: match cli.max_mem.as_deref() {
            Some(raw) => Some(parse_byte_size(raw)?),
            None => env_byte_size("IMG_MAX_MEM", "LIBIMG_MAX_MEM")?,
        },
        max_bytes_read: match cli.max_bytes_read.as_deref() {
            Some(raw) => Some(parse_byte_size(raw)?),
            None => env_byte_size("IMG_MAX_BYTES_READ", "LIBIMG_MAX_BYTES_READ")?,
        },
        max_width: match cli.max_width {
            Some(v) => Some(v),
            None => env_u32("IMG_MAX_WIDTH", "LIBIMG_MAX_WIDTH")?,
        },
        max_height: match cli.max_height {
            Some(v) => Some(v),
            None => env_u32("IMG_MAX_HEIGHT", "LIBIMG_MAX_HEIGHT")?,
        },
        timeout_ms: match cli.timeout_ms {
            Some(v) => Some(v),
            None => env_u64("IMG_TIMEOUT_MS", "LIBIMG_TIMEOUT_MS")?,
        },
    };
    let mut configs = cli.configs.clone();
    if configs.is_empty()
        && let Some((_, env_cfg)) = env_with_fallback("IMG_CONFIG", "LIBIMG_CONFIG")?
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
                    human::format_probe_single(
                        path,
                        &report,
                        opts,
                        ctx.budget(),
                        out_fmt.stdout_style,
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
                    human::format_probe_table(
                        &ordered,
                        &reports,
                        ctx.budget(),
                        out_fmt.stdout_style,
                    )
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
                human::format_ops(&report, kind.as_deref(), out_fmt.stdout_style)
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
                human::format_plan(&report, ctx.budget(), out_fmt.stdout_style)
            })?;
            Ok(if failed { 2 } else { 0 })
        }
        Commands::Run {
            dag,
            input,
            output,
            out_format,
            manifest,
        } => {
            let doc = load_dag(&dag)?;
            if manifest.is_some() && doc.sinks.is_empty() && doc.srcset.is_none() {
                return Err(AgentError::invalid_input(
                    "`--manifest` requires a DAG with `sinks` or `srcset`",
                    Some("Add `sinks` or `srcset` to the DAG, or use `img export`.".to_owned()),
                ));
            }
            let input_bytes = input
                .as_deref()
                .or_else(|| {
                    doc.source
                        .as_ref()
                        .and_then(|s| s.path.as_deref().map(Path::new))
                })
                .and_then(|p| input_file_len(p, out_fmt));
            let report = run_dag_path(
                &doc,
                input.as_deref(),
                output.as_deref(),
                out_format.as_deref(),
                &ctx,
            )?;
            let want_ndjson = out_fmt.format == CliFormat::Ndjson;
            if let Some(ref mpath) = manifest {
                let Some(ref m) = report.manifest else {
                    return Err(AgentError::invalid_input(
                        "`--manifest` requires a DAG with `sinks` or `srcset`",
                        Some("Add `sinks` or `srcset` to the DAG, or use `img export`.".to_owned()),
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
                human::format_run(
                    &dag,
                    input_bytes,
                    &report,
                    manifest.as_deref(),
                    out_fmt.stdout_style,
                )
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
            let input_bytes = input_file_len(&input, out_fmt);
            let started = Instant::now();
            let result = export_srcset_path(&input, spec, &ctx)?;
            let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let want_ndjson = out_fmt.format == CliFormat::Ndjson;
            if let Some(ref mpath) = manifest {
                write_manifest_file(&result, mpath, want_ndjson, out_fmt.compact)?;
            }
            if want_ndjson {
                let stdout = io::stdout();
                result.write_ndjson(&mut stdout.lock())?;
                return Ok(0);
            }
            emit_report(&result, out_fmt, || {
                human::format_export(
                    &input,
                    input_bytes,
                    &result,
                    manifest.as_deref(),
                    elapsed_ms,
                    out_fmt.stdout_style,
                )
            })?;
            Ok(0)
        }
        Commands::Convert {
            input,
            output,
            out_format,
        } => {
            let input_bytes = input_file_len(&input, out_fmt);
            let report = convert_path(&input, &output, out_format.as_deref(), &ctx)?;
            emit_report(&report, out_fmt, || {
                human::format_convert(&input, input_bytes, &report, out_fmt.stdout_style)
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
            let input_bytes = input_file_len(&input, out_fmt);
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
                human::format_preview(&input, input_bytes, &report, out_fmt.stdout_style)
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
                human::format_diff(&left, &right, &report, out_fmt.stdout_style)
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
                human::format_fit_style(&report, out_fmt.stdout_style)
            })?;
            Ok(0)
        }
        Commands::ApplyStyle(args) => {
            let geometry = args.geometry.into_spec()?;
            let input_bytes = input_file_len(&args.input, out_fmt);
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
                human::format_apply_style(&req.input, input_bytes, &report, out_fmt.stdout_style)
            })?;
            Ok(0)
        }
        Commands::Geometry(args) => {
            let spec = args.geometry.into_spec()?;
            let input_bytes = input_file_len(&args.input, out_fmt);
            let report = geometry_path(
                &args.input,
                &args.output,
                args.out_format.as_deref(),
                &spec,
                &ctx,
            )?;
            emit_report(&report, out_fmt, || {
                human::format_geometry(&args.input, input_bytes, &report, out_fmt.stdout_style)
            })?;
            Ok(0)
        }
        Commands::Mcp => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            run_mcp_stdio(&ctx, stdin.lock(), stdout.lock())?;
            Ok(0)
        }
        Commands::Upgrade(_) => unreachable!("dispatched before loading AgentContext"),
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

pub(crate) fn emit_report<T: Serialize>(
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
            eprintln!("{}", human::format_error(err, mode.stderr_style));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_help_lists_every_subcommand_and_info_alias() {
        let mut cmd = Cli::command().color(ColorChoice::Never);
        let help = cmd.render_help().to_string();
        assert!(help.starts_with("img "), "unexpected help header: {help}");
        assert!(!help.contains('\x1b'));
        for heading in [
            "Inspect:",
            "Transform:",
            "Style:",
            "Pipeline & Agent:",
            "Maintenance:",
            "Options:",
            "Examples:",
            "Environment:",
        ] {
            assert!(help.contains(heading), "missing heading {heading}:\n{help}");
        }
        for sub in cmd.get_subcommands() {
            if sub.is_hide_set() || sub.get_name() == "help" {
                continue;
            }
            assert!(
                help.contains(&format!("  {}", sub.get_name())),
                "grouped help omitted subcommand `{}`:\n{help}",
                sub.get_name()
            );
        }
        assert!(help.contains("probe, info"));
        assert!(help.contains("--no-color"));
        assert!(help.contains("--ndjson"));
        assert!(help.contains("--agent"));
        cmd.debug_assert();
    }

    #[test]
    fn output_mode_defaults_to_human_and_gates_color_per_stream() {
        let tty = OutputEnv {
            stdout_tty: true,
            stderr_tty: true,
            ..OutputEnv::default()
        };
        let def = resolve_output_mode_from(OutputFlags::default(), tty).expect("default");
        assert_eq!(def.format, CliFormat::Human);
        assert!(!def.agent);
        assert!(!def.compact);
        assert_eq!(def.stdout_style, Style::new(true));
        assert_eq!(def.stderr_style, Style::new(true));

        // Piped stdout keeps stderr color when stderr is a TTY.
        let piped_out = resolve_output_mode_from(
            OutputFlags::default(),
            OutputEnv {
                stdout_tty: false,
                stderr_tty: true,
                ..OutputEnv::default()
            },
        )
        .expect("piped");
        assert_eq!(piped_out.stdout_style, Style::new(false));
        assert_eq!(piped_out.stderr_style, Style::new(true));
        assert!(piped_out.compact);

        // --no-color, NO_COLOR, and TERM=dumb each disable ANSI on TTY.
        for (flags, env) in [
            (
                OutputFlags {
                    no_color: true,
                    ..OutputFlags::default()
                },
                tty,
            ),
            (
                OutputFlags::default(),
                OutputEnv {
                    no_color: true,
                    ..tty
                },
            ),
            (
                OutputFlags::default(),
                OutputEnv {
                    term_dumb: true,
                    ..tty
                },
            ),
        ] {
            let m = resolve_output_mode_from(flags, env).expect("no color");
            assert_eq!(m.stdout_style, Style::new(false));
            assert_eq!(m.stderr_style, Style::new(false));
        }

        // Agent mode forces compact ANSI-free JSON; --format human overrides format
        // while staying ANSI-free when agent is active.
        let agent_env = OutputEnv {
            agent: Some("1"),
            ..tty
        };
        let ag = resolve_output_mode_from(OutputFlags::default(), agent_env).expect("agent");
        assert_eq!(ag.format, CliFormat::Json);
        assert!(ag.agent && ag.compact);
        assert_eq!(ag.stdout_style, Style::new(false));
        assert_eq!(ag.stderr_style, Style::new(false));

        let ag_human = resolve_output_mode_from(
            OutputFlags {
                format: Some(CliFormat::Human),
                ..OutputFlags::default()
            },
            agent_env,
        )
        .expect("agent human override");
        assert_eq!(ag_human.format, CliFormat::Human);
        assert_eq!(ag_human.stdout_style, Style::new(false));

        // --ndjson overrides --json; MCP always stays compact ANSI-free JSON.
        let nd = resolve_output_mode_from(
            OutputFlags {
                json: true,
                ndjson: true,
                ..OutputFlags::default()
            },
            tty,
        )
        .expect("ndjson");
        assert_eq!(nd.format, CliFormat::Ndjson);
        assert!(nd.compact);

        let mcp = resolve_output_mode_from(
            OutputFlags {
                is_mcp: true,
                format: Some(CliFormat::Human),
                ..OutputFlags::default()
            },
            tty,
        )
        .expect("mcp");
        assert_eq!(mcp.format, CliFormat::Json);
        assert!(mcp.compact);
        assert_eq!(mcp.stderr_style, Style::new(false));

        // Invalid IMG_FORMAT is rejected with the variable name.
        let bad = resolve_output_mode_from(
            OutputFlags::default(),
            OutputEnv {
                format: Some(("IMG_FORMAT", "yaml")),
                ..tty
            },
        )
        .expect_err("invalid format");
        assert_eq!(bad.code.as_ref(), "INVALID_INPUT");
        assert!(bad.message.contains("IMG_FORMAT"));
    }

    #[test]
    fn env_fallback_prefers_non_empty_img_and_handles_explicit_zero() {
        let picked = pick_env_fallback(
            "IMG_AGENT",
            Ok("0".to_owned()),
            "LIBIMG_AGENT",
            Ok("1".to_owned()),
        )
        .expect("pick");
        assert_eq!(picked, Some(("IMG_AGENT", "0".to_owned())));
        assert!(!parse_agent_flag("0"));

        let fallback = pick_env_fallback(
            "IMG_MAX_WIDTH",
            Ok("   ".to_owned()),
            "LIBIMG_MAX_WIDTH",
            Ok("64".to_owned()),
        )
        .expect("fallback");
        assert_eq!(fallback, Some(("LIBIMG_MAX_WIDTH", "64".to_owned())));
    }

    #[test]
    fn scan_raw_output_flags_skips_global_option_values_and_detects_mcp() {
        let scan = |items: &[&str]| {
            let args: Vec<OsString> = items.iter().map(OsString::from).collect();
            scan_raw_output_flags(&args)
        };
        assert!(scan(&["img", "--config", "cfg.toml", "mcp", "--bogus"]).is_mcp);
        assert!(scan(&["img", "--max-mem", "256M", "--timeout-ms", "500", "mcp"]).is_mcp);
        assert!(!scan(&["img", "--config", "mcp", "probe", "--bogus"]).is_mcp);
        assert!(!scan(&["img", "help", "mcp"]).is_mcp);
        assert!(!scan(&["img", "--", "mcp"]).is_mcp);
        let missing_cfg_val = scan(&["img", "--config", "--json", "probe"]);
        assert!(missing_cfg_val.json && !missing_cfg_val.is_mcp);
    }
}
