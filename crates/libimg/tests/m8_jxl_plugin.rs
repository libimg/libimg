#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

//! Offline integration tests for the M8 standalone Tier-2 JPEG XL `LIPC` v1 plugin
//! (`plugins/libimg-plugin-jxl`) and the non-`wasm32` `libimg::plugin` JXL bridge helpers.
//!
//! All tests run 100% offline without requiring system `djxl` or `cjxl` binaries.

use std::collections::hash_map::RandomState;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use libimg::codec::PREFLIGHT_HEADER_WINDOW;
use libimg::core::{CodecInfo, CodecOrigin, FormatProbe, SeekTier};
use libimg::plugin::{
    JXL_CODEC_ID, JXL_CODESTREAM_MAGIC, JXL_CONTAINER_MAGIC, JXL_DEFAULT_PRIORITY,
    JxlPluginOptions, PLUGIN_IPC_HEADER_LEN, PLUGIN_IPC_MAGIC, PLUGIN_IPC_VERSION, is_jxl_magic,
    jxl_codestream_probe, jxl_container_probe, jxl_plugin_manifest, jxl_subprocess_plugin,
    register_jxl_plugin, validate_spdx_expression,
};
use libimg::{
    CodecPlugin, ContainerKind, DecodeCapabilities, ImgContext, ImgError, PluginLimits,
    ResourceBudget, SubprocessCodecPlugin,
};
use libimg_test::fuzz::{assert_rejected_safely, build_b1_to_b10_bombs, strict_fuzz_budget};

const OP_PROBE: u8 = 1;
const OP_PREFLIGHT: u8 = 2;

const STATUS_OK: u8 = 0;
const STATUS_ERR_MALFORMED: u8 = 1;
const STATUS_ERR_UNSUPPORTED: u8 = 2;
const STATUS_ERR_BUDGET_EXCEEDED: u8 = 3;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn new(label: &str) -> Self {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for attempt in 0..64u32 {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0u128, |d| d.as_nanos());
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u32(pid);
            hasher.write_u64(seq);
            hasher.write_u32(attempt);
            hasher.write_u128(nanos);
            let path = base.join(format!(
                "libimg-m8-jxl-{label}-{pid}-{:016x}",
                hasher.finish()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self { path },
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("create temp dir {}: {err}", path.display()),
            }
        }
        panic!("failed to allocate unique test temp dir for {label}");
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn ensure_jxl_plugin_bin() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let exe = std::env::current_exe().expect("current_exe");
        let profile_dir = exe
            .ancestors()
            .skip(1)
            .find(|dir| {
                matches!(
                    dir.file_name().and_then(|s| s.to_str()),
                    Some("deps" | "build")
                )
            })
            .and_then(Path::parent)
            .expect("cargo profile dir");
        let target_dir = profile_dir
            .parent()
            .expect("cargo target dir")
            .join("plugin-jxl-target");
        let manifest = workspace_root().join("plugins/libimg-plugin-jxl/Cargo.toml");
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let out = Command::new(cargo)
            .args(["build", "--offline", "--locked", "--manifest-path"])
            .arg(&manifest)
            .arg("--target-dir")
            .arg(&target_dir)
            .output()
            .expect("spawn cargo build for libimg-plugin-jxl");
        assert!(
            out.status.success(),
            "building libimg-plugin-jxl failed ({}):\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let bin_name = if cfg!(target_os = "windows") {
            "libimg-plugin-jxl.exe"
        } else {
            "libimg-plugin-jxl"
        };
        let bin = target_dir.join("debug").join(bin_name);
        assert!(bin.is_file(), "missing plugin binary at {}", bin.display());
        bin
    })
}

struct LsbBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl LsbBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn write_bits(&mut self, value: u32, count: u8) {
        for i in 0..count {
            let byte_idx = self.bit_pos / 8;
            let bit_idx = self.bit_pos % 8;
            if byte_idx == self.bytes.len() {
                self.bytes.push(0);
            }
            if ((value >> i) & 1) != 0 {
                self.bytes[byte_idx] |= 1 << bit_idx;
            }
            self.bit_pos += 1;
        }
    }

    fn write_jxl_dim(&mut self, dim: u32) {
        assert!(
            (1..=(1 << 30)).contains(&dim),
            "dim out of JXL SizeHeader range"
        );
        let v = dim - 1;
        let (sel, bits) = if v < (1 << 9) {
            (0, 9)
        } else if v < (1 << 13) {
            (1, 13)
        } else if v < (1 << 18) {
            (2, 18)
        } else {
            (3, 30)
        };
        self.write_bits(sel, 2);
        self.write_bits(v, bits);
    }

    fn finish_codestream(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 + self.bytes.len());
        out.extend_from_slice(&JXL_CODESTREAM_MAGIC);
        out.extend_from_slice(&self.bytes);
        out
    }
}

fn jxl_header_div8(width: u32, height: u32, ratio: u32) -> Vec<u8> {
    assert!((8..=256).contains(&height) && height.is_multiple_of(8));
    let mut bw = LsbBitWriter::new();
    bw.write_bits(1, 1);
    bw.write_bits(height / 8 - 1, 5);
    bw.write_bits(ratio, 3);
    if ratio == 0 {
        assert!((8..=256).contains(&width) && width.is_multiple_of(8));
        bw.write_bits(width / 8 - 1, 5);
    }
    bw.finish_codestream()
}

fn jxl_header_exact(width: u32, height: u32) -> Vec<u8> {
    let mut bw = LsbBitWriter::new();
    bw.write_bits(0, 1);
    bw.write_jxl_dim(height);
    bw.write_bits(0, 3);
    bw.write_jxl_dim(width);
    bw.finish_codestream()
}

fn jxl_header_ratio(height: u32, ratio: u32) -> Vec<u8> {
    assert!((1..=7).contains(&ratio));
    let mut bw = LsbBitWriter::new();
    bw.write_bits(0, 1);
    bw.write_jxl_dim(height);
    bw.write_bits(ratio, 3);
    bw.finish_codestream()
}

fn make_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = u32::try_from(8 + payload.len()).expect("box fits u32");
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn make_large_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (16 + payload.len()) as u64;
    let mut out = Vec::with_capacity(16 + payload.len());
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

fn make_eof_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn jxl_ftyp_box() -> Vec<u8> {
    make_box(b"ftyp", b"jxl \0\0\0\0jxl ")
}

fn jxl_container(boxes: &[Vec<u8>]) -> Vec<u8> {
    let mut out = JXL_CONTAINER_MAGIC.to_vec();
    out.extend_from_slice(&jxl_ftyp_box());
    for b in boxes {
        out.extend_from_slice(b);
    }
    out
}

fn make_jxlp(index: u32, is_last: bool, chunk: &[u8]) -> Vec<u8> {
    let raw = if is_last { index | 0x8000_0000 } else { index };
    let mut payload = Vec::with_capacity(4 + chunk.len());
    payload.extend_from_slice(&raw.to_be_bytes());
    payload.extend_from_slice(chunk);
    make_box(b"jxlp", &payload)
}

fn encode_wire_budget(
    budget: &ResourceBudget,
    max_response_bytes: u64,
    max_wall_ms: u64,
) -> [u8; 52] {
    let mut out = [0u8; 52];
    out[0..4].copy_from_slice(&budget.max_width.to_le_bytes());
    out[4..8].copy_from_slice(&budget.max_height.to_le_bytes());
    out[8..16].copy_from_slice(&budget.max_pixels.to_le_bytes());
    out[16..24].copy_from_slice(&max_response_bytes.to_le_bytes());
    out[24..32].copy_from_slice(&budget.max_metadata_bytes.to_le_bytes());
    out[32..36].copy_from_slice(&budget.max_frames.to_le_bytes());
    out[36..40].copy_from_slice(&budget.max_scans.to_le_bytes());
    out[40..44].copy_from_slice(&budget.max_decompressed_ratio.to_le_bytes());
    out[44..52].copy_from_slice(&max_wall_ms.to_le_bytes());
    out
}

fn build_lipc_frame(opcode: u8, parts: &[&[u8]]) -> Vec<u8> {
    let len: usize = parts.iter().map(|p| p.len()).sum();
    let mut frame = Vec::with_capacity(PLUGIN_IPC_HEADER_LEN + len);
    frame.extend_from_slice(&PLUGIN_IPC_MAGIC);
    frame.extend_from_slice(&PLUGIN_IPC_VERSION.to_le_bytes());
    frame.push(opcode);
    frame.push(0);
    frame.extend_from_slice(&(u32::try_from(len).expect("frame len")).to_le_bytes());
    for part in parts {
        frame.extend_from_slice(part);
    }
    frame
}

fn run_raw_lipc(
    args: &[&str],
    envs: &[(&str, &Path)],
    env_remove: &[&str],
    request: &[u8],
) -> (u8, Vec<u8>) {
    let mut cmd = Command::new(ensure_jxl_plugin_bin());
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for key in env_remove {
        cmd.env_remove(key);
    }
    for (key, val) in envs {
        cmd.env(key, val);
    }
    let mut child = cmd.spawn().expect("spawn libimg-plugin-jxl");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        if let Err(err) = stdin.write_all(request) {
            assert_eq!(
                err.kind(),
                std::io::ErrorKind::BrokenPipe,
                "write stdin: {err}"
            );
        }
    }
    let out = child.wait_with_output().expect("wait libimg-plugin-jxl");
    assert!(
        out.status.success(),
        "plugin exited non-zero ({}): stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stdout.len() >= PLUGIN_IPC_HEADER_LEN,
        "short LIPC response: {} bytes",
        out.stdout.len()
    );
    assert_eq!(&out.stdout[0..4], &PLUGIN_IPC_MAGIC);
    assert_eq!(
        u16::from_le_bytes([out.stdout[4], out.stdout[5]]),
        PLUGIN_IPC_VERSION
    );
    assert_eq!(out.stdout[7], 0, "response flags must be 0");
    let status = out.stdout[6];
    let payload_len =
        u32::from_le_bytes([out.stdout[8], out.stdout[9], out.stdout[10], out.stdout[11]]) as usize;
    assert_eq!(
        out.stdout.len(),
        PLUGIN_IPC_HEADER_LEN + payload_len,
        "no trailing bytes allowed after LIPC response frame"
    );
    (status, out.stdout[PLUGIN_IPC_HEADER_LEN..].to_vec())
}

fn test_budget() -> ResourceBudget {
    let mut b = ResourceBudget::strict();
    b.max_wall_ms = 10_000;
    b
}

#[test]
fn host_bridge_manifest_probes_and_validation() {
    assert_eq!(JXL_CODEC_ID, "jxl");
    assert_eq!(JXL_CODESTREAM_MAGIC, [0xFF, 0x0A]);
    assert_eq!(
        JXL_CONTAINER_MAGIC,
        [
            0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A
        ]
    );
    assert_eq!(JXL_DEFAULT_PRIORITY, 70);

    assert!(is_jxl_magic(&[0xFF, 0x0A]));
    assert!(is_jxl_magic(&[0xFF, 0x0A, 0x01, 0x02]));
    assert!(is_jxl_magic(&JXL_CONTAINER_MAGIC));
    assert!(!is_jxl_magic(&[]));
    assert!(!is_jxl_magic(&[0xFF]));
    assert!(!is_jxl_magic(&JXL_CONTAINER_MAGIC[..11]));
    assert!(!is_jxl_magic(&[0xFF, 0xD8, 0xFF, 0xE0]));
    assert!(!is_jxl_magic(b"\x89PNG\r\n\x1a\n"));
    assert!(!is_jxl_magic(b"\x00\x00\x00\x14ftypavif\0\0\0\0avif"));

    let cs_probe = jxl_codestream_probe();
    let box_probe = jxl_container_probe();
    cs_probe.validate().expect("valid codestream probe");
    box_probe.validate().expect("valid container probe");
    assert!(cs_probe.matches(&[0xFF, 0x0A, 0x00]));
    assert!(!cs_probe.matches(&JXL_CONTAINER_MAGIC));
    assert!(box_probe.matches(&JXL_CONTAINER_MAGIC));
    assert!(!box_probe.matches(&[0xFF, 0x0A, 0x00]));

    let tmp = TestTempDir::new("manifest");
    let fake_exe = tmp.path().join("does-not-exist-plugin");
    let default_opts = JxlPluginOptions::default();
    let manifest = jxl_plugin_manifest(&fake_exe, &default_opts).expect("default manifest");
    assert_eq!(manifest.id, "jxl");
    assert_eq!(manifest.license, "MIT OR Apache-2.0");
    validate_spdx_expression(&manifest.license).expect("valid SPDX");
    assert_eq!(manifest.priority, 70);
    assert!(manifest.args.is_empty());
    assert!(manifest.can_decode && manifest.can_encode);
    assert_eq!(
        manifest.capabilities.seek_tier,
        SeekTier::TierCMinusMultiPass
    );
    assert_eq!(manifest.capabilities.max_bit_depth, 32);

    let custom_opts = JxlPluginOptions {
        djxl: Some(PathBuf::from("/opt/jxl/bin/djxl")),
        cjxl: Some(PathBuf::from("/opt/jxl/bin/cjxl")),
        container: true,
        priority: 95,
        can_decode: true,
        can_encode: false,
    };
    let custom = jxl_plugin_manifest(&fake_exe, &custom_opts).expect("custom manifest");
    assert_eq!(
        custom.args,
        vec![
            "--djxl=/opt/jxl/bin/djxl",
            "--cjxl=/opt/jxl/bin/cjxl",
            "--container",
        ]
    );
    assert_eq!(custom.priority, 95);
    assert!(custom.can_decode && !custom.can_encode);

    // Invalid manifest / option inputs.
    assert!(jxl_plugin_manifest("", &default_opts).is_err());
    assert!(
        jxl_plugin_manifest(
            &fake_exe,
            &JxlPluginOptions {
                djxl: Some(PathBuf::new()),
                ..JxlPluginOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        jxl_plugin_manifest(
            &fake_exe,
            &JxlPluginOptions {
                cjxl: Some(PathBuf::from("/bin/cjxl\0bad")),
                ..JxlPluginOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        jxl_plugin_manifest(
            &fake_exe,
            &JxlPluginOptions {
                can_decode: false,
                can_encode: false,
                ..JxlPluginOptions::default()
            }
        )
        .is_err()
    );
    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let bad_utf8 = PathBuf::from(OsString::from_vec(vec![b'/', 0xFF, b'x']));
        assert!(
            jxl_plugin_manifest(
                &fake_exe,
                &JxlPluginOptions {
                    djxl: Some(bad_utf8),
                    ..JxlPluginOptions::default()
                }
            )
            .is_err()
        );
    }

    // `with_extra_probes` boundary checks.
    let budget = test_budget();
    let limits = PluginLimits::from_budget(&budget).expect("limits");
    let base = SubprocessCodecPlugin::new(manifest, limits).expect("base plugin");
    assert!(base.extra_probes().is_empty());

    let at_edge = FormatProbe::new(
        "jxl",
        "image/jxl",
        vec!["jxl".to_owned()],
        (PREFLIGHT_HEADER_WINDOW - 4) as u64,
        b"EDGE".to_vec(),
        None,
    )
    .expect("edge probe");
    let with_edge = base
        .clone()
        .with_extra_probes([at_edge])
        .expect("fits window");
    assert_eq!(with_edge.extra_probes().len(), 1);

    let past_edge = FormatProbe::new(
        "jxl",
        "image/jxl",
        vec!["jxl".to_owned()],
        (PREFLIGHT_HEADER_WINDOW - 3) as u64,
        b"OVER".to_vec(),
        None,
    )
    .expect("past edge probe");
    assert!(matches!(
        base.clone().with_extra_probes([past_edge]),
        Err(ImgError::MalformedContainer { .. })
    ));

    let overflow_probe = FormatProbe::new(
        "jxl",
        "image/jxl",
        vec!["jxl".to_owned()],
        u64::MAX - 1,
        b"OVER".to_vec(),
        None,
    )
    .expect("overflow probe");
    assert!(base.clone().with_extra_probes([overflow_probe]).is_err());

    let invalid_probe = FormatProbe {
        format_id: "jxl".to_owned(),
        mime_type: "image/jxl".to_owned(),
        extensions: vec!["jxl".to_owned()],
        magic_offset: 0,
        magic_bytes: Vec::new(),
        magic_mask: None,
    };
    assert!(base.with_extra_probes([invalid_probe]).is_err());

    // In-process dual-magic probe does not spawn `fake_exe`; duplicate & unregister lifecycle.
    let mut ctx = ImgContext::new(budget).expect("ctx");
    #[cfg(feature = "jxl")]
    assert_eq!(
        ctx.unregister_codec(JXL_CODEC_ID).map(|i| i.origin),
        Some(CodecOrigin::Builtin)
    );
    ctx.codecs_mut()
        .register(CodecInfo {
            id: JXL_CODEC_ID.to_owned(),
            display_name: "JPEG XL (probe-only)".to_owned(),
            probe: jxl_codestream_probe(),
            capabilities: DecodeCapabilities::default(),
            origin: CodecOrigin::DataConfig,
            can_decode: false,
            can_encode: false,
            priority: 70,
        })
        .expect("register probe-only descriptor");
    assert!(register_jxl_plugin(&mut ctx, &fake_exe, limits, &default_opts).is_err());
    assert!(ctx.unregister_codec(JXL_CODEC_ID).is_some());

    let plugin =
        register_jxl_plugin(&mut ctx, &fake_exe, limits, &default_opts).expect("register jxl");
    assert_eq!(plugin.extra_probes(), &[jxl_container_probe()]);
    assert!(plugin.probe(&[0xFF, 0x0A, 0x00, 0x00]));
    assert!(plugin.probe(&JXL_CONTAINER_MAGIC));
    assert!(!plugin.probe(&[0xFF, 0xD8, 0xFF]));
    assert!(register_jxl_plugin(&mut ctx, &fake_exe, limits, &default_opts).is_err());
    assert!(ctx.unregister_codec(JXL_CODEC_ID).is_some());
}

#[test]
fn native_probe_and_preflight_bare_size_headers() {
    let tmp = TestTempDir::new("bare");
    let opts = JxlPluginOptions {
        djxl: Some(tmp.path().join("missing-djxl")),
        cjxl: Some(tmp.path().join("missing-cjxl")),
        ..JxlPluginOptions::default()
    };
    let mut budget = test_budget();
    budget.max_width = 400_000;
    budget.max_height = 16_384;
    budget.max_pixels = 64 * 1024 * 1024;
    budget.max_live_bytes = 256 * 1024 * 1024;
    budget.max_total_bytes = 256 * 1024 * 1024;
    let limits = PluginLimits::from_budget(&budget).expect("limits");
    let mut ctx = ImgContext::new(budget.clone()).expect("ctx");
    let plugin =
        register_jxl_plugin(&mut ctx, ensure_jxl_plugin_bin(), limits, &opts).expect("register");

    // OP_PROBE over IPC.
    assert!(
        plugin
            .probe_ipc(&[0xFF, 0x0A], &budget)
            .expect("probe bare")
    );
    assert!(
        plugin
            .probe_ipc(&JXL_CONTAINER_MAGIC, &budget)
            .expect("probe box")
    );
    for neg in [
        &[][..],
        &[0xFF][..],
        &JXL_CONTAINER_MAGIC[..11],
        &[0xFF, 0xD8, 0xFF, 0xE0][..],
        &b"\x89PNG\r\n\x1a\n"[..],
        &b"\x00\x00\x00\x14ftypavif\0\0\0\0avif"[..],
    ] {
        assert!(!plugin.probe_ipc(neg, &budget).expect("probe neg"));
    }

    // All SizeHeader branches: div8, all 4 u32 bit-width selectors (9/13/18/30), all 7 ratios.
    let cases = [
        (jxl_header_div8(8, 8, 0), 8, 8),
        (jxl_header_div8(256, 256, 0), 256, 256),
        (jxl_header_div8(16, 24, 0), 16, 24),
        (jxl_header_div8(0, 16, 1), 16, 16),
        (jxl_header_exact(1, 1), 1, 1),
        (jxl_header_exact(512, 512), 512, 512),
        (jxl_header_exact(513, 1000), 513, 1000),
        (jxl_header_exact(8192, 4096), 8192, 4096),
        (jxl_header_exact(10_000, 3), 10_000, 3),
        (jxl_header_exact(300_000, 1), 300_000, 1),
        (jxl_header_ratio(90, 1), 90, 90),
        (jxl_header_ratio(90, 2), 108, 90),
        (jxl_header_ratio(90, 3), 120, 90),
        (jxl_header_ratio(90, 4), 135, 90),
        (jxl_header_ratio(90, 5), 160, 90),
        (jxl_header_ratio(100, 6), 125, 100),
        (jxl_header_ratio(90, 7), 180, 90),
    ];
    for (bytes, exp_w, exp_h) in cases {
        let rep = ctx.probe(&bytes).expect("ctx.probe bare jxl");
        assert_eq!(rep.container, ContainerKind::Jxl);
        assert_eq!((rep.width, rep.height), (Some(exp_w), Some(exp_h)));
        assert_eq!(
            rep.estimated_live_bytes,
            u64::from(exp_w) * u64::from(exp_h) * 4
        );
        assert_eq!(rep.frames, 1);
        assert_eq!(rep.metadata_bytes, 0);
        assert!(!rep.has_gain_map);
    }

    // 300_000x1 is rejected under strict budget.
    let strict = test_budget();
    assert!(matches!(
        plugin.preflight(&jxl_header_exact(300_000, 1), &strict),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Truncated bare SizeHeaders.
    let wide = jxl_header_exact(300_000, 1);
    for trunc in [
        &[0xFF, 0x0A][..],
        &[0xFF, 0x0A, 0x01][..],
        &wide[..wide.len() - 1],
    ] {
        assert!(matches!(
            plugin.preflight(trunc, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
    }
}

#[test]
fn native_preflight_isobmff_containers_jxlc_and_jxlp() {
    let tmp = TestTempDir::new("boxes");
    let opts = JxlPluginOptions {
        djxl: Some(tmp.path().join("missing-djxl")),
        cjxl: Some(tmp.path().join("missing-cjxl")),
        ..JxlPluginOptions::default()
    };
    let budget = test_budget();
    let limits = PluginLimits::from_budget(&budget).expect("limits");
    let mut ctx = ImgContext::new(budget.clone()).expect("ctx");
    let plugin =
        register_jxl_plugin(&mut ctx, ensure_jxl_plugin_bin(), limits, &opts).expect("register");

    let cs = jxl_header_exact(640, 480);

    // Standard 32-bit jxlc, 64-bit extended-size jxlc, and EOF-extending (size32=0) jxlc.
    for container in [
        jxl_container(&[make_box(b"jxll", &[5]), make_box(b"jxlc", &cs)]),
        jxl_container(&[make_large_box(b"jxlc", &cs)]),
        jxl_container(&[make_eof_box(b"jxlc", &cs)]),
    ] {
        let rep = ctx.probe(&container).expect("probe jxlc variant");
        assert_eq!(rep.container, ContainerKind::Jxl);
        assert_eq!((rep.width, rep.height), (Some(640), Some(480)));
        assert_eq!(rep.estimated_live_bytes, 640 * 480 * 4);
    }

    // Sequential jxlp (full header + tail) and split-signature jxlp ([0xFF] | [0x0A, ...]).
    let jxlp_two = jxl_container(&[
        make_jxlp(0, false, &cs),
        make_jxlp(1, true, &[0xAA, 0xBB, 0xCC]),
    ]);
    let rep = ctx.probe(&jxlp_two).expect("probe jxlp two-part");
    assert_eq!((rep.width, rep.height), (Some(640), Some(480)));

    let jxlp_split_sig = jxl_container(&[
        make_jxlp(0, false, &cs[..1]),
        make_jxlp(1, false, &cs[1..3]),
        make_jxlp(2, true, &cs[3..]),
    ]);
    let rep = ctx.probe(&jxlp_split_sig).expect("probe split-sig jxlp");
    assert_eq!((rep.width, rep.height), (Some(640), Some(480)));

    // Byte-by-byte jxlp reassembly directly through plugin.preflight.
    let byte_parts: Vec<Vec<u8>> = cs
        .iter()
        .enumerate()
        .map(|(i, &b)| make_jxlp(i as u32, i + 1 == cs.len(), &[b]))
        .collect();
    let rep = plugin
        .preflight(&jxl_container(&byte_parts), &budget)
        .expect("probe byte-split jxlp");
    assert_eq!((rep.width, rep.height), (Some(640), Some(480)));

    // Metadata accounting without double-counting nested boxes inside `jumb`.
    let exif_payload = b"\0\0\0\x02XXII*\0\x08\0\0\0"; // 14 bytes, tiff_off = 2
    let xml_payload = b"<xmp/>"; // 6 bytes
    let brob_payload = b"Exif\x01\x02\x03"; // 7 bytes
    let jbrd_payload = b"JBRD1234"; // 8 bytes
    let colr_prof = b"prof12345"; // 5 bytes charged (minus 4-byte method)
    let colr_ricc = b"rICC123"; // 3 bytes charged
    // Valid ISO/IEC 18181-2 `jhgm` v0 payload (61-byte single-channel ISO/TS 21496-1
    // metadata + empty color_encoding/alt_icc + minimal 8x8 bare JXL codestream header).
    let mut jhgm_iso = Vec::with_capacity(61);
    jhgm_iso.extend_from_slice(&[0, 0, 0, 0, 0]); // min_ver=0, writer_ver=0, flags=0 (mono)
    for (n, d) in [
        (0u32, 1u32),
        (2, 1),
        (0, 1),
        (2, 1),
        (1, 1),
        (1, 64),
        (1, 64),
    ] {
        jhgm_iso.extend_from_slice(&n.to_be_bytes());
        jhgm_iso.extend_from_slice(&d.to_be_bytes());
    }
    let mut jhgm_payload_vec = Vec::new();
    jhgm_payload_vec.push(0); // jhgm version 0
    jhgm_payload_vec.extend_from_slice(&(jhgm_iso.len() as u16).to_be_bytes());
    jhgm_payload_vec.extend_from_slice(&jhgm_iso);
    jhgm_payload_vec.push(0); // color_encoding len = 0
    jhgm_payload_vec.extend_from_slice(&0u32.to_be_bytes()); // alt_icc len = 0
    jhgm_payload_vec.extend_from_slice(&jxl_header_exact(8, 8));
    let jhgm_payload = jhgm_payload_vec.as_slice();
    let jumb_inner = make_box(b"xml ", b"<nested/>"); // 17 bytes total, charged once
    let expected_meta = (exif_payload.len()
        + xml_payload.len()
        + brob_payload.len()
        + jbrd_payload.len()
        + 5
        + 3
        + jhgm_payload.len()
        + jumb_inner.len()) as u64;
    let rich = jxl_container(&[
        make_box(b"Exif", exif_payload),
        make_box(b"xml ", xml_payload),
        make_box(b"brob", brob_payload),
        make_box(b"jbrd", jbrd_payload),
        make_box(b"colr", colr_prof),
        make_box(b"colr", colr_ricc),
        make_box(b"jhgm", jhgm_payload),
        make_box(b"jumb", &jumb_inner),
        make_box(b"jxlc", &cs),
    ]);
    let rep = ctx.probe(&rich).expect("probe rich metadata container");
    assert_eq!(rep.metadata_bytes, expected_meta);
    assert!(rep.has_gain_map);
    assert_eq!((rep.width, rep.height), (Some(640), Some(480)));

    // Compatible-brand ftyp accepted; missing 'jxl ' brand rejected.
    let mut compat = JXL_CONTAINER_MAGIC.to_vec();
    compat.extend_from_slice(&make_box(b"ftyp", b"mif1\0\0\0\0jxl "));
    compat.extend_from_slice(&make_box(b"jxlc", &cs));
    assert_eq!(ctx.probe(&compat).expect("compat ftyp").width, Some(640));

    let mut wrong_brand = JXL_CONTAINER_MAGIC.to_vec();
    wrong_brand.extend_from_slice(&make_box(b"ftyp", b"avif\0\0\0\0mif1"));
    wrong_brand.extend_from_slice(&make_box(b"jxlc", &cs));
    assert!(matches!(
        ctx.probe(&wrong_brand),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[test]
fn b1_to_b10_and_jxl_bomb_cycle_rejections() {
    let tmp = TestTempDir::new("bombs");
    let marker = tmp.path().join("djxl-was-spawned");
    #[cfg(unix)]
    let djxl_path = unix_shims::write_marker_only_shim(tmp.path(), "djxl-trap", &marker);
    #[cfg(not(unix))]
    let djxl_path = tmp.path().join("missing-djxl");

    let opts = JxlPluginOptions {
        djxl: Some(djxl_path),
        cjxl: Some(tmp.path().join("missing-cjxl")),
        ..JxlPluginOptions::default()
    };

    let mut fuzz_budget = strict_fuzz_budget();
    fuzz_budget.max_wall_ms = fuzz_budget.max_wall_ms.max(5_000);
    let fuzz_limits = PluginLimits::from_budget(&fuzz_budget).expect("fuzz limits");
    let mut fuzz_ctx = ImgContext::new(fuzz_budget.clone()).expect("fuzz ctx");
    let fuzz_plugin =
        register_jxl_plugin(&mut fuzz_ctx, ensure_jxl_plugin_bin(), fuzz_limits, &opts)
            .expect("register");

    let bombs = build_b1_to_b10_bombs();
    assert!(bombs.len() >= 20);
    let mut saw_b8 = false;
    for (name, bytes) in &bombs {
        assert_rejected_safely(fuzz_ctx.probe(bytes), &format!("ctx.probe {name}"));
        assert_rejected_safely(
            fuzz_ctx.decode_bytes(bytes),
            &format!("ctx.decode_bytes {name}"),
        );
        let pre = fuzz_plugin.preflight(bytes, &fuzz_budget);
        let dec = fuzz_plugin.decode(bytes, &fuzz_budget);
        if *name == "b8_jxl_modular_amp" {
            saw_b8 = true;
            assert!(
                matches!(pre, Err(ImgError::BudgetExceeded { .. })),
                "expected BudgetExceeded on b8 preflight, got {pre:?}"
            );
            assert!(
                matches!(dec, Err(ImgError::BudgetExceeded { .. })),
                "expected BudgetExceeded on b8 decode, got {dec:?}"
            );
        } else {
            assert_rejected_safely(pre, &format!("plugin.preflight {name}"));
            assert_rejected_safely(dec, &format!("plugin.decode {name}"));
        }
    }
    assert!(saw_b8, "expected b8_jxl_modular_amp in B1-B10 seeds");

    // JXL-specific budget bombs.
    let budget = test_budget();
    let limits = PluginLimits::from_budget(&budget).expect("limits");
    let mut ctx = ImgContext::new(budget.clone()).expect("ctx");
    let plugin =
        register_jxl_plugin(&mut ctx, ensure_jxl_plugin_bin(), limits, &opts).expect("register");

    let huge_cs = jxl_header_exact(100_000, 100_000);
    assert!(matches!(
        plugin.preflight(&huge_cs, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let split_bomb = jxl_container(&[
        make_jxlp(0, false, &huge_cs[..1]),
        make_jxlp(1, true, &huge_cs[1..]),
    ]);
    assert!(matches!(
        ctx.probe(&split_bomb),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        ctx.decode_bytes(&split_bomb),
        Err(ImgError::BudgetExceeded { .. })
    ));

    let mut tight_px = budget.clone();
    tight_px.max_pixels = 100;
    assert!(matches!(
        plugin.preflight(&jxl_header_exact(16, 16), &tight_px),
        Err(ImgError::BudgetExceeded { .. })
    ));

    let mut tight_resp = limits;
    tight_resp.max_response_bytes = 512;
    let tight_plugin =
        jxl_subprocess_plugin(ensure_jxl_plugin_bin(), tight_resp, &opts).expect("tight plugin");
    assert!(matches!(
        tight_plugin.preflight(&jxl_header_exact(16, 16), &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Truncated-prefix metadata bomb claiming > max_metadata_bytes.
    let mut meta_bomb = JXL_CONTAINER_MAGIC.to_vec();
    meta_bomb.extend_from_slice(&jxl_ftyp_box());
    meta_bomb.extend_from_slice(
        &(u32::try_from(budget.max_metadata_bytes + 1024).unwrap()).to_be_bytes(),
    );
    meta_bomb.extend_from_slice(b"xml ");
    meta_bomb.extend_from_slice(b"<x");
    assert!(matches!(
        plugin.preflight(&meta_bomb, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Oversized ispe inside meta/iprp/ipco.
    let mut ispe = vec![0u8; 12];
    ispe[4..8].copy_from_slice(&100_000u32.to_be_bytes());
    ispe[8..12].copy_from_slice(&100_000u32.to_be_bytes());
    let ipco = make_box(b"ipco", &make_box(b"ispe", &ispe));
    let iprp = make_box(b"iprp", &ipco);
    let mut meta_payload = vec![0u8; 4];
    meta_payload.extend_from_slice(&iprp);
    assert!(matches!(
        plugin.preflight(&jxl_container(&[make_box(b"meta", &meta_payload)]), &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Deeply nested jumb (depth 40 > 32) and box-count flood (2100 > 2048).
    let mut deep_jumb = Vec::new();
    for _ in 0..40 {
        deep_jumb = make_box(b"jumb", &deep_jumb);
    }
    assert_rejected_safely(
        plugin.preflight(&jxl_container(&[deep_jumb]), &budget),
        "deep jumb nesting",
    );
    let flood: Vec<Vec<u8>> = (0..2100).map(|_| make_box(b"free", &[])).collect();
    assert_rejected_safely(
        plugin.preflight(&jxl_container(&flood), &budget),
        "box-count flood",
    );

    // Malformed & cyclic JXL containers rejected on preflight.
    let ok_cs = jxl_header_exact(8, 8);
    let mut no_ftyp = JXL_CONTAINER_MAGIC.to_vec();
    no_ftyp.extend_from_slice(&make_box(b"jxlc", &ok_cs));

    let mut undersized = JXL_CONTAINER_MAGIC.to_vec();
    undersized.extend_from_slice(&jxl_ftyp_box());
    undersized.extend_from_slice(&4u32.to_be_bytes());
    undersized.extend_from_slice(b"free");

    let mut undersized_large = JXL_CONTAINER_MAGIC.to_vec();
    undersized_large.extend_from_slice(&jxl_ftyp_box());
    undersized_large.extend_from_slice(&1u32.to_be_bytes());
    undersized_large.extend_from_slice(b"free");
    undersized_large.extend_from_slice(&8u64.to_be_bytes());

    let mut overflow_large = JXL_CONTAINER_MAGIC.to_vec();
    overflow_large.extend_from_slice(&jxl_ftyp_box());
    overflow_large.extend_from_slice(&1u32.to_be_bytes());
    overflow_large.extend_from_slice(b"free");
    overflow_large.extend_from_slice(&u64::MAX.to_be_bytes());

    let mut nested_meta_body = vec![0u8; 4];
    nested_meta_body.extend_from_slice(&make_box(b"meta", &[0, 0, 0, 0]));

    let mut bad_preflight = vec![
        ("missing_ftyp_before_jxlc", no_ftyp),
        ("dup_ftyp", jxl_container(&[jxl_ftyp_box()])),
        ("dup_sig", jxl_container(&[JXL_CONTAINER_MAGIC.to_vec()])),
        ("jxll_zero", jxl_container(&[make_box(b"jxll", &[0])])),
        ("jxll_len", jxl_container(&[make_box(b"jxll", &[5, 10])])),
        (
            "dup_jxlc",
            jxl_container(&[make_box(b"jxlc", &ok_cs), make_box(b"jxlc", &ok_cs)]),
        ),
        (
            "mixed_jxlc_jxlp",
            jxl_container(&[make_box(b"jxlc", &ok_cs), make_jxlp(0, true, &ok_cs)]),
        ),
        (
            "jxlp_out_of_order",
            jxl_container(&[make_jxlp(1, true, &ok_cs)]),
        ),
        (
            "jxlp_dup",
            jxl_container(&[make_jxlp(0, false, &ok_cs), make_jxlp(0, true, &[])]),
        ),
        (
            "jxlp_after_final",
            jxl_container(&[make_jxlp(0, true, &ok_cs), make_jxlp(1, true, &[])]),
        ),
        (
            "jxlp_trunc",
            jxl_container(&[make_box(b"jxlp", &[0, 0, 0])]),
        ),
        (
            "nested_jxlc",
            jxl_container(&[make_box(b"jumb", &make_box(b"jxlc", &ok_cs))]),
        ),
        (
            "bad_jxlc_magic",
            jxl_container(&[make_box(b"jxlc", &[0xFF, 0xD8, 0xFF, 0xE0])]),
        ),
        ("undersized_box", undersized),
        ("undersized_large_box", undersized_large),
        ("overflow_large_box", overflow_large),
        (
            "nested_meta_cycle",
            jxl_container(&[make_box(b"meta", &nested_meta_body)]),
        ),
        (
            "exif_offset_oob",
            jxl_container(&[make_box(b"Exif", b"\0\0\0\x10ABCD")]),
        ),
    ];
    for inner in [b"brob", b"jxlc", b"jxlp", b"JXL ", b"ftyp", b"jxll"] {
        bad_preflight.push(("forbidden_brob", jxl_container(&[make_box(b"brob", inner)])));
    }
    for (label, bytes) in &bad_preflight {
        assert_rejected_safely(
            plugin.preflight(bytes, &budget),
            &format!("preflight {label}"),
        );
        assert_rejected_safely(plugin.decode(bytes, &budget), &format!("decode {label}"));
    }

    // Complete-stream-only defects rejected on decode (prefix-tolerant on preflight).
    let mut trunc_jxlc = JXL_CONTAINER_MAGIC.to_vec();
    trunc_jxlc.extend_from_slice(&jxl_ftyp_box());
    trunc_jxlc.extend_from_slice(&64u32.to_be_bytes());
    trunc_jxlc.extend_from_slice(b"jxlc");
    trunc_jxlc.extend_from_slice(&ok_cs);
    for (label, bytes) in [
        ("sig_only", JXL_CONTAINER_MAGIC.to_vec()),
        ("no_codestream", jxl_container(&[])),
        (
            "unterminated_jxlp",
            jxl_container(&[make_jxlp(0, false, &ok_cs)]),
        ),
        ("trunc_jxlc", trunc_jxlc),
    ] {
        assert!(
            matches!(
                plugin.decode(&bytes, &budget),
                Err(ImgError::MalformedContainer { .. })
            ),
            "expected MalformedContainer for decode {label}"
        );
    }

    assert!(
        !marker.exists(),
        "djxl must never be spawned for any bomb or malformed JXL input"
    );
}

#[test]
fn raw_lipc_framing_and_cli_validation() {
    let budget = test_budget();
    let probe_ok = build_lipc_frame(OP_PROBE, &[&JXL_CODESTREAM_MAGIC]);
    assert_eq!(run_raw_lipc(&[], &[], &[], &probe_ok), (STATUS_OK, vec![1]));

    // Invalid CLI flags produce structured STATUS_ERR_MALFORMED.
    for args in [
        &["--bogus"][..],
        &["--djxl="][..],
        &["--cjxl"][..],
        &["--djxl", ""][..],
    ] {
        let (status, msg) = run_raw_lipc(args, &[], &[], &probe_ok);
        assert_eq!(status, STATUS_ERR_MALFORMED, "args={args:?}");
        assert!(!msg.is_empty());
    }

    // Bad magic, bad version, non-zero flags, unknown opcode, trailing byte.
    let mut bad_magic = probe_ok.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        run_raw_lipc(&[], &[], &[], &bad_magic).0,
        STATUS_ERR_MALFORMED
    );

    let mut bad_ver = probe_ok.clone();
    bad_ver[4] = 2;
    assert_eq!(
        run_raw_lipc(&[], &[], &[], &bad_ver).0,
        STATUS_ERR_UNSUPPORTED
    );

    let mut bad_flags = probe_ok.clone();
    bad_flags[7] = 1;
    assert_eq!(
        run_raw_lipc(&[], &[], &[], &bad_flags).0,
        STATUS_ERR_MALFORMED
    );

    let bad_op = build_lipc_frame(99, &[]);
    assert_eq!(
        run_raw_lipc(&[], &[], &[], &bad_op).0,
        STATUS_ERR_UNSUPPORTED
    );

    let mut trailing = probe_ok;
    trailing.push(0x00);
    assert_eq!(
        run_raw_lipc(&[], &[], &[], &trailing).0,
        STATUS_ERR_MALFORMED
    );

    // Zero WireBudget max_response_bytes truncates error payload to 0 bytes.
    let zero_wb = encode_wire_budget(&budget, 0, 1_000);
    let cs = jxl_header_exact(4, 4);
    let req = build_lipc_frame(OP_PREFLIGHT, &[&zero_wb, &cs]);
    let (status, payload) = run_raw_lipc(&[], &[], &[], &req);
    assert_eq!(status, STATUS_ERR_BUDGET_EXCEEDED);
    assert!(payload.is_empty());

    // Zero max_wall_ms rejected as budget exceeded.
    let zero_wall = encode_wire_budget(&budget, 4096, 0);
    let req = build_lipc_frame(OP_PREFLIGHT, &[&zero_wall, &cs]);
    assert_eq!(
        run_raw_lipc(&[], &[], &[], &req).0,
        STATUS_ERR_BUDGET_EXCEEDED
    );
}

#[cfg(unix)]
mod unix_shims {
    use super::*;
    use std::io::{Cursor, Read};
    use std::os::unix::fs::PermissionsExt;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use libimg::core::{AlphaMode, BitDepth, ChannelLayout, Primaries, SampleType, TransferFn};
    use libimg::io::StreamSource;
    use libimg::{DecodedImage, GainMap, GainMapImageFormat, GainMapKind, ImageSpec, PixelFormat};

    const OP_DECODE: u8 = 3;
    const OP_ENCODE: u8 = 4;

    const SHIM_PY: &str = r#"
import os, stat, struct, sys, time

SIG_BOX = b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"
FTYP_BOX = struct.pack(">I", 20) + b"ftypjxl \x00\x00\x00\x00jxl "
MARKER = b"SHIMJXL1"

def encode_jxl_header(w, h, is_float=False, want_icc=False, is_gray=False):
    bits = []
    def push(val, n):
        for i in range(n):
            bits.append((val >> i) & 1)
    def push_dim(d):
        v = d - 1
        for sel, n in ((0, 9), (1, 13), (2, 18), (3, 30)):
            if v < (1 << n):
                push(sel, 2)
                push(v, n)
                return
        raise ValueError("dim too large")
    push(0, 1)
    push_dim(h)
    push(0, 3)
    push_dim(w)
    if is_float or want_icc:
        push(0, 1)  # all_default=0
        push(0, 1)  # extra_fields=0
        if is_float:
            push(1, 1); push(0, 2); push(7, 4)  # f32 exp=8
        else:
            push(0, 1); push(0, 2)  # u8
        push(1, 1)  # modular_16bit_buffers
        push(0, 2)  # num_extra_channels=0
        push(0, 1)  # xyb_encoded=0
        if want_icc:
            push(0, 1); push(1, 1); push(1 if is_gray else 0, 2)
        else:
            push(1, 1)  # ce_all_default=1
        push(0, 2)  # extensions=0
        push(1, 1)  # default_transform=1
    out = bytearray(b"\xff\x0a")
    for i in range(0, len(bits), 8):
        b = 0
        for j, bit in enumerate(bits[i:i+8]):
            b |= bit << j
        out.append(b)
    return bytes(out)

def parse_pnm(raw, filename):
    if raw.startswith(b"P5\n") or raw.startswith(b"P6\n"):
        magic = raw[:2]
        exp = "input.pgm" if magic == b"P5" else "input.ppm"
        assert filename == exp, f"expected {exp}, got {filename}"
        p1 = raw.index(b"\n", 3)
        p2 = raw.index(b"\n", p1 + 1)
        w, h = (int(x) for x in raw[3:p1].split())
        maxval = int(raw[p1+1:p2])
        depth = 1 if magic == b"P5" else 3
        data = raw[p2+1:]
    elif raw.startswith(b"P7\n"):
        assert filename == "input.pam", f"expected input.pam, got {filename}"
        end = raw.index(b"ENDHDR\n")
        fields = {}
        for line in raw[3:end].decode("ascii").splitlines():
            k, v = line.split(None, 1)
            fields[k] = v
        w, h = int(fields["WIDTH"]), int(fields["HEIGHT"])
        depth, maxval = int(fields["DEPTH"]), int(fields["MAXVAL"])
        assert (depth, fields["TUPLTYPE"]) in ((2, "GRAYSCALE_ALPHA"), (4, "RGB_ALPHA"))
        data = raw[end+7:]
    elif raw.startswith(b"PF\n") or raw.startswith(b"Pf\n"):
        assert filename == "input.pfm", f"expected input.pfm, got {filename}"
        p1 = raw.index(b"\n", 3)
        p2 = raw.index(b"\n", p1 + 1)
        w, h = (int(x) for x in raw[3:p1].split())
        scale = float(raw[p1+1:p2])
        assert scale == -1.0, f"expected -1.0 scale, got {scale}"
        depth = 3 if raw.startswith(b"PF\n") else 1
        maxval = -1
        data = raw[p2+1:]
    else:
        raise AssertionError(f"unexpected PNM magic: {raw[:8]!r}")
    bps = 4 if maxval == -1 else (2 if maxval > 255 else 1)
    assert len(data) == w * h * depth * bps, f"len mismatch {len(data)}"
    return w, h, depth, maxval, data

def unwrap_codestream(raw):
    if raw.startswith(b"\xff\x0a"):
        return raw
    assert raw.startswith(SIG_BOX), "bad JXL magic"
    pos = 0
    parts = []
    while pos < len(raw):
        sz = struct.unpack_from(">I", raw, pos)[0]
        typ = raw[pos+4:pos+8]
        if sz == 1:
            sz = struct.unpack_from(">Q", raw, pos+8)[0]
            hdr = 16
        elif sz == 0:
            sz = len(raw) - pos
            hdr = 8
        else:
            hdr = 8
        payload = raw[pos+hdr:pos+sz]
        if typ == b"jxlc":
            return payload
        if typ == b"jxlp":
            parts.append(payload[4:])
        pos += sz
    return b"".join(parts)

def append_line(path, text):
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
            fh.flush()

def main():
    role, mode, cwd_log, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    args = sys.argv[5:]
    cwd = os.getcwd()
    assert stat.S_IMODE(os.stat(cwd).st_mode) == 0o700, "temp dir must be 0700"
    append_line(cwd_log, cwd)

    if mode == "sleep":
        if extra:
            with open(extra, "w", encoding="utf-8") as fh:
                fh.write(str(os.getpid()))
                fh.flush()
        time.sleep(10)
        return

    if role == "cjxl":
        assert args[:2] == ["-d", "0"], f"unexpected cjxl args: {args}"
        rest = args[2:]
        container = False
        icc_bytes = b""
        if rest and rest[0] == "--container=1":
            container = True
            rest = rest[1:]
        if len(rest) >= 2 and rest[0] == "-x" and rest[1] == "icc_pathname=input.icc":
            assert stat.S_IMODE(os.stat("input.icc").st_mode) == 0o600, "input.icc must be 0600"
            icc_bytes = open("input.icc", "rb").read()
            rest = rest[2:]
        if len(rest) != 2:
            raise AssertionError(f"unexpected cjxl args: {args}")
        inp, outp = rest[0], rest[1]
        assert outp == "output.jxl"
        assert stat.S_IMODE(os.stat(inp).st_mode) == 0o600, "input must be 0600"
        raw = open(inp, "rb").read()
        w, h, depth, maxval, data = parse_pnm(raw, inp)
        if mode == "wrong_magic":
            open(outp, "wb").write(b"NOT_A_JXL_FILE")
            return
        if mode == "bare_only":
            open(outp, "wb").write(encode_jxl_header(w, h))
            return
        if mode == "wrong_dims":
            open(outp, "wb").write(encode_jxl_header(w + 1, h))
            return
        if mode == "oversize":
            open(outp, "wb").write(b"\xff\x0a" + b"\x00" * int(extra))
            return
        if mode == "ok_pam":
            tupl = {1: "GRAYSCALE", 2: "GRAYSCALE_ALPHA", 3: "RGB", 4: "RGB_ALPHA"}[depth]
            payload = (
                f"P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH {depth}\n"
                f"MAXVAL {maxval}\nTUPLTYPE {tupl}\nENDHDR\n"
            ).encode("ascii") + data
        else:
            payload = raw
        if maxval == -1:
            # Mirror djxl v0.11.2: emit big-endian PFM with positive scale 1.0.
            magic = b"PF" if depth == 3 else b"Pf"
            cnt = w * h * depth
            be = struct.pack(f">{cnt}I", *struct.unpack(f"<{cnt}I", data))
            payload = magic + f"\n{w} {h}\n1.0\n".encode("ascii") + be
        hdr_cs = encode_jxl_header(w, h, is_float=(maxval == -1), want_icc=bool(icc_bytes), is_gray=(depth == 1))
        if icc_bytes:
            cs = hdr_cs + MARKER + b"\x01" + struct.pack("<II", len(payload), len(icc_bytes)) + payload + icc_bytes
        else:
            cs = hdr_cs + MARKER + b"\x00" + struct.pack("<I", len(payload)) + payload
        if container:
            blob = SIG_BOX + FTYP_BOX + struct.pack(">I", 8 + len(cs)) + b"jxlc" + cs
        else:
            blob = cs
        open(outp, "wb").write(blob)
        return

    assert role == "djxl"
    assert len(args) in (2, 3) and args[0] == "input.jxl" and args[1] in ("output.pam", "output.pfm"), f"unexpected djxl args: {args}"
    out_name = args[1]
    icc_out = None
    if len(args) == 3:
        assert args[2] == "--icc_out=output.icc", f"unexpected djxl args: {args}"
        icc_out = "output.icc"
    assert stat.S_IMODE(os.stat("input.jxl").st_mode) == 0o600, "input.jxl must be 0600"
    if mode == "fail_noisy":
        sys.stderr.write("E" * (128 * 1024))
        sys.stderr.flush()
        sys.exit(2)
    if mode == "missing_output":
        return
    if mode == "animated":
        open("output-000000.pam", "wb").write(b"P5\n1 1\n255\n\x00")
        open("output-000001.pam", "wb").write(b"P5\n1 1\n255\n\xff")
        return
    if mode == "animated_djxl":
        open("output.pam-0.pam", "wb").write(b"P5\n1 1\n255\n\x00")
        open("output.pam-1.pam", "wb").write(b"P5\n1 1\n255\n\xff")
        return
    if mode == "symlink":
        os.symlink(extra, "output.pam")
        return
    if mode == "oversize_live_stall":
        with open("output.pam", "wb") as fh:
            fh.write(b"\x00" * int(extra))
            fh.flush()
        time.sleep(10)
        return
    if mode == "wrong_dims":
        open("output.pam", "wb").write(b"P5\n2 2\n255\n\x00\x00\x00\x00")
        return
    if mode == "bad_maxval_sample":
        open("output.pam", "wb").write(b"P5\n1 1\n1023\n" + struct.pack(">H", 1024))
        return
    if mode == "trailing_bytes":
        open("output.pam", "wb").write(b"P5\n1 1\n255\n\x42\x99")
        return
    if mode == "solid_rgba8":
        w, h = (int(x) for x in extra.split("x"))
        hdr = f"P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n".encode()
        open("output.pam", "wb").write(hdr + b"\x7f" * (w * h * 4))
        return
    if mode == "solid_rgba16":
        w, h = (int(x) for x in extra.split("x"))
        hdr = f"P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH 4\nMAXVAL 65535\nTUPLTYPE RGB_ALPHA\nENDHDR\n".encode()
        open("output.pam", "wb").write(hdr + b"\x12\x34" * (w * h * 4))
        return
    if mode == "stdout_noise":
        sys.stdout.buffer.write(b"CORRUPT_LIPC_STDOUT" * 100)
        sys.stdout.buffer.flush()
    if mode == "tag_marker" and extra:
        open(extra, "w", encoding="utf-8").write("hit")

    if mode == "icc_symlink":
        open(out_name, "wb").write(b"P5\n1 1\n255\n\x42")
        os.symlink(extra, "output.icc")
        return
    if mode == "icc_oversize":
        open(out_name, "wb").write(b"P5\n1 1\n255\n\x42")
        open("output.icc", "wb").write(b"I" * int(extra))
        return
    if mode == "pfm_bad_scale":
        open(out_name, "wb").write(b"Pf\n1 1\nNaN\n\x00\x00\x00\x00")
        return
    cs = unwrap_codestream(open("input.jxl", "rb").read())
    idx = cs.index(MARKER)
    kind = cs[idx + len(MARKER)]
    if kind == 1:
        n, in_len = struct.unpack_from("<II", cs, idx + len(MARKER) + 1)
        start = idx + len(MARKER) + 9
        open(out_name, "wb").write(cs[start:start + n])
        if icc_out is not None:
            open(icc_out, "wb").write(cs[start + n:start + n + in_len])
    else:
        assert kind == 0
        n = struct.unpack_from("<I", cs, idx + len(MARKER) + 1)[0]
        start = idx + len(MARKER) + 5
        open(out_name, "wb").write(cs[start:start + n])

if __name__ == "__main__":
    main()
"#;

    fn sh_quote(s: &str) -> String {
        format!("'{}'", s.replace('\'', "'\\''"))
    }

    fn python_bin() -> String {
        std::env::var("PYO3_PYTHON").unwrap_or_else(|_| "python3".to_owned())
    }

    fn ensure_shim_script(dir: &Path) -> PathBuf {
        let script = dir.join("jxl_shim.py");
        if !script.exists() {
            fs::write(&script, SHIM_PY).expect("write jxl_shim.py");
        }
        script
    }

    fn write_shim(
        dir: &Path,
        name: &str,
        role: &str,
        mode: &str,
        cwd_log: Option<&Path>,
        extra: &str,
    ) -> PathBuf {
        let script = ensure_shim_script(dir);
        let wrapper = dir.join(name);
        let log_str = cwd_log.map_or("", |p| p.to_str().expect("utf8 path"));
        let pid_pre = if mode == "sleep" && !extra.is_empty() {
            format!("printf '%s' \"$$\" > {}\n", sh_quote(extra))
        } else {
            String::new()
        };
        let body = format!(
            "#!/bin/sh\n{pid_pre}exec {} -B -S {} {} {} {} {} \"$@\"\n",
            sh_quote(&python_bin()),
            sh_quote(script.to_str().expect("utf8 script")),
            sh_quote(role),
            sh_quote(mode),
            sh_quote(log_str),
            sh_quote(extra),
        );
        fs::write(&wrapper, body).expect("write shim wrapper");
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).expect("chmod shim");
        wrapper
    }

    pub(super) fn write_marker_only_shim(dir: &Path, name: &str, marker: &Path) -> PathBuf {
        let wrapper = dir.join(name);
        let body = format!(
            "#!/bin/sh\n: > {}\nexit 99\n",
            sh_quote(marker.to_str().expect("utf8 marker"))
        );
        fs::write(&wrapper, body).expect("write marker shim");
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).expect("chmod marker");
        wrapper
    }

    fn assert_recorded_cwds_cleaned(cwd_log: &Path, min_count: usize) {
        let text = fs::read_to_string(cwd_log).expect("read cwd_log");
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
        assert!(
            lines.len() >= min_count,
            "expected >= {min_count} recorded temp dirs, got {}",
            lines.len()
        );
        for line in lines {
            assert!(
                !Path::new(line).exists(),
                "plugin leaked temporary directory: {line}"
            );
        }
    }

    fn assert_pid_gone(pid_file: &Path) {
        let pid_str = fs::read_to_string(pid_file).expect("read pid file");
        let pid: u32 = pid_str.trim().parse().expect("valid pid");
        let deadline = Instant::now() + Duration::from_millis(500);
        loop {
            let alive = Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !alive {
                return;
            }
            if Instant::now() >= deadline {
                let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
                panic!("timed-out child pid {pid} was still alive after plugin returned");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn wrap_shim_codestream(w: u32, h: u32, pnm: &[u8]) -> Vec<u8> {
        let mut cs = jxl_header_exact(w, h);
        cs.extend_from_slice(b"SHIMJXL1");
        cs.push(0);
        cs.extend_from_slice(&(u32::try_from(pnm.len()).expect("len")).to_le_bytes());
        cs.extend_from_slice(pnm);
        cs
    }

    fn make_pattern_image(w: u32, h: u32, fmt: PixelFormat) -> DecodedImage {
        let spec = ImageSpec::new(w, h, fmt).expect("spec");
        let len = spec.buffer_bytes().expect("buffer_bytes");
        let mut data = Vec::with_capacity(len);
        if fmt.sample_type == SampleType::U16 {
            let corners = [0x0000u16, 0x0102, 0xFEFF, 0xFFFF, 0x1234, 0xABCD];
            for i in 0..(len / 2) {
                let val = if i < corners.len() {
                    corners[i]
                } else {
                    ((i as u32 * 7919 + 0x0305) & 0xFFFF) as u16
                };
                data.extend_from_slice(&val.to_le_bytes());
            }
        } else {
            for i in 0..len {
                data.push(((i * 37 + 13) & 0xFF) as u8);
            }
        }
        DecodedImage::new(spec, DecodeCapabilities::default(), data).expect("image")
    }

    fn encode_image_header_u8(w: u32, h: u32, layout: u8, pixel_len: u32) -> [u8; 36] {
        let mut hdr = [0u8; 36];
        hdr[0..4].copy_from_slice(&w.to_le_bytes());
        hdr[4..8].copy_from_slice(&h.to_le_bytes());
        hdr[8] = layout;
        hdr[9] = 0; // U8
        hdr[10] = 8;
        hdr[12] = 1; // sRGB
        hdr[14] = 1; // sRGB
        hdr[16] = if layout == 1 || layout == 3 { 0 } else { 2 };
        hdr[20..24].copy_from_slice(&1u32.to_le_bytes());
        hdr[32..36].copy_from_slice(&pixel_len.to_le_bytes());
        hdr
    }

    struct CountingReader {
        inner: Cursor<Vec<u8>>,
        bytes_read: Arc<AtomicU64>,
    }

    impl Read for CountingReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
            Ok(n)
        }
    }

    #[test]
    fn roundtrip_decode_encode_all_layouts_u8_u16_bare_and_container() {
        let tmp = TestTempDir::new("roundtrip");
        let cwd_log = tmp.path().join("cwds.log");
        let djxl = write_shim(tmp.path(), "djxl", "djxl", "ok", Some(&cwd_log), "");
        let cjxl_native = write_shim(tmp.path(), "cjxl-native", "cjxl", "ok", Some(&cwd_log), "");
        let cjxl_pam = write_shim(tmp.path(), "cjxl-pam", "cjxl", "ok_pam", Some(&cwd_log), "");

        let formats = [
            (PixelFormat::GRAY8, AlphaMode::Opaque),
            (
                PixelFormat::new(
                    ChannelLayout::GrayAlpha,
                    SampleType::U8,
                    BitDepth::B8,
                    false,
                )
                .unwrap(),
                AlphaMode::Straight,
            ),
            (PixelFormat::RGB8, AlphaMode::Opaque),
            (PixelFormat::RGBA8, AlphaMode::Straight),
            (PixelFormat::GRAY16, AlphaMode::Opaque),
            (
                PixelFormat::new(
                    ChannelLayout::GrayAlpha,
                    SampleType::U16,
                    BitDepth::B16,
                    false,
                )
                .unwrap(),
                AlphaMode::Straight,
            ),
            (
                PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false)
                    .unwrap(),
                AlphaMode::Opaque,
            ),
            (PixelFormat::RGBA16, AlphaMode::Straight),
        ];

        let budget = test_budget();
        let limits = PluginLimits::from_budget(&budget).expect("limits");

        for (container, cjxl) in [(false, &cjxl_native), (true, &cjxl_pam)] {
            let mut ctx = ImgContext::new(budget.clone()).expect("ctx");
            register_jxl_plugin(
                &mut ctx,
                ensure_jxl_plugin_bin(),
                limits,
                &JxlPluginOptions {
                    djxl: Some(djxl.clone()),
                    cjxl: Some(cjxl.clone()),
                    container,
                    ..JxlPluginOptions::default()
                },
            )
            .expect("register");

            for (fmt, exp_alpha) in formats {
                let src = make_pattern_image(5, 3, fmt);
                let encoded = ctx
                    .encode_bytes_as_id(&src, JXL_CODEC_ID)
                    .expect("encode jxl");
                if container {
                    assert!(encoded.starts_with(&JXL_CONTAINER_MAGIC));
                } else {
                    assert!(encoded.starts_with(&JXL_CODESTREAM_MAGIC));
                }

                let rep = ctx.probe(&encoded).expect("probe encoded");
                assert_eq!(rep.container, ContainerKind::Jxl);
                assert_eq!((rep.width, rep.height), (Some(5), Some(3)));

                let dec = ctx.decode_bytes(&encoded).expect("decode_bytes");
                assert_eq!((dec.spec.width, dec.spec.height), (5, 3));
                assert_eq!(dec.spec.format, fmt);
                assert_eq!(dec.spec.color.primaries, Primaries::Srgb);
                assert_eq!(dec.spec.color.transfer, TransferFn::Srgb);
                assert_eq!(dec.spec.color.alpha, exp_alpha);
                assert_eq!(
                    dec.data, src.data,
                    "pixel parity for {fmt:?} container={container}"
                );

                if fmt == PixelFormat::RGBA16 {
                    let by_id = ctx
                        .decode_bytes_as_id(&encoded, JXL_CODEC_ID)
                        .expect("decode_bytes_as_id");
                    assert_eq!(by_id.data, src.data);

                    let file_path = tmp.path().join(if container {
                        "sample-box.jxl"
                    } else {
                        "sample-bare.jxl"
                    });
                    fs::write(&file_path, &encoded).expect("write jxl file");
                    let opened = ctx.open(&file_path).expect("ctx.open");
                    assert_eq!(opened.data, src.data);
                }
            }
        }

        // Multi-part jxlp decode, 10-bit MAXVAL 1023 scaling, and 90-degree orientation swap.
        let mut ctx = ImgContext::new(budget).expect("ctx");
        register_jxl_plugin(
            &mut ctx,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                djxl: Some(djxl),
                cjxl: Some(cjxl_native),
                ..JxlPluginOptions::default()
            },
        )
        .expect("register");

        let pnm_rgb = b"P6\n2 1\n255\n\x10\x20\x30\x40\x50\x60";
        let cs = wrap_shim_codestream(2, 1, pnm_rgb);
        let jxlp_blob = jxl_container(&[
            make_jxlp(0, false, &cs[..1]),
            make_jxlp(1, false, &cs[1..10]),
            make_jxlp(2, true, &cs[10..]),
        ]);
        let dec = ctx.decode_bytes(&jxlp_blob).expect("decode jxlp");
        assert_eq!(dec.data, [0x10, 0x20, 0x30, 0x40, 0x50, 0x60]);

        let mut pnm_10 = b"P5\n3 1\n1023\n".to_vec();
        for v in [0u16, 512, 1023] {
            pnm_10.extend_from_slice(&v.to_be_bytes());
        }
        let dec_10 = ctx
            .decode_bytes(&wrap_shim_codestream(3, 1, &pnm_10))
            .expect("decode 10-bit");
        assert_eq!(dec_10.spec.format, PixelFormat::GRAY16);
        let got_10: Vec<u16> = dec_10
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b))
            .collect();
        assert_eq!(got_10, [0, ((512u32 * 65_535 + 511) / 1023) as u16, 65_535]);

        let rotated_pnm = b"P5\n3 2\n255\n\x01\x02\x03\x04\x05\x06";
        let dec_rot = ctx
            .decode_bytes(&wrap_shim_codestream(2, 3, rotated_pnm))
            .expect("decode orientation-swapped");
        assert_eq!((dec_rot.spec.width, dec_rot.spec.height), (3, 2));
        assert_eq!(dec_rot.data, [1, 2, 3, 4, 5, 6]);

        // Frame 0 of a multi-frame image (frame_count=3) preserves ICC and EXIF metadata.
        let mut with_meta = make_pattern_image(4, 2, PixelFormat::RGB8);
        with_meta.spec.frame_count = 3;
        with_meta.spec.color.icc_profile = Some(Arc::from(vec![0xAAu8; 32]));
        with_meta.spec.exif = Some(Arc::from(vec![0xBBu8; 16]));
        let enc_meta = ctx
            .encode_bytes_as_id(&with_meta, JXL_CODEC_ID)
            .expect("encode with meta");
        let dec_meta = ctx.decode_bytes(&enc_meta).expect("decode with meta");
        assert_eq!(dec_meta.data, with_meta.data);
        assert_eq!(
            dec_meta.spec.color.icc_profile.as_deref(),
            Some([0xAAu8; 32].as_slice())
        );
        assert_eq!(dec_meta.spec.exif.as_deref(), Some([0xBBu8; 16].as_slice()));

        // Attached GainMap and unsupported pixel formats return UnsupportedFeature.
        let mut with_gm = make_pattern_image(2, 2, PixelFormat::RGB8);
        with_gm.spec.has_gain_map = true;
        with_gm.gain_map = Some(GainMap {
            kind: GainMapKind::Iso21496,
            image_format: GainMapImageFormat::Av1,
            image_data: Arc::from([1u8; 8].as_slice()),
            width: Some(2),
            height: Some(2),
            iso_21496: Some(Arc::from([0u8; 4].as_slice())),
            xmp: None,
            primary_xmp: None,
            av1c: None,
        });
        assert!(matches!(
            ctx.encode_bytes_as_id(&with_gm, JXL_CODEC_ID),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        for bad_fmt in [
            PixelFormat::RGBA_F32,
            PixelFormat::new(ChannelLayout::Bgr, SampleType::U8, BitDepth::B8, false).unwrap(),
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap(),
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B10, false).unwrap(),
        ] {
            let img = make_pattern_image(2, 2, bad_fmt);
            assert!(
                matches!(
                    ctx.encode_bytes_as_id(&img, JXL_CODEC_ID),
                    Err(ImgError::UnsupportedFeature { .. })
                ),
                "expected UnsupportedFeature for {bad_fmt:?}"
            );
        }

        assert_recorded_cwds_cleaned(&cwd_log, 36);
    }

    #[test]
    fn missing_tools_return_unsupported_and_env_path_resolution() {
        let tmp = TestTempDir::new("env");
        let budget = test_budget();
        let limits = PluginLimits::from_budget(&budget).expect("limits");
        let cs = wrap_shim_codestream(2, 2, b"P5\n2 2\n255\n\x01\x02\x03\x04");
        let img = make_pattern_image(2, 2, PixelFormat::GRAY8);

        // Missing explicit tools via ImgContext -> UnsupportedFeature, while probe succeeds.
        let mut ctx = ImgContext::new(budget.clone()).expect("ctx");
        register_jxl_plugin(
            &mut ctx,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                djxl: Some(tmp.path().join("no-such-djxl")),
                cjxl: Some(tmp.path().join("no-such-cjxl")),
                ..JxlPluginOptions::default()
            },
        )
        .expect("register");
        assert_eq!(ctx.probe(&cs).expect("probe without tools").width, Some(2));
        assert!(matches!(
            ctx.decode_bytes(&cs),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            ctx.encode_bytes_as_id(&img, JXL_CODEC_ID),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        // can_decode=false / can_encode=false honored.
        let mut enc_only = ImgContext::new(budget.clone()).expect("ctx");
        register_jxl_plugin(
            &mut enc_only,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                can_decode: false,
                can_encode: true,
                ..JxlPluginOptions::default()
            },
        )
        .expect("register enc_only");
        assert!(matches!(
            enc_only.decode_bytes_as_id(&cs, JXL_CODEC_ID),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        // Isolated TMPDIR + empty PATH + unset env vars -> STATUS_ERR_UNSUPPORTED, no temp files.
        let iso_tmp = tmp.path().join("iso-tmp");
        let empty_path = tmp.path().join("empty-path");
        fs::create_dir(&iso_tmp).unwrap();
        fs::create_dir(&empty_path).unwrap();

        let wb = encode_wire_budget(&budget, 1024 * 1024, 5_000);
        let dec_req = build_lipc_frame(OP_DECODE, &[&wb, &cs]);
        let enc_hdr = encode_image_header_u8(2, 2, 0, 4);
        let enc_req = build_lipc_frame(OP_ENCODE, &[&wb, &enc_hdr, &[1, 2, 3, 4]]);

        for req in [&dec_req, &enc_req] {
            let (status, _) = run_raw_lipc(
                &[],
                &[("TMPDIR", &iso_tmp), ("PATH", &empty_path)],
                &["LIBIMG_JXL_DJXL", "LIBIMG_JXL_CJXL"],
                req,
            );
            assert_eq!(status, STATUS_ERR_UNSUPPORTED);
            assert_eq!(fs::read_dir(&iso_tmp).unwrap().count(), 0);
        }

        // Resolve absolute python path so shims run even when PATH is restricted to bin_dir.
        let bin_dir = tmp.path().join("bin");
        fs::create_dir(&bin_dir).unwrap();
        let py_abs = Command::new(python_bin())
            .args(["-B", "-S", "-c", "import sys; print(sys.executable)"])
            .output()
            .expect("resolve python executable");
        assert!(py_abs.status.success());
        let py_exe = String::from_utf8(py_abs.stdout).unwrap().trim().to_owned();
        let script = ensure_shim_script(tmp.path());
        let write_abs_shim = |dir: &Path, name: &str, role: &str, mode: &str, extra: &str| {
            let p = dir.join(name);
            let body = format!(
                "#!/bin/sh\nexec {} -B -S {} {} {} '' {} \"$@\"\n",
                sh_quote(&py_exe),
                sh_quote(script.to_str().unwrap()),
                sh_quote(role),
                sh_quote(mode),
                sh_quote(extra),
            );
            fs::write(&p, body).unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
            p
        };

        let env_marker = tmp.path().join("env.hit");
        let cli_marker = tmp.path().join("cli.hit");
        let env_djxl = write_abs_shim(
            tmp.path(),
            "env-djxl",
            "djxl",
            "tag_marker",
            env_marker.to_str().unwrap(),
        );
        let cli_djxl = write_abs_shim(
            tmp.path(),
            "cli-djxl",
            "djxl",
            "tag_marker",
            cli_marker.to_str().unwrap(),
        );
        let env_cjxl = write_abs_shim(tmp.path(), "env-cjxl", "cjxl", "ok", "");

        // LIBIMG_JXL_DJXL and LIBIMG_JXL_CJXL resolve with empty PATH.
        assert_eq!(
            run_raw_lipc(
                &[],
                &[
                    ("TMPDIR", &iso_tmp),
                    ("PATH", &empty_path),
                    ("LIBIMG_JXL_DJXL", &env_djxl),
                ],
                &[],
                &dec_req,
            )
            .0,
            STATUS_OK
        );
        assert!(env_marker.exists());
        assert_eq!(
            run_raw_lipc(
                &[],
                &[
                    ("TMPDIR", &iso_tmp),
                    ("PATH", &empty_path),
                    ("LIBIMG_JXL_CJXL", &env_cjxl),
                ],
                &[],
                &enc_req,
            )
            .0,
            STATUS_OK
        );
        assert_eq!(fs::read_dir(&iso_tmp).unwrap().count(), 0);

        // --djxl CLI flag overrides LIBIMG_JXL_DJXL.
        fs::remove_file(&env_marker).unwrap();
        assert_eq!(
            run_raw_lipc(
                &["--djxl", cli_djxl.to_str().unwrap()],
                &[
                    ("TMPDIR", &iso_tmp),
                    ("PATH", &empty_path),
                    ("LIBIMG_JXL_DJXL", &env_djxl),
                ],
                &[],
                &dec_req,
            )
            .0,
            STATUS_OK
        );
        assert!(cli_marker.exists() && !env_marker.exists());

        // PATH lookup for bare `djxl` and `cjxl`.
        write_abs_shim(&bin_dir, "djxl", "djxl", "ok", "");
        write_abs_shim(&bin_dir, "cjxl", "cjxl", "ok", "");
        for req in [&dec_req, &enc_req] {
            assert_eq!(
                run_raw_lipc(
                    &[],
                    &[("TMPDIR", &iso_tmp), ("PATH", &bin_dir)],
                    &["LIBIMG_JXL_DJXL", "LIBIMG_JXL_CJXL"],
                    req,
                )
                .0,
                STATUS_OK
            );
            assert_eq!(fs::read_dir(&iso_tmp).unwrap().count(), 0);
        }
    }

    #[test]
    fn timeout_kills_child_and_cleans_temp_dir() {
        let tmp = TestTempDir::new("timeout");
        let cwd_log = tmp.path().join("cwds.log");
        let djxl_pid = tmp.path().join("djxl.pid");
        let cjxl_pid = tmp.path().join("cjxl.pid");
        let djxl = write_shim(
            tmp.path(),
            "djxl-sleep",
            "djxl",
            "sleep",
            Some(&cwd_log),
            djxl_pid.to_str().unwrap(),
        );
        let cjxl = write_shim(
            tmp.path(),
            "cjxl-sleep",
            "cjxl",
            "sleep",
            Some(&cwd_log),
            cjxl_pid.to_str().unwrap(),
        );

        let budget = test_budget();
        let mut limits = PluginLimits::from_budget(&budget).expect("limits");
        limits.timeout = Duration::from_millis(600);
        let mut ctx = ImgContext::new(budget.clone()).expect("ctx");
        register_jxl_plugin(
            &mut ctx,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                djxl: Some(djxl.clone()),
                cjxl: Some(cjxl),
                ..JxlPluginOptions::default()
            },
        )
        .expect("register");

        let cs = wrap_shim_codestream(2, 2, b"P5\n2 2\n255\n\x00\x00\x00\x00");
        let t0 = Instant::now();
        let res = ctx.decode_bytes(&cs);
        assert!(
            matches!(res, Err(ImgError::BudgetExceeded { .. })),
            "got {res:?}"
        );
        assert!(t0.elapsed() < Duration::from_secs(5), "decode timeout hung");
        assert_pid_gone(&djxl_pid);

        let img = make_pattern_image(2, 2, PixelFormat::GRAY8);
        let t1 = Instant::now();
        let res = ctx.encode_bytes_as_id(&img, JXL_CODEC_ID);
        assert!(
            matches!(res, Err(ImgError::BudgetExceeded { .. })),
            "got {res:?}"
        );
        assert!(t1.elapsed() < Duration::from_secs(5), "encode timeout hung");
        assert_pid_gone(&cjxl_pid);

        // Direct LIPC v1 max_wall_ms enforcement with isolated TMPDIR (no host kill timer).
        let iso_tmp = tmp.path().join("iso-tmp");
        fs::create_dir(&iso_tmp).unwrap();
        let raw_pid = tmp.path().join("raw.pid");
        let djxl_raw = write_shim(
            tmp.path(),
            "djxl-raw-sleep",
            "djxl",
            "sleep",
            Some(&cwd_log),
            raw_pid.to_str().unwrap(),
        );
        let wb = encode_wire_budget(&budget, 1024 * 1024, 600);
        let req = build_lipc_frame(OP_DECODE, &[&wb, &cs]);
        let t2 = Instant::now();
        let (status, _) = run_raw_lipc(
            &["--djxl", djxl_raw.to_str().unwrap()],
            &[("TMPDIR", &iso_tmp)],
            &[],
            &req,
        );
        assert_eq!(status, STATUS_ERR_BUDGET_EXCEEDED);
        assert!(t2.elapsed() < Duration::from_secs(5));
        assert_pid_gone(&raw_pid);
        assert_eq!(fs::read_dir(&iso_tmp).unwrap().count(), 0);

        assert_recorded_cwds_cleaned(&cwd_log, 3);
    }

    #[test]
    fn ratio_bomb_response_cap_and_adversarial_tool_outputs() {
        let tmp = TestTempDir::new("adv");
        let cwd_log = tmp.path().join("cwds.log");
        let trap_marker = tmp.path().join("trap.hit");
        let trap_djxl = write_marker_only_shim(tmp.path(), "djxl-trap", &trap_marker);

        // Pre-spawn ratio bomb: 64x64 (4096 px) in ~5 bytes with max_decompressed_ratio=64.
        let mut ratio_budget = test_budget();
        ratio_budget.max_decompressed_ratio = 64;
        let trap_plugin = jxl_subprocess_plugin(
            ensure_jxl_plugin_bin(),
            PluginLimits::from_budget(&ratio_budget).unwrap(),
            &JxlPluginOptions {
                djxl: Some(trap_djxl.clone()),
                ..JxlPluginOptions::default()
            },
        )
        .unwrap();
        assert!(matches!(
            trap_plugin.decode(&jxl_header_exact(64, 64), &ratio_budget),
            Err(ImgError::BudgetExceeded { .. })
        ));
        assert!(
            !trap_marker.exists(),
            "pre-spawn ratio bomb must not spawn djxl"
        );

        // Pre-spawn max_response_bytes guard: 32x32 (1024 px + 36 B > 512 B).
        let budget = test_budget();
        let mut small_limits = PluginLimits::from_budget(&budget).unwrap();
        small_limits.max_response_bytes = 512;
        let small_trap = jxl_subprocess_plugin(
            ensure_jxl_plugin_bin(),
            small_limits,
            &JxlPluginOptions {
                djxl: Some(trap_djxl),
                ..JxlPluginOptions::default()
            },
        )
        .unwrap();
        let mut padded_32 = jxl_header_exact(32, 32);
        padded_32.resize(1024, 0);
        assert!(matches!(
            small_trap.decode(&padded_32, &budget),
            Err(ImgError::BudgetExceeded { .. })
        ));
        assert!(
            !trap_marker.exists(),
            "pre-spawn response cap must not spawn djxl"
        );

        // Post-spawn ratio bomb: 16x16 (256 px), 100 B input, ratio=4 -> 1 B/px passes (256<=400),
        // RGBA8 (1024 B > 400) rejected.
        let mut post_ratio = test_budget();
        post_ratio.max_decompressed_ratio = 4;
        let mut padded_16 = jxl_header_exact(16, 16);
        padded_16.resize(100, 0);
        let djxl_rgba8 = write_shim(
            tmp.path(),
            "djxl-rgba8",
            "djxl",
            "solid_rgba8",
            Some(&cwd_log),
            "16x16",
        );
        let p = jxl_subprocess_plugin(
            ensure_jxl_plugin_bin(),
            PluginLimits::from_budget(&post_ratio).unwrap(),
            &JxlPluginOptions {
                djxl: Some(djxl_rgba8),
                ..JxlPluginOptions::default()
            },
        )
        .unwrap();
        assert!(matches!(
            p.decode(&padded_16, &post_ratio),
            Err(ImgError::BudgetExceeded { .. })
        ));

        // Post-spawn max_response_bytes guard: 16x16 RGBA16 = 2048 + 36 > 1024 (1 B/px 292 <= 1024).
        let djxl_rgba16 = write_shim(
            tmp.path(),
            "djxl-rgba16",
            "djxl",
            "solid_rgba16",
            Some(&cwd_log),
            "16x16",
        );
        let mut cap_1k = PluginLimits::from_budget(&budget).unwrap();
        cap_1k.max_response_bytes = 1024;
        let p = jxl_subprocess_plugin(
            ensure_jxl_plugin_bin(),
            cap_1k,
            &JxlPluginOptions {
                djxl: Some(djxl_rgba16),
                ..JxlPluginOptions::default()
            },
        )
        .unwrap();
        let mut padded_16_big = jxl_header_exact(16, 16);
        padded_16_big.resize(2048, 0);
        assert!(matches!(
            p.decode(&padded_16_big, &budget),
            Err(ImgError::BudgetExceeded { .. })
        ));

        // Helper for 1x1 adversarial djxl outputs.
        let limits = PluginLimits::from_budget(&budget).unwrap();
        let cs_1x1 = wrap_shim_codestream(1, 1, b"P5\n1 1\n255\n\x42");
        let run_djxl_mode = |name: &str, mode: &str, extra: &str| {
            let shim = write_shim(tmp.path(), name, "djxl", mode, Some(&cwd_log), extra);
            let plugin = jxl_subprocess_plugin(
                ensure_jxl_plugin_bin(),
                limits,
                &JxlPluginOptions {
                    djxl: Some(shim),
                    ..JxlPluginOptions::default()
                },
            )
            .unwrap();
            plugin.decode(&cs_1x1, &budget)
        };

        // Live output-size guard kills a stalling tool immediately (well under 10s).
        let t0 = Instant::now();
        assert!(matches!(
            run_djxl_mode("djxl-stall", "oversize_live_stall", "16384"),
            Err(ImgError::BudgetExceeded { .. })
        ));
        assert!(
            t0.elapsed() < Duration::from_secs(5),
            "live output guard did not kill early"
        );

        assert!(matches!(
            run_djxl_mode("djxl-noisy", "fail_noisy", ""),
            Err(ImgError::IoError { .. })
        ));
        assert_eq!(
            run_djxl_mode("djxl-stdout", "stdout_noise", "")
                .expect("stdout noise ignored")
                .data,
            [0x42]
        );
        let outside = tmp.path().join("outside.pam");
        fs::write(&outside, b"P5\n1 1\n255\n\x99").unwrap();
        assert!(matches!(
            run_djxl_mode("djxl-symlink", "symlink", outside.to_str().unwrap()),
            Err(ImgError::IoError { .. })
        ));
        assert!(matches!(
            run_djxl_mode("djxl-anim", "animated", ""),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            run_djxl_mode("djxl-anim-ext", "animated_djxl", ""),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            run_djxl_mode("djxl-missing", "missing_output", ""),
            Err(ImgError::IoError { .. })
        ));
        assert!(matches!(
            run_djxl_mode("djxl-dims", "wrong_dims", ""),
            Err(ImgError::MalformedContainer { .. })
        ));
        assert!(matches!(
            run_djxl_mode("djxl-maxval", "bad_maxval_sample", ""),
            Err(ImgError::MalformedContainer { .. })
        ));
        assert!(matches!(
            run_djxl_mode("djxl-trail", "trailing_bytes", ""),
            Err(ImgError::MalformedContainer { .. })
        ));

        // Adversarial cjxl outputs.
        let img = make_pattern_image(2, 2, PixelFormat::GRAY8);
        let run_cjxl_mode =
            |name: &str, mode: &str, extra: &str, container: bool, lim: PluginLimits| {
                let shim = write_shim(tmp.path(), name, "cjxl", mode, Some(&cwd_log), extra);
                let plugin = jxl_subprocess_plugin(
                    ensure_jxl_plugin_bin(),
                    lim,
                    &JxlPluginOptions {
                        cjxl: Some(shim),
                        container,
                        ..JxlPluginOptions::default()
                    },
                )
                .unwrap();
                plugin.encode(&img, &budget)
            };
        assert!(matches!(
            run_cjxl_mode("cjxl-magic", "wrong_magic", "", false, limits),
            Err(ImgError::MalformedContainer { .. })
        ));
        assert!(matches!(
            run_cjxl_mode("cjxl-bare", "bare_only", "", true, limits),
            Err(ImgError::MalformedContainer { .. })
        ));
        assert!(matches!(
            run_cjxl_mode("cjxl-dims", "wrong_dims", "", false, limits),
            Err(ImgError::MalformedContainer { .. })
        ));
        assert!(matches!(
            run_cjxl_mode("cjxl-big", "oversize", "2048", false, cap_1k),
            Err(ImgError::BudgetExceeded { .. })
        ));

        assert_recorded_cwds_cleaned(&cwd_log, 16);
    }

    #[test]
    fn stream_source_over_64kib_bare_container_and_early_abort() {
        let tmp = TestTempDir::new("stream");
        let cwd_log = tmp.path().join("cwds.log");
        let djxl = write_shim(tmp.path(), "djxl", "djxl", "ok", Some(&cwd_log), "");
        let cjxl = write_shim(tmp.path(), "cjxl", "cjxl", "ok", Some(&cwd_log), "");

        let budget = test_budget();
        let limits = PluginLimits::from_budget(&budget).unwrap();
        let mut ctx_bare = ImgContext::new(budget.clone()).unwrap();
        register_jxl_plugin(
            &mut ctx_bare,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                djxl: Some(djxl.clone()),
                cjxl: Some(cjxl.clone()),
                container: false,
                ..JxlPluginOptions::default()
            },
        )
        .unwrap();
        let mut ctx_box = ImgContext::new(budget.clone()).unwrap();
        register_jxl_plugin(
            &mut ctx_box,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                djxl: Some(djxl),
                cjxl: Some(cjxl),
                container: true,
                ..JxlPluginOptions::default()
            },
        )
        .unwrap();

        // 160x120 RGBA8 = 76,800 B (> PREFLIGHT_HEADER_WINDOW = 65,536 B).
        let src = make_pattern_image(160, 120, PixelFormat::RGBA8);
        let bare = ctx_bare.encode_bytes_as_id(&src, JXL_CODEC_ID).unwrap();
        let boxed = ctx_box.encode_bytes_as_id(&src, JXL_CODEC_ID).unwrap();
        let jxlp_big = jxl_container(&[
            make_jxlp(0, false, &bare[..40_000]),
            make_jxlp(1, true, &bare[40_000..]),
        ]);
        for (label, blob) in [("bare", &bare), ("jxlc", &boxed), ("jxlp", &jxlp_big)] {
            assert!(
                blob.len() > PREFLIGHT_HEADER_WINDOW,
                "{label} must exceed 64 KiB (got {})",
                blob.len()
            );

            let count = Arc::new(AtomicU64::new(0));
            let stream = StreamSource::new(CountingReader {
                inner: Cursor::new(blob.clone()),
                bytes_read: count.clone(),
            });
            let rep = ctx_bare.probe_source(&stream).expect("probe_source >64KiB");
            assert_eq!(rep.container, ContainerKind::Jxl);
            assert_eq!((rep.width, rep.height), (Some(160), Some(120)), "{label}");
            assert!(
                count.load(Ordering::Relaxed) <= PREFLIGHT_HEADER_WINDOW as u64,
                "{label}: probe_source read {} bytes",
                count.load(Ordering::Relaxed)
            );

            let (dec_unknown, io_unknown) = ctx_bare
                .decode_source(&StreamSource::new(Cursor::new(blob.clone())))
                .expect("decode_source unknown len");
            assert_eq!(dec_unknown.data, src.data, "{label} unknown len parity");
            assert_eq!(io_unknown.bytes_read, blob.len() as u64);

            let (dec_known, io_known) = ctx_bare
                .decode_source(&StreamSource::with_len(
                    Cursor::new(blob.clone()),
                    blob.len() as u64,
                ))
                .expect("decode_source known len");
            assert_eq!(dec_known.data, src.data, "{label} known len parity");
            assert_eq!(io_known.bytes_read, blob.len() as u64);
        }

        // Container with a 70 KiB leading `free` box so `jxlc` begins past 64 KiB.
        let delayed = jxl_container(&[
            make_box(b"free", &vec![0u8; 70 * 1024]),
            make_box(b"jxlc", &bare),
        ]);
        let rep = ctx_bare
            .probe_source(&StreamSource::new(Cursor::new(delayed.clone())))
            .expect("probe_source delayed jxlc");
        assert_eq!(rep.container, ContainerKind::Jxl);
        assert_eq!((rep.width, rep.height), (None, None));
        let (dec_delayed, _) = ctx_bare
            .decode_source(&StreamSource::new(Cursor::new(delayed)))
            .expect("decode_source delayed jxlc");
        assert_eq!(dec_delayed.data, src.data);

        // > 64 KiB ISOBMFF JXL container dimension bomb aborts inside the 64 KiB header window
        // before buffering the rest of the stream and without spawning djxl.
        let marker = tmp.path().join("bomb-djxl.hit");
        let trap = write_marker_only_shim(tmp.path(), "djxl-trap", &marker);
        let mut ctx_trap = ImgContext::new(budget).unwrap();
        register_jxl_plugin(
            &mut ctx_trap,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                djxl: Some(trap),
                ..JxlPluginOptions::default()
            },
        )
        .unwrap();
        let mut bomb_cs = jxl_header_exact(50_000, 50_000);
        bomb_cs.resize(128 * 1024, 0);
        let bomb_box = jxl_container(&[make_box(b"jxlc", &bomb_cs)]);
        let count = Arc::new(AtomicU64::new(0));
        let stream = StreamSource::new(CountingReader {
            inner: Cursor::new(bomb_box),
            bytes_read: count.clone(),
        });
        assert!(matches!(
            ctx_trap.decode_source(&stream),
            Err(ImgError::BudgetExceeded { .. })
        ));
        assert!(
            count.load(Ordering::Relaxed) <= PREFLIGHT_HEADER_WINDOW as u64,
            "bomb read {} bytes (expected <= {PREFLIGHT_HEADER_WINDOW})",
            count.load(Ordering::Relaxed)
        );
        assert!(!marker.exists(), "djxl must not spawn on streaming bomb");

        assert_recorded_cwds_cleaned(&cwd_log, 9);
    }

    fn jxl_header_with_meta(
        w: u32,
        h: u32,
        orientation: u8,
        anim: bool,
        is_float: bool,
        want_icc: bool,
    ) -> Vec<u8> {
        let mut bw = LsbBitWriter::new();
        bw.write_bits(0, 1);
        bw.write_jxl_dim(h);
        bw.write_bits(0, 3);
        bw.write_jxl_dim(w);
        bw.write_bits(0, 1); // all_default = 0
        let extra = orientation != 1 || anim;
        bw.write_bits(u32::from(extra), 1);
        if extra {
            bw.write_bits(u32::from(orientation - 1), 3);
            bw.write_bits(0, 1); // have_intrinsic_size
            bw.write_bits(0, 1); // have_preview
            bw.write_bits(u32::from(anim), 1);
            if anim {
                bw.write_bits(0, 2);
                bw.write_bits(0, 2);
                bw.write_bits(0, 2);
                bw.write_bits(0, 1);
            }
        }
        if is_float {
            bw.write_bits(1, 1);
            bw.write_bits(0, 2);
            bw.write_bits(7, 4);
        } else {
            bw.write_bits(0, 1);
            bw.write_bits(0, 2);
        }
        bw.write_bits(1, 1); // modular_16bit_buffers
        bw.write_bits(0, 2); // num_extra_channels = 0
        bw.write_bits(0, 1); // xyb_encoded = 0
        if want_icc {
            bw.write_bits(0, 1);
            bw.write_bits(1, 1);
            bw.write_bits(0, 2);
        } else {
            bw.write_bits(1, 1);
        }
        if extra {
            bw.write_bits(1, 1); // tone_mapping all_default = 1
        }
        bw.write_bits(0, 2); // extensions = 0
        bw.write_bits(1, 1); // default_transform = 1
        bw.finish_codestream()
    }

    #[test]
    fn m19_jxl_f32_pfm_metadata_orientation_and_adversarial() {
        let tmp = TestTempDir::new("m19-jxl");
        let cwd_log = tmp.path().join("cwds.log");
        let djxl = write_shim(tmp.path(), "djxl", "djxl", "ok", Some(&cwd_log), "");
        let cjxl = write_shim(tmp.path(), "cjxl", "cjxl", "ok", Some(&cwd_log), "");
        let budget = test_budget();
        let limits = PluginLimits::default();

        let mut ctx = ImgContext::new(budget.clone()).expect("ctx");
        register_jxl_plugin(
            &mut ctx,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                djxl: Some(djxl),
                cjxl: Some(cjxl),
                ..JxlPluginOptions::default()
            },
        )
        .expect("register");

        // F32 Gray and RGB HDR round-trip (LE write -> BE PFM from shim -> exact LE bits).
        for (fmt, vals) in [
            (
                PixelFormat::new(ChannelLayout::Gray, SampleType::F32, BitDepth::B32, false)
                    .unwrap(),
                vec![0.0f32, -0.25, 1.5, 4.25, 10.0, 0.0625],
            ),
            (
                PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false)
                    .unwrap(),
                vec![
                    0.0, 0.5, 1.0, 2.5, -0.25, 10.0, 0.125, 0.75, 1.5, 3.25, -0.0, 0.0625, 8.0,
                    -1.5, 0.25, 100.0, 0.0, 1.0,
                ],
            ),
        ] {
            let mut spec = ImageSpec::new(2, 3, fmt).expect("spec");
            spec.exif = Some(Arc::from(b"II*\0\x08\0\0\0".as_slice()));
            let mut data = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let img =
                DecodedImage::new(spec, DecodeCapabilities::default(), data.clone()).expect("img");
            let enc = ctx.encode_bytes_as_id(&img, JXL_CODEC_ID).expect("enc f32");
            assert!(enc.starts_with(&JXL_CONTAINER_MAGIC));
            let dec = ctx.decode_bytes(&enc).expect("dec f32");
            assert_eq!(dec.spec.format, fmt);
            assert_eq!(dec.data, data);
            assert_eq!(
                dec.spec.exif.as_deref(),
                Some(b"II*\0\x08\0\0\0".as_slice())
            );
        }

        // GrayAlpha F32 remains unsupported (PFM is Gray/Rgb only).
        let ga_f32 = make_pattern_image(
            2,
            2,
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::F32,
                BitDepth::B32,
                false,
            )
            .unwrap(),
        );
        assert!(matches!(
            ctx.encode_bytes_as_id(&ga_f32, JXL_CODEC_ID),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        // Preflight reports ImageMetadata orientation across 1-byte-split jxlp boxes.
        let orient_cs = jxl_header_with_meta(16, 8, 6, false, false, false);
        let parts: Vec<Vec<u8>> = orient_cs
            .iter()
            .enumerate()
            .map(|(i, &b)| make_jxlp(i as u32, i + 1 == orient_cs.len(), &[b]))
            .collect();
        let orient_box = jxl_container(&parts);
        let wb = encode_wire_budget(
            &budget,
            limits.max_response_bytes,
            limits.timeout.as_millis() as u64,
        );
        let frame = build_lipc_frame(OP_PREFLIGHT, &[&wb, &orient_box]);
        let (st, payload) = run_raw_lipc(&[], &[], &[], &frame);
        assert_eq!(st, STATUS_OK);
        assert_eq!(payload[1], 6, "expected orientation 6 from split jxlp");

        // Animated ImageMetadata and duplicate/nested jxll & duplicate jbrd reject pre-spawn.
        let marker = tmp.path().join("trap");
        let trap = write_marker_only_shim(tmp.path(), "djxl-trap", &marker);
        let mut ctx_trap = ImgContext::new(budget.clone()).expect("ctx_trap");
        register_jxl_plugin(
            &mut ctx_trap,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                djxl: Some(trap),
                ..JxlPluginOptions::default()
            },
        )
        .expect("reg trap");
        let anim_cs = jxl_header_with_meta(4, 4, 1, true, false, false);
        assert!(matches!(
            ctx_trap.decode_bytes(&anim_cs),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        for bad in [
            jxl_container(&[
                make_box(b"jxll", &[5]),
                make_box(b"jxll", &[10]),
                make_box(b"jxlc", &orient_cs),
            ]),
            jxl_container(&[
                make_box(b"jumb", &make_box(b"jxll", &[5])),
                make_box(b"jxlc", &orient_cs),
            ]),
            jxl_container(&[
                make_box(b"jbrd", b"1"),
                make_box(b"jbrd", b"2"),
                make_box(b"jxlc", &orient_cs),
            ]),
        ] {
            assert!(matches!(
                ctx_trap.decode_bytes(&bad),
                Err(ImgError::MalformedContainer { .. })
            ));
        }
        assert!(
            !marker.exists(),
            "djxl must not spawn on pre-rejected inputs"
        );

        // Adversarial ICC symlink, oversized ICC, and NaN PFM scale.
        let secret = tmp.path().join("secret.icc");
        fs::write(&secret, b"SECRET_ICC").expect("secret");
        let icc_cs = jxl_header_with_meta(1, 1, 1, false, false, true);
        let f32_cs = jxl_header_with_meta(1, 1, 1, false, true, false);
        for (name, mode, extra, input, tight_meta) in [
            (
                "icc-sym",
                "icc_symlink",
                secret.to_str().unwrap(),
                &icc_cs,
                None,
            ),
            ("icc-big", "icc_oversize", "2048", &icc_cs, Some(1024u64)),
            ("pfm-nan", "pfm_bad_scale", "", &f32_cs, None),
        ] {
            let bad_djxl = write_shim(tmp.path(), name, "djxl", mode, None, extra);
            let mut b = budget.clone();
            if let Some(m) = tight_meta {
                b.max_metadata_bytes = m;
            }
            let mut c = ImgContext::new(b).expect("c");
            register_jxl_plugin(
                &mut c,
                ensure_jxl_plugin_bin(),
                limits,
                &JxlPluginOptions {
                    djxl: Some(bad_djxl),
                    ..JxlPluginOptions::default()
                },
            )
            .expect("reg");
            let res = c.decode_bytes(input);
            if mode == "icc_oversize" {
                assert!(
                    matches!(res, Err(ImgError::BudgetExceeded { .. })),
                    "{name}: {res:?}"
                );
            } else {
                assert!(res.is_err(), "{name} must fail");
            }
        }

        assert_recorded_cwds_cleaned(&cwd_log, 4);
    }

    #[test]
    fn m19_jxl_real_cjxl_djxl_blackbox_when_configured() {
        let (Ok(djxl), Ok(cjxl)) = (
            std::env::var("LIBIMG_TEST_REAL_DJXL"),
            std::env::var("LIBIMG_TEST_REAL_CJXL"),
        ) else {
            return;
        };
        let budget = ResourceBudget::default();
        let limits = PluginLimits {
            timeout: Duration::from_secs(30),
            ..PluginLimits::default()
        };
        let mut ctx = ImgContext::new(budget).expect("ctx");
        register_jxl_plugin(
            &mut ctx,
            ensure_jxl_plugin_bin(),
            limits,
            &JxlPluginOptions {
                djxl: Some(PathBuf::from(&djxl)),
                cjxl: Some(PathBuf::from(&cjxl)),
                ..JxlPluginOptions::default()
            },
        )
        .expect("register real jxl");

        // Lossless bit-exact round-trip across U8, U16 (all 4 layouts) and F32 (Gray, Rgb).
        for fmt in [
            PixelFormat::GRAY8,
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U8,
                BitDepth::B8,
                false,
            )
            .unwrap(),
            PixelFormat::RGB8,
            PixelFormat::RGBA8,
            PixelFormat::GRAY16,
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U16,
                BitDepth::B16,
                false,
            )
            .unwrap(),
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap(),
            PixelFormat::RGBA16,
        ] {
            let src = make_pattern_image(7, 5, fmt);
            let enc = ctx
                .encode_bytes_as_id(&src, JXL_CODEC_ID)
                .expect("real enc");
            let dec = ctx.decode_bytes(&enc).expect("real dec");
            assert_eq!(dec.spec.format, fmt, "fmt mismatch {fmt:?}");
            assert_eq!(dec.data, src.data, "pixel mismatch {fmt:?}");
        }
        for (fmt, vals) in [
            (
                PixelFormat::new(ChannelLayout::Gray, SampleType::F32, BitDepth::B32, false)
                    .unwrap(),
                vec![0.0f32, 0.5, -0.25, 1.5, 4.25, 10.0],
            ),
            (
                PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false)
                    .unwrap(),
                vec![
                    0.0, 0.5, 1.0, 2.5, -0.25, 10.0, 0.125, 0.75, 1.5, 3.25, 0.0, 0.0625, 8.0,
                    -1.5, 0.25, 100.0, 0.0, 1.0,
                ],
            ),
        ] {
            let spec = ImageSpec::new(2, 3, fmt).expect("spec");
            let data: Vec<u8> = vals.into_iter().flat_map(f32::to_le_bytes).collect();
            let src =
                DecodedImage::new(spec, DecodeCapabilities::default(), data.clone()).expect("src");
            let enc = ctx
                .encode_bytes_as_id(&src, JXL_CODEC_ID)
                .expect("real f32 enc");
            let dec = ctx.decode_bytes(&enc).expect("real f32 dec");
            assert_eq!(dec.spec.format, fmt, "f32 fmt mismatch {fmt:?}");
            assert_eq!(dec.data, data, "f32 bit mismatch {fmt:?}");
        }

        // Optional real corpus fixtures + ICC/EXIF preservation round-trip.
        if let Ok(dir) = std::env::var("LIBIMG_TEST_REAL_JXL_CORPUS") {
            let dir = PathBuf::from(dir);
            let bikes = fs::read(dir.join("real_s1_bicycles_jxl")).expect("bikes");
            let dec_b = ctx.decode_bytes(&bikes).expect("decode bicycles");
            assert_eq!((dec_b.spec.width, dec_b.spec.height), (1024, 631));
            assert_eq!(dec_b.spec.format, PixelFormat::RGB8);

            let patches = fs::read(dir.join("real_s1_patches_jxl")).expect("patches");
            let dec_p = ctx.decode_bytes(&patches).expect("decode patches");
            assert_eq!((dec_p.spec.width, dec_p.spec.height), (1600, 1096));
            assert_eq!(dec_p.spec.format, PixelFormat::RGBA8);
            let exif = dec_p.spec.exif.clone().expect("patches exif");
            assert!(!exif.is_empty());
            let icc = dec_p.spec.color.icc_profile.clone().expect("patches icc");
            assert!(!icc.is_empty());

            // Round-trip real ICC + EXIF through cjxl/djxl.
            let mut rt = make_pattern_image(4, 4, PixelFormat::RGB8);
            rt.spec.color.icc_profile = Some(icc.clone());
            rt.spec.exif = Some(exif.clone());
            let enc_rt = ctx
                .encode_bytes_as_id(&rt, JXL_CODEC_ID)
                .expect("enc icc+exif");
            let dec_rt = ctx.decode_bytes(&enc_rt).expect("dec icc+exif");
            assert_eq!(dec_rt.data, rt.data);
            assert_eq!(dec_rt.spec.exif.as_deref(), Some(exif.as_ref()));

            // Also verify 2924-byte custom ICC if provided.
            if let Ok(icc_path) = std::env::var("LIBIMG_TEST_REAL_JXL_ICC") {
                let custom_icc: Arc<[u8]> = Arc::from(fs::read(icc_path).expect("custom icc"));
                rt.spec.color.icc_profile = Some(custom_icc.clone());
                let enc_c = ctx
                    .encode_bytes_as_id(&rt, JXL_CODEC_ID)
                    .expect("enc custom icc");
                let dec_c = ctx.decode_bytes(&enc_c).expect("dec custom icc");
                assert_eq!(dec_c.data, rt.data);
                assert_eq!(
                    dec_c.spec.color.icc_profile.as_deref(),
                    Some(custom_icc.as_ref())
                );
                assert_eq!(dec_c.spec.exif.as_deref(), Some(exif.as_ref()));
            }

            // Bomb fixture must be rejected cleanly.
            let bomb = fs::read(dir.join("bomb_b8_jxl_modular_amp")).expect("bomb");
            assert!(ctx.decode_bytes(&bomb).is_err(), "bomb must fail");
        }
    }
}
