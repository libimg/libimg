-- libimg Benchmark Telemetry Database Schema (v1)
-- Canonical source of truth embedded by crates/libimg-bench-schema.
-- Required connection pragmas:
--   PRAGMA journal_mode = DELETE;
--   PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY NOT NULL,
    started_at_utc  TEXT NOT NULL,
    finished_at_utc TEXT,
    git_sha         TEXT NOT NULL,
    suite_id        TEXT NOT NULL,
    corpus_slice    TEXT NOT NULL CHECK (corpus_slice IN ('ci_fast', 'full', 'adversarial')),
    schema_version  TEXT NOT NULL,
    notes           TEXT,
    raw_json        TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS machines (
    host_env_sha256   TEXT PRIMARY KEY NOT NULL CHECK (length(host_env_sha256) = 64),
    machine_id        TEXT NOT NULL,
    os                TEXT NOT NULL,
    arch              TEXT NOT NULL,
    cpu_model         TEXT NOT NULL,
    physical_cores    INTEGER NOT NULL CHECK (physical_cores >= 1),
    logical_cores     INTEGER NOT NULL CHECK (logical_cores >= 1),
    ram_bytes         INTEGER NOT NULL CHECK (ram_bytes >= 1),
    gpu_vendor        TEXT,
    gpu_adapter       TEXT,
    gpu_backend       TEXT,
    wasm_host_kind    TEXT,
    wasm_host_version TEXT,
    raw_json          TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS binaries (
    binary_spec_sha256    TEXT PRIMARY KEY NOT NULL CHECK (length(binary_spec_sha256) = 64),
    binary_id             TEXT NOT NULL,
    library_name          TEXT NOT NULL,
    version_or_commit     TEXT NOT NULL,
    license               TEXT NOT NULL,
    unsafe_tier           TEXT NOT NULL CHECK (unsafe_tier IN ('forbid_unsafe', 'isolated_simd_asm', 'ipc_sandboxed', 'native_c_cpp')),
    fairness_tier         TEXT NOT NULL CHECK (fairness_tier IN ('matched_llvm', 'upstream_default', 'pure_safe', 'wasm_simd128', 'wasm_scalar', 'browser_webgpu')),
    compiler              TEXT NOT NULL,
    opt_level             TEXT NOT NULL,
    target_cpu            TEXT NOT NULL,
    allocator             TEXT NOT NULL,
    wasm_raw_bytes        INTEGER,
    wasm_gzip_bytes       INTEGER,
    wasm_brotli_bytes     INTEGER,
    wasm_features_profile TEXT,
    raw_json              TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS inputs (
    input_spec_sha256 TEXT PRIMARY KEY NOT NULL CHECK (length(input_spec_sha256) = 64),
    input_id          TEXT NOT NULL,
    corpus_slice      TEXT NOT NULL CHECK (corpus_slice IN ('ci_fast', 'full', 'adversarial')),
    bomb_class        TEXT CHECK (bomb_class IS NULL OR bomb_class IN (
        'b1_png_deflate', 'b2_extreme_aspect_overflow', 'b3_jpeg_scan_bomb',
        'b4_cyclic_ifd_chain', 'b5_metadata_chunk_bomb', 'b6_animated_frame_bomb',
        'b7_isobmff_grid_box_loop', 'b8_jxl_modular_amp', 'b9_exr_corrupt_chunk',
        'b10_truncated_or_opcode_overflow', 'oss_fuzz', 'damaged_corpus'
    )),
    size_class        TEXT NOT NULL CHECK (size_class IN ('S0', 'S1', 'S2', 'S3', 'S4', 'strip')),
    format_family     TEXT NOT NULL,
    format_variant    TEXT NOT NULL,
    bitstream_tier    TEXT NOT NULL CHECK (bitstream_tier IN ('A', 'A-', 'B', 'C+', 'C', 'C-')),
    width             INTEGER NOT NULL CHECK (width >= 1),
    height            INTEGER NOT NULL CHECK (height >= 1),
    frames            INTEGER NOT NULL CHECK (frames >= 1),
    channels          INTEGER NOT NULL CHECK (channels >= 1),
    sample_type       TEXT NOT NULL,
    byte_len          INTEGER NOT NULL CHECK (byte_len >= 0),
    transport_profile TEXT NOT NULL CHECK (transport_profile IN ('T_mem', 'T_warm_fs', 'T_cold_ooc', 'T_stream', 'T_range_http')),
    mask_topology     TEXT CHECK (mask_topology IS NULL OR mask_topology IN ('T1', 'T2', 'T3', 'T4', 'T5')),
    mask_alpha        REAL CHECK (mask_alpha IS NULL OR (mask_alpha >= 0.0 AND mask_alpha <= 1.0)),
    raw_json          TEXT NOT NULL,
    CHECK (corpus_slice != 'adversarial' OR bomb_class IS NOT NULL)
) STRICT;

CREATE TABLE IF NOT EXISTS tests (
    test_spec_sha256  TEXT PRIMARY KEY NOT NULL CHECK (length(test_spec_sha256) = 64),
    test_id           TEXT NOT NULL,
    tier              TEXT NOT NULL CHECK (tier IN ('micro_kernel', 'pipeline', 'e2e_serving')),
    comparison_mode   TEXT NOT NULL CHECK (comparison_mode IN ('bit_exact', 'kernel_equivalent', 'task_equivalent')),
    op_kind           TEXT NOT NULL CHECK (op_kind IN ('builtin_dag', 'compiled_kernel')),
    working_precision TEXT NOT NULL,
    transfer_space    TEXT NOT NULL,
    alpha_mode        TEXT NOT NULL,
    oracle_class      TEXT NOT NULL CHECK (oracle_class IN ('Class1', 'Class2', 'Class3', 'Class4', 'Class5')),
    multi_rep_regime  TEXT CHECK (multi_rep_regime IS NULL OR multi_rep_regime IN ('R0', 'R1', 'R2', 'R3', 'R4', 'R5')),
    raw_json          TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS trials (
    trial_spec_sha256  TEXT PRIMARY KEY NOT NULL CHECK (length(trial_spec_sha256) = 64),
    trial_id           TEXT NOT NULL,
    binary_spec_sha256 TEXT NOT NULL REFERENCES binaries(binary_spec_sha256),
    input_spec_sha256  TEXT NOT NULL REFERENCES inputs(input_spec_sha256),
    test_spec_sha256   TEXT NOT NULL REFERENCES tests(test_spec_sha256),
    host_env_sha256    TEXT NOT NULL REFERENCES machines(host_env_sha256),
    threads            INTEGER NOT NULL CHECK (threads >= 1),
    worker_pool_m      INTEGER NOT NULL CHECK (worker_pool_m >= 1),
    inner_threads_n    INTEGER NOT NULL CHECK (inner_threads_n >= 1),
    raw_json           TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS results (
    result_id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                     TEXT NOT NULL REFERENCES runs(run_id),
    trial_spec_sha256          TEXT NOT NULL REFERENCES trials(trial_spec_sha256),
    trial_id                   TEXT NOT NULL,
    trial_date_utc             TEXT NOT NULL,
    started_at_utc             TEXT NOT NULL,
    finished_at_utc            TEXT NOT NULL,
    pre_temp_c                 REAL,
    post_temp_c                REAL,
    pre_freq_mhz               REAL,
    post_freq_mhz              REAL,
    valid_for_ranking          INTEGER NOT NULL CHECK (valid_for_ranking IN (0, 1)),
    fidelity_passed            INTEGER NOT NULL CHECK (fidelity_passed IN (0, 1)),
    budget_honored             INTEGER NOT NULL CHECK (budget_honored IN (0, 1)),
    leaked_bytes               INTEGER NOT NULL CHECK (leaked_bytes >= 0),
    crash_or_ub                INTEGER NOT NULL CHECK (crash_or_ub IN (0, 1)),
    abort_latency_ns           INTEGER CHECK (abort_latency_ns IS NULL OR abort_latency_ns >= 0),
    abort_peak_bytes           INTEGER CHECK (abort_peak_bytes IS NULL OR abort_peak_bytes >= 0),
    sanitizer_mode             TEXT NOT NULL CHECK (sanitizer_mode IN ('none', 'asan', 'msan', 'ubsan', 'asan_ubsan', 'wasm_san')),
    median_ns                  INTEGER NOT NULL CHECK (median_ns >= 0),
    mad_ns                     INTEGER NOT NULL CHECK (mad_ns >= 0),
    iqr_ns                     INTEGER NOT NULL CHECK (iqr_ns >= 0),
    ci95_low_ns                INTEGER NOT NULL CHECK (ci95_low_ns >= 0),
    ci95_high_ns               INTEGER NOT NULL CHECK (ci95_high_ns >= 0),
    p95_ns                     INTEGER NOT NULL CHECK (p95_ns >= 0),
    p99_ns                     INTEGER NOT NULL CHECK (p99_ns >= 0),
    cpu_time_ns                INTEGER NOT NULL CHECK (cpu_time_ns >= 0),
    src_mp_s                   REAL NOT NULL CHECK (src_mp_s >= 0.0),
    dst_mp_s                   REAL NOT NULL CHECK (dst_mp_s >= 0.0),
    vm_hwm_bytes               INTEGER NOT NULL CHECK (vm_hwm_bytes >= 0),
    peak_live_bytes            INTEGER NOT NULL CHECK (peak_live_bytes >= 0),
    wsa                        REAL NOT NULL CHECK (wsa >= 0.0),
    temp_disk_bytes            INTEGER NOT NULL CHECK (temp_disk_bytes >= 0),
    bytes_read                 INTEGER NOT NULL CHECK (bytes_read >= 0),
    read_amplification         REAL CHECK (read_amplification IS NULL OR read_amplification >= 0.0),
    total_energy_uj            INTEGER CHECK (total_energy_uj IS NULL OR total_energy_uj >= 0),
    edp_j_s                    REAL CHECK (edp_j_s IS NULL OR edp_j_s >= 0.0),
    ssimulacra2                REAL,
    butteraugli                REAL,
    de00_p95                   REAL,
    gpu_t_cold_init_ns         INTEGER,
    gpu_t_kernel_pipelined_ns  INTEGER,
    gpu_t_e2e_host_pinned_ns   INTEGER,
    wasm_fetch_compile_ms      REAL,
    wasm_instantiate_ms        REAL,
    raw_json                   TEXT NOT NULL,
    UNIQUE (run_id, trial_spec_sha256),
    CHECK (valid_for_ranking = 0 OR (fidelity_passed = 1 AND budget_honored = 1 AND leaked_bytes = 0 AND crash_or_ub = 0))
) STRICT;

CREATE INDEX IF NOT EXISTS idx_results_trial_date ON results(trial_id, trial_date_utc);
CREATE INDEX IF NOT EXISTS idx_results_valid_ranking ON results(valid_for_ranking, trial_spec_sha256);
CREATE INDEX IF NOT EXISTS idx_trials_dims ON trials(binary_spec_sha256, input_spec_sha256, test_spec_sha256, host_env_sha256);

-- 1. Latest valid leaderboard rows per trial_spec_sha256 partitioned by tier & fairness_tier
CREATE VIEW IF NOT EXISTS v_leaderboard AS
WITH latest_valid AS (
    SELECT
        r.*,
        ROW_NUMBER() OVER (
            PARTITION BY r.trial_spec_sha256
            ORDER BY r.trial_date_utc DESC, r.finished_at_utc DESC, r.result_id DESC
        ) AS rn
    FROM results r
    WHERE r.valid_for_ranking = 1
)
SELECT
    r.run_id,
    r.trial_date_utc,
    r.trial_spec_sha256,
    r.trial_id,
    t.tier,
    t.comparison_mode,
    b.binary_id,
    b.library_name,
    b.version_or_commit,
    b.unsafe_tier,
    b.fairness_tier,
    i.corpus_slice,
    i.input_id,
    i.format_family,
    i.size_class,
    i.transport_profile,
    m.machine_id,
    m.arch,
    tr.threads,
    r.median_ns,
    r.mad_ns,
    r.src_mp_s,
    r.vm_hwm_bytes,
    r.peak_live_bytes,
    r.wsa,
    r.bytes_read,
    r.read_amplification,
    r.ssimulacra2,
    r.butteraugli,
    r.de00_p95,
    r.total_energy_uj,
    r.edp_j_s,
    r.gpu_t_kernel_pipelined_ns,
    r.gpu_t_e2e_host_pinned_ns,
    r.budget_honored,
    r.crash_or_ub,
    r.leaked_bytes
FROM latest_valid r
JOIN trials tr   ON tr.trial_spec_sha256 = r.trial_spec_sha256
JOIN binaries b  ON b.binary_spec_sha256 = tr.binary_spec_sha256
JOIN inputs i    ON i.input_spec_sha256 = tr.input_spec_sha256
JOIN tests t     ON t.test_spec_sha256 = tr.test_spec_sha256
JOIN machines m  ON m.host_env_sha256 = tr.host_env_sha256
WHERE r.rn = 1
  AND i.corpus_slice != 'adversarial'
  AND i.bomb_class IS NULL;

-- 2. Corpus throughput & memory rollup over latest valid rows by library / format / size / tier
-- (Exact geometric mean `geomean_src_mp_s` is computed by `TelemetryDb::corpus_geomean_rates()`
--  so this view remains 100% portable across SQLite builds without SQLITE_ENABLE_MATH_FUNCTIONS.)
CREATE VIEW IF NOT EXISTS v_corpus_rates AS
SELECT
    library_name,
    unsafe_tier,
    fairness_tier,
    corpus_slice,
    format_family,
    size_class,
    transport_profile,
    tier,
    threads,
    COUNT(*) AS n_trials,
    AVG(src_mp_s) AS avg_src_mp_s,
    MIN(src_mp_s) AS min_src_mp_s,
    MAX(src_mp_s) AS max_src_mp_s,
    AVG(vm_hwm_bytes) AS avg_vm_hwm_bytes,
    AVG(read_amplification) AS avg_read_amplification
FROM v_leaderboard
GROUP BY
    library_name,
    unsafe_tier,
    fairness_tier,
    corpus_slice,
    format_family,
    size_class,
    transport_profile,
    tier,
    threads;

-- 3. Speed x Quality x Memory x Energy Pareto projection over latest valid rows
CREATE VIEW IF NOT EXISTS v_pareto_slices AS
SELECT
    run_id,
    trial_id,
    binary_id,
    library_name,
    version_or_commit,
    unsafe_tier,
    tier,
    comparison_mode,
    format_family,
    size_class,
    machine_id,
    src_mp_s,
    vm_hwm_bytes,
    peak_live_bytes,
    total_energy_uj,
    edp_j_s,
    ssimulacra2,
    butteraugli,
    de00_p95,
    gpu_t_kernel_pipelined_ns,
    gpu_t_e2e_host_pinned_ns
FROM v_leaderboard;

-- 4. Time-ordered CI regression series across all runs
CREATE VIEW IF NOT EXISTS v_regression_series AS
SELECT
    r.trial_date_utc,
    rn.git_sha,
    r.run_id,
    r.trial_id,
    b.binary_id,
    b.library_name,
    b.version_or_commit,
    b.unsafe_tier,
    m.machine_id,
    tr.host_env_sha256,
    r.median_ns,
    r.mad_ns,
    r.src_mp_s,
    r.vm_hwm_bytes,
    r.valid_for_ranking,
    r.budget_honored,
    r.crash_or_ub,
    r.leaked_bytes
FROM results r
JOIN runs rn    ON rn.run_id = r.run_id
JOIN trials tr  ON tr.trial_spec_sha256 = r.trial_spec_sha256
JOIN binaries b ON b.binary_spec_sha256 = tr.binary_spec_sha256
JOIN machines m ON m.host_env_sha256 = tr.host_env_sha256
ORDER BY r.trial_date_utc ASC, r.result_id ASC;

-- 5. Web/WASM bundle footprint & startup latency view (latest valid ranking rows)
CREATE VIEW IF NOT EXISTS v_wasm_bundles AS
WITH latest_valid_wasm AS (
    SELECT
        r.*,
        ROW_NUMBER() OVER (
            PARTITION BY r.trial_spec_sha256
            ORDER BY r.trial_date_utc DESC, r.finished_at_utc DESC, r.result_id DESC
        ) AS rn
    FROM results r
    WHERE r.valid_for_ranking = 1
)
SELECT
    r.run_id,
    r.trial_date_utc,
    b.binary_id,
    b.library_name,
    b.version_or_commit,
    b.fairness_tier,
    b.wasm_features_profile,
    b.wasm_raw_bytes,
    b.wasm_gzip_bytes,
    b.wasm_brotli_bytes,
    m.wasm_host_kind,
    m.wasm_host_version,
    r.wasm_fetch_compile_ms,
    r.wasm_instantiate_ms,
    r.src_mp_s,
    r.vm_hwm_bytes,
    r.valid_for_ranking
FROM latest_valid_wasm r
JOIN trials tr  ON tr.trial_spec_sha256 = r.trial_spec_sha256
JOIN binaries b ON b.binary_spec_sha256 = tr.binary_spec_sha256
JOIN machines m ON m.host_env_sha256 = tr.host_env_sha256
WHERE r.rn = 1 AND (b.wasm_raw_bytes IS NOT NULL OR r.wasm_instantiate_ms IS NOT NULL);

-- ============================================================================
-- Unified M20 SOTA comparative telemetry table (additive, backward-compatible)
-- ============================================================================
-- Note: additive columns on `machines` (unified_memory, unified_memory_bytes,
-- memory_architecture, performance_cores, efficiency_cores, is_apple_gpu,
-- target_capabilities_json) and `results` (psnr_db, stripe_psnr_db, fc_rms,
-- de00_mean, hl_rmse, output_sha256, gpu_vram_peak_bytes,
-- gpu_t_e2e_unified_shared_ns), plus `v_sota_latest`, are applied idempotently
-- by `TelemetryDb::migrate()` via `ALTER TABLE ... ADD COLUMN` so fresh and
-- migrated legacy v1 databases share byte-identical `sqlite_master` DDL while
-- leaving every historical row untouched.
CREATE TABLE IF NOT EXISTS sota_results (
    sota_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL REFERENCES runs(run_id),
    host_env_sha256   TEXT NOT NULL REFERENCES machines(host_env_sha256),
    recorded_at_utc   TEXT NOT NULL,
    category          TEXT NOT NULL CHECK (category IN (
        'codecs', 'jxl', 'raw', 'color_science',
        'wgpu_tiled', 'burst_hdr', 'wasm_bundle', 'wasm_simd128'
    )),
    workload_id       TEXT NOT NULL,
    input_id          TEXT NOT NULL,
    format_family     TEXT NOT NULL,
    format_variant    TEXT NOT NULL,
    vendor            TEXT,
    width             INTEGER NOT NULL CHECK (width >= 0),
    height            INTEGER NOT NULL CHECK (height >= 0),
    frames            INTEGER NOT NULL CHECK (frames >= 1),
    input_bytes       INTEGER NOT NULL CHECK (input_bytes >= 0),
    input_sha256      TEXT CHECK (input_sha256 IS NULL OR length(input_sha256) = 64),
    engine_id         TEXT NOT NULL,
    engine_label      TEXT NOT NULL,
    engine_version    TEXT NOT NULL,
    is_libimg         INTEGER NOT NULL CHECK (is_libimg IN (0, 1)),
    unsafe_tier       TEXT NOT NULL CHECK (unsafe_tier IN ('forbid_unsafe', 'isolated_simd_asm', 'ipc_sandboxed', 'native_c_cpp')),
    methodology       TEXT NOT NULL CHECK (methodology IN ('in_process', 'cli_subprocess', 'wgpu_compute', 'v8_wasm', 'artifact_size')),
    threads           INTEGER NOT NULL CHECK (threads >= 1),
    runs              INTEGER NOT NULL CHECK (runs >= 0),
    median_ns         INTEGER CHECK (median_ns IS NULL OR median_ns >= 0),
    min_ns            INTEGER CHECK (min_ns IS NULL OR min_ns >= 0),
    mad_ns            INTEGER CHECK (mad_ns IS NULL OR mad_ns >= 0),
    cpu_time_ns       INTEGER CHECK (cpu_time_ns IS NULL OR cpu_time_ns >= 0),
    src_mp_s          REAL CHECK (src_mp_s IS NULL OR src_mp_s >= 0.0),
    peak_rss_bytes    INTEGER CHECK (peak_rss_bytes IS NULL OR peak_rss_bytes >= 0),
    peak_vram_bytes   INTEGER CHECK (peak_vram_bytes IS NULL OR peak_vram_bytes >= 0),
    vram_cap_bytes    INTEGER CHECK (vram_cap_bytes IS NULL OR vram_cap_bytes >= 0),
    h2d_bytes         INTEGER CHECK (h2d_bytes IS NULL OR h2d_bytes >= 0),
    d2h_bytes         INTEGER CHECK (d2h_bytes IS NULL OR d2h_bytes >= 0),
    tile_count        INTEGER CHECK (tile_count IS NULL OR tile_count >= 0),
    tile_inner_px     INTEGER CHECK (tile_inner_px IS NULL OR tile_inner_px >= 0),
    tile_halo_px      INTEGER CHECK (tile_halo_px IS NULL OR tile_halo_px >= 0),
    seam_max_err      REAL CHECK (seam_max_err IS NULL OR seam_max_err >= 0.0),
    wasm_raw_bytes    INTEGER CHECK (wasm_raw_bytes IS NULL OR wasm_raw_bytes >= 0),
    wasm_brotli_bytes INTEGER CHECK (wasm_brotli_bytes IS NULL OR wasm_brotli_bytes >= 0),
    wasm_cap_bytes    INTEGER CHECK (wasm_cap_bytes IS NULL OR wasm_cap_bytes >= 0),
    cases_passed      INTEGER CHECK (cases_passed IS NULL OR cases_passed >= 0),
    parity_status     TEXT NOT NULL CHECK (parity_status IN ('bit_exact', 'within_tol', 'verified', 'reference', 'unsupported')),
    output_sha256     TEXT CHECK (output_sha256 IS NULL OR length(output_sha256) = 64),
    exact_mismatches  INTEGER CHECK (exact_mismatches IS NULL OR exact_mismatches >= 0),
    max_abs_err       REAL CHECK (max_abs_err IS NULL OR max_abs_err >= 0.0),
    rmse              REAL CHECK (rmse IS NULL OR rmse >= 0.0),
    psnr_db           REAL,
    stripe_psnr_db    REAL,
    fc_rms            REAL CHECK (fc_rms IS NULL OR fc_rms >= 0.0),
    de00_mean         REAL CHECK (de00_mean IS NULL OR de00_mean >= 0.0),
    de00_max          REAL CHECK (de00_max IS NULL OR de00_max >= 0.0),
    hl_rmse           REAL CHECK (hl_rmse IS NULL OR hl_rmse >= 0.0),
    notes             TEXT,
    UNIQUE (run_id, host_env_sha256, category, workload_id, input_id, engine_id, threads),
    CHECK (parity_status != 'unsupported' OR median_ns IS NULL)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_sota_results_cat_run
    ON sota_results(category, run_id, workload_id, input_id);

