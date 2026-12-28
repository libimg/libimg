pub const SQLITE_V1_DDL: &str = include_str!("../schema/sqlite_v1.sql");

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::SQLITE_V1_DDL;
    use crate::canonical::to_canonical_json;
    use crate::error::{Result, SchemaError};
    use crate::types::{
        BinarySpec, HostEnvSpec, InputSpec, ResultsSpec, RunMetadata, SotaResultSpec, TestSpec,
        TrialSpec,
    };
    use rusqlite::{Connection, OpenFlags, params};
    use std::collections::BTreeMap;
    use std::path::Path;

    fn to_sql_i64(val: u64, field: &str) -> Result<i64> {
        i64::try_from(val).map_err(|_| SchemaError::Validation {
            field: field.to_string(),
            message: format!("value {val} exceeds SQLite signed 64-bit integer max"),
        })
    }

    fn to_sql_opt_i64(val: Option<u64>, field: &str) -> Result<Option<i64>> {
        val.map(|v| to_sql_i64(v, field)).transpose()
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct CorpusGeomeanRate {
        pub library_name: String,
        pub unsafe_tier: String,
        pub fairness_tier: String,
        pub corpus_slice: String,
        pub format_family: String,
        pub size_class: String,
        pub transport_profile: String,
        pub tier: String,
        pub threads: u32,
        pub n_trials: usize,
        pub geomean_src_mp_s: f64,
    }

    pub struct AtomicIngestBatch<'a> {
        pub hosts: &'a [HostEnvSpec],
        pub binaries: &'a [BinarySpec],
        pub inputs: &'a [InputSpec],
        pub tests: &'a [TestSpec],
        pub runs: &'a [RunMetadata],
        pub trials: &'a [TrialSpec],
        pub results: &'a [ResultsSpec],
        pub sota_results: &'a [SotaResultSpec],
    }

    pub struct TelemetryDb {
        conn: Connection,
    }

    impl TelemetryDb {
        /// Open or create a file-backed telemetry SQLite DB with `journal_mode = DELETE` and `foreign_keys = ON`.
        pub fn open(path: impl AsRef<Path>) -> Result<Self> {
            let path = path.as_ref();
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let conn = Connection::open(path)?;
            let db = Self { conn };
            db.configure_pragmas(false)?;
            db.migrate()?;
            Ok(db)
        }

        /// Open an existing file-backed telemetry SQLite DB strictly read-only without running migrations.
        pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
            let conn = Connection::open_with_flags(
                path.as_ref(),
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?;
            Ok(Self { conn })
        }

        /// Open an in-memory telemetry SQLite DB (useful for fast unit tests).
        pub fn open_in_memory() -> Result<Self> {
            let conn = Connection::open_in_memory()?;
            let db = Self { conn };
            db.configure_pragmas(true)?;
            db.migrate()?;
            Ok(db)
        }

        pub fn connection(&self) -> &Connection {
            &self.conn
        }

        fn configure_pragmas(&self, in_memory: bool) -> Result<()> {
            if !in_memory {
                let mode: String =
                    self.conn
                        .query_row("PRAGMA journal_mode = DELETE;", [], |r| r.get(0))?;
                if !mode.eq_ignore_ascii_case("delete") {
                    return Err(SchemaError::Validation {
                        field: "sqlite.journal_mode".to_string(),
                        message: format!("expected 'delete', got '{mode}'"),
                    });
                }
            }
            self.conn.execute_batch("PRAGMA foreign_keys = ON;")?;
            Ok(())
        }

        pub fn migrate(&self) -> Result<()> {
            self.conn.execute_batch(SQLITE_V1_DDL)?;
            const ADDITIVE_COLUMNS: &[(&str, &str, &str)] = &[
                (
                    "machines",
                    "unified_memory",
                    "INTEGER CHECK (unified_memory IS NULL OR unified_memory IN (0, 1))",
                ),
                (
                    "machines",
                    "unified_memory_bytes",
                    "INTEGER CHECK (unified_memory_bytes IS NULL OR unified_memory_bytes >= 0)",
                ),
                ("machines", "memory_architecture", "TEXT"),
                (
                    "machines",
                    "performance_cores",
                    "INTEGER CHECK (performance_cores IS NULL OR performance_cores >= 0)",
                ),
                (
                    "machines",
                    "efficiency_cores",
                    "INTEGER CHECK (efficiency_cores IS NULL OR efficiency_cores >= 0)",
                ),
                (
                    "machines",
                    "is_apple_gpu",
                    "INTEGER CHECK (is_apple_gpu IS NULL OR is_apple_gpu IN (0, 1))",
                ),
                ("machines", "target_capabilities_json", "TEXT"),
                ("results", "psnr_db", "REAL"),
                ("results", "stripe_psnr_db", "REAL"),
                ("results", "fc_rms", "REAL"),
                ("results", "de00_mean", "REAL"),
                ("results", "hl_rmse", "REAL"),
                (
                    "results",
                    "output_sha256",
                    "TEXT CHECK (output_sha256 IS NULL OR length(output_sha256) = 64)",
                ),
                (
                    "results",
                    "gpu_vram_peak_bytes",
                    "INTEGER CHECK (gpu_vram_peak_bytes IS NULL OR gpu_vram_peak_bytes >= 0)",
                ),
                (
                    "results",
                    "gpu_t_e2e_unified_shared_ns",
                    "INTEGER CHECK (gpu_t_e2e_unified_shared_ns IS NULL OR gpu_t_e2e_unified_shared_ns >= 0)",
                ),
            ];
            for &(table, col, decl) in ADDITIVE_COLUMNS {
                if !self.has_column(table, col)? {
                    let sql = format!("ALTER TABLE {table} ADD COLUMN {col} {decl}");
                    self.conn.execute(&sql, [])?;
                }
            }
            self.conn.execute_batch(
                "CREATE VIEW IF NOT EXISTS v_sota_latest AS
SELECT
    s.sota_id,
    s.run_id,
    rn.git_sha,
    rn.suite_id,
    s.recorded_at_utc,
    m.machine_id,
    m.os,
    m.arch,
    m.cpu_model,
    m.unified_memory,
    m.unified_memory_bytes,
    m.memory_architecture,
    m.is_apple_gpu,
    s.category,
    s.workload_id,
    s.input_id,
    s.format_family,
    s.format_variant,
    s.vendor,
    s.width,
    s.height,
    s.frames,
    s.engine_id,
    s.engine_label,
    s.engine_version,
    s.is_libimg,
    s.unsafe_tier,
    s.methodology,
    s.threads,
    s.runs,
    s.median_ns,
    s.min_ns,
    s.mad_ns,
    s.src_mp_s,
    s.peak_vram_bytes,
    s.wasm_brotli_bytes,
    s.wasm_cap_bytes,
    s.parity_status,
    s.output_sha256,
    s.psnr_db,
    s.stripe_psnr_db,
    s.fc_rms,
    s.de00_mean,
    s.de00_max,
    s.hl_rmse
FROM (
    SELECT
        sr.*,
        ROW_NUMBER() OVER (
            PARTITION BY mh.machine_id, sr.category, sr.workload_id, sr.input_id, sr.engine_id, sr.threads
            ORDER BY sr.recorded_at_utc DESC, sr.sota_id DESC
        ) AS rn_idx
    FROM sota_results sr
    JOIN machines mh ON mh.host_env_sha256 = sr.host_env_sha256
) s
JOIN runs rn    ON rn.run_id = s.run_id
JOIN machines m ON m.host_env_sha256 = s.host_env_sha256
WHERE s.rn_idx = 1;",
            )?;
            Ok(())
        }

        /// Return `true` when `table` exists in `sqlite_master` (safe on read-only legacy DBs).
        pub fn has_table(&self, table: &str) -> Result<bool> {
            let count: i64 = self.conn.query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
                params![table],
                |r| r.get(0),
            )?;
            Ok(count > 0)
        }

        /// Return `true` when `column` exists on `table` (safe on read-only legacy DBs).
        pub fn has_column(&self, table: &str, column: &str) -> Result<bool> {
            let count: i64 = self.conn.query_row(
                "SELECT COUNT(*) FROM pragma_table_info(?1) WHERE name = ?2",
                params![table, column],
                |r| r.get(0),
            )?;
            Ok(count > 0)
        }

        /// Compact the SQLite database file in place while preserving `journal_mode = DELETE`.
        pub fn vacuum(&self) -> Result<()> {
            self.conn.execute_batch("VACUUM;")?;
            Ok(())
        }

        pub fn journal_mode(&self) -> Result<String> {
            Ok(self
                .conn
                .query_row("PRAGMA journal_mode;", [], |r| r.get(0))?)
        }

        pub fn foreign_keys_enabled(&self) -> Result<bool> {
            let enabled: i64 = self
                .conn
                .query_row("PRAGMA foreign_keys;", [], |r| r.get(0))?;
            Ok(enabled == 1)
        }

        pub fn ingest_run(&self, run: &RunMetadata) -> Result<()> {
            run.validate()?;
            Self::upsert_run_conn(&self.conn, run)
        }

        fn upsert_run_conn(conn: &Connection, run: &RunMetadata) -> Result<()> {
            let raw_json = to_canonical_json(run)?;
            conn.execute(
                "INSERT OR IGNORE INTO runs (
                run_id, started_at_utc, finished_at_utc, git_sha, suite_id,
                corpus_slice, schema_version, notes, raw_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    run.run_id,
                    run.started_at_utc,
                    run.finished_at_utc,
                    run.git_sha,
                    run.suite_id,
                    run.corpus_slice.as_str(),
                    run.schema_version,
                    run.notes,
                    raw_json,
                ],
            )?;
            Ok(())
        }

        pub fn ingest_trial(&mut self, trial: &TrialSpec) -> Result<()> {
            trial.validate()?;
            let tx = self.conn.transaction()?;
            Self::ingest_trial_in_tx(&tx, trial)?;
            tx.commit()?;
            Ok(())
        }

        fn upsert_host_conn(
            conn: &Connection,
            host_env_sha256: &str,
            host_env: &HostEnvSpec,
        ) -> Result<()> {
            let machine_json = to_canonical_json(host_env)?;
            let gpu_vendor = host_env.gpu.as_ref().map(|g| g.vendor.as_str());
            let gpu_adapter = host_env.gpu.as_ref().map(|g| g.adapter.as_str());
            let gpu_backend = host_env.gpu.as_ref().map(|g| g.backend.as_str());
            let wasm_host_kind = host_env.wasm_host.as_ref().map(|w| w.kind.as_str());
            let wasm_host_version = host_env.wasm_host.as_ref().map(|w| w.version.as_str());

            let tc = host_env.target_capabilities.as_ref();
            let unified_memory = tc
                .map(|c| c.unified_memory)
                .or_else(|| host_env.gpu.as_ref().map(|g| g.unified_memory))
                .map(i64::from);
            let unified_memory_bytes = to_sql_opt_i64(
                tc.and_then(|c| c.unified_memory_bytes),
                "host_env.target_capabilities.unified_memory_bytes",
            )?;
            let memory_architecture = tc.and_then(|c| c.memory_architecture.as_deref());
            let performance_cores = tc.map(|c| i64::from(c.performance_cores));
            let efficiency_cores = tc.map(|c| i64::from(c.efficiency_cores));
            let is_apple_gpu = tc.map(|c| i64::from(c.is_apple_gpu));
            let tc_json = tc.map(to_canonical_json).transpose()?;

            conn.execute(
                "INSERT OR IGNORE INTO machines (
                host_env_sha256, machine_id, os, arch, cpu_model,
                physical_cores, logical_cores, ram_bytes,
                gpu_vendor, gpu_adapter, gpu_backend,
                wasm_host_kind, wasm_host_version, raw_json,
                unified_memory, unified_memory_bytes, memory_architecture,
                performance_cores, efficiency_cores, is_apple_gpu,
                target_capabilities_json
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14,
                ?15, ?16, ?17, ?18, ?19, ?20, ?21
            )",
                params![
                    host_env_sha256,
                    host_env.machine_id,
                    host_env.os,
                    host_env.arch,
                    host_env.cpu_model,
                    i64::from(host_env.physical_cores),
                    i64::from(host_env.logical_cores),
                    to_sql_i64(host_env.ram_bytes, "host_env.ram_bytes")?,
                    gpu_vendor,
                    gpu_adapter,
                    gpu_backend,
                    wasm_host_kind,
                    wasm_host_version,
                    machine_json,
                    unified_memory,
                    unified_memory_bytes,
                    memory_architecture,
                    performance_cores,
                    efficiency_cores,
                    is_apple_gpu,
                    tc_json,
                ],
            )?;
            Ok(())
        }

        fn upsert_binary_conn(
            conn: &Connection,
            binary_spec_sha256: &str,
            binary: &BinarySpec,
        ) -> Result<()> {
            let binary_json = to_canonical_json(binary)?;
            let wasm_art = binary.build.wasm_artifact.as_ref();
            conn.execute(
                "INSERT OR IGNORE INTO binaries (
                binary_spec_sha256, binary_id, library_name, version_or_commit, license,
                unsafe_tier, fairness_tier, compiler, opt_level, target_cpu, allocator,
                wasm_raw_bytes, wasm_gzip_bytes, wasm_brotli_bytes, wasm_features_profile, raw_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
                params![
                    binary_spec_sha256,
                    binary.binary_id,
                    binary.library_name,
                    binary.version_or_commit,
                    binary.license,
                    binary.unsafe_tier.as_str(),
                    binary.fairness_tier.as_str(),
                    binary.build.compiler,
                    binary.build.opt_level,
                    binary.build.target_cpu,
                    binary.build.allocator,
                    to_sql_opt_i64(
                        wasm_art.map(|w| w.raw_bytes),
                        "binary.build.wasm_artifact.raw_bytes",
                    )?,
                    to_sql_opt_i64(
                        wasm_art.map(|w| w.gzip_bytes),
                        "binary.build.wasm_artifact.gzip_bytes",
                    )?,
                    to_sql_opt_i64(
                        wasm_art.map(|w| w.brotli_bytes),
                        "binary.build.wasm_artifact.brotli_bytes",
                    )?,
                    wasm_art.map(|w| w.features_profile.as_str()),
                    binary_json,
                ],
            )?;
            Ok(())
        }

        fn upsert_input_conn(
            conn: &Connection,
            input_spec_sha256: &str,
            input: &InputSpec,
        ) -> Result<()> {
            let input_json = to_canonical_json(input)?;
            let primary = &input.assets[0];
            let bomb_class = input.bomb_class.map(|b| b.as_str());
            let mask_topo = input.mask.as_ref().map(|m| m.topology.as_str());
            let mask_alpha = input.mask.as_ref().map(|m| m.alpha);
            conn.execute(
                "INSERT OR IGNORE INTO inputs (
                input_spec_sha256, input_id, corpus_slice, bomb_class, size_class,
                format_family, format_variant, bitstream_tier,
                width, height, frames, channels, sample_type, byte_len,
                transport_profile, mask_topology, mask_alpha, raw_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)",
                params![
                    input_spec_sha256,
                    input.input_id,
                    input.corpus_slice.as_str(),
                    bomb_class,
                    input.size_class.as_str(),
                    primary.format_family,
                    primary.format_variant,
                    primary.bitstream_tier.as_str(),
                    i64::from(primary.width),
                    i64::from(primary.height),
                    i64::from(primary.frames),
                    i64::from(primary.channels),
                    primary.sample_type,
                    to_sql_i64(primary.byte_len, "input.assets[0].byte_len")?,
                    input.transport.profile.as_str(),
                    mask_topo,
                    mask_alpha,
                    input_json,
                ],
            )?;
            Ok(())
        }

        fn upsert_test_conn(
            conn: &Connection,
            test_spec_sha256: &str,
            test: &TestSpec,
        ) -> Result<()> {
            let test_json = to_canonical_json(test)?;
            let mr_regime = test.multi_rep.as_ref().map(|m| m.regime.as_str());
            conn.execute(
                "INSERT OR IGNORE INTO tests (
                test_spec_sha256, test_id, tier, comparison_mode, op_kind,
                working_precision, transfer_space, alpha_mode, oracle_class,
                multi_rep_regime, raw_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    test_spec_sha256,
                    test.test_id,
                    test.tier.as_str(),
                    test.comparison_mode.as_str(),
                    test.operation.kind.as_str(),
                    test.math_contract.working_precision,
                    test.math_contract.transfer_space,
                    test.math_contract.alpha_mode,
                    test.oracle.class.as_str(),
                    mr_regime,
                    test_json,
                ],
            )?;
            Ok(())
        }

        fn ingest_trial_in_tx(tx: &rusqlite::Transaction<'_>, trial: &TrialSpec) -> Result<()> {
            Self::upsert_host_conn(tx, &trial.host_env_sha256, &trial.host_env)?;
            Self::upsert_binary_conn(tx, &trial.binary_spec_sha256, &trial.binary)?;
            Self::upsert_input_conn(tx, &trial.input_spec_sha256, &trial.input)?;
            Self::upsert_test_conn(tx, &trial.test_spec_sha256, &trial.test)?;

            let trial_json = to_canonical_json(trial)?;
            tx.execute(
                "INSERT OR IGNORE INTO trials (
                trial_spec_sha256, trial_id, binary_spec_sha256,
                input_spec_sha256, test_spec_sha256, host_env_sha256,
                threads, worker_pool_m, inner_threads_n, raw_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    trial.trial_spec_sha256,
                    trial.trial_id,
                    trial.binary_spec_sha256,
                    trial.input_spec_sha256,
                    trial.test_spec_sha256,
                    trial.host_env_sha256,
                    i64::from(trial.execution.threads),
                    i64::from(trial.execution.worker_pool_m),
                    i64::from(trial.execution.inner_threads_n),
                    trial_json,
                ],
            )?;
            Ok(())
        }

        pub fn ingest_result(&self, res: &ResultsSpec) -> Result<()> {
            res.validate()?;
            Self::ingest_result_conn(&self.conn, res)
        }

        fn ingest_result_conn(conn: &Connection, res: &ResultsSpec) -> Result<()> {
            let run_exists: i64 = conn.query_row(
                "SELECT COUNT(*) FROM runs WHERE run_id = ?1",
                params![res.run_id],
                |r| r.get(0),
            )?;
            if run_exists == 0 {
                return Err(SchemaError::MissingForeignKey {
                    table: "runs".to_string(),
                    key: res.run_id.clone(),
                });
            }
            let stored_trial: Option<(String, String, String, String, String)> = match conn
                .query_row(
                    "SELECT trial_id, binary_spec_sha256, input_spec_sha256, test_spec_sha256, host_env_sha256
                     FROM trials WHERE trial_spec_sha256 = ?1",
                    params![res.trial_spec_sha256],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                ) {
                Ok(row) => Some(row),
                Err(rusqlite::Error::QueryReturnedNoRows) => None,
                Err(e) => return Err(e.into()),
            };
            let (stored_id, stored_bin, stored_inp, stored_tst, stored_hst) = stored_trial
                .ok_or_else(|| SchemaError::MissingForeignKey {
                    table: "trials".to_string(),
                    key: res.trial_spec_sha256.clone(),
                })?;

            if stored_id != res.trial_id {
                return Err(SchemaError::DigestMismatch {
                    field: "results.trial_id".to_string(),
                    expected: stored_id,
                    found: res.trial_id.clone(),
                });
            }
            for (field, expected, found) in [
                (
                    "results.binary_spec_sha256",
                    stored_bin,
                    &res.binary_spec_sha256,
                ),
                (
                    "results.input_spec_sha256",
                    stored_inp,
                    &res.input_spec_sha256,
                ),
                (
                    "results.test_spec_sha256",
                    stored_tst,
                    &res.test_spec_sha256,
                ),
                ("results.host_env_sha256", stored_hst, &res.host_env_sha256),
            ] {
                if &expected != found {
                    return Err(SchemaError::DigestMismatch {
                        field: field.to_string(),
                        expected,
                        found: found.clone(),
                    });
                }
            }

            let raw_json = to_canonical_json(res)?;
            let gpu = res.timing.gpu.as_ref();
            let wasm = res.timing.wasm.as_ref();
            let energy = res.energy.as_ref();

            conn.execute(
                "INSERT OR IGNORE INTO results (
                run_id, trial_spec_sha256, trial_id, trial_date_utc,
                started_at_utc, finished_at_utc,
                pre_temp_c, post_temp_c, pre_freq_mhz, post_freq_mhz,
                valid_for_ranking, fidelity_passed,
                budget_honored, leaked_bytes, crash_or_ub,
                abort_latency_ns, abort_peak_bytes, sanitizer_mode,
                median_ns, mad_ns, iqr_ns, ci95_low_ns, ci95_high_ns,
                p95_ns, p99_ns, cpu_time_ns,
                src_mp_s, dst_mp_s,
                vm_hwm_bytes, peak_live_bytes, wsa, temp_disk_bytes,
                bytes_read, read_amplification,
                total_energy_uj, edp_j_s,
                ssimulacra2, butteraugli, de00_p95,
                gpu_t_cold_init_ns, gpu_t_kernel_pipelined_ns, gpu_t_e2e_host_pinned_ns,
                wasm_fetch_compile_ms, wasm_instantiate_ms,
                raw_json,
                psnr_db, stripe_psnr_db, fc_rms, de00_mean, hl_rmse,
                output_sha256, gpu_vram_peak_bytes, gpu_t_e2e_unified_shared_ns
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6,
                ?7, ?8, ?9, ?10,
                ?11, ?12,
                ?13, ?14, ?15,
                ?16, ?17, ?18,
                ?19, ?20, ?21, ?22, ?23,
                ?24, ?25, ?26,
                ?27, ?28,
                ?29, ?30, ?31, ?32,
                ?33, ?34,
                ?35, ?36,
                ?37, ?38, ?39,
                ?40, ?41, ?42,
                ?43, ?44,
                ?45,
                ?46, ?47, ?48, ?49, ?50,
                ?51, ?52, ?53
            )",
                params![
                    res.run_id,
                    res.trial_spec_sha256,
                    res.trial_id,
                    res.trial_date_utc,
                    res.started_at_utc,
                    res.finished_at_utc,
                    res.pre_temp_c,
                    res.post_temp_c,
                    res.pre_freq_mhz,
                    res.post_freq_mhz,
                    i64::from(res.valid_for_ranking),
                    i64::from(res.fidelity.passed),
                    i64::from(res.budget_honored),
                    to_sql_i64(res.leaked_bytes, "results.leaked_bytes")?,
                    i64::from(res.crash_or_ub),
                    to_sql_opt_i64(res.abort_latency_ns, "results.abort_latency_ns")?,
                    to_sql_opt_i64(res.abort_peak_bytes, "results.abort_peak_bytes")?,
                    res.sanitizer_mode.as_str(),
                    to_sql_i64(res.timing.median_ns, "results.timing.median_ns")?,
                    to_sql_i64(res.timing.mad_ns, "results.timing.mad_ns")?,
                    to_sql_i64(res.timing.iqr_ns, "results.timing.iqr_ns")?,
                    to_sql_i64(res.timing.ci95_low_ns, "results.timing.ci95_low_ns")?,
                    to_sql_i64(res.timing.ci95_high_ns, "results.timing.ci95_high_ns")?,
                    to_sql_i64(res.timing.p95_ns, "results.timing.p95_ns")?,
                    to_sql_i64(res.timing.p99_ns, "results.timing.p99_ns")?,
                    to_sql_i64(res.timing.cpu_time_ns, "results.timing.cpu_time_ns")?,
                    res.throughput.src_mp_s,
                    res.throughput.dst_mp_s,
                    to_sql_i64(res.memory.vm_hwm_bytes, "results.memory.vm_hwm_bytes")?,
                    to_sql_i64(res.memory.peak_live_bytes, "results.memory.peak_live_bytes")?,
                    res.memory.wsa,
                    to_sql_i64(res.memory.temp_disk_bytes, "results.memory.temp_disk_bytes")?,
                    to_sql_i64(res.transport.bytes_read, "results.transport.bytes_read")?,
                    res.transport.read_amplification,
                    to_sql_opt_i64(
                        energy.map(|e| e.total_energy_uj),
                        "results.energy.total_energy_uj",
                    )?,
                    energy.map(|e| e.edp_j_s),
                    res.fidelity.ssimulacra2,
                    res.fidelity.butteraugli,
                    res.fidelity.de00_p95,
                    to_sql_opt_i64(
                        gpu.map(|g| g.t_cold_init_ns),
                        "results.timing.gpu.t_cold_init_ns",
                    )?,
                    to_sql_opt_i64(
                        gpu.map(|g| g.t_kernel_pipelined_ns),
                        "results.timing.gpu.t_kernel_pipelined_ns",
                    )?,
                    to_sql_opt_i64(
                        gpu.map(|g| g.t_e2e_host_pinned_ns),
                        "results.timing.gpu.t_e2e_host_pinned_ns",
                    )?,
                    wasm.map(|w| w.fetch_compile_ms),
                    wasm.map(|w| w.instantiate_ms),
                    raw_json,
                    res.fidelity.psnr_db,
                    res.fidelity.stripe_psnr_db,
                    res.fidelity.fc_rms,
                    res.fidelity.de00_mean,
                    res.fidelity.hl_rmse,
                    res.fidelity.output_sha256.as_deref(),
                    to_sql_opt_i64(res.memory.vram_peak_bytes, "results.memory.vram_peak_bytes")?,
                    to_sql_opt_i64(
                        gpu.and_then(|g| g.t_e2e_unified_shared_ns),
                        "results.timing.gpu.t_e2e_unified_shared_ns",
                    )?,
                ],
            )?;
            Ok(())
        }

        pub fn ingest_sota_result(&self, row: &SotaResultSpec) -> Result<()> {
            row.validate()?;
            Self::ingest_sota_result_conn(&self.conn, row)
        }

        fn ingest_sota_result_conn(conn: &Connection, row: &SotaResultSpec) -> Result<()> {
            let run_exists: i64 = conn.query_row(
                "SELECT COUNT(*) FROM runs WHERE run_id = ?1",
                params![row.run_id],
                |r| r.get(0),
            )?;
            if run_exists == 0 {
                return Err(SchemaError::MissingForeignKey {
                    table: "runs".to_string(),
                    key: row.run_id.clone(),
                });
            }
            let host_exists: i64 = conn.query_row(
                "SELECT COUNT(*) FROM machines WHERE host_env_sha256 = ?1",
                params![row.host_env_sha256],
                |r| r.get(0),
            )?;
            if host_exists == 0 {
                return Err(SchemaError::MissingForeignKey {
                    table: "machines".to_string(),
                    key: row.host_env_sha256.clone(),
                });
            }

            conn.execute(
                "INSERT OR IGNORE INTO sota_results (
                run_id, host_env_sha256, recorded_at_utc, category, workload_id,
                input_id, format_family, format_variant, vendor,
                width, height, frames, input_bytes, input_sha256,
                engine_id, engine_label, engine_version, is_libimg,
                unsafe_tier, methodology, threads, runs,
                median_ns, min_ns, mad_ns, cpu_time_ns, src_mp_s,
                peak_rss_bytes, peak_vram_bytes, vram_cap_bytes, h2d_bytes, d2h_bytes,
                tile_count, tile_inner_px, tile_halo_px, seam_max_err,
                wasm_raw_bytes, wasm_brotli_bytes, wasm_cap_bytes, cases_passed,
                parity_status, output_sha256, exact_mismatches,
                max_abs_err, rmse, psnr_db, stripe_psnr_db, fc_rms,
                de00_mean, de00_max, hl_rmse, notes
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5,
                ?6, ?7, ?8, ?9,
                ?10, ?11, ?12, ?13, ?14,
                ?15, ?16, ?17, ?18,
                ?19, ?20, ?21, ?22,
                ?23, ?24, ?25, ?26, ?27,
                ?28, ?29, ?30, ?31, ?32,
                ?33, ?34, ?35, ?36,
                ?37, ?38, ?39, ?40,
                ?41, ?42, ?43,
                ?44, ?45, ?46, ?47, ?48,
                ?49, ?50, ?51, ?52
            )",
                params![
                    row.run_id,
                    row.host_env_sha256,
                    row.recorded_at_utc,
                    row.category.as_str(),
                    row.workload_id,
                    row.input_id,
                    row.format_family,
                    row.format_variant,
                    row.vendor.as_deref(),
                    i64::from(row.width),
                    i64::from(row.height),
                    i64::from(row.frames),
                    to_sql_i64(row.input_bytes, "sota.input_bytes")?,
                    row.input_sha256.as_deref(),
                    row.engine_id,
                    row.engine_label,
                    row.engine_version,
                    i64::from(row.is_libimg),
                    row.unsafe_tier.as_str(),
                    row.methodology.as_str(),
                    i64::from(row.threads),
                    i64::from(row.runs),
                    to_sql_opt_i64(row.median_ns, "sota.median_ns")?,
                    to_sql_opt_i64(row.min_ns, "sota.min_ns")?,
                    to_sql_opt_i64(row.mad_ns, "sota.mad_ns")?,
                    to_sql_opt_i64(row.cpu_time_ns, "sota.cpu_time_ns")?,
                    row.src_mp_s,
                    to_sql_opt_i64(row.peak_rss_bytes, "sota.peak_rss_bytes")?,
                    to_sql_opt_i64(row.peak_vram_bytes, "sota.peak_vram_bytes")?,
                    to_sql_opt_i64(row.vram_cap_bytes, "sota.vram_cap_bytes")?,
                    to_sql_opt_i64(row.h2d_bytes, "sota.h2d_bytes")?,
                    to_sql_opt_i64(row.d2h_bytes, "sota.d2h_bytes")?,
                    row.tile_count.map(i64::from),
                    row.tile_inner_px.map(i64::from),
                    row.tile_halo_px.map(i64::from),
                    row.seam_max_err,
                    to_sql_opt_i64(row.wasm_raw_bytes, "sota.wasm_raw_bytes")?,
                    to_sql_opt_i64(row.wasm_brotli_bytes, "sota.wasm_brotli_bytes")?,
                    to_sql_opt_i64(row.wasm_cap_bytes, "sota.wasm_cap_bytes")?,
                    row.cases_passed.map(i64::from),
                    row.parity_status.as_str(),
                    row.output_sha256.as_deref(),
                    to_sql_opt_i64(row.exact_mismatches, "sota.exact_mismatches")?,
                    row.max_abs_err,
                    row.rmse,
                    row.psnr_db,
                    row.stripe_psnr_db,
                    row.fc_rms,
                    row.de00_mean,
                    row.de00_max,
                    row.hl_rmse,
                    row.notes.as_deref(),
                ],
            )?;
            Ok(())
        }

        pub fn ingest_batch(
            &mut self,
            run: &RunMetadata,
            trials: &[TrialSpec],
            results: &[ResultsSpec],
        ) -> Result<()> {
            let runs = std::slice::from_ref(run);
            let batch = AtomicIngestBatch {
                hosts: &[],
                binaries: &[],
                inputs: &[],
                tests: &[],
                runs,
                trials,
                results,
                sota_results: &[],
            };
            self.ingest_atomic(&batch)
        }

        /// Atomically validate and ingest dimensions, runs, trials, and results in a single SQLite transaction.
        pub fn ingest_atomic(&mut self, batch: &AtomicIngestBatch<'_>) -> Result<()> {
            for h in batch.hosts {
                h.validate()?;
            }
            for b in batch.binaries {
                b.validate()?;
            }
            for i in batch.inputs {
                i.validate()?;
            }
            for t in batch.tests {
                t.validate()?;
            }
            for r in batch.runs {
                r.validate()?;
            }
            for t in batch.trials {
                t.validate()?;
            }
            for r in batch.results {
                r.validate()?;
            }
            for s in batch.sota_results {
                s.validate()?;
            }

            let tx = self.conn.transaction()?;
            for h in batch.hosts {
                let sha = h.canonical_sha256()?;
                Self::upsert_host_conn(&tx, &sha, h)?;
            }
            for b in batch.binaries {
                let sha = b.canonical_sha256()?;
                Self::upsert_binary_conn(&tx, &sha, b)?;
            }
            for i in batch.inputs {
                let sha = i.canonical_sha256()?;
                Self::upsert_input_conn(&tx, &sha, i)?;
            }
            for t in batch.tests {
                let sha = t.canonical_sha256()?;
                Self::upsert_test_conn(&tx, &sha, t)?;
            }
            for r in batch.runs {
                Self::upsert_run_conn(&tx, r)?;
            }
            for t in batch.trials {
                Self::ingest_trial_in_tx(&tx, t)?;
            }
            for r in batch.results {
                Self::ingest_result_conn(&tx, r)?;
            }
            for s in batch.sota_results {
                Self::ingest_sota_result_conn(&tx, s)?;
            }
            tx.commit()?;
            Ok(())
        }

        pub fn table_row_count(&self, table: &str) -> Result<i64> {
            const ALLOWED: &[&str] = &[
                "runs",
                "machines",
                "binaries",
                "inputs",
                "tests",
                "trials",
                "results",
                "sota_results",
            ];
            if !ALLOWED.contains(&table) {
                return Err(SchemaError::Validation {
                    field: "table".to_string(),
                    message: format!("unknown table '{table}'"),
                });
            }
            let sql = format!("SELECT COUNT(*) FROM {table}");
            Ok(self.conn.query_row(&sql, [], |r| r.get(0))?)
        }

        pub fn view_row_count(&self, view: &str) -> Result<i64> {
            const ALLOWED: &[&str] = &[
                "v_leaderboard",
                "v_corpus_rates",
                "v_pareto_slices",
                "v_regression_series",
                "v_wasm_bundles",
                "v_sota_latest",
            ];
            if !ALLOWED.contains(&view) {
                return Err(SchemaError::Validation {
                    field: "view".to_string(),
                    message: format!("unknown view '{view}'"),
                });
            }
            let sql = format!("SELECT COUNT(*) FROM {view}");
            Ok(self.conn.query_row(&sql, [], |r| r.get(0))?)
        }

        /// Compute exact geometric-mean throughput grouped across `(library_name, unsafe_tier, fairness_tier, corpus_slice, format_family, size_class, transport_profile, tier, threads)`
        /// over the latest valid ranking row per `trial_spec_sha256` with `src_mp_s > 0`.
        pub fn corpus_geomean_rates(&self) -> Result<Vec<CorpusGeomeanRate>> {
            let mut stmt = self.conn.prepare(
            "SELECT library_name, unsafe_tier, fairness_tier, corpus_slice, format_family, size_class, transport_profile, tier, threads, src_mp_s
             FROM v_leaderboard
             WHERE src_mp_s > 0.0",
        )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, String>(6)?,
                    row.get::<_, String>(7)?,
                    row.get::<_, u32>(8)?,
                    row.get::<_, f64>(9)?,
                ))
            })?;

            type Key = (
                String,
                String,
                String,
                String,
                String,
                String,
                String,
                String,
                u32,
            );
            let mut groups: BTreeMap<Key, (f64, usize)> = BTreeMap::new();
            for item in rows {
                let (lib, ut, ft, cs, ff, sc, tp, tier, thr, mp) = item?;
                let entry = groups
                    .entry((lib, ut, ft, cs, ff, sc, tp, tier, thr))
                    .or_insert((0.0, 0));
                entry.0 += mp.ln();
                entry.1 += 1;
            }

            Ok(groups
                .into_iter()
                .map(
                    |(
                        (
                            library_name,
                            unsafe_tier,
                            fairness_tier,
                            corpus_slice,
                            format_family,
                            size_class,
                            transport_profile,
                            tier,
                            threads,
                        ),
                        (ln_sum, n_trials),
                    )| {
                        CorpusGeomeanRate {
                            library_name,
                            unsafe_tier,
                            fairness_tier,
                            corpus_slice,
                            format_family,
                            size_class,
                            transport_profile,
                            tier,
                            threads,
                            n_trials,
                            geomean_src_mp_s: (ln_sum / n_trials as f64).exp(),
                        }
                    },
                )
                .collect())
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::{AtomicIngestBatch, CorpusGeomeanRate, TelemetryDb};
