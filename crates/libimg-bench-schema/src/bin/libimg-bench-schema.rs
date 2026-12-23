#[cfg(not(target_arch = "wasm32"))]
use libimg_bench_schema::TelemetryDb;
use libimg_bench_schema::{BaselineManifest, emit_all_schemas};
use std::path::PathBuf;
use std::process;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("emit-schemas") => {
            let out_dir = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("specs/bench/schema"));
            emit_all_schemas(&out_dir)?;
            println!("emitted JSON schemas to {}", out_dir.display());
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        Some("init-db") => {
            let db_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("data/benchmarks.sqlite"));
            let db = TelemetryDb::open(&db_path)?;
            println!(
                "initialized {} (journal_mode={}, foreign_keys={})",
                db_path.display(),
                db.journal_mode()?,
                db.foreign_keys_enabled()?
            );
            Ok(())
        }
        Some("validate-baselines") => {
            let path = args
                .get(2)
                .ok_or("usage: libimg-bench-schema validate-baselines <toml-path>")?;
            let text = std::fs::read_to_string(path)?;
            let manifest = BaselineManifest::from_toml_str(&text)?;
            println!(
                "validated baseline manifest '{}' ({} binaries)",
                manifest.bundle_id,
                manifest.binaries.len()
            );
            Ok(())
        }
        _ => {
            eprintln!(
                "usage:\n  libimg-bench-schema emit-schemas [dir]\n  libimg-bench-schema init-db [sqlite_path]\n  libimg-bench-schema validate-baselines <toml_path>"
            );
            process::exit(2);
        }
    }
}
