use crate::error::{Result, SchemaError};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Verify a floating-point value is finite (neither `NaN` nor `±Infinity`).
pub fn check_finite(v: f64, path: &str) -> Result<()> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(SchemaError::NonFiniteFloat {
            path: path.to_string(),
        })
    }
}

/// Verify an optional floating-point value is finite when present.
pub fn check_opt_finite(v: Option<f64>, path: &str) -> Result<()> {
    if let Some(val) = v {
        check_finite(val, path)?;
    }
    Ok(())
}

/// Serialize any `Serialize` value into RFC 8785 / JCS canonical JSON string.
///
/// Keys are sorted lexicographically by UTF-16 code units, zero insignificant
/// whitespace is emitted, `-0.0` is normalized to `0`, and string escaping follows
/// RFC 8785 §3.2.2.2.
pub fn to_canonical_json<T: Serialize>(value: &T) -> Result<String> {
    let val = serde_json::to_value(value)?;
    let mut out = String::new();
    write_canonical_value(&val, &mut out, "$")?;
    Ok(out)
}

/// Compute lowercase 64-character hex SHA-256 of the RFC 8785 canonical JSON of `value`.
pub fn canonical_sha256_hex<T: Serialize>(value: &T) -> Result<String> {
    let canonical = to_canonical_json(value)?;
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    Ok(hex::encode(hasher.finalize()))
}

fn write_canonical_value(val: &Value, out: &mut String, path: &str) -> Result<()> {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(SchemaError::NonFiniteFloat {
                        path: path.to_string(),
                    });
                }
                if f == 0.0 {
                    out.push('0');
                } else {
                    // serde_json uses Ryu shortest round-trip formatting.
                    // Normalize integral floats like `10.0` -> `10` if exact integer?
                    // Note: RFC 8785 ECMAScript Number::toString prints `10.0` as `10`.
                    if f.fract() == 0.0 && f.abs() < 1e15 {
                        out.push_str(&format!("{:.0}", f));
                    } else {
                        out.push_str(&serde_json::to_string(&f)?);
                    }
                }
            } else {
                return Err(SchemaError::NonFiniteFloat {
                    path: path.to_string(),
                });
            }
        }
        Value::String(s) => write_canonical_string(s, out),
        Value::Array(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_value(item, out, &format!("{path}[{idx}]"))?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            // RFC 8785 §3.2.3: Sort keys by UTF-16 code units.
            entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_string(k, out);
                out.push(':');
                write_canonical_value(v, out, &format!("{path}.{k}"))?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_canonical_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
