//! Unified CSV reader for E-Nose Signal Lab (Section 1.5, Code 1.1).

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct UnifiedRecording {
    pub dataset: String,
    pub name: String,
    pub label: String,
    pub fs: f64,
    pub time_axis: Vec<f64>,
    pub channels: Vec<String>,
    /// Column-major sensor data: `columns[ch][sample]`.
    pub columns: Vec<Vec<f64>>,
}

/// Load a unified CSV file with `# dataset=...; name=...; label=...; fs=...` header.
pub fn load_unified_csv<P: AsRef<Path>>(path: P) -> Result<UnifiedRecording, String> {
    let p = path.as_ref();
    let file = File::open(p).map_err(|e| format!("Failed to open {}: {e}", p.display()))?;
    let reader = BufReader::new(file);

    let mut dataset = String::from("unknown");
    let mut name = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("recording")
        .to_string();
    let mut label = String::new();
    let mut fs = 1.0f64;

    let mut header: Option<Vec<String>> = None;
    let mut time_axis: Vec<f64> = Vec::new();
    let mut columns: Vec<Vec<f64>> = Vec::new();

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("I/O error reading {}: {e}", p.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(meta) = trimmed.strip_prefix('#') {
            for part in meta.split(';') {
                if let Some((k, v)) = part.split_once('=') {
                    let key = k.trim();
                    let val = v.trim();
                    match key {
                        "dataset" => dataset = val.to_string(),
                        "name" => name = val.to_string(),
                        "label" => label = val.to_string(),
                        "fs" => {
                            if let Ok(parsed) = val.parse::<f64>() {
                                if parsed > 0.0 {
                                    fs = parsed;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            continue;
        }
        if header.is_none() {
            let cols: Vec<String> = trimmed.split(',').map(|s| s.trim().to_string()).collect();
            if cols.len() < 2 {
                return Err(format!("CSV header in {} has fewer than 2 columns", p.display()));
            }
            let n_ch = cols.len() - 1;
            columns = vec![Vec::new(); n_ch];
            header = Some(cols);
            continue;
        }

        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() < columns.len() + 1 {
            continue;
        }
        let t_val = parts[0]
            .trim()
            .parse::<f64>()
            .unwrap_or(time_axis.len() as f64 / fs);
        time_axis.push(t_val);
        for (ch, col) in columns.iter_mut().enumerate() {
            let v = parts[ch + 1].trim().parse::<f64>().unwrap_or(0.0);
            col.push(v);
        }
    }

    let hdr = header.ok_or_else(|| format!("No CSV header found in {}", p.display()))?;
    let channels = hdr[1..].to_vec();

    Ok(UnifiedRecording {
        dataset,
        name,
        label,
        fs,
        time_axis,
        channels,
        columns,
    })
}
