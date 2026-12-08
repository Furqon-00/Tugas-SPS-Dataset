//! Command-line runner for `enose-dsp` (Section 6.6, Code 6.5).
//!
//! Usage:
//!   enose-cli <unified_csv> <channel_idx> <filter> [size=21] [cutoff=0.2] [order=4] [sigma=3.0] [baseline=none]

use std::env;
use std::process;

use enose_dsp::io::load_unified_csv;
use enose_dsp::pipeline::{run, PipelineConfig};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!(
            "Usage: {} <csv_path> <channel_index> <filter> [size] [cutoff_nyq] [order] [sigma] [baseline]",
            args[0]
        );
        eprintln!("Filters: none, moving_average, gaussian, savgol, fir_lowpass, fir_highpass, butter_lowpass, butter_highpass, median, hampel");
        process::exit(1);
    }

    let csv_path = &args[1];
    let ch: usize = args[2].parse().unwrap_or_else(|_| {
        eprintln!("Invalid channel index: {}", args[2]);
        process::exit(1);
    });
    let filter = &args[3];
    let size: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(21);
    let cutoff: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.2);
    let order: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(4);
    let sigma: f64 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(3.0);
    let baseline = args.get(8).map(|s| s.as_str()).unwrap_or("none");

    let rec = load_unified_csv(csv_path).unwrap_or_else(|e| {
        eprintln!("Error loading CSV: {e}");
        process::exit(1);
    });
    if ch >= rec.columns.len() {
        eprintln!(
            "Channel index {ch} out of bounds (file has {} channels)",
            rec.columns.len()
        );
        process::exit(1);
    }

    let cfg = PipelineConfig {
        fs: rec.fs,
        baseline,
        n_base: 10,
        filter,
        size,
        cutoff,
        order,
        sigma,
        zero_phase: true,
        spec_window: "hann",
    };

    let out = run(&rec.columns[ch], &cfg).unwrap_or_else(|e| {
        eprintln!("Pipeline error: {e}");
        process::exit(1);
    });

    println!(
        "File: {} | Dataset: {} | Label: {} | Channel: {} | N={} | fs={} Hz",
        rec.name,
        rec.dataset,
        rec.label,
        rec.channels[ch],
        rec.columns[ch].len(),
        rec.fs
    );
    println!(
        "Filter: {} (size={}, cutoff={:.3}xNyq, order={}, b/a={}/{}) | SNR={:.3} dB | time={:.3} ms",
        filter,
        size,
        cutoff,
        order,
        out.b.len(),
        out.a.len(),
        out.snr_db,
        out.compute_ms
    );
    for (k, v) in out.features.as_pairs() {
        println!("  {k:<22}: {v:.6}");
    }
}
