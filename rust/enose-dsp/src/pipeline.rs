//! Full signal processing pipeline matching Python `enose_sps.pipeline.run`.

use std::time::Instant;

use crate::conv::{gaussian_kernel, moving_average_kernel, savgol_coeffs, savgol_filter};
use crate::features::{baseline_correct, response_features, ResponseFeatures};
use crate::filters::{butter, filtfilt, fir_design, freqz, hampel, lfilter, median_filter};
use crate::spectral::magnitude_spectrum;

#[derive(Debug, Clone)]
pub struct PipelineConfig<'a> {
    pub fs: f64,
    pub baseline: &'a str,
    pub n_base: usize,
    pub filter: &'a str,
    pub size: usize,
    pub cutoff: f64,
    pub order: usize,
    pub sigma: f64,
    pub zero_phase: bool,
    pub spec_window: &'a str,
}

#[derive(Debug, Clone)]
pub struct PipelineOutput {
    pub raw: Vec<f64>,
    pub filtered: Vec<f64>,
    pub spec_f: Vec<f64>,
    pub spec_raw_db: Vec<f64>,
    pub spec_filt_db: Vec<f64>,
    pub resp_f: Vec<f64>,
    pub resp_db: Vec<f64>,
    pub b: Vec<f64>,
    pub a: Vec<f64>,
    pub features: ResponseFeatures,
    pub snr_db: f64,
    pub compute_ms: f64,
}

#[inline]
fn to_db(vals: &[f64]) -> Vec<f64> {
    vals.iter().map(|&v| 20.0 * v.max(1e-12).log10()).collect()
}

fn apply_linear(raw: &[f64], b: &[f64], a: &[f64], zero_phase: bool) -> Result<Vec<f64>, String> {
    if zero_phase && raw.len() > 3 * b.len().max(a.len()) {
        filtfilt(b, a, raw)
    } else {
        lfilter(b, a, raw)
    }
}

pub fn run(x: &[f64], cfg: &PipelineConfig<'_>) -> Result<PipelineOutput, String> {
    let t0 = Instant::now();
    let fs_eff = if cfg.fs > 0.0 { cfg.fs } else { 1.0 };
    let dt = 1.0 / fs_eff;
    let raw = baseline_correct(x, cfg.n_base, cfg.baseline)?;

    let fkey = cfg.filter.trim().to_ascii_lowercase();
    let k_odd = (cfg.size | 1).max(3);
    let cut_norm = cfg.cutoff.clamp(1e-4, 0.999);
    let fc_hz = cut_norm * (0.5 * fs_eff);
    let ord_i = cfg.order.max(1);
    let sig_f = cfg.sigma.max(0.1);

    let mut b = vec![1.0];
    let mut a = vec![1.0];

    let filtered = match fkey.as_str() {
        "none" => raw.clone(),
        "moving_average" => {
            let m_len = cfg.size.max(1);
            b = moving_average_kernel(m_len)?;
            apply_linear(&raw, &b, &a, cfg.zero_phase)?
        }
        "gaussian" => {
            b = gaussian_kernel(sig_f, Some(k_odd))?;
            apply_linear(&raw, &b, &a, cfg.zero_phase)?
        }
        "savgol" => {
            let n_sig = raw.len();
            let max_odd = if n_sig % 2 == 1 { n_sig } else { n_sig.saturating_sub(1).max(1) };
            let mut k_sg = k_odd.min(max_odd);
            if k_sg % 2 == 0 {
                k_sg = k_sg.saturating_sub(1).max(1);
            }
            let poly = ord_i.min(k_sg.saturating_sub(1));
            b = savgol_coeffs(k_sg, poly, 0, dt)?;
            savgol_filter(&raw, k_sg, poly, 0, dt)?
        }
        "fir_lowpass" => {
            b = fir_design(k_odd, &[fc_hz], fs_eff, "lowpass", "hamming")?;
            apply_linear(&raw, &b, &a, cfg.zero_phase)?
        }
        "fir_highpass" => {
            b = fir_design(k_odd, &[fc_hz], fs_eff, "highpass", "hamming")?;
            apply_linear(&raw, &b, &a, cfg.zero_phase)?
        }
        "fir_bandpass" => {
            let fc2_hz = (cut_norm + 0.25).min(0.95) * (0.5 * fs_eff);
            b = fir_design(k_odd, &[fc_hz, fc2_hz], fs_eff, "bandpass", "hamming")?;
            apply_linear(&raw, &b, &a, cfg.zero_phase)?
        }
        "fir_bandstop" => {
            let fc2_hz = (cut_norm + 0.25).min(0.95) * (0.5 * fs_eff);
            b = fir_design(k_odd, &[fc_hz, fc2_hz], fs_eff, "bandstop", "hamming")?;
            apply_linear(&raw, &b, &a, cfg.zero_phase)?
        }
        "butter_lowpass" => {
            let (bb, aa) = butter(ord_i, fc_hz, fs_eff, "lowpass")?;
            b = bb;
            a = aa;
            apply_linear(&raw, &b, &a, cfg.zero_phase)?
        }
        "butter_highpass" => {
            let (bb, aa) = butter(ord_i, fc_hz, fs_eff, "highpass")?;
            b = bb;
            a = aa;
            apply_linear(&raw, &b, &a, cfg.zero_phase)?
        }
        "median" => median_filter(&raw, k_odd)?,
        "hampel" => hampel(&raw, k_odd, sig_f)?,
        _ => return Err(format!("Unsupported filter type: {}", cfg.filter)),
    };

    let (spec_f, spec_raw_mag) = magnitude_spectrum(&raw, fs_eff, cfg.spec_window, None)?;
    let (_, spec_filt_mag) = magnitude_spectrum(&filtered, fs_eff, cfg.spec_window, None)?;
    let spec_raw_db = to_db(&spec_raw_mag);
    let spec_filt_db = to_db(&spec_filt_mag);

    let (resp_f, h_vec) = freqz(&b, &a, 256, fs_eff)?;
    let is_zero_phase_linear = cfg.zero_phase
        && matches!(
            fkey.as_str(),
            "moving_average"
                | "gaussian"
                | "fir_lowpass"
                | "fir_highpass"
                | "fir_bandpass"
                | "fir_bandstop"
                | "butter_lowpass"
                | "butter_highpass"
        );
    let h_mag: Vec<f64> = h_vec
        .iter()
        .map(|c| {
            let m = c.abs();
            if is_zero_phase_linear { m * m } else { m }
        })
        .collect();
    let resp_db = to_db(&h_mag);

    let features = response_features(&filtered, dt);

    let noise_pow: f64 = raw
        .iter()
        .zip(filtered.iter())
        .map(|(r, f)| (r - f).powi(2))
        .sum();
    let sig_pow: f64 = filtered.iter().map(|f| f * f).sum();
    let snr_db = if noise_pow > 1e-18 && sig_pow > 0.0 {
        10.0 * (sig_pow / noise_pow).log10()
    } else if noise_pow <= 1e-18 {
        f64::INFINITY
    } else {
        0.0
    };

    let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(PipelineOutput {
        raw,
        filtered,
        spec_f,
        spec_raw_db,
        spec_filt_db,
        resp_f,
        resp_db,
        b,
        a,
        features,
        snr_db,
        compute_ms,
    })
}
