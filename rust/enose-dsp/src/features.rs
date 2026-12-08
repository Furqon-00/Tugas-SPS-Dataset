//! Chapter 5: E-nose baseline manipulation and nine transient response features.

use crate::spectral::magnitude_spectrum;

#[derive(Debug, Clone, Default)]
pub struct ResponseFeatures {
    pub peak: f64,
    pub t_peak: f64,
    pub steady_state: f64,
    pub area: f64,
    pub max_slope: f64,
    pub min_slope: f64,
    pub rise_time_10_90: f64,
    pub energy: f64,
    pub spectral_centroid_bin: f64,
}

impl ResponseFeatures {
    pub fn as_pairs(&self) -> [(&'static str, f64); 9] {
        [
            ("peak", self.peak),
            ("t_peak", self.t_peak),
            ("steady_state", self.steady_state),
            ("area", self.area),
            ("max_slope", self.max_slope),
            ("min_slope", self.min_slope),
            ("rise_time_10_90", self.rise_time_10_90),
            ("energy", self.energy),
            ("spectral_centroid_bin", self.spectral_centroid_bin),
        ]
    }
}

/// Baseline correction: none, difference, relative, fractional (Section 1.2 & Appendix B).
pub fn baseline_correct(x: &[f64], n_base: usize, mode: &str) -> Result<Vec<f64>, String> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let key = mode.trim().to_ascii_lowercase();
    if key == "none" {
        return Ok(x.to_vec());
    }
    let nb = n_base.max(1).min(n);
    let y0 = x[..nb].iter().sum::<f64>() / (nb as f64);
    match key.as_str() {
        "difference" => Ok(x.iter().map(|&v| v - y0).collect()),
        "relative" => {
            if y0.abs() > 1e-12 {
                Ok(x.iter().map(|&v| v / y0).collect())
            } else {
                Ok(x.to_vec())
            }
        }
        "fractional" => {
            if y0.abs() > 1e-12 {
                Ok(x.iter().map(|&v| (v - y0) / y0).collect())
            } else {
                Ok(x.iter().map(|&v| v - y0).collect())
            }
        }
        _ => Err(format!("Unknown baseline mode: {mode}")),
    }
}

/// Extract nine standard e-nose transient response features (Section 5.1, Fig. 6.2).
pub fn response_features(x: &[f64], dt: f64) -> ResponseFeatures {
    let n = x.len();
    if n == 0 {
        return ResponseFeatures::default();
    }

    let mut idx_peak = 0usize;
    let mut peak = x[0].abs();
    for (i, &v) in x.iter().enumerate().skip(1) {
        let a = v.abs();
        if a > peak {
            peak = a;
            idx_peak = i;
        }
    }
    let t_peak = (idx_peak as f64) * dt;

    let tail = (n / 10).max(1);
    let steady_state = x[n - tail..].iter().sum::<f64>() / (tail as f64);

    let area = if n > 1 {
        let mut s = 0.0;
        for i in 0..n - 1 {
            s += 0.5 * (x[i] + x[i + 1]);
        }
        s * dt
    } else {
        0.0
    };

    let (max_slope, min_slope) = if n >= 2 {
        let mut max_g = f64::NEG_INFINITY;
        let mut min_g = f64::INFINITY;
        for i in 0..n {
            let g = if i == 0 {
                (x[1] - x[0]) / dt
            } else if i == n - 1 {
                (x[n - 1] - x[n - 2]) / dt
            } else {
                (x[i + 1] - x[i - 1]) / (2.0 * dt)
            };
            if g > max_g {
                max_g = g;
            }
            if g < min_g {
                min_g = g;
            }
        }
        (max_g, min_g)
    } else {
        (0.0, 0.0)
    };

    let rise_time_10_90 = if peak > 0.0 && idx_peak > 0 {
        let thr10 = 0.1 * peak;
        let thr90 = 0.9 * peak;
        let i10 = (0..=idx_peak)
            .find(|&i| x[i].abs() >= thr10)
            .unwrap_or(0);
        let i90 = (0..=idx_peak)
            .find(|&i| x[i].abs() >= thr90)
            .unwrap_or(idx_peak);
        (i90.saturating_sub(i10) as f64) * dt
    } else {
        0.0
    };

    let energy: f64 = x.iter().map(|&v| v * v).sum();

    let spectral_centroid_bin = match magnitude_spectrum(x, 1.0 / dt, "rect", None) {
        Ok((_, mag)) => {
            let sum_mag: f64 = mag.iter().sum();
            if sum_mag > 0.0 {
                mag.iter()
                    .enumerate()
                    .map(|(k, &m)| (k as f64) * m)
                    .sum::<f64>()
                    / sum_mag
            } else {
                0.0
            }
        }
        Err(_) => 0.0,
    };

    ResponseFeatures {
        peak,
        t_peak,
        steady_state,
        area,
        max_slope,
        min_slope,
        rise_time_10_90,
        energy,
        spectral_centroid_bin,
    }
}
