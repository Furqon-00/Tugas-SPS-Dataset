//! Chapter 2: Direct convolution, smoothing kernels, Savitzky-Golay, and cross-correlation.

use crate::linalg;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Full,
    Same,
    Valid,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" => Ok(Self::Full),
            "same" => Ok(Self::Same),
            "valid" => Ok(Self::Valid),
            other => Err(format!("Unknown convolution mode: {other}")),
        }
    }
}

/// Odd-symmetric signal extension: x[-k] = 2*x[0] - x[k].
pub fn odd_extend(x: &[f64], pad: usize) -> Result<Vec<f64>, String> {
    let n = x.len();
    if pad == 0 {
        return Ok(x.to_vec());
    }
    if n < 2 {
        let v = x.first().copied().unwrap_or(0.0);
        return Ok(vec![v; n + 2 * pad]);
    }
    if pad >= n {
        return Err(format!("pad ({pad}) must be smaller than signal length ({n})"));
    }
    let mut out = Vec::with_capacity(n + 2 * pad);
    for k in (1..=pad).rev() {
        out.push(2.0 * x[0] - x[k]);
    }
    out.extend_from_slice(x);
    for k in 1..=pad {
        out.push(2.0 * x[n - 1] - x[n - 1 - k]);
    }
    Ok(out)
}

/// Direct linear convolution via shift-and-add (Algorithm 1, Code 2.2).
pub fn convolve(x: &[f64], h: &[f64], mode: Mode) -> Result<Vec<f64>, String> {
    let (n, m) = (x.len(), h.len());
    if n == 0 || m == 0 {
        return Err("Input signals to convolve must be non-empty".into());
    }
    let mut y = vec![0.0; n + m - 1];
    for (k, &hk) in h.iter().enumerate() {
        for (i, &xi) in x.iter().enumerate() {
            y[k + i] += hk * xi;
        }
    }
    Ok(match mode {
        Mode::Full => y,
        Mode::Same => {
            if n >= m {
                let s = (m - 1) / 2;
                y[s..s + n].to_vec()
            } else {
                let s = (n - 1) / 2;
                y[s..s + m].to_vec()
            }
        }
        Mode::Valid => {
            if n >= m {
                y[m - 1..n].to_vec()
            } else {
                y[n - 1..m].to_vec()
            }
        }
    })
}

pub fn moving_average_kernel(m: usize) -> Result<Vec<f64>, String> {
    if m == 0 {
        return Err("Kernel length M must be >= 1".into());
    }
    Ok(vec![1.0 / (m as f64); m])
}

pub fn gaussian_kernel(sigma: f64, size: Option<usize>) -> Result<Vec<f64>, String> {
    if sigma <= 0.0 {
        return Err("sigma must be > 0".into());
    }
    let ks: Vec<f64> = match size {
        None => {
            let radius = (3.0 * sigma).round().max(1.0) as isize;
            (-radius..=radius).map(|k| k as f64).collect()
        }
        Some(m) => {
            if m == 0 {
                return Err("Kernel length M must be >= 1".into());
            }
            let center = 0.5 * (m - 1) as f64;
            (0..m).map(|i| i as f64 - center).collect()
        }
    };
    let mut h: Vec<f64> = ks
        .iter()
        .map(|&k| (-0.5 * (k / sigma).powi(2)).exp())
        .collect();
    let sum: f64 = h.iter().sum();
    for v in &mut h {
        *v /= sum;
    }
    Ok(h)
}

fn factorial(d: usize) -> f64 {
    let mut acc = 1.0;
    for i in 2..=d {
        acc *= i as f64;
    }
    acc
}

/// Savitzky-Golay FIR coefficients in convolution order (Eq. 2.3-2.4).
pub fn savgol_coeffs(w: usize, p: usize, d: usize, dt: f64) -> Result<Vec<f64>, String> {
    if w == 0 || w % 2 == 0 {
        return Err("Window length w must be a positive odd integer".into());
    }
    if p >= w {
        return Err("Polynomial order p must satisfy p < w".into());
    }
    if d > p {
        return Err("Derivative order d must satisfy d <= p".into());
    }
    if dt <= 0.0 {
        return Err("dt must be > 0".into());
    }

    let m = (w / 2) as isize;
    let cols = p + 1;
    let mut a = vec![vec![0.0; cols]; w];
    for i in 0..w {
        let ki = (i as isize - m) as f64;
        let mut pow = 1.0;
        for j in 0..cols {
            a[i][j] = pow;
            pow *= ki;
        }
    }

    let mut ata = vec![vec![0.0; cols]; cols];
    for r in 0..cols {
        for c in 0..cols {
            let mut s = 0.0;
            for i in 0..w {
                s += a[i][r] * a[i][c];
            }
            ata[r][c] = s;
        }
    }

    let mut e_d = vec![0.0; cols];
    e_d[d] = 1.0;
    let v = linalg::solve(&ata, &e_d)?;

    let scale = factorial(d) / dt.powi(d as i32);
    let mut coeffs = vec![0.0; w];
    for i in 0..w {
        let mut val = 0.0;
        for j in 0..cols {
            val += a[i][j] * v[j];
        }
        // Reverse for convolution order
        coeffs[w - 1 - i] = val * scale;
    }
    Ok(coeffs)
}

pub fn savgol_filter(x: &[f64], w: usize, p: usize, d: usize, dt: f64) -> Result<Vec<f64>, String> {
    let h = savgol_coeffs(w, p, d, dt)?;
    let half = w / 2;
    if half == 0 {
        return Ok(x.iter().map(|&xi| xi * h[0]).collect());
    }
    if x.len() <= half {
        return convolve(x, &h, Mode::Same);
    }
    let x_ext = odd_extend(x, half)?;
    convolve(&x_ext, &h, Mode::Valid)
}

/// Normalized cross-correlation returning (lags, r).
pub fn xcorr(x: &[f64], y: &[f64]) -> Result<(Vec<i64>, Vec<f64>), String> {
    if x.is_empty() || y.is_empty() {
        return Err("Inputs to xcorr must be non-empty".into());
    }
    let y_rev: Vec<f64> = y.iter().rev().copied().collect();
    let mut r = convolve(x, &y_rev, Mode::Full)?;
    let nx: f64 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let ny: f64 = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    let denom = nx * ny;
    if denom > 0.0 {
        for v in &mut r {
            *v /= denom;
        }
    }
    let start = -((y.len() - 1) as i64);
    let end = x.len() as i64;
    let lags: Vec<i64> = (start..end).collect();
    Ok((lags, r))
}
