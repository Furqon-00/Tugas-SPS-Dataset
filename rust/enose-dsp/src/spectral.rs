//! Chapter 3: Direct DFT, radix-2 FFT/IFFT, Goertzel, windows, periodogram, Welch, STFT.

use std::f64::consts::PI;

use crate::complex::Complex;

#[inline]
pub fn next_pow2(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        n.next_power_of_two()
    }
}

/// Direct O(N^2) DFT using (k*n mod N) argument reduction (Section 3.1).
pub fn dft(x: &[f64]) -> Vec<Complex> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![Complex::ZERO; n];
    let inv_n = -2.0 * PI / (n as f64);
    for (k, out_k) in out.iter_mut().enumerate() {
        let mut acc = Complex::ZERO;
        for (i, &xi) in x.iter().enumerate() {
            let kn = (k * i) % n;
            let w = Complex::cis(inv_n * (kn as f64));
            acc = acc + w.scale(xi);
        }
        *out_k = acc;
    }
    out
}

fn fft_radix2_inplace(a: &mut [Complex], inverse: bool) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            a.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut size = 2usize;
    while size <= n {
        let half = size / 2;
        let angle_step = sign * 2.0 * PI / (size as f64);
        let w_step = Complex::cis(angle_step);
        for start in (0..n).step_by(size) {
            let mut w = Complex::ONE;
            for k in 0..half {
                if k & 15 == 0 {
                    w = Complex::cis(angle_step * (k as f64));
                }
                let top = a[start + k];
                let bot = a[start + k + half] * w;
                a[start + k] = top + bot;
                a[start + k + half] = top - bot;
                w = w * w_step;
            }
        }
        size *= 2;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for v in a.iter_mut() {
            *v = v.scale(inv_n);
        }
    }
}

/// Iterative radix-2 Cooley-Tukey FFT (Algorithm 2, Code 3.1).
pub fn fft(x: &[f64], nfft: Option<usize>) -> Result<Vec<Complex>, String> {
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let n = match nfft {
        None => next_pow2(x.len()),
        Some(0) => return Err("nfft must be >= 1".into()),
        Some(req) => next_pow2(req),
    };
    let mut buf = vec![Complex::ZERO; n];
    let m = x.len().min(n);
    for i in 0..m {
        buf[i] = Complex::from(x[i]);
    }
    fft_radix2_inplace(&mut buf, false);
    Ok(buf)
}

/// Inverse FFT (radix-2 when power of two, direct IDFT otherwise).
pub fn ifft(x: &[Complex]) -> Vec<Complex> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n.is_power_of_two() {
        let mut buf = x.to_vec();
        fft_radix2_inplace(&mut buf, true);
        return buf;
    }
    let mut out = vec![Complex::ZERO; n];
    let step = 2.0 * PI / (n as f64);
    let inv_n = 1.0 / (n as f64);
    for (i, out_i) in out.iter_mut().enumerate() {
        let mut acc = Complex::ZERO;
        for (k, &xk) in x.iter().enumerate() {
            let kn = (k * i) % n;
            acc = acc + xk * Complex::cis(step * (kn as f64));
        }
        *out_i = acc.scale(inv_n);
    }
    out
}

/// Single-bin DFT via Goertzel second-order recursion (Eq. 3.5).
pub fn goertzel(x: &[f64], k: f64) -> Result<Complex, String> {
    if x.is_empty() {
        return Err("Input signal to goertzel must be non-empty".into());
    }
    let n = x.len() as f64;
    let omega = 2.0 * PI * k / n;
    let (sin_w, cos_w) = omega.sin_cos();
    let coeff = 2.0 * cos_w;
    let mut s_prev = 0.0;
    let mut s_prev2 = 0.0;
    for &xi in x {
        let s = xi + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    Ok(Complex::new(cos_w * s_prev - s_prev2, sin_w * s_prev))
}

/// Analysis windows: rect, hann, hamming, blackman (Eq. 3.6-3.8).
pub fn window(name: &str, n: usize) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Err("Window length N must be >= 1".into());
    }
    let key = name.trim().to_ascii_lowercase();
    match key.as_str() {
        "rect" | "rectangular" | "boxcar" | "none" => Ok(vec![1.0; n]),
        "hann" | "hanning" => {
            if n == 1 {
                return Ok(vec![1.0]);
            }
            let d = (n - 1) as f64;
            Ok((0..n)
                .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / d).cos())
                .collect())
        }
        "hamming" => {
            if n == 1 {
                return Ok(vec![1.0]);
            }
            let d = (n - 1) as f64;
            Ok((0..n)
                .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / d).cos())
                .collect())
        }
        "blackman" => {
            if n == 1 {
                return Ok(vec![1.0]);
            }
            let d = (n - 1) as f64;
            Ok((0..n)
                .map(|i| {
                    let t = 2.0 * PI * i as f64 / d;
                    0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos()
                })
                .collect())
        }
        _ => Err(format!("Unknown window name: {name}")),
    }
}

fn spectrum_exact(seg: &[f64], nfft: usize) -> Result<Vec<Complex>, String> {
    if nfft.is_power_of_two() {
        fft(seg, Some(nfft))
    } else {
        let mut buf = vec![0.0; nfft];
        let m = seg.len().min(nfft);
        buf[..m].copy_from_slice(&seg[..m]);
        Ok(dft(&buf))
    }
}

/// One-sided windowed amplitude spectrum |X[k]| (mean removed before windowing).
pub fn magnitude_spectrum(
    x: &[f64],
    fs: f64,
    win: &str,
    nfft: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = x.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let w = window(win, n)?;
    let mean = x.iter().sum::<f64>() / (n as f64);
    let xw: Vec<f64> = x
        .iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| (xi - mean) * wi)
        .collect();
    let nf = match nfft {
        None => next_pow2(n),
        Some(v) => next_pow2(v),
    };
    let spec = fft(&xw, Some(nf))?;
    let k_max = nf / 2 + 1;
    let freqs: Vec<f64> = (0..k_max).map(|k| (k as f64) * fs / (nf as f64)).collect();
    let mag: Vec<f64> = spec[..k_max].iter().map(|c| c.abs()).collect();
    Ok((freqs, mag))
}

/// One-sided periodogram PSD estimate (Eq. 3.9).
pub fn periodogram(
    x: &[f64],
    fs: f64,
    win: &str,
    nfft: Option<usize>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = x.len();
    if n == 0 {
        return Err("Input signal must be non-empty".into());
    }
    let nf = nfft.unwrap_or(n);
    let w = window(win, n)?;
    let mean = x.iter().sum::<f64>() / (n as f64);
    let xw: Vec<f64> = x
        .iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| (xi - mean) * wi)
        .collect();
    let spec = spectrum_exact(&xw, nf)?;
    let k_max = nf / 2 + 1;
    let w_pow: f64 = w.iter().map(|v| v * v).sum();
    let scale = 1.0 / (fs * w_pow);
    let mut p: Vec<f64> = spec[..k_max].iter().map(|c| c.norm_sqr() * scale).collect();
    if nf % 2 == 0 {
        if k_max > 2 {
            for v in &mut p[1..k_max - 1] {
                *v *= 2.0;
            }
        }
    } else if k_max > 1 {
        for v in &mut p[1..k_max] {
            *v *= 2.0;
        }
    }
    let freqs: Vec<f64> = (0..k_max).map(|k| (k as f64) * fs / (nf as f64)).collect();
    Ok((freqs, p))
}

/// Welch's averaged overlapped periodogram PSD estimator (Section 3.4).
pub fn welch(
    x: &[f64],
    fs: f64,
    nperseg: usize,
    noverlap: Option<usize>,
    win: &str,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = x.len();
    if n == 0 {
        return Err("Input signal must be non-empty".into());
    }
    let seg_len = nperseg.min(n).max(1);
    let ov = noverlap.unwrap_or(seg_len / 2);
    if ov >= seg_len {
        return Err("noverlap must be < nperseg".into());
    }
    let step = seg_len - ov;
    let w = window(win, seg_len)?;
    let w_pow: f64 = w.iter().map(|v| v * v).sum();
    let scale = 1.0 / (fs * w_pow);
    let k_max = seg_len / 2 + 1;
    let mut acc = vec![0.0; k_max];
    let mut count = 0usize;
    let mut start = 0usize;
    while start + seg_len <= n {
        let seg = &x[start..start + seg_len];
        let mean = seg.iter().sum::<f64>() / (seg_len as f64);
        let seg_w: Vec<f64> = seg
            .iter()
            .zip(w.iter())
            .map(|(&xi, &wi)| (xi - mean) * wi)
            .collect();
        let spec = spectrum_exact(&seg_w, seg_len)?;
        for k in 0..k_max {
            acc[k] += spec[k].norm_sqr();
        }
        count += 1;
        start += step;
    }
    let denom = count.max(1) as f64;
    let mut p: Vec<f64> = acc.iter().map(|&v| (v / denom) * scale).collect();
    if seg_len % 2 == 0 {
        if k_max > 2 {
            for v in &mut p[1..k_max - 1] {
                *v *= 2.0;
            }
        }
    } else if k_max > 1 {
        for v in &mut p[1..k_max] {
            *v *= 2.0;
        }
    }
    let freqs: Vec<f64> = (0..k_max)
        .map(|k| (k as f64) * fs / (seg_len as f64))
        .collect();
    Ok((freqs, p))
}

/// Short-Time Fourier Transform (Eq. 3.10). Returns (times, freqs, frames).
pub fn stft(
    x: &[f64],
    fs: f64,
    win_len: usize,
    hop: usize,
    win: &str,
) -> Result<(Vec<f64>, Vec<f64>, Vec<Vec<Complex>>), String> {
    if win_len == 0 || hop == 0 {
        return Err("win_len and hop must be >= 1".into());
    }
    if x.len() < win_len {
        return Err("Signal length must be >= win_len".into());
    }
    let w = window(win, win_len)?;
    let k_max = win_len / 2 + 1;
    let mut times = Vec::new();
    let mut frames = Vec::new();
    let mut start = 0usize;
    while start + win_len <= x.len() {
        let seg_w: Vec<f64> = x[start..start + win_len]
            .iter()
            .zip(w.iter())
            .map(|(&xi, &wi)| xi * wi)
            .collect();
        let spec = spectrum_exact(&seg_w, win_len)?;
        frames.push(spec[..k_max].to_vec());
        times.push((start as f64 + 0.5 * win_len as f64) / fs);
        start += hop;
    }
    let freqs: Vec<f64> = (0..k_max)
        .map(|k| (k as f64) * fs / (win_len as f64))
        .collect();
    Ok((times, freqs, frames))
}
