//! Chapter 4: FIR window design, Butterworth IIR (bilinear + prewarping), DF-II-T lfilter,
//! lfilter_zi, zero-phase filtfilt, freqz, median_filter, and hampel.

use std::f64::consts::PI;

use crate::complex::Complex;
use crate::conv::odd_extend;
use crate::linalg;
use crate::spectral::window;

#[inline]
fn sinc(u: f64) -> f64 {
    if u.abs() < 1e-12 {
        1.0
    } else {
        let x = PI * u;
        x.sin() / x
    }
}

fn ideal_lp(numtaps: usize, fc: f64, fs: f64) -> Vec<f64> {
    let alpha = 0.5 * (numtaps - 1) as f64;
    let fc_norm = 2.0 * fc / fs;
    (0..numtaps)
        .map(|i| fc_norm * sinc(fc_norm * (i as f64 - alpha)))
        .collect()
}

/// Windowed-sinc FIR filter design matching scipy.signal.firwin (Section 4.2).
pub fn fir_design(
    numtaps: usize,
    cutoff: &[f64],
    fs: f64,
    kind: &str,
    win: &str,
) -> Result<Vec<f64>, String> {
    if numtaps == 0 {
        return Err("numtaps must be >= 1".into());
    }
    if fs <= 0.0 {
        return Err("fs must be > 0".into());
    }
    let nyq = 0.5 * fs;
    let k = kind.trim().to_ascii_lowercase();
    if (k == "highpass" || k == "bandstop") && numtaps % 2 == 0 {
        return Err(format!("FIR {k} requires an odd number of taps"));
    }

    let alpha = 0.5 * (numtaps - 1) as f64;
    let mut delta = vec![0.0; numtaps];
    if numtaps % 2 == 1 {
        delta[numtaps / 2] = 1.0;
    }

    let (hd, scale_freq) = match k.as_str() {
        "lowpass" => {
            if cutoff.is_empty() {
                return Err("lowpass requires 1 cutoff frequency".into());
            }
            let fc = cutoff[0];
            if !(fc > 0.0 && fc < nyq) {
                return Err(format!("cutoff ({fc}) must lie in (0, {nyq})"));
            }
            (ideal_lp(numtaps, fc, fs), 0.0)
        }
        "highpass" => {
            if cutoff.is_empty() {
                return Err("highpass requires 1 cutoff frequency".into());
            }
            let fc = cutoff[0];
            if !(fc > 0.0 && fc < nyq) {
                return Err(format!("cutoff ({fc}) must lie in (0, {nyq})"));
            }
            let lp = ideal_lp(numtaps, fc, fs);
            let hp: Vec<f64> = delta.iter().zip(lp.iter()).map(|(d, l)| d - l).collect();
            (hp, nyq)
        }
        "bandpass" => {
            if cutoff.len() < 2 {
                return Err("bandpass requires 2 cutoff frequencies [f1, f2]".into());
            }
            let (f1, f2) = (cutoff[0], cutoff[1]);
            if !(f1 > 0.0 && f1 < f2 && f2 < nyq) {
                return Err(format!("bandpass cutoffs ({f1}, {f2}) must satisfy 0 < f1 < f2 < {nyq}"));
            }
            let lp2 = ideal_lp(numtaps, f2, fs);
            let lp1 = ideal_lp(numtaps, f1, fs);
            let bp: Vec<f64> = lp2.iter().zip(lp1.iter()).map(|(a, b)| a - b).collect();
            (bp, 0.5 * (f1 + f2))
        }
        "bandstop" => {
            if cutoff.len() < 2 {
                return Err("bandstop requires 2 cutoff frequencies [f1, f2]".into());
            }
            let (f1, f2) = (cutoff[0], cutoff[1]);
            if !(f1 > 0.0 && f1 < f2 && f2 < nyq) {
                return Err(format!("bandstop cutoffs ({f1}, {f2}) must satisfy 0 < f1 < f2 < {nyq}"));
            }
            let lp2 = ideal_lp(numtaps, f2, fs);
            let lp1 = ideal_lp(numtaps, f1, fs);
            let bs: Vec<f64> = (0..numtaps).map(|i| delta[i] - (lp2[i] - lp1[i])).collect();
            (bs, 0.0)
        }
        _ => return Err(format!("Unknown FIR filter kind: {kind}")),
    };

    let w = window(win, numtaps)?;
    let mut h: Vec<f64> = hd.iter().zip(w.iter()).map(|(a, b)| a * b).collect();
    let s: f64 = (0..numtaps)
        .map(|i| h[i] * (2.0 * PI * (scale_freq / fs) * (i as f64 - alpha)).cos())
        .sum();
    for v in &mut h {
        *v /= s;
    }
    Ok(h)
}

fn poly_from_roots(roots: &[Complex]) -> Vec<Complex> {
    let mut p = vec![Complex::ONE];
    for &r in roots {
        let mut next = vec![Complex::ZERO; p.len() + 1];
        for (i, &c) in p.iter().enumerate() {
            next[i] = next[i] + c;
            next[i + 1] = next[i + 1] - c * r;
        }
        p = next;
    }
    p
}

/// Butterworth IIR filter design via prewarped bilinear transform (Section 4.3, Code 4.1).
pub fn butter(
    order: usize,
    cutoff: f64,
    fs: f64,
    kind: &str,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if order == 0 {
        return Err("Butterworth order must be >= 1".into());
    }
    if fs <= 0.0 {
        return Err("fs must be > 0".into());
    }
    let nyq = 0.5 * fs;
    if !(cutoff > 0.0 && cutoff < nyq) {
        return Err(format!("cutoff ({cutoff}) must lie in (0, {nyq})"));
    }

    let wn = cutoff / nyq;
    let fs2 = 2.0;
    let wc = fs2 * (PI * wn / 2.0).tan();

    let proto: Vec<Complex> = (1..=order)
        .map(|k| Complex::cis(PI * (2 * k + order - 1) as f64 / (2 * order) as f64))
        .collect();

    let (p, zd, gain_num) = match kind.trim().to_ascii_lowercase().as_str() {
        "lowpass" => {
            let p: Vec<Complex> = proto.iter().map(|q| q.scale(wc)).collect();
            let zd = vec![Complex::from(-1.0); order];
            (p, zd, wc.powi(order as i32))
        }
        "highpass" => {
            let p: Vec<Complex> = proto.iter().map(|&q| Complex::from(wc) / q).collect();
            let zd = vec![Complex::from(1.0); order];
            (p, zd, fs2.powi(order as i32))
        }
        _ => return Err(format!("Unknown Butterworth kind: {kind}")),
    };

    let fs2_c = Complex::from(fs2);
    let pd: Vec<Complex> = p.iter().map(|&pp| (fs2_c + pp) / (fs2_c - pp)).collect();
    let den = p.iter().fold(Complex::ONE, |acc, &pp| acc * (fs2_c - pp));
    let kd = gain_num * (Complex::ONE / den).re;

    let b: Vec<f64> = poly_from_roots(&zd).iter().map(|c| c.re * kd).collect();
    let a: Vec<f64> = poly_from_roots(&pd).iter().map(|c| c.re).collect();
    Ok((b, a))
}

fn normalize_ba(b: &[f64], a: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
    if a.is_empty() || a[0] == 0.0 {
        return Err("Denominator a[0] must be non-zero".into());
    }
    let a0 = a[0];
    let n = b.len().max(a.len());
    let mut b_out = vec![0.0; n];
    let mut a_out = vec![0.0; n];
    for i in 0..b.len() {
        b_out[i] = b[i] / a0;
    }
    for i in 0..a.len() {
        a_out[i] = a[i] / a0;
    }
    Ok((b_out, a_out))
}

/// Direct Form II Transposed filter with explicit initial/final state (Code 4.3).
pub fn lfilter_state(
    b: &[f64],
    a: &[f64],
    x: &[f64],
    zi: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let (b, a) = normalize_ba(b, a)?;
    let n = b.len();
    if n == 1 {
        let y: Vec<f64> = x.iter().map(|&xi| b[0] * xi).collect();
        return Ok((y, Vec::new()));
    }
    if zi.len() != n - 1 {
        return Err(format!(
            "zi length ({}) must equal max(len(b), len(a)) - 1 ({})",
            zi.len(),
            n - 1
        ));
    }
    let mut z = zi.to_vec();
    let mut y = Vec::with_capacity(x.len());
    for &xi in x {
        let yi = b[0] * xi + z[0];
        for k in 1..n - 1 {
            z[k - 1] = b[k] * xi + z[k] - a[k] * yi;
        }
        z[n - 2] = b[n - 1] * xi - a[n - 1] * yi;
        y.push(yi);
    }
    Ok((y, z))
}

pub fn lfilter(b: &[f64], a: &[f64], x: &[f64]) -> Result<Vec<f64>, String> {
    let n = b.len().max(a.len());
    let zi = vec![0.0; n.saturating_sub(1)];
    let (y, _) = lfilter_state(b, a, x, &zi)?;
    Ok(y)
}

/// Steady-state DF-II-T initial conditions for unit step input (Section 4.5.1).
pub fn lfilter_zi(b: &[f64], a: &[f64]) -> Result<Vec<f64>, String> {
    let (b, a) = normalize_ba(b, a)?;
    let n = b.len();
    if n <= 1 {
        return Ok(Vec::new());
    }
    let m = n - 1;
    let mut mat = vec![vec![0.0; m]; m];
    for i in 0..m {
        mat[i][i] = 1.0;
        mat[i][0] += a[i + 1];
        if i + 1 < m {
            mat[i][i + 1] -= 1.0;
        }
    }
    let rhs: Vec<f64> = (0..m).map(|i| b[i + 1] - a[i + 1] * b[0]).collect();
    linalg::solve(&mat, &rhs)
}

/// Zero-phase forward-backward filter matching scipy.signal.filtfilt (Section 4.5.1).
pub fn filtfilt(b: &[f64], a: &[f64], x: &[f64]) -> Result<Vec<f64>, String> {
    let (b, a) = normalize_ba(b, a)?;
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let ntaps = b.len().max(a.len());
    if ntaps == 1 {
        let g = b[0] * b[0];
        return Ok(x.iter().map(|&xi| g * xi).collect());
    }
    let edge = (3 * ntaps).min(n.saturating_sub(1));
    if edge == 0 {
        return Ok(x.to_vec());
    }

    let x_ext = odd_extend(x, edge)?;
    let zi = lfilter_zi(&b, &a)?;

    let zi_fwd: Vec<f64> = zi.iter().map(|&z| z * x_ext[0]).collect();
    let (y_fwd, _) = lfilter_state(&b, &a, &x_ext, &zi_fwd)?;

    let y_rev: Vec<f64> = y_fwd.into_iter().rev().collect();
    let zi_bwd: Vec<f64> = zi.iter().map(|&z| z * y_rev[0]).collect();
    let (y_bwd, _) = lfilter_state(&b, &a, &y_rev, &zi_bwd)?;

    let out: Vec<f64> = y_bwd.into_iter().rev().skip(edge).take(n).collect();
    Ok(out)
}

/// Frequency response H(e^{jw}) at n points in [0, fs/2).
pub fn freqz(b: &[f64], a: &[f64], n: usize, fs: f64) -> Result<(Vec<f64>, Vec<Complex>), String> {
    if n == 0 {
        return Err("n must be >= 1".into());
    }
    let mut freqs = Vec::with_capacity(n);
    let mut h = Vec::with_capacity(n);
    for i in 0..n {
        let w = PI * (i as f64) / (n as f64);
        freqs.push(w * fs / (2.0 * PI));
        let mut num = Complex::ZERO;
        for (k, &bk) in b.iter().enumerate() {
            num = num + Complex::cis(-w * (k as f64)).scale(bk);
        }
        let mut den = Complex::ZERO;
        for (k, &ak) in a.iter().enumerate() {
            den = den + Complex::cis(-w * (k as f64)).scale(ak);
        }
        h.push(num / den);
    }
    Ok((freqs, h))
}

fn median_sorted(vals: &[f64]) -> f64 {
    let m = vals.len();
    if m % 2 == 1 {
        vals[m / 2]
    } else {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    }
}

/// 1D sliding median filter with edge clamping (Section 4.6).
pub fn median_filter(x: &[f64], k: usize) -> Result<Vec<f64>, String> {
    if k == 0 || k % 2 == 0 {
        return Err("Median window k must be a positive odd integer".into());
    }
    let n = x.len();
    if n == 0 || k == 1 {
        return Ok(x.to_vec());
    }
    let half = (k / 2) as isize;
    let mut buf = vec![0.0; k];
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        for (slot, j) in (-half..=half).enumerate() {
            let idx = (i as isize + j).clamp(0, (n - 1) as isize) as usize;
            buf[slot] = x[idx];
        }
        buf.sort_by(|a, b| a.total_cmp(b));
        y.push(buf[k / 2]);
    }
    Ok(y)
}

/// Hampel outlier-rejection filter using local median and 1.4826 * MAD (Eq. 4.9).
pub fn hampel(x: &[f64], k: usize, nsigma: f64) -> Result<Vec<f64>, String> {
    if k == 0 || k % 2 == 0 {
        return Err("Hampel window k must be a positive odd integer".into());
    }
    let n = x.len();
    if n == 0 || k == 1 {
        return Ok(x.to_vec());
    }
    let half = k / 2;
    let mut y = x.to_vec();
    let mut win_vals = Vec::with_capacity(k);
    let mut devs = Vec::with_capacity(k);

    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n);
        win_vals.clear();
        win_vals.extend_from_slice(&x[lo..hi]);
        win_vals.sort_by(|a, b| a.total_cmp(b));
        let med = median_sorted(&win_vals);

        devs.clear();
        devs.extend(win_vals.iter().map(|&v| (v - med).abs()));
        devs.sort_by(|a, b| a.total_cmp(b));
        let mad = median_sorted(&devs);
        let thresh = nsigma * 1.4826 * mad;
        if (x[i] - med).abs() > thresh {
            y[i] = med;
        }
    }
    Ok(y)
}
