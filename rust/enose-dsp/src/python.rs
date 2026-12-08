//! PyO3 Python bindings for `enose_dsp` (Section 6.2, Code 6.1).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::complex::Complex;
use crate::{conv, features, filters, pipeline, spectral};

fn err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

#[pyfunction]
#[pyo3(signature = (x, h, mode = "full"))]
fn convolve(x: Vec<f64>, h: Vec<f64>, mode: &str) -> PyResult<Vec<f64>> {
    let m = conv::Mode::parse(mode).map_err(err)?;
    conv::convolve(&x, &h, m).map_err(err)
}

#[pyfunction]
fn moving_average_kernel(m: usize) -> PyResult<Vec<f64>> {
    conv::moving_average_kernel(m).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (sigma, size = None))]
fn gaussian_kernel(sigma: f64, size: Option<usize>) -> PyResult<Vec<f64>> {
    conv::gaussian_kernel(sigma, size).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (w, p, d = 0, dt = 1.0))]
fn savgol_coeffs(w: usize, p: usize, d: usize, dt: f64) -> PyResult<Vec<f64>> {
    conv::savgol_coeffs(w, p, d, dt).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (x, w, p, d = 0, dt = 1.0))]
fn savgol_filter(x: Vec<f64>, w: usize, p: usize, d: usize, dt: f64) -> PyResult<Vec<f64>> {
    conv::savgol_filter(&x, w, p, d, dt).map_err(err)
}

#[pyfunction]
fn xcorr(x: Vec<f64>, y: Vec<f64>) -> PyResult<(Vec<i64>, Vec<f64>)> {
    conv::xcorr(&x, &y).map_err(err)
}

#[pyfunction]
fn dft(x: Vec<f64>) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let out = spectral::dft(&x);
    Ok((
        out.iter().map(|c| c.re).collect(),
        out.iter().map(|c| c.im).collect(),
    ))
}

#[pyfunction]
#[pyo3(signature = (x, nfft = None))]
fn fft(x: Vec<f64>, nfft: Option<usize>) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let out = spectral::fft(&x, nfft).map_err(err)?;
    Ok((
        out.iter().map(|c| c.re).collect(),
        out.iter().map(|c| c.im).collect(),
    ))
}

#[pyfunction]
fn ifft(re: Vec<f64>, im: Vec<f64>) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if re.len() != im.len() {
        return Err(PyValueError::new_err("re and im must have equal length"));
    }
    let inp: Vec<Complex> = re
        .into_iter()
        .zip(im.into_iter())
        .map(|(r, i)| Complex::new(r, i))
        .collect();
    let out = spectral::ifft(&inp);
    Ok((
        out.iter().map(|c| c.re).collect(),
        out.iter().map(|c| c.im).collect(),
    ))
}

#[pyfunction]
fn goertzel(x: Vec<f64>, k: f64) -> PyResult<(f64, f64)> {
    let c = spectral::goertzel(&x, k).map_err(err)?;
    Ok((c.re, c.im))
}

#[pyfunction]
fn window(name: &str, n: usize) -> PyResult<Vec<f64>> {
    spectral::window(name, n).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (x, fs = 1.0, win = "hann", nfft = None))]
fn magnitude_spectrum(
    x: Vec<f64>,
    fs: f64,
    win: &str,
    nfft: Option<usize>,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    spectral::magnitude_spectrum(&x, fs, win, nfft).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (x, fs = 1.0, nperseg = 256, noverlap = None, win = "hann"))]
fn welch(
    x: Vec<f64>,
    fs: f64,
    nperseg: usize,
    noverlap: Option<usize>,
    win: &str,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    spectral::welch(&x, fs, nperseg, noverlap, win).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (numtaps, cutoff, fs = 1.0, kind = "lowpass", win = "hamming"))]
fn fir_design(
    numtaps: usize,
    cutoff: Vec<f64>,
    fs: f64,
    kind: &str,
    win: &str,
) -> PyResult<Vec<f64>> {
    filters::fir_design(numtaps, &cutoff, fs, kind, win).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (order, cutoff, fs = 1.0, kind = "lowpass"))]
fn butter(order: usize, cutoff: f64, fs: f64, kind: &str) -> PyResult<(Vec<f64>, Vec<f64>)> {
    filters::butter(order, cutoff, fs, kind).map_err(err)
}

#[pyfunction]
fn lfilter(b: Vec<f64>, a: Vec<f64>, x: Vec<f64>) -> PyResult<Vec<f64>> {
    filters::lfilter(&b, &a, &x).map_err(err)
}

#[pyfunction]
fn lfilter_state(
    b: Vec<f64>,
    a: Vec<f64>,
    x: Vec<f64>,
    zi: Vec<f64>,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    filters::lfilter_state(&b, &a, &x, &zi).map_err(err)
}

#[pyfunction]
fn lfilter_zi(b: Vec<f64>, a: Vec<f64>) -> PyResult<Vec<f64>> {
    filters::lfilter_zi(&b, &a).map_err(err)
}

#[pyfunction]
fn filtfilt(b: Vec<f64>, a: Vec<f64>, x: Vec<f64>) -> PyResult<Vec<f64>> {
    filters::filtfilt(&b, &a, &x).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (b, a, n = 512, fs = 1.0))]
fn freqz(b: Vec<f64>, a: Vec<f64>, n: usize, fs: f64) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let (f, h) = filters::freqz(&b, &a, n, fs).map_err(err)?;
    Ok((
        f,
        h.iter().map(|c| c.re).collect(),
        h.iter().map(|c| c.im).collect(),
    ))
}

#[pyfunction]
fn median_filter(x: Vec<f64>, k: usize) -> PyResult<Vec<f64>> {
    filters::median_filter(&x, k).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (x, k = 7, nsigma = 3.0))]
fn hampel(x: Vec<f64>, k: usize, nsigma: f64) -> PyResult<Vec<f64>> {
    filters::hampel(&x, k, nsigma).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (x, n_base = 10, mode = "none"))]
fn baseline_correct(x: Vec<f64>, n_base: usize, mode: &str) -> PyResult<Vec<f64>> {
    features::baseline_correct(&x, n_base, mode).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (x, dt = 1.0))]
fn response_features<'py>(py: Python<'py>, x: Vec<f64>, dt: f64) -> PyResult<Bound<'py, PyDict>> {
    let feats = features::response_features(&x, dt);
    let d = PyDict::new(py);
    for (k, v) in feats.as_pairs() {
        d.set_item(k, v)?;
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x, fs = 1.0, baseline = "none", n_base = 10, filt = "none", size = 21, cutoff = 0.1, order = 4, sigma = 3.0, zero_phase = true, spec_window = "hann"))]
#[allow(clippy::too_many_arguments)]
fn run_pipeline<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    fs: f64,
    baseline: &str,
    n_base: usize,
    filt: &str,
    size: usize,
    cutoff: f64,
    order: usize,
    sigma: f64,
    zero_phase: bool,
    spec_window: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = pipeline::PipelineConfig {
        fs,
        baseline,
        n_base,
        filter: filt,
        size,
        cutoff,
        order,
        sigma,
        zero_phase,
        spec_window,
    };
    let out = pipeline::run(&x, &cfg).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("raw", out.raw)?;
    d.set_item("filtered", out.filtered)?;
    d.set_item("spec_f", out.spec_f)?;
    d.set_item("spec_raw_db", out.spec_raw_db)?;
    d.set_item("spec_filt_db", out.spec_filt_db)?;
    d.set_item("resp_f", out.resp_f)?;
    d.set_item("resp_db", out.resp_db)?;
    d.set_item("b", out.b)?;
    d.set_item("a", out.a)?;
    d.set_item("snr_db", out.snr_db)?;
    d.set_item("compute_ms", out.compute_ms)?;

    let fd = PyDict::new(py);
    for (k, v) in out.features.as_pairs() {
        fd.set_item(k, v)?;
    }
    d.set_item("features", fd)?;
    Ok(d)
}

#[pymodule]
fn enose_dsp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(convolve, m)?)?;
    m.add_function(wrap_pyfunction!(moving_average_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(savgol_coeffs, m)?)?;
    m.add_function(wrap_pyfunction!(savgol_filter, m)?)?;
    m.add_function(wrap_pyfunction!(xcorr, m)?)?;
    m.add_function(wrap_pyfunction!(dft, m)?)?;
    m.add_function(wrap_pyfunction!(fft, m)?)?;
    m.add_function(wrap_pyfunction!(ifft, m)?)?;
    m.add_function(wrap_pyfunction!(goertzel, m)?)?;
    m.add_function(wrap_pyfunction!(window, m)?)?;
    m.add_function(wrap_pyfunction!(magnitude_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(welch, m)?)?;
    m.add_function(wrap_pyfunction!(fir_design, m)?)?;
    m.add_function(wrap_pyfunction!(butter, m)?)?;
    m.add_function(wrap_pyfunction!(lfilter, m)?)?;
    m.add_function(wrap_pyfunction!(lfilter_state, m)?)?;
    m.add_function(wrap_pyfunction!(lfilter_zi, m)?)?;
    m.add_function(wrap_pyfunction!(filtfilt, m)?)?;
    m.add_function(wrap_pyfunction!(freqz, m)?)?;
    m.add_function(wrap_pyfunction!(median_filter, m)?)?;
    m.add_function(wrap_pyfunction!(hampel, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_correct, m)?)?;
    m.add_function(wrap_pyfunction!(response_features, m)?)?;
    m.add_function(wrap_pyfunction!(run_pipeline, m)?)?;
    Ok(())
}
