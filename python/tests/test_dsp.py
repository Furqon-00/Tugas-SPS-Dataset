"""Cross-verification test suite: NumPy vs SciPy, Rust (PyO3) vs Python, and full pipeline.

Matches Section 6.4 of Modul SPS Lanjut - Pengolahan Sinyal Electronic Nose.
Run from `sps-enose/python`:
    python -m pytest -q tests
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage, signal as spsig

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from enose_sps import analysis, backend, dsp, loaders, pipeline


# ---------------------------------------------------------------------------
# Deterministic test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def test_signal() -> np.ndarray:
    rng = np.random.default_rng(2026)
    t = np.arange(256, dtype=np.float64)
    # Realistic e-nose pulse + drift + broadband noise + impulsive spikes
    pulse = 120.0 * np.exp(-0.5 * ((t - 80.0) / 18.0) ** 2)
    drift = 0.05 * t + 10.0 * np.sin(2.0 * np.pi * t / 256.0)
    noise = rng.normal(0.0, 1.8, size=len(t))
    sig = 200.0 + pulse + drift + noise
    sig[40] -= 95.0
    sig[150] += 110.0
    return sig


@pytest.fixture(scope="module")
def rust_backend():
    if not backend.has_rust_backend():
        pytest.skip("enose_dsp Rust PyO3 extension not installed yet")
    return backend.get_backend("rust")


# ---------------------------------------------------------------------------
# Part 1: Python/NumPy implementation vs SciPy / NumPy reference
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_convolve_vs_numpy(test_signal, mode):
    h = np.array([0.1, 0.25, 0.3, 0.25, 0.1])
    got = dsp.convolve(test_signal, h, mode=mode)
    ref = np.convolve(test_signal, h, mode=mode)
    assert np.allclose(got, ref, rtol=1e-10, atol=1e-10)


def test_dft_vs_numpy(test_signal):
    x = test_signal[:97]
    got = dsp.dft(x)
    ref = np.fft.fft(x)
    assert np.allclose(got, ref, rtol=1e-10, atol=1e-9)


def test_fft_exact_pow2_vs_numpy(test_signal):
    got = dsp.fft(test_signal)
    ref = np.fft.fft(test_signal)
    assert np.allclose(got, ref, rtol=1e-10, atol=1e-9)


def test_fft_zero_padded_vs_numpy(test_signal):
    x = test_signal[:60]
    got = dsp.fft(x, nfft=512)
    ref = np.fft.fft(x, n=512)
    assert np.allclose(got, ref, rtol=1e-10, atol=1e-9)


def test_ifft_roundtrip(test_signal):
    X = dsp.fft(test_signal)
    rec = dsp.ifft(X)
    assert np.allclose(rec.real, test_signal, rtol=1e-10, atol=1e-9)
    assert np.allclose(rec.imag, 0.0, atol=1e-9)


def test_goertzel_vs_dft(test_signal):
    x = test_signal[:120]
    X = np.fft.fft(x)
    for k in (0, 3, 17, 59):
        got = dsp.goertzel(x, k)
        assert np.isclose(got, X[k], rtol=1e-9, atol=1e-8)


@pytest.mark.parametrize("name", ["rect", "hann", "hamming", "blackman"])
def test_windows_vs_scipy(name):
    n = 64
    got = dsp.window(name, n)
    scipy_name = "boxcar" if name == "rect" else name
    ref = spsig.get_window(scipy_name, n, fftbins=False)
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "kind,cutoff",
    [
        ("lowpass", 0.15),
        ("highpass", 0.2),
        ("bandpass", (0.1, 0.3)),
        ("bandstop", (0.12, 0.28)),
    ],
)
def test_fir_design_vs_scipy(kind, cutoff):
    numtaps = 41
    fs = 1.0
    got = dsp.fir_design(numtaps, cutoff, fs=fs, kind=kind, win="hamming")
    ref = spsig.firwin(numtaps, cutoff, fs=fs, pass_zero=kind, window="hamming")
    assert np.allclose(got, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("order", [1, 2, 4, 5])
@pytest.mark.parametrize("kind", ["lowpass", "highpass"])
def test_butter_vs_scipy(order, kind):
    fs = 2.0
    fc = 0.25
    b_got, a_got = dsp.butter(order, fc, fs=fs, kind=kind)
    btype = "low" if kind == "lowpass" else "high"
    b_ref, a_ref = spsig.butter(order, fc, btype=btype, fs=fs)
    assert np.allclose(b_got, b_ref, rtol=1e-10, atol=1e-12)
    assert np.allclose(a_got, a_ref, rtol=1e-10, atol=1e-12)


def test_lfilter_and_zi_vs_scipy(test_signal):
    b, a = dsp.butter(4, 0.12, fs=1.0, kind="lowpass")
    zi_got = dsp.lfilter_zi(b, a)
    zi_ref = spsig.lfilter_zi(b, a)
    assert np.allclose(zi_got, zi_ref, rtol=1e-10, atol=1e-10)

    y_got = dsp.lfilter(b, a, test_signal)
    y_ref = spsig.lfilter(b, a, test_signal)
    assert np.allclose(y_got, y_ref, rtol=1e-10, atol=1e-10)

    y_zi_got, zf_got = dsp.lfilter(b, a, test_signal, zi=zi_got * test_signal[0])
    y_zi_ref, zf_ref = spsig.lfilter(b, a, test_signal, zi=zi_ref * test_signal[0])
    assert np.allclose(y_zi_got, y_zi_ref, rtol=1e-10, atol=1e-10)
    assert np.allclose(zf_got, zf_ref, rtol=1e-10, atol=1e-10)


def test_filtfilt_vs_scipy(test_signal):
    b, a = dsp.butter(4, 0.1, fs=1.0, kind="lowpass")
    y_got = dsp.filtfilt(b, a, test_signal)
    y_ref = spsig.filtfilt(b, a, test_signal)
    assert np.allclose(y_got, y_ref, rtol=1e-5, atol=1e-8)


def test_savgol_vs_scipy(test_signal):
    c_got = dsp.savgol_coeffs(11, 2, d=0, dt=1.0)
    c_ref = spsig.savgol_coeffs(11, 2, deriv=0, delta=1.0, use="conv")
    assert np.allclose(c_got, c_ref, rtol=1e-10, atol=1e-10)

    c1_got = dsp.savgol_coeffs(9, 2, d=1, dt=2.0)
    c1_ref = spsig.savgol_coeffs(9, 2, deriv=1, delta=2.0, use="conv")
    assert np.allclose(c1_got, c1_ref, rtol=1e-10, atol=1e-10)

    y_got = dsp.savgol_filter(test_signal, 11, 2, d=0, dt=1.0)
    y_ref = spsig.savgol_filter(test_signal, 11, 2, deriv=0, delta=1.0)
    # Interior samples match exactly regardless of edge extension convention
    assert np.allclose(y_got[5:-5], y_ref[5:-5], rtol=1e-10, atol=1e-10)


def test_median_filter_vs_scipy(test_signal):
    got = dsp.median_filter(test_signal, 7)
    ref = ndimage.median_filter(test_signal, size=7, mode="nearest")
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_welch_vs_scipy(test_signal):
    fs = 2.0
    nperseg = 64
    noverlap = 32
    f_got, p_got = dsp.welch(test_signal, fs=fs, nperseg=nperseg, noverlap=noverlap, win="hann")
    w = dsp.window("hann", nperseg)
    f_ref, p_ref = spsig.welch(
        test_signal, fs=fs, window=w, nperseg=nperseg, noverlap=noverlap, detrend="constant"
    )
    assert np.allclose(f_got, f_ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(p_got, p_ref, rtol=1e-9, atol=1e-10)


def test_freqz_vs_scipy():
    b, a = dsp.butter(3, 0.2, fs=1.0, kind="lowpass")
    f_got, H_got = dsp.freqz(b, a, n=128, fs=1.0)
    f_ref, H_ref = spsig.freqz(b, a, worN=128, fs=1.0)
    assert np.allclose(f_got, f_ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(H_got, H_ref, rtol=1e-10, atol=1e-10)


def test_unified_csv_roundtrip(tmp_path, test_signal):
    rec = loaders.Recording(
        dataset="synthetic",
        name="unit_test_01",
        time=np.arange(len(test_signal), dtype=np.float64) * 2.0,
        X=np.column_stack([test_signal, test_signal * 0.5]),
        channels=["MQ2", "MQ135"],
        fs=0.5,
        label="S050",
    )
    fp = loaders.save_unified_csv(rec, tmp_path / "sample.csv")
    loaded = loaders.load_unified_csv(fp)
    assert loaded.dataset == "synthetic"
    assert loaded.name == "unit_test_01"
    assert loaded.label == "S050"
    assert np.isclose(loaded.fs, 0.5)
    assert loaded.channels == ["MQ2", "MQ135"]
    assert np.allclose(loaded.time, rec.time)
    assert np.allclose(loaded.X, rec.X)


# ---------------------------------------------------------------------------
# Part 2: Rust (PyO3) vs Python/NumPy cross-verification (Section 6.4)
# ---------------------------------------------------------------------------

def test_rust_convolve_xcorr_kernels(test_signal, rust_backend):
    h = dsp.gaussian_kernel(2.5)
    assert np.allclose(rust_backend.gaussian_kernel(2.5), h, rtol=1e-12, atol=1e-12)
    assert np.allclose(rust_backend.moving_average_kernel(15), dsp.moving_average_kernel(15))
    for mode in ("full", "same", "valid"):
        assert np.allclose(
            rust_backend.convolve(test_signal, h, mode=mode),
            dsp.convolve(test_signal, h, mode=mode),
            rtol=1e-10,
            atol=1e-10,
        )
    lags_py, r_py = dsp.xcorr(test_signal[:80], test_signal[20:60])
    lags_rs, r_rs = rust_backend.xcorr(test_signal[:80], test_signal[20:60])
    assert np.array_equal(lags_py, lags_rs)
    assert np.allclose(r_py, r_rs, rtol=1e-10, atol=1e-10)


def test_rust_savgol_and_derivative(test_signal, rust_backend):
    for d in (0, 1, 2):
        assert np.allclose(
            rust_backend.savgol_coeffs(11, 3, d=d, dt=2.0),
            dsp.savgol_coeffs(11, 3, d=d, dt=2.0),
            rtol=1e-10,
            atol=1e-10,
        )
        assert np.allclose(
            rust_backend.savgol_filter(test_signal, 11, 3, d=d, dt=2.0),
            dsp.savgol_filter(test_signal, 11, 3, d=d, dt=2.0),
            rtol=1e-9,
            atol=1e-9,
        )


def test_rust_spectral_suite(test_signal, rust_backend):
    assert np.allclose(rust_backend.dft(test_signal[:64]), dsp.dft(test_signal[:64]), rtol=1e-9, atol=1e-9)
    X_py = dsp.fft(test_signal, nfft=512)
    X_rs = rust_backend.fft(test_signal, nfft=512)
    assert np.allclose(X_rs, X_py, rtol=1e-9, atol=1e-9)
    assert np.allclose(rust_backend.ifft(X_rs), dsp.ifft(X_py), rtol=1e-9, atol=1e-9)
    assert np.isclose(rust_backend.goertzel(test_signal, 9), dsp.goertzel(test_signal, 9), rtol=1e-9, atol=1e-8)

    f_py, m_py = dsp.magnitude_spectrum(test_signal, fs=1.0, win="hann")
    f_rs, m_rs = rust_backend.magnitude_spectrum(test_signal, fs=1.0, win="hann")
    assert np.allclose(f_rs, f_py)
    assert np.allclose(m_rs, m_py, rtol=1e-9, atol=1e-9)

    fw_py, pw_py = dsp.welch(test_signal, fs=1.0, nperseg=64, noverlap=32, win="hann")
    fw_rs, pw_rs = rust_backend.welch(test_signal, fs=1.0, nperseg=64, noverlap=32, win="hann")
    assert np.allclose(fw_rs, fw_py)
    assert np.allclose(pw_rs, pw_py, rtol=1e-9, atol=1e-9)


def test_rust_filters_and_nonlinear(test_signal, rust_backend):
    b_py, a_py = dsp.butter(4, 0.1, fs=1.0, kind="lowpass")
    b_rs, a_rs = rust_backend.butter(4, 0.1, fs=1.0, kind="lowpass")
    assert np.allclose(b_rs, b_py, rtol=1e-10, atol=1e-12)
    assert np.allclose(a_rs, a_py, rtol=1e-10, atol=1e-12)
    assert np.allclose(rust_backend.lfilter_zi(b_rs, a_rs), dsp.lfilter_zi(b_py, a_py), rtol=1e-10, atol=1e-10)
    assert np.allclose(rust_backend.lfilter(b_rs, a_rs, test_signal), dsp.lfilter(b_py, a_py, test_signal), rtol=1e-8, atol=1e-8)
    assert np.allclose(rust_backend.filtfilt(b_rs, a_rs, test_signal), dsp.filtfilt(b_py, a_py, test_signal), rtol=1e-5, atol=1e-8)

    assert np.allclose(rust_backend.median_filter(test_signal, 7), dsp.median_filter(test_signal, 7))
    assert np.allclose(rust_backend.hampel(test_signal, 9, 3.0), dsp.hampel(test_signal, 9, 3.0))

    for mode in ("none", "difference", "relative", "fractional"):
        assert np.allclose(
            rust_backend.baseline_correct(test_signal, 10, mode),
            dsp.baseline_correct(test_signal, 10, mode),
            rtol=1e-10,
            atol=1e-10,
        )


# ---------------------------------------------------------------------------
# Part 3: Full pipeline parity across all filters (Python vs Rust)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("filt", pipeline.SUPPORTED_FILTERS)
@pytest.mark.parametrize("zero_phase", [True, False])
def test_pipeline_python_and_rust_parity(test_signal, filt, zero_phase):
    out_py = pipeline.run(
        test_signal,
        fs=1.0,
        baseline="difference",
        n_base=10,
        filt=filt,
        size=15,
        cutoff=0.2,
        order=3,
        sigma=2.5,
        zero_phase=zero_phase,
        spec_window="hann",
        backend="python",
    )
    assert len(out_py["filtered"]) == len(test_signal)
    assert len(out_py["features"]) == 9

    if backend.has_rust_backend():
        out_rs = pipeline.run(
            test_signal,
            fs=1.0,
            baseline="difference",
            n_base=10,
            filt=filt,
            size=15,
            cutoff=0.2,
            order=3,
            sigma=2.5,
            zero_phase=zero_phase,
            spec_window="hann",
            backend="rust",
        )
        assert np.allclose(out_rs["filtered"], out_py["filtered"], rtol=1e-5, atol=1e-8)
        assert np.allclose(out_rs["spec_filt_db"], out_py["spec_filt_db"], rtol=1e-5, atol=1e-5)
        # Compare filter magnitude response above -150 dB floor (Section 6.4)
        mask = (out_py["resp_db"] > -150.0) & (out_rs["resp_db"] > -150.0)
        assert np.allclose(out_rs["resp_db"][mask], out_py["resp_db"][mask], rtol=1e-5, atol=1e-5)
        for k, v_py in out_py["features"].items():
            assert np.isclose(out_rs["features"][k], v_py, rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------------------
# Part 4: Extended Dashboard Analytics (Group delay, Onset, Tau, Inspect, Bench)
# ---------------------------------------------------------------------------

def test_group_delay_linear_phase_fir():
    numtaps = 41
    h = dsp.fir_design(numtaps, 0.2, fs=1.0, kind="lowpass", win="hamming")
    freqs, gd = dsp.group_delay(h, [1.0], n=128, fs=1.0)
    passband = freqs < 0.12
    assert np.allclose(gd[passband], (numtaps - 1) / 2.0, atol=1e-6)


def test_onset_detection_and_first_order_compensation():
    t = np.arange(300, dtype=np.float64)
    # Two clean first-order exposure steps with tau = 6 s
    tau_true = 6.0
    c = np.zeros_like(t)
    c[40:120] = 100.0
    c[180:250] = 150.0
    k = np.arange(50, dtype=np.float64)
    h = np.exp(-k / tau_true)
    h /= np.sum(h)
    y = dsp.convolve(c, h, mode="full")[:len(t)]

    det = dsp.detect_onsets(y, fs=1.0, sg_window=9, sg_poly=2, mad_thresh=4.0, min_sep=30)
    assert len(det["onset_indices"]) >= 2

    tau_est = dsp.estimate_tau(y[:130], dt=1.0)
    assert 3.0 <= tau_est <= 12.0

    c_hat = dsp.compensate_first_order(y, tau=tau_true, dt=1.0, sg_window=9, sg_poly=2)
    # Compensated signal should reach 80% of step height faster than raw measured response
    t80_raw = int(np.nonzero(y[:120] >= 80.0)[0][0])
    t80_comp = int(np.nonzero(c_hat[:120] >= 80.0)[0][0])
    assert t80_comp < t80_raw


def test_inspect_recording_and_benchmark(test_signal):
    rec = loaders.Recording(
        dataset="calibration",
        name="diag_test",
        time=np.arange(len(test_signal), dtype=np.float64),
        X=np.column_stack([test_signal, np.where(np.arange(len(test_signal)) < 10, -5000.0, test_signal)]),
        channels=["G01", "G02"],
        fs=1.0,
        label="ammonia",
    )
    insp = analysis.inspect_recording(rec)
    assert insp["sat_count"] == 10
    assert insp["sat_pct"] > 1.0
    assert "Saturasi" in insp["report_text"]

    bench = analysis.run_benchmark(n=512, n_dft=128, repeats=1)
    assert len(bench["labels"]) == 7
    assert all(v > 0.0 for v in bench["py_ms"])


def test_short_signal_savgol_and_multicycle_tau():
    # Regression guard for short OB signals (N=15) when GUI size > N
    short_sig = np.linspace(0.1, 1.5, 15)
    out = pipeline.run(short_sig, fs=5.0, filt="savgol", size=61, order=4, zero_phase=True)
    assert len(out["filtered"]) == len(short_sig)
    assert np.all(np.isfinite(out["filtered"]))

    # Regression guard for periodic multi-cycle signals (like 31.7h polymer)
    t = np.arange(800, dtype=np.float64) * 30.0
    sig = np.zeros_like(t)
    for start in range(40, 760, 80):
        pulse = np.zeros_like(t)
        m = (np.arange(len(t)) >= start) & (np.arange(len(t)) < start + 35)
        k = np.arange(np.sum(m), dtype=np.float64)
        pulse[m] = (start / 40.0) * (1.0 - np.exp(-k * 30.0 / 180.0))
        sig += pulse
    tau_est = dsp.estimate_tau(sig, dt=30.0)
    assert 60.0 <= tau_est <= 600.0
