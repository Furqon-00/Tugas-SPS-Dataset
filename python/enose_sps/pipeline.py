"""End-to-end e-nose signal processing pipeline shared by CLI, GUI, and tests."""

from __future__ import annotations

import time
from typing import Any, Dict, Sequence

import numpy as np

from . import dsp
from .backend import RustBackend, get_backend


SUPPORTED_FILTERS = (
    "none",
    "moving_average",
    "gaussian",
    "savgol",
    "fir_lowpass",
    "fir_highpass",
    "fir_bandpass",
    "fir_bandstop",
    "butter_lowpass",
    "butter_highpass",
    "median",
    "hampel",
)


def _to_db(mag: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(mag, floor))


def _apply_linear_filter(
    raw: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
    zero_phase: bool,
) -> np.ndarray:
    if zero_phase and len(raw) > 3 * max(len(b), len(a)):
        return dsp.filtfilt(b, a, raw)
    return dsp.lfilter(b, a, raw)


def run(
    x: Sequence[float],
    fs: float = 1.0,
    baseline: str = "none",
    n_base: int = 10,
    filt: str = "none",
    size: int = 21,
    cutoff: float = 0.1,
    order: int = 4,
    sigma: float = 3.0,
    zero_phase: bool = True,
    spec_window: str = "hann",
    backend: str = "python",
    cutoff2: float = 0.45,
) -> Dict[str, Any]:
    """Run baseline -> filter -> spectrum -> frequency response -> features."""
    t0 = time.perf_counter()
    eng = get_backend(backend)
    fkey = filt.strip().lower()
    if isinstance(eng, RustBackend) and fkey not in ("fir_bandpass", "fir_bandstop"):
        out = eng.run_pipeline(
            x, fs, baseline, n_base, filt, size, cutoff, order, sigma, zero_phase, spec_window
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        b_arr = np.asarray(out["b"], dtype=np.float64)
        a_arr = np.asarray(out["a"], dtype=np.float64)
        _, gd = dsp.group_delay(b_arr, a_arr, n=256, fs=float(fs) if fs > 0 else 1.0)
        if zero_phase and fkey in (
            "moving_average",
            "gaussian",
            "fir_lowpass",
            "fir_highpass",
            "butter_lowpass",
            "butter_highpass",
        ):
            gd = np.where(np.isfinite(gd), 0.0, np.nan)
        return {
            "raw": np.asarray(out["raw"], dtype=np.float64),
            "filtered": np.asarray(out["filtered"], dtype=np.float64),
            "spec_f": np.asarray(out["spec_f"], dtype=np.float64),
            "spec_raw_db": np.asarray(out["spec_raw_db"], dtype=np.float64),
            "spec_filt_db": np.asarray(out["spec_filt_db"], dtype=np.float64),
            "resp_f": np.asarray(out["resp_f"], dtype=np.float64),
            "resp_db": np.asarray(out["resp_db"], dtype=np.float64),
            "resp_gd": gd,
            "b": b_arr,
            "a": a_arr,
            "features": dict(out["features"]),
            "snr_db": float(out["snr_db"]),
            "compute_ms": elapsed_ms,
        }

    x_arr = np.asarray(x, dtype=np.float64).ravel()
    fs_eff = float(fs) if fs > 0.0 else 1.0
    dt = 1.0 / fs_eff
    raw = dsp.baseline_correct(x_arr, n_base=int(n_base), mode=baseline)

    k_odd = max(3, int(size) | 1)
    cut_norm = min(max(float(cutoff), 1e-4), 0.98)
    cut2_norm = min(max(float(cutoff2), cut_norm + 0.01), 0.995)
    fc_hz = cut_norm * (0.5 * fs_eff)
    fc2_hz = cut2_norm * (0.5 * fs_eff)
    ord_i = max(1, int(order))
    sig_f = max(0.1, float(sigma))

    b = np.array([1.0], dtype=np.float64)
    a = np.array([1.0], dtype=np.float64)

    if fkey == "none":
        filtered = raw.copy()
    elif fkey == "moving_average":
        m_len = max(1, int(size))
        b = dsp.moving_average_kernel(m_len)
        filtered = _apply_linear_filter(raw, b, a, zero_phase)
    elif fkey == "gaussian":
        b = dsp.gaussian_kernel(sig_f, M=k_odd)
        filtered = _apply_linear_filter(raw, b, a, zero_phase)
    elif fkey == "savgol":
        n_sig = len(raw)
        max_odd = n_sig if n_sig % 2 == 1 else max(1, n_sig - 1)
        k_sg = min(k_odd, max_odd)
        if k_sg % 2 == 0:
            k_sg = max(1, k_sg - 1)
        poly = min(ord_i, max(0, k_sg - 1))
        b = dsp.savgol_coeffs(k_sg, poly, d=0, dt=dt)
        filtered = dsp.savgol_filter(raw, k_sg, poly, d=0, dt=dt)
    elif fkey == "fir_lowpass":
        b = dsp.fir_design(k_odd, fc_hz, fs=fs_eff, kind="lowpass", win="hamming")
        filtered = _apply_linear_filter(raw, b, a, zero_phase)
    elif fkey == "fir_highpass":
        b = dsp.fir_design(k_odd, fc_hz, fs=fs_eff, kind="highpass", win="hamming")
        filtered = _apply_linear_filter(raw, b, a, zero_phase)
    elif fkey == "fir_bandpass":
        b = dsp.fir_design(k_odd, (fc_hz, fc2_hz), fs=fs_eff, kind="bandpass", win="hamming")
        filtered = _apply_linear_filter(raw, b, a, zero_phase)
    elif fkey == "fir_bandstop":
        b = dsp.fir_design(k_odd, (fc_hz, fc2_hz), fs=fs_eff, kind="bandstop", win="hamming")
        filtered = _apply_linear_filter(raw, b, a, zero_phase)
    elif fkey == "butter_lowpass":
        b, a = dsp.butter(ord_i, fc_hz, fs=fs_eff, kind="lowpass")
        filtered = _apply_linear_filter(raw, b, a, zero_phase)
    elif fkey == "butter_highpass":
        b, a = dsp.butter(ord_i, fc_hz, fs=fs_eff, kind="highpass")
        filtered = _apply_linear_filter(raw, b, a, zero_phase)
    elif fkey == "median":
        filtered = dsp.median_filter(raw, k_odd)
    elif fkey == "hampel":
        filtered = dsp.hampel(raw, k=k_odd, nsigma=sig_f)
    else:
        raise ValueError(f"Unsupported filter type: {filt!r}")

    spec_f, spec_raw_mag = dsp.magnitude_spectrum(raw, fs=fs_eff, win=spec_window)
    _, spec_filt_mag = dsp.magnitude_spectrum(filtered, fs=fs_eff, win=spec_window)
    spec_raw_db = _to_db(spec_raw_mag)
    spec_filt_db = _to_db(spec_filt_mag)

    resp_f, H = dsp.freqz(b, a, n=256, fs=fs_eff)
    _, resp_gd = dsp.group_delay(b, a, n=256, fs=fs_eff)
    H_mag = np.abs(H)
    if zero_phase and fkey in (
        "moving_average",
        "gaussian",
        "fir_lowpass",
        "fir_highpass",
        "fir_bandpass",
        "fir_bandstop",
        "butter_lowpass",
        "butter_highpass",
    ):
        H_mag = H_mag ** 2
        resp_gd = np.where(np.isfinite(resp_gd), 0.0, np.nan)
    resp_db = _to_db(H_mag)

    feats = dsp.response_features(filtered, dt=dt)

    diff = raw - filtered
    noise_pow = float(np.sum(diff ** 2))
    sig_pow = float(np.sum(filtered ** 2))
    if noise_pow > 1e-18 and sig_pow > 0.0:
        snr_db = 10.0 * float(np.log10(sig_pow / noise_pow))
    else:
        snr_db = float("inf") if noise_pow <= 1e-18 else 0.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "raw": raw,
        "filtered": filtered,
        "spec_f": spec_f,
        "spec_raw_db": spec_raw_db,
        "spec_filt_db": spec_filt_db,
        "resp_f": resp_f,
        "resp_db": resp_db,
        "resp_gd": resp_gd,
        "b": b,
        "a": a,
        "features": feats,
        "snr_db": snr_db,
        "compute_ms": elapsed_ms,
    }
