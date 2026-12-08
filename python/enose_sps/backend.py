"""Unified backend facade switching transparently between NumPy (Python) and PyO3 (Rust)."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple, Union

import numpy as np

from . import dsp


def has_rust_backend() -> bool:
    try:
        import enose_dsp  # noqa: F401
        return True
    except ImportError:
        return False


class PythonBackend:
    """Pure Python/NumPy DSP backend."""

    name = "python"

    def convolve(self, x, h, mode="full"):
        return dsp.convolve(x, h, mode=mode)

    def moving_average_kernel(self, M):
        return dsp.moving_average_kernel(M)

    def gaussian_kernel(self, sigma, M=None):
        return dsp.gaussian_kernel(sigma, M=M)

    def savgol_coeffs(self, w, p, d=0, dt=1.0):
        return dsp.savgol_coeffs(w, p, d=d, dt=dt)

    def savgol_filter(self, x, w, p, d=0, dt=1.0):
        return dsp.savgol_filter(x, w, p, d=d, dt=dt)

    def xcorr(self, x, y):
        return dsp.xcorr(x, y)

    def dft(self, x):
        return dsp.dft(x)

    def fft(self, x, nfft=None):
        return dsp.fft(x, nfft=nfft)

    def ifft(self, X):
        return dsp.ifft(X)

    def goertzel(self, x, k):
        return dsp.goertzel(x, k)

    def window(self, name, N):
        return dsp.window(name, N)

    def magnitude_spectrum(self, x, fs=1.0, win="hann", nfft=None):
        return dsp.magnitude_spectrum(x, fs=fs, win=win, nfft=nfft)

    def welch(self, x, fs=1.0, nperseg=256, noverlap=None, win="hann"):
        return dsp.welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap, win=win)

    def fir_design(self, numtaps, cutoff, fs=1.0, kind="lowpass", win="hamming"):
        return dsp.fir_design(numtaps, cutoff, fs=fs, kind=kind, win=win)

    def butter(self, order, cutoff, fs=1.0, kind="lowpass"):
        return dsp.butter(order, cutoff, fs=fs, kind=kind)

    def lfilter(self, b, a, x, zi=None):
        return dsp.lfilter(b, a, x, zi=zi)

    def lfilter_zi(self, b, a):
        return dsp.lfilter_zi(b, a)

    def filtfilt(self, b, a, x):
        return dsp.filtfilt(b, a, x)

    def freqz(self, b, a, n=512, fs=1.0):
        return dsp.freqz(b, a, n=n, fs=fs)

    def median_filter(self, x, k):
        return dsp.median_filter(x, k)

    def hampel(self, x, k=7, nsigma=3.0):
        return dsp.hampel(x, k=k, nsigma=nsigma)

    def baseline_correct(self, x, n_base=10, mode="none"):
        return dsp.baseline_correct(x, n_base=n_base, mode=mode)

    def response_features(self, x, dt=1.0):
        return dsp.response_features(x, dt=dt)


class RustBackend:
    """Compiled Rust DSP backend via PyO3 (`enose_dsp` module)."""

    name = "rust"

    def __init__(self) -> None:
        try:
            import enose_dsp
        except ImportError as exc:
            raise RuntimeError(
                "Modul Rust 'enose_dsp' belum terpasang. Bangun dengan:\n"
                "  cd rust/enose-dsp && maturin build --release -F python\n"
                "  pip install ../target/wheels/enose_dsp-*.whl"
            ) from exc
        self._rs = enose_dsp

    @staticmethod
    def _to_list(x: Sequence[float]) -> list[float]:
        return np.asarray(x, dtype=np.float64).ravel().tolist()

    def convolve(self, x, h, mode="full"):
        return np.asarray(self._rs.convolve(self._to_list(x), self._to_list(h), mode), dtype=np.float64)

    def moving_average_kernel(self, M):
        return np.asarray(self._rs.moving_average_kernel(int(M)), dtype=np.float64)

    def gaussian_kernel(self, sigma, M=None):
        return np.asarray(self._rs.gaussian_kernel(float(sigma), M), dtype=np.float64)

    def savgol_coeffs(self, w, p, d=0, dt=1.0):
        return np.asarray(self._rs.savgol_coeffs(int(w), int(p), int(d), float(dt)), dtype=np.float64)

    def savgol_filter(self, x, w, p, d=0, dt=1.0):
        return np.asarray(
            self._rs.savgol_filter(self._to_list(x), int(w), int(p), int(d), float(dt)),
            dtype=np.float64,
        )

    def xcorr(self, x, y):
        lags, r = self._rs.xcorr(self._to_list(x), self._to_list(y))
        return np.asarray(lags, dtype=np.int64), np.asarray(r, dtype=np.float64)

    def dft(self, x):
        re, im = self._rs.dft(self._to_list(x))
        return np.asarray(re, dtype=np.float64) + 1j * np.asarray(im, dtype=np.float64)

    def fft(self, x, nfft=None):
        re, im = self._rs.fft(self._to_list(x), nfft)
        return np.asarray(re, dtype=np.float64) + 1j * np.asarray(im, dtype=np.float64)

    def ifft(self, X):
        X_arr = np.asarray(X, dtype=np.complex128).ravel()
        re, im = self._rs.ifft(X_arr.real.tolist(), X_arr.imag.tolist())
        return np.asarray(re, dtype=np.float64) + 1j * np.asarray(im, dtype=np.float64)

    def goertzel(self, x, k):
        re, im = self._rs.goertzel(self._to_list(x), float(k))
        return complex(re, im)

    def window(self, name, N):
        return np.asarray(self._rs.window(name, int(N)), dtype=np.float64)

    def magnitude_spectrum(self, x, fs=1.0, win="hann", nfft=None):
        freqs, mag = self._rs.magnitude_spectrum(self._to_list(x), float(fs), win, nfft)
        return np.asarray(freqs, dtype=np.float64), np.asarray(mag, dtype=np.float64)

    def welch(self, x, fs=1.0, nperseg=256, noverlap=None, win="hann"):
        freqs, psd = self._rs.welch(self._to_list(x), float(fs), int(nperseg), noverlap, win)
        return np.asarray(freqs, dtype=np.float64), np.asarray(psd, dtype=np.float64)

    def fir_design(self, numtaps, cutoff, fs=1.0, kind="lowpass", win="hamming"):
        if isinstance(cutoff, (list, tuple, np.ndarray)):
            cut_list = [float(c) for c in cutoff]
        else:
            cut_list = [float(cutoff)]
        return np.asarray(
            self._rs.fir_design(int(numtaps), cut_list, float(fs), kind, win),
            dtype=np.float64,
        )

    def butter(self, order, cutoff, fs=1.0, kind="lowpass"):
        b, a = self._rs.butter(int(order), float(cutoff), float(fs), kind)
        return np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)

    def lfilter(self, b, a, x, zi=None):
        if zi is None:
            y = self._rs.lfilter(self._to_list(b), self._to_list(a), self._to_list(x))
            return np.asarray(y, dtype=np.float64)
        y, zf = self._rs.lfilter_state(
            self._to_list(b), self._to_list(a), self._to_list(x), self._to_list(zi)
        )
        return np.asarray(y, dtype=np.float64), np.asarray(zf, dtype=np.float64)

    def lfilter_zi(self, b, a):
        return np.asarray(self._rs.lfilter_zi(self._to_list(b), self._to_list(a)), dtype=np.float64)

    def filtfilt(self, b, a, x):
        return np.asarray(
            self._rs.filtfilt(self._to_list(b), self._to_list(a), self._to_list(x)),
            dtype=np.float64,
        )

    def freqz(self, b, a, n=512, fs=1.0):
        freqs, re, im = self._rs.freqz(self._to_list(b), self._to_list(a), int(n), float(fs))
        return (
            np.asarray(freqs, dtype=np.float64),
            np.asarray(re, dtype=np.float64) + 1j * np.asarray(im, dtype=np.float64),
        )

    def median_filter(self, x, k):
        return np.asarray(self._rs.median_filter(self._to_list(x), int(k)), dtype=np.float64)

    def hampel(self, x, k=7, nsigma=3.0):
        return np.asarray(self._rs.hampel(self._to_list(x), int(k), float(nsigma)), dtype=np.float64)

    def baseline_correct(self, x, n_base=10, mode="none"):
        return np.asarray(self._rs.baseline_correct(self._to_list(x), int(n_base), mode), dtype=np.float64)

    def response_features(self, x, dt=1.0):
        return dict(self._rs.response_features(self._to_list(x), float(dt)))

    def run_pipeline(
        self,
        x,
        fs,
        baseline="none",
        n_base=10,
        filt="none",
        size=21,
        cutoff=0.1,
        order=4,
        sigma=3.0,
        zero_phase=True,
        spec_window="hann",
    ):
        return self._rs.run_pipeline(
            self._to_list(x),
            float(fs),
            baseline,
            int(n_base),
            filt,
            int(size),
            float(cutoff),
            int(order),
            float(sigma),
            bool(zero_phase),
            spec_window,
        )


def get_backend(name: str = "python") -> Union[PythonBackend, RustBackend]:
    """Return a DSP backend instance ('python' or 'rust')."""
    key = name.strip().lower()
    if key in ("python", "numpy", "python (numpy)"):
        return PythonBackend()
    if key in ("rust", "pyo3", "rust (pyo3)", "rust via pyo3"):
        return RustBackend()
    raise ValueError(f"Unknown backend: {name!r}")
