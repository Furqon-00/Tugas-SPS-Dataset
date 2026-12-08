"""Core digital signal processing algorithms implemented from first principles (NumPy).

Covers all algorithms in Modul SPS Lanjut - Pengolahan Sinyal Electronic Nose:
- Chapter 2: Convolution, smoothing kernels, Savitzky-Golay, cross-correlation
- Chapter 3: Direct DFT, radix-2 FFT/IFFT, Goertzel, windows, periodogram, Welch, STFT
- Chapter 4: FIR window design, Butterworth IIR (bilinear + prewarping), DF-II-T lfilter,
             lfilter_zi, zero-phase filtfilt, freqz, median & Hampel non-linear filters
- Chapter 5: Baseline correction and transient response feature extraction
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_1d_float(x: Sequence[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.ravel()
    return arr


def _odd_extend(x: np.ndarray, pad: int) -> np.ndarray:
    """Odd-symmetric signal extension: x[-k] = 2*x[0] - x[k] on both ends."""
    n = len(x)
    if pad <= 0:
        return x.copy()
    if n < 2:
        return np.pad(x, (pad, pad), mode="edge")
    if pad >= n:
        raise ValueError(f"pad ({pad}) must be smaller than signal length ({n})")
    left = 2.0 * x[0] - x[pad:0:-1]
    right = 2.0 * x[-1] - x[-2:-pad - 2:-1]
    return np.concatenate([left, x, right])


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


# ---------------------------------------------------------------------------
# Chapter 2: Convolution, Kernels, Savitzky-Golay, Cross-correlation
# ---------------------------------------------------------------------------

def convolve(x: Sequence[float], h: Sequence[float], mode: str = "full") -> np.ndarray:
    """Direct linear convolution via shift-and-add (Algorithm 1, Code 2.1)."""
    x = _as_1d_float(x)
    h = _as_1d_float(h)
    n, m = len(x), len(h)
    if n == 0 or m == 0:
        raise ValueError("Input signals to convolve must be non-empty")
    y = np.zeros(n + m - 1, dtype=np.float64)
    for k in range(m):
        y[k:k + n] += h[k] * x
    if mode == "full":
        return y
    if mode == "same":
        if n >= m:
            s = (m - 1) // 2
            return y[s:s + n]
        s = (n - 1) // 2
        return y[s:s + m]
    if mode == "valid":
        if n >= m:
            return y[m - 1:n]
        return y[n - 1:m]
    raise ValueError(f"Unknown convolution mode: {mode!r}")


def moving_average_kernel(M: int) -> np.ndarray:
    """Uniform moving-average impulse response of length M."""
    if M < 1:
        raise ValueError("Kernel length M must be >= 1")
    return np.full(int(M), 1.0 / M, dtype=np.float64)


def gaussian_kernel(sigma: float, M: int | None = None) -> np.ndarray:
    """Normalized Gaussian smoothing kernel."""
    if sigma <= 0.0:
        raise ValueError("sigma must be > 0")
    if M is None:
        radius = max(1, int(round(3.0 * sigma)))
        k = np.arange(-radius, radius + 1, dtype=np.float64)
    else:
        if M < 1:
            raise ValueError("Kernel length M must be >= 1")
        center = 0.5 * (M - 1)
        k = np.arange(M, dtype=np.float64) - center
    h = np.exp(-0.5 * (k / sigma) ** 2)
    return h / np.sum(h)


def savgol_coeffs(w: int, p: int, d: int = 0, dt: float = 1.0) -> np.ndarray:
    """Savitzky-Golay FIR coefficients in convolution order (Eq. 2.3-2.4)."""
    if w < 1 or w % 2 == 0:
        raise ValueError("Window length w must be a positive odd integer")
    if p < 0 or p >= w:
        raise ValueError("Polynomial order p must satisfy 0 <= p < w")
    if d < 0 or d > p:
        raise ValueError("Derivative order d must satisfy 0 <= d <= p")
    if dt <= 0.0:
        raise ValueError("dt must be > 0")

    m = w // 2
    k = np.arange(-m, m + 1, dtype=np.float64)
    # Vandermonde matrix A (w x (p+1)), A[i, j] = k[i]^j
    A = np.vander(k, N=p + 1, increasing=True)
    ata = A.T @ A
    e_d = np.zeros(p + 1, dtype=np.float64)
    e_d[d] = 1.0
    v = np.linalg.solve(ata, e_d)
    # Row d of A^+ = (A v)^T
    coeffs_dot = A @ v
    scale = math.factorial(d) / (dt ** d)
    # Reverse for convolution order: y[n] = sum h[k] x[n-k]
    return (coeffs_dot * scale)[::-1].copy()


def savgol_filter(
    x: Sequence[float],
    w: int,
    p: int,
    d: int = 0,
    dt: float = 1.0,
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing/differentiation with odd-symmetric edge extension."""
    x = _as_1d_float(x)
    n = len(x)
    if n == 0:
        return x.copy()
    # Clamp window length to odd integer <= n so short signals (e.g., OB N=15) never fail
    max_odd = n if n % 2 == 1 else max(1, n - 1)
    w_eff = min(int(w), max_odd)
    if w_eff % 2 == 0:
        w_eff = max(1, w_eff - 1)
    p_eff = min(int(p), max(0, w_eff - 1))
    if d > p_eff:
        if d == 1 and n >= 2:
            return central_diff(x, dt=dt)
        return np.zeros(n, dtype=np.float64)
    h = savgol_coeffs(w_eff, p_eff, d=d, dt=dt)
    half = w_eff // 2
    if half == 0:
        return x * h[0]
    x_ext = _odd_extend(x, half)
    return convolve(x_ext, h, mode="valid")


def xcorr(x: Sequence[float], y: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Normalized cross-correlation r_xy[l] = sum_n x[n+l] y[n] / (||x|| ||y||)."""
    x = _as_1d_float(x)
    y = _as_1d_float(y)
    if len(x) == 0 or len(y) == 0:
        raise ValueError("Inputs to xcorr must be non-empty")
    raw = convolve(x, y[::-1], mode="full")
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    r = raw / denom if denom > 0.0 else raw
    lags = np.arange(-(len(y) - 1), len(x), dtype=np.int64)
    return lags, r


# ---------------------------------------------------------------------------
# Chapter 3: DFT, Radix-2 FFT/IFFT, Goertzel, Windows, Periodogram, Welch, STFT
# ---------------------------------------------------------------------------

def dft(x: Sequence[complex]) -> np.ndarray:
    """Direct O(N^2) Discrete Fourier Transform (Eq. 3.1)."""
    x_arr = np.asarray(x, dtype=np.complex128).ravel()
    n = len(x_arr)
    if n == 0:
        return np.array([], dtype=np.complex128)
    idx = np.arange(n, dtype=np.int64)
    kn = (idx[:, None] * idx[None, :]) % n
    angle = -2.0 * np.pi * kn / n
    W = np.cos(angle) + 1j * np.sin(angle)
    return W @ x_arr


def _fft_radix2_inplace(a: np.ndarray, inverse: bool = False) -> np.ndarray:
    n = len(a)
    if n <= 1:
        return a
    bits = (n - 1).bit_length()
    for i in range(n):
        j = int(f"{i:0{bits}b}"[::-1], 2)
        if j > i:
            a[i], a[j] = a[j], a[i]

    sign = 1.0 if inverse else -1.0
    size = 2
    while size <= n:
        half = size // 2
        angle_step = sign * 2.0 * np.pi / size
        # Vectorized butterflies per stage for speed while keeping exact radix-2 structure
        k = np.arange(half, dtype=np.float64)
        w = np.cos(angle_step * k) + 1j * np.sin(angle_step * k)
        a_view = a.reshape(-1, size)
        top = a_view[:, :half].copy()
        bot = a_view[:, half:] * w[None, :]
        a_view[:, :half] = top + bot
        a_view[:, half:] = top - bot
        size *= 2

    if inverse:
        a /= n
    return a


def fft(x: Sequence[complex], nfft: int | None = None) -> np.ndarray:
    """Iterative radix-2 Cooley-Tukey FFT (Algorithm 2). Zero-pads to power of 2."""
    x_arr = np.asarray(x, dtype=np.complex128).ravel()
    if len(x_arr) == 0:
        return np.array([], dtype=np.complex128)
    if nfft is None:
        n = _next_pow2(len(x_arr))
    else:
        if nfft < 1:
            raise ValueError("nfft must be >= 1")
        n = _next_pow2(int(nfft))
    buf = np.zeros(n, dtype=np.complex128)
    m = min(len(x_arr), n)
    buf[:m] = x_arr[:m]
    return _fft_radix2_inplace(buf, inverse=False)


def ifft(X: Sequence[complex]) -> np.ndarray:
    """Inverse FFT (radix-2 for power-of-2 lengths, direct IDFT otherwise)."""
    X_arr = np.asarray(X, dtype=np.complex128).ravel()
    n = len(X_arr)
    if n == 0:
        return np.array([], dtype=np.complex128)
    if (n & (n - 1)) == 0:
        return _fft_radix2_inplace(X_arr.copy(), inverse=True)
    idx = np.arange(n, dtype=np.int64)
    kn = (idx[:, None] * idx[None, :]) % n
    angle = 2.0 * np.pi * kn / n
    W_inv = np.cos(angle) + 1j * np.sin(angle)
    return (W_inv @ X_arr) / n


def goertzel(x: Sequence[float], k: float) -> complex:
    """Single-bin DFT via second-order Goertzel recursion (Eq. 3.5)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n == 0:
        raise ValueError("Input signal to goertzel must be non-empty")
    omega = 2.0 * math.pi * float(k) / n
    cos_w = math.cos(omega)
    sin_w = math.sin(omega)
    coeff = 2.0 * cos_w
    s_prev = 0.0
    s_prev2 = 0.0
    for xi in x_arr:
        s = float(xi) + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    real = cos_w * s_prev - s_prev2
    imag = sin_w * s_prev
    return complex(real, imag)


def window(name: str, N: int) -> np.ndarray:
    """Symmetric analysis windows: rect, hann, hamming, blackman (Eq. 3.6-3.8)."""
    if N < 1:
        raise ValueError("Window length N must be >= 1")
    key = name.strip().lower()
    if key in ("rect", "rectangular", "boxcar", "none"):
        return np.ones(N, dtype=np.float64)
    if N == 1:
        return np.ones(1, dtype=np.float64)
    n = np.arange(N, dtype=np.float64)
    denom = float(N - 1)
    if key in ("hann", "hanning"):
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)
    if key == "hamming":
        return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / denom)
    if key == "blackman":
        return (
            0.42
            - 0.5 * np.cos(2.0 * np.pi * n / denom)
            + 0.08 * np.cos(4.0 * np.pi * n / denom)
        )
    raise ValueError(f"Unknown window name: {name!r}")


def _spectrum_exact(seg: np.ndarray, nfft: int) -> np.ndarray:
    if (nfft & (nfft - 1)) == 0:
        return fft(seg, nfft=nfft)
    buf = np.zeros(nfft, dtype=np.float64)
    m = min(len(seg), nfft)
    buf[:m] = seg[:m]
    return dft(buf)


def magnitude_spectrum(
    x: Sequence[float],
    fs: float = 1.0,
    win: str = "hann",
    nfft: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """One-sided windowed amplitude spectrum |X[k]| (mean removed before windowing)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    w = window(win, n)
    xw = (x_arr - np.mean(x_arr)) * w
    nf = _next_pow2(n) if nfft is None else _next_pow2(int(nfft))
    X = fft(xw, nfft=nf)
    k_max = nf // 2 + 1
    freqs = np.arange(k_max, dtype=np.float64) * (fs / nf)
    mag = np.abs(X[:k_max])
    return freqs, mag


def periodogram(
    x: Sequence[float],
    fs: float = 1.0,
    win: str = "hann",
    nfft: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """One-sided power spectral density estimate (Eq. 3.9)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n == 0:
        raise ValueError("Input signal must be non-empty")
    nf = n if nfft is None else int(nfft)
    w = window(win, n)
    xw = (x_arr - np.mean(x_arr)) * w
    X = _spectrum_exact(xw, nf)
    k_max = nf // 2 + 1
    scale = 1.0 / (fs * float(np.sum(w ** 2)))
    P = (np.abs(X[:k_max]) ** 2) * scale
    if nf % 2 == 0:
        if k_max > 2:
            P[1:-1] *= 2.0
    else:
        if k_max > 1:
            P[1:] *= 2.0
    freqs = np.arange(k_max, dtype=np.float64) * (fs / nf)
    return freqs, P


def welch(
    x: Sequence[float],
    fs: float = 1.0,
    nperseg: int = 256,
    noverlap: int | None = None,
    win: str = "hann",
) -> Tuple[np.ndarray, np.ndarray]:
    """Welch's averaged overlapped periodogram PSD estimator (Section 3.4)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n == 0:
        raise ValueError("Input signal must be non-empty")
    seg_len = min(int(nperseg), n)
    ov = seg_len // 2 if noverlap is None else int(noverlap)
    if ov < 0 or ov >= seg_len:
        raise ValueError("noverlap must satisfy 0 <= noverlap < nperseg")
    step = seg_len - ov
    w = window(win, seg_len)
    scale = 1.0 / (fs * float(np.sum(w ** 2)))
    k_max = seg_len // 2 + 1
    acc = np.zeros(k_max, dtype=np.float64)
    count = 0
    for start in range(0, n - seg_len + 1, step):
        seg = x_arr[start:start + seg_len]
        seg_w = (seg - np.mean(seg)) * w
        X = _spectrum_exact(seg_w, seg_len)
        acc += np.abs(X[:k_max]) ** 2
        count += 1
    P = (acc / max(count, 1)) * scale
    if seg_len % 2 == 0:
        if k_max > 2:
            P[1:-1] *= 2.0
    else:
        if k_max > 1:
            P[1:] *= 2.0
    freqs = np.arange(k_max, dtype=np.float64) * (fs / seg_len)
    return freqs, P


def stft(
    x: Sequence[float],
    fs: float = 1.0,
    win_len: int = 128,
    hop: int = 16,
    win: str = "hann",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-Time Fourier Transform (Eq. 3.10). Returns (times, freqs, S)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if win_len < 1 or hop < 1:
        raise ValueError("win_len and hop must be >= 1")
    if n < win_len:
        raise ValueError("Signal length must be >= win_len")
    w = window(win, win_len)
    k_max = win_len // 2 + 1
    starts = list(range(0, n - win_len + 1, hop))
    S = np.zeros((len(starts), k_max), dtype=np.complex128)
    for idx, start in enumerate(starts):
        seg = x_arr[start:start + win_len] * w
        X = _spectrum_exact(seg, win_len)
        S[idx, :] = X[:k_max]
    times = (np.asarray(starts, dtype=np.float64) + 0.5 * win_len) / fs
    freqs = np.arange(k_max, dtype=np.float64) * (fs / win_len)
    return times, freqs, S


# ---------------------------------------------------------------------------
# Chapter 4: Digital Filters (FIR Window, Butterworth IIR, DF-II-T, Non-linear)
# ---------------------------------------------------------------------------

def _ideal_lp(numtaps: int, fc: float, fs: float) -> np.ndarray:
    alpha = 0.5 * (numtaps - 1)
    n = np.arange(numtaps, dtype=np.float64) - alpha
    fc_norm = 2.0 * fc / fs
    return fc_norm * np.sinc(fc_norm * n)


def fir_design(
    numtaps: int,
    cutoff: Union[float, Sequence[float]],
    fs: float = 1.0,
    kind: str = "lowpass",
    win: str = "hamming",
) -> np.ndarray:
    """Windowed-sinc FIR filter design matching scipy.signal.firwin (Section 4.2)."""
    if numtaps < 1:
        raise ValueError("numtaps must be >= 1")
    if fs <= 0.0:
        raise ValueError("fs must be > 0")
    nyq = 0.5 * fs
    k = kind.strip().lower()
    alpha = 0.5 * (numtaps - 1)
    n = np.arange(numtaps, dtype=np.float64)

    if k in ("highpass", "bandstop") and numtaps % 2 == 0:
        raise ValueError(f"FIR {k} requires an odd number of taps (even order M)")

    delta = np.zeros(numtaps, dtype=np.float64)
    if numtaps % 2 == 1:
        delta[numtaps // 2] = 1.0

    if k == "lowpass":
        fc = float(cutoff)
        if not (0.0 < fc < nyq):
            raise ValueError(f"cutoff ({fc}) must lie in (0, fs/2={nyq})")
        hd = _ideal_lp(numtaps, fc, fs)
        scale_freq = 0.0
    elif k == "highpass":
        fc = float(cutoff)
        if not (0.0 < fc < nyq):
            raise ValueError(f"cutoff ({fc}) must lie in (0, fs/2={nyq})")
        hd = delta - _ideal_lp(numtaps, fc, fs)
        scale_freq = nyq
    elif k == "bandpass":
        f1, f2 = float(cutoff[0]), float(cutoff[1])
        if not (0.0 < f1 < f2 < nyq):
            raise ValueError(f"bandpass cutoffs ({f1}, {f2}) must satisfy 0 < f1 < f2 < fs/2")
        hd = _ideal_lp(numtaps, f2, fs) - _ideal_lp(numtaps, f1, fs)
        scale_freq = 0.5 * (f1 + f2)
    elif k == "bandstop":
        f1, f2 = float(cutoff[0]), float(cutoff[1])
        if not (0.0 < f1 < f2 < nyq):
            raise ValueError(f"bandstop cutoffs ({f1}, {f2}) must satisfy 0 < f1 < f2 < fs/2")
        hd = delta - (_ideal_lp(numtaps, f2, fs) - _ideal_lp(numtaps, f1, fs))
        scale_freq = 0.0
    else:
        raise ValueError(f"Unknown FIR filter kind: {kind!r}")

    h = hd * window(win, numtaps)
    c = np.cos(2.0 * np.pi * (scale_freq / fs) * (n - alpha))
    s = float(np.sum(h * c))
    return h / s


def _poly_from_roots(roots: Sequence[complex]) -> np.ndarray:
    p = np.array([1.0 + 0.0j], dtype=np.complex128)
    for r in roots:
        p = np.convolve(p, np.array([1.0 + 0.0j, -complex(r)], dtype=np.complex128))
    return p


def butter(
    order: int,
    cutoff: float,
    fs: float = 1.0,
    kind: str = "lowpass",
) -> Tuple[np.ndarray, np.ndarray]:
    """Butterworth IIR design via prewarped bilinear transform (Section 4.3, Code 4.1)."""
    if order < 1:
        raise ValueError("Butterworth order must be >= 1")
    if fs <= 0.0:
        raise ValueError("fs must be > 0")
    nyq = 0.5 * fs
    if not (0.0 < cutoff < nyq):
        raise ValueError(f"cutoff ({cutoff}) must lie in (0, fs/2={nyq})")

    wn = cutoff / nyq
    fs2 = 2.0
    wc = fs2 * math.tan(math.pi * wn / 2.0)

    proto = [
        complex(
            math.cos(math.pi * (2 * k + order - 1) / (2 * order)),
            math.sin(math.pi * (2 * k + order - 1) / (2 * order)),
        )
        for k in range(1, order + 1)
    ]

    k_norm = kind.strip().lower()
    if k_norm == "lowpass":
        p = [q * wc for q in proto]
        pd = [(fs2 + pp) / (fs2 - pp) for pp in p]
        zd = [-1.0 + 0.0j] * order
        den = 1.0 + 0.0j
        for pp in p:
            den *= (fs2 - pp)
        kd = (wc ** order) * (1.0 / den).real
    elif k_norm == "highpass":
        p = [wc / q for q in proto]
        pd = [(fs2 + pp) / (fs2 - pp) for pp in p]
        zd = [1.0 + 0.0j] * order
        den = 1.0 + 0.0j
        for pp in p:
            den *= (fs2 - pp)
        kd = (fs2 ** order) * (1.0 / den).real
    else:
        raise ValueError(f"Unknown Butterworth kind: {kind!r} (expected 'lowpass' or 'highpass')")

    b = _poly_from_roots(zd).real * kd
    a = _poly_from_roots(pd).real
    return b, a


def _normalize_ba(b: Sequence[float], a: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    b_arr = _as_1d_float(b)
    a_arr = _as_1d_float(a)
    if len(a_arr) == 0 or a_arr[0] == 0.0:
        raise ValueError("Denominator a[0] must be non-zero")
    a0 = a_arr[0]
    b_arr = b_arr / a0
    a_arr = a_arr / a0
    n = max(len(b_arr), len(a_arr))
    if len(b_arr) < n:
        b_arr = np.pad(b_arr, (0, n - len(b_arr)))
    if len(a_arr) < n:
        a_arr = np.pad(a_arr, (0, n - len(a_arr)))
    return b_arr, a_arr


def lfilter(
    b: Sequence[float],
    a: Sequence[float],
    x: Sequence[float],
    zi: Sequence[float] | None = None,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Direct Form II Transposed causal filter (Eq. 4.6-4.8, Code 4.2)."""
    b_arr, a_arr = _normalize_ba(b, a)
    x_arr = _as_1d_float(x)
    n = len(b_arr)
    if n == 1:
        y = b_arr[0] * x_arr
        if zi is not None:
            return y, np.array([], dtype=np.float64)
        return y

    if zi is None:
        z = np.zeros(n - 1, dtype=np.float64)
    else:
        z = _as_1d_float(zi).copy()
        if len(z) != n - 1:
            raise ValueError(f"zi length ({len(z)}) must equal max(len(b), len(a)) - 1 ({n - 1})")

    y = np.empty(len(x_arr), dtype=np.float64)
    b0 = float(b_arr[0])
    for i, xi in enumerate(x_arr):
        xf = float(xi)
        yi = b0 * xf + z[0]
        for k in range(1, n - 1):
            z[k - 1] = b_arr[k] * xf + z[k] - a_arr[k] * yi
        z[n - 2] = b_arr[n - 1] * xf - a_arr[n - 1] * yi
        y[i] = yi

    if zi is not None:
        return y, z
    return y


def lfilter_zi(b: Sequence[float], a: Sequence[float]) -> np.ndarray:
    """Steady-state DF-II-T initial conditions for unit step input (Section 4.5.1)."""
    b_arr, a_arr = _normalize_ba(b, a)
    n = len(b_arr)
    if n <= 1:
        return np.array([], dtype=np.float64)
    m = n - 1
    M = np.eye(m, dtype=np.float64)
    for i in range(m):
        M[i, 0] += a_arr[i + 1]
    for i in range(m - 1):
        M[i, i + 1] -= 1.0
    rhs = b_arr[1:] - a_arr[1:] * b_arr[0]
    return np.linalg.solve(M, rhs)


def filtfilt(b: Sequence[float], a: Sequence[float], x: Sequence[float]) -> np.ndarray:
    """Zero-phase forward-backward filter matching scipy.signal.filtfilt (Section 4.5.1)."""
    b_arr, a_arr = _normalize_ba(b, a)
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n == 0:
        return x_arr.copy()
    ntaps = max(len(b_arr), len(a_arr))
    if ntaps == 1:
        return (b_arr[0] ** 2) * x_arr
    edge = min(3 * ntaps, n - 1)
    if edge <= 0:
        return x_arr.copy()

    x_ext = _odd_extend(x_arr, edge)
    zi = lfilter_zi(b_arr, a_arr)
    y_fwd, _ = lfilter(b_arr, a_arr, x_ext, zi * x_ext[0])
    y_rev = y_fwd[::-1]
    y_bwd, _ = lfilter(b_arr, a_arr, y_rev, zi * y_rev[0])
    return y_bwd[::-1][edge:edge + n].copy()


def freqz(
    b: Sequence[float],
    a: Sequence[float],
    n: int = 512,
    fs: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Frequency response H(e^{jw}) evaluated at n points in [0, fs/2)."""
    b_arr = _as_1d_float(b)
    a_arr = _as_1d_float(a)
    w = np.linspace(0.0, np.pi, int(n), endpoint=False)
    kb = np.arange(len(b_arr), dtype=np.float64)
    ka = np.arange(len(a_arr), dtype=np.float64)
    num = np.exp(-1j * np.outer(w, kb)) @ b_arr
    den = np.exp(-1j * np.outer(w, ka)) @ a_arr
    H = num / den
    freqs = w * fs / (2.0 * np.pi)
    return freqs, H


def group_delay(
    b: Sequence[float],
    a: Sequence[float],
    n: int = 512,
    fs: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Group delay tau_g(w) = -d(angle H)/dw in samples (Section 4.5, Fig. 4.1)."""
    b_arr = _as_1d_float(b)
    a_arr = _as_1d_float(a)
    w = np.linspace(0.0, np.pi, int(n), endpoint=False)
    kb = np.arange(len(b_arr), dtype=np.float64)
    ka = np.arange(len(a_arr), dtype=np.float64)
    eb = np.exp(-1j * np.outer(w, kb))
    ea = np.exp(-1j * np.outer(w, ka))
    B = eb @ b_arr
    A = ea @ a_arr
    Bd = eb @ (kb * b_arr)
    Ad = ea @ (ka * a_arr)

    H_abs = np.abs(B / np.where(np.abs(A) > 1e-15, A, 1e-15))
    max_h = float(np.max(H_abs)) if len(H_abs) > 0 else 1.0
    gd = np.full(len(w), np.nan, dtype=np.float64)
    valid = (np.abs(B) > 1e-6 * max(1.0, float(np.max(np.abs(B))))) & (
        np.abs(A) > 1e-12
    ) & (H_abs > 1e-3 * max(max_h, 1e-12))
    if np.any(valid):
        gd[valid] = np.real(Bd[valid] / B[valid]) - np.real(Ad[valid] / A[valid])
    freqs = w * fs / (2.0 * np.pi)
    return freqs, gd


def central_diff(x: Sequence[float], dt: float = 1.0) -> np.ndarray:
    """Central difference derivative kernel h = [1, 0, -1] / (2*dt) (Section 2.4)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    d = np.empty(n, dtype=np.float64)
    d[0] = (x_arr[1] - x_arr[0]) / dt
    if n > 2:
        d[1:-1] = (x_arr[2:] - x_arr[:-2]) / (2.0 * dt)
    d[-1] = (x_arr[-1] - x_arr[-2]) / dt
    return d


def detect_onsets(
    x: Sequence[float],
    fs: float = 1.0,
    sg_window: int = 9,
    sg_poly: int = 2,
    mad_thresh: float = 4.0,
    min_sep: int = 15,
) -> Dict[str, object]:
    """Detect exposure onsets via Savitzky-Golay derivative + k*MAD threshold (Fig. 2.2)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    dt = 1.0 / (fs if fs > 0.0 else 1.0)
    w = max(3, int(sg_window) | 1)
    if w >= n:
        w = max(3, (n - 1) | 1) if n >= 4 else 1
    p = min(max(1, int(sg_poly)), max(1, w - 1))

    cd = central_diff(x_arr, dt=dt)
    if w >= 3 and n >= w:
        sg_d = savgol_filter(x_arr, w, p, d=1, dt=dt)
    else:
        sg_d = cd.copy()

    med = float(np.median(sg_d))
    mad = float(np.median(np.abs(sg_d - med)))
    sigma_rob = 1.4826 * mad
    thresh = float(mad_thresh) * sigma_rob

    onsets: list[int] = []
    if thresh > 0.0:
        above = np.nonzero(sg_d > (med + thresh))[0]
        last = -min_sep - 1
        for idx in above:
            ii = int(idx)
            if ii - last >= min_sep:
                # Shift back to nearest local minimum within small lookback window
                lo = max(0, ii - min(12, max(2, min_sep // 2)))
                local_min = lo + int(np.argmin(x_arr[lo:ii + 1]))
                if not onsets or (local_min - onsets[-1]) >= min_sep // 2:
                    onsets.append(local_min)
                    last = ii

    return {
        "central_diff": cd,
        "sg_diff": sg_d,
        "threshold": med + thresh,
        "mad": mad,
        "onset_indices": np.asarray(onsets, dtype=np.int64),
    }


def estimate_tau(x: Sequence[float], dt: float = 1.0) -> float:
    """Estimate first-order sensor time constant tau from local 63.2% rise time (Section 2.6)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n < 5:
        return dt
    base = float(np.median(x_arr[:max(1, min(15, n // 10))]))
    y = x_arr - base
    abs_y = np.abs(y)
    idx_peak = int(np.argmax(abs_y))
    peak = float(abs_y[idx_peak])
    if peak <= 1e-12 or idx_peak == 0:
        return dt

    # Walk backward from idx_peak to locate the trough of THIS pulse (not an earlier cycle)
    tol = 0.02 * peak
    i_base = idx_peak
    best_val = float(abs_y[idx_peak])
    stagnant = 0
    max_walk = min(idx_peak, max(15, min(120, n // 2)))
    for step in range(1, max_walk + 1):
        v = float(abs_y[idx_peak - step])
        if v <= best_val + tol:
            if v < best_val:
                best_val = v
                i_base = idx_peak - step
                stagnant = 0
            else:
                stagnant += 1
        else:
            stagnant += 1
        if stagnant >= 6 and (peak - best_val) > 0.15 * peak:
            break
    base_val = float(abs_y[i_base])
    amp = peak - base_val
    if amp <= 1e-12:
        return dt

    rise_seg = abs_y[i_base:idx_peak + 1] - base_val
    i_start_arr = np.nonzero(rise_seg >= 0.05 * amp)[0]
    i_63_arr = np.nonzero(rise_seg >= 0.632 * amp)[0]
    i0 = int(i_start_arr[0]) if len(i_start_arr) > 0 else 0
    i63 = int(i_63_arr[0]) if len(i_63_arr) > 0 else len(rise_seg) - 1
    return max(dt, float(max(1, i63 - i0)) * dt)


def compensate_first_order(
    x: Sequence[float],
    tau: float,
    dt: float = 1.0,
    sg_window: int = 9,
    sg_poly: int = 2,
) -> np.ndarray:
    """Inverse first-order dynamic compensation c_hat = y + tau * dy/dt (Eq. 2.5)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    w = max(3, int(sg_window) | 1)
    if n < w:
        dy = central_diff(x_arr, dt=dt)
    else:
        p = min(max(1, int(sg_poly)), w - 1)
        dy = savgol_filter(x_arr, w, p, d=1, dt=dt)
    return x_arr + float(tau) * dy


def median_filter(x: Sequence[float], k: int) -> np.ndarray:
    """1D sliding median filter with edge clamping (Section 4.6)."""
    if k < 1 or k % 2 == 0:
        raise ValueError("Median window k must be a positive odd integer")
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n == 0 or k == 1:
        return x_arr.copy()
    half = k // 2
    y = np.empty(n, dtype=np.float64)
    for i in range(n):
        buf = [x_arr[min(max(i + j, 0), n - 1)] for j in range(-half, half + 1)]
        buf.sort()
        y[i] = buf[half]
    return y


def hampel(x: Sequence[float], k: int = 7, nsigma: float = 3.0) -> np.ndarray:
    """Hampel outlier-rejection filter using local median and 1.4826*MAD (Eq. 4.9)."""
    if k < 1 or k % 2 == 0:
        raise ValueError("Hampel window k must be a positive odd integer")
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n == 0 or k == 1:
        return x_arr.copy()
    half = k // 2
    y = x_arr.copy()
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        win_slice = np.sort(x_arr[lo:hi])
        m = len(win_slice)
        med = win_slice[m // 2] if m % 2 == 1 else 0.5 * (win_slice[m // 2 - 1] + win_slice[m // 2])
        abs_dev = np.sort(np.abs(win_slice - med))
        mad = abs_dev[m // 2] if m % 2 == 1 else 0.5 * (abs_dev[m // 2 - 1] + abs_dev[m // 2])
        thresh = nsigma * 1.4826 * mad
        if abs(x_arr[i] - med) > thresh:
            y[i] = med
    return y


# ---------------------------------------------------------------------------
# Chapter 5: E-Nose Baseline Correction & Response Features
# ---------------------------------------------------------------------------

def baseline_correct(
    x: Sequence[float],
    n_base: int = 10,
    mode: str = "none",
) -> np.ndarray:
    """Baseline manipulation: none, difference, relative, fractional (Section 1.2 & App. B)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n == 0:
        return x_arr.copy()
    key = mode.strip().lower()
    if key == "none":
        return x_arr.copy()
    nb = max(1, min(int(n_base), n))
    y0 = float(np.mean(x_arr[:nb]))
    if key == "difference":
        return x_arr - y0
    if key == "relative":
        return x_arr / y0 if abs(y0) > 1e-12 else x_arr.copy()
    if key == "fractional":
        return (x_arr - y0) / y0 if abs(y0) > 1e-12 else x_arr - y0
    raise ValueError(f"Unknown baseline mode: {mode!r}")


def response_features(x: Sequence[float], dt: float = 1.0) -> Dict[str, float]:
    """Extract the nine standard transient e-nose features (Section 5.1, Fig. 6.2)."""
    x_arr = _as_1d_float(x)
    n = len(x_arr)
    if n == 0:
        return {
            "peak": 0.0,
            "t_peak": 0.0,
            "steady_state": 0.0,
            "area": 0.0,
            "max_slope": 0.0,
            "min_slope": 0.0,
            "rise_time_10_90": 0.0,
            "energy": 0.0,
            "spectral_centroid_bin": 0.0,
        }

    abs_x = np.abs(x_arr)
    idx_peak = int(np.argmax(abs_x))
    peak = float(abs_x[idx_peak])
    t_peak = float(idx_peak) * dt

    tail = max(1, n // 10)
    steady_state = float(np.mean(x_arr[-tail:]))

    area = float(0.5 * np.sum(x_arr[:-1] + x_arr[1:]) * dt) if n > 1 else 0.0

    if n >= 2:
        grad = np.empty(n, dtype=np.float64)
        grad[0] = (x_arr[1] - x_arr[0]) / dt
        if n > 2:
            grad[1:-1] = (x_arr[2:] - x_arr[:-2]) / (2.0 * dt)
        grad[-1] = (x_arr[-1] - x_arr[-2]) / dt
        max_slope = float(np.max(grad))
        min_slope = float(np.min(grad))
    else:
        max_slope = 0.0
        min_slope = 0.0

    if peak > 0.0 and idx_peak > 0:
        seg = abs_x[:idx_peak + 1]
        i10_arr = np.nonzero(seg >= 0.1 * peak)[0]
        i90_arr = np.nonzero(seg >= 0.9 * peak)[0]
        i10 = int(i10_arr[0]) if len(i10_arr) > 0 else 0
        i90 = int(i90_arr[0]) if len(i90_arr) > 0 else idx_peak
        rise_time = float(max(0, i90 - i10)) * dt
    else:
        rise_time = 0.0

    energy = float(np.sum(x_arr ** 2))

    _, mag = magnitude_spectrum(x_arr, fs=1.0 / dt, win="rect")
    mag_sum = float(np.sum(mag))
    if mag_sum > 0.0:
        bins = np.arange(len(mag), dtype=np.float64)
        centroid = float(np.sum(bins * mag) / mag_sum)
    else:
        centroid = 0.0

    return {
        "peak": peak,
        "t_peak": t_peak,
        "steady_state": steady_state,
        "area": area,
        "max_slope": max_slope,
        "min_slope": min_slope,
        "rise_time_10_90": rise_time,
        "energy": energy,
        "spectral_centroid_bin": centroid,
    }
