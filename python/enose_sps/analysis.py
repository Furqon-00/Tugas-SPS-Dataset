"""Data-quality inspection (Ch. 1), ML/PCA/Drift analytics (Ch. 5), and benchmarks (Ch. 6).

All supervised models wrap StandardScaler inside sklearn Pipelines so preprocessing
parameters are strictly fitted on training folds only (zero data leakage).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import backend, dsp, loaders


# ---------------------------------------------------------------------------
# Chapter 1: Recording Inspection & Artifact Diagnostics
# ---------------------------------------------------------------------------

def inspect_recording(rec: loaders.Recording) -> Dict[str, Any]:
    """Analyze signal quality, sampling uniformity, saturation, hold artifacts, and noise."""
    X = np.asarray(rec.X, dtype=np.float64)
    t = np.asarray(rec.time, dtype=np.float64)
    n, c = X.shape if X.ndim == 2 else (len(X), 1)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    nan_count = int(np.sum(~np.isfinite(X)))
    finite_mask = np.isfinite(X)
    sat_mask = finite_mask & (X < -1000.0)
    sat_count = int(np.sum(sat_mask))
    sat_pct = 100.0 * sat_count / max(1, X.size)

    if n > 1:
        diffs = np.abs(np.diff(X, axis=0))
        hold_mask = np.isfinite(diffs) & (diffs == 0.0)
        hold_pct_per_ch = 100.0 * np.mean(hold_mask, axis=0)
        hold_pct = float(np.mean(hold_pct_per_ch))

        dt = np.diff(t)
        dt_pos = dt[np.isfinite(dt) & (dt > 0)]
        dt_min = float(np.min(dt_pos)) if len(dt_pos) else 0.0
        dt_med = float(np.median(dt_pos)) if len(dt_pos) else 0.0
        dt_max = float(np.max(dt_pos)) if len(dt_pos) else 0.0
        dt_std = float(np.std(dt_pos)) if len(dt_pos) else 0.0
        non_uniform = bool(dt_med > 0 and (dt_max > 2.5 * dt_med or dt_std > 0.15 * dt_med))
    else:
        dt = np.array([], dtype=np.float64)
        hold_pct_per_ch = np.zeros(c, dtype=np.float64)
        hold_pct = 0.0
        dt_min = dt_med = dt_max = dt_std = 0.0
        non_uniform = False

    # Spike count via robust 6*MAD on first differences
    spike_count = 0
    for ch in range(c):
        col = X[:, ch]
        col = col[np.isfinite(col)]
        if len(col) >= 5:
            d1 = np.diff(col)
            med_d = float(np.median(d1))
            mad_d = float(np.median(np.abs(d1 - med_d)))
            if mad_d > 1e-12:
                spike_count += int(np.sum(np.abs(d1 - med_d) > 8.0 * 1.4826 * mad_d))

    # Quantization check on channel 0
    col0 = X[:, 0]
    col0 = col0[np.isfinite(col0)]
    uniq0 = np.unique(col0)
    min_step0 = float(np.min(np.diff(uniq0))) if len(uniq0) > 1 else 0.0
    coarse_quant = bool(len(uniq0) <= max(12, n // 4) and n >= 20)

    recommendations: List[str] = []
    if sat_pct > 1.0:
        recommendations.append(
            f"Saturasi panjang terdeteksi ({sat_pct:.2f}% sampel < -1000): tandai tidak valid, jangan langsung difilter."
        )
    elif sat_count > 0:
        recommendations.append(
            f"Dropout/nilai ekstrem singkat ({sat_count} sampel < -1000): gunakan filter Median (k>=7) atau Hampel."
        )
    if non_uniform:
        recommendations.append(
            f"Cuplikan tidak seragam (dt median={dt_med:.2f}, maks={dt_max:.2f}): segmentasikan sesi atau interpolasi ulang sebelum DFT."
        )
    if hold_pct > 15.0:
        recommendations.append(
            f"Jejak sample-and-hold tinggi ({hold_pct:.1f}% sampel berurutan identik): laju penyimpanan > laju pembaruan sensor."
        )
    if coarse_quant:
        recommendations.append(
            f"Kuantisasi ADC kasar ({len(uniq0)} level unik pada {rec.channels[0]}): hindari turunan beda hingga, gunakan SG/Gaussian atau fitur integral."
        )
    if spike_count > 0 and sat_pct <= 1.0:
        recommendations.append(
            f"Terdeteksi {spike_count} lonjakan/transisi tajam (>8*MAD pada selisih orde-1): uji Median/Hampel atau SG."
        )
    if not recommendations:
        recommendations.append(
            "Sinyal relatif bersih & seragam: aman untuk analisis FFT/Welch, Savitzky-Golay, atau Butterworth filtfilt."
        )

    ch_rows: List[str] = []
    ch_rows.append(f"{'Kanal':<10} {'Min':>10} {'Mean':>10} {'Max':>10} {'Std':>10} {'Hold%':>7} {'Sat%':>6}")
    ch_rows.append("-" * 68)
    for ch in range(min(c, 20)):
        col = X[:, ch]
        fin = col[np.isfinite(col)]
        if len(fin) == 0:
            ch_rows.append(f"{rec.channels[ch]:<10} {'NaN':>10} {'NaN':>10} {'NaN':>10} {'NaN':>10} {0.0:7.1f} {0.0:6.1f}")
            continue
        sat_ch = 100.0 * float(np.mean(fin < -1000.0))
        ch_rows.append(
            f"{rec.channels[ch]:<10} {np.min(fin):10.3g} {np.mean(fin):10.3g} "
            f"{np.max(fin):10.3g} {np.std(fin):10.3g} {hold_pct_per_ch[ch]:7.1f} {sat_ch:6.1f}"
        )
    if c > 20:
        ch_rows.append(f"... ({c - 20} kanal lainnya tidak ditampilkan)")

    summary_lines = [
        f"Dataset          : {rec.dataset}",
        f"Rekaman          : {rec.name}   (Label: {rec.label or '-'})",
        f"Dimensi          : N = {n} sampel  x  C = {c} kanal",
        f"Frekuensi cuplik : fs = {rec.fs:.5g} Hz  (dt median = {dt_med:.4g})",
        f"Rentang dt       : min = {dt_min:.4g} | median = {dt_med:.4g} | maks = {dt_max:.4g} | non-seragam = {'YA' if non_uniform else 'tidak'}",
        f"Sampel NaN/Inf   : {nan_count}",
        f"Saturasi (<-1000): {sat_count} sampel ({sat_pct:.2f}%)",
        f"Sample-and-hold  : {hold_pct:.1f}% pasangan berurutan identik",
        f"Step unik ch-0   : {len(uniq0)} level (min step ~ {min_step0:.4g})",
        "",
        "Rekomendasi Pengolahan (Tabel 4.1):",
        *[f"  * {r}" for r in recommendations],
        "",
        "Ringkasan Statistik per Kanal:",
        *ch_rows,
    ]

    return {
        "n_samples": n,
        "n_channels": c,
        "fs": float(rec.fs),
        "nan_count": nan_count,
        "sat_count": sat_count,
        "sat_pct": sat_pct,
        "hold_pct": hold_pct,
        "non_uniform": non_uniform,
        "dt_min": dt_min,
        "dt_med": dt_med,
        "dt_max": dt_max,
        "dt_axis": np.arange(len(dt), dtype=np.float64),
        "dt_values": dt,
        "recommendations": recommendations,
        "report_text": "\n".join(summary_lines),
    }


# ---------------------------------------------------------------------------
# Chapter 5: Feature Extraction, PCA, k-NN/LDA, Drift Silhouette, Ridge LOO
# ---------------------------------------------------------------------------

def _five_time_features(X: np.ndarray, dt: float, n_base: int = 10) -> np.ndarray:
    """Five standard per-channel features from Section 5.1:
    mean, max delta, min delta, integral area, max slope.
    """
    n, c = X.shape
    nb = max(1, min(n_base, n))
    feats = np.empty(c * 5, dtype=np.float64)
    for ch in range(c):
        col = X[:, ch]
        if not np.all(np.isfinite(col)):
            med = float(np.nanmedian(col)) if np.any(np.isfinite(col)) else 0.0
            col = np.where(np.isfinite(col), col, med)
        y0 = float(np.mean(col[:nb]))
        dy = col - y0
        area = float(0.5 * np.sum(dy[:-1] + dy[1:]) * dt) if n > 1 else 0.0
        grad = dsp.central_diff(dy, dt=dt) if n > 1 else np.zeros(1)
        base_idx = ch * 5
        feats[base_idx + 0] = float(np.mean(col))
        feats[base_idx + 1] = float(np.max(dy))
        feats[base_idx + 2] = float(np.min(dy))
        feats[base_idx + 3] = area
        feats[base_idx + 4] = float(np.max(grad))
    return feats


def _pca_2d(F: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    scaler = StandardScaler()
    Z = scaler.fit_transform(F)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    n_comp = min(2, Z.shape[0], Z.shape[1])
    pca = PCA(n_components=n_comp)
    coords = pca.fit_transform(Z)
    if n_comp < 2:
        coords = np.column_stack([coords, np.zeros(len(coords))])
        var = (float(pca.explained_variance_ratio_[0]) * 100.0, 0.0)
    else:
        var = (
            float(pca.explained_variance_ratio_[0]) * 100.0,
            float(pca.explained_variance_ratio_[1]) * 100.0,
        )
    return coords[:, 0], coords[:, 1], var


def _cv_knn_lda(F: np.ndarray, y: np.ndarray, n_splits: int = 5, k: int = 5) -> Dict[str, Tuple[float, float]]:
    _, counts = np.unique(y, return_counts=True)
    splits = max(2, min(n_splits, int(np.min(counts))))
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
    knn = Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=k))])
    lda = Pipeline([("sc", StandardScaler()), ("clf", LinearDiscriminantAnalysis())])
    s_knn = cross_val_score(knn, F, y, cv=cv, scoring="accuracy") * 100.0
    s_lda = cross_val_score(lda, F, y, cv=cv, scoring="accuracy") * 100.0
    return {
        "knn": (float(np.mean(s_knn)), float(np.std(s_knn))),
        "lda": (float(np.mean(s_lda)), float(np.std(s_lda))),
    }


def _pack_scatter(
    x: np.ndarray,
    y: np.ndarray,
    labels: List[str],
    shapes: Optional[List[int]] = None,
) -> Dict[str, Any]:
    uniq = sorted(set(labels))
    label_to_id = {lbl: idx for idx, lbl in enumerate(uniq)}
    group_ids = [label_to_id[lbl] for lbl in labels]
    return {
        "x": [float(v) for v in x],
        "y": [float(v) for v in y],
        "groups": group_ids,
        "group_names": uniq,
        "shapes": shapes if shapes is not None else [0] * len(x),
    }


def run_ml_experiment(
    datasets_dir: Path | str,
    task: str,
    use_filter: bool = True,
    ref_chemical: str = "tetrahydrofuran",
) -> Dict[str, Any]:
    """Run reproducible Chapter 5 ML / PCA / Drift / Regression evaluation on real datasets."""
    root = Path(datasets_dir)
    key = task.strip().lower()

    # ------------------------------------------------------------------
    # 1. PORK ADULTERATION (7 classes, 420 records)
    # ------------------------------------------------------------------
    if key == "pork":
        recs = loaders.load_pork(root, include_env=False)
        labels = [r.label for r in recs]
        F_raw = np.vstack([_five_time_features(r.X, dt=2.0, n_base=5) for r in recs])
        F_sg = np.vstack([
            _five_time_features(
                np.column_stack([dsp.savgol_filter(r.X[:, ch], 11, 2) for ch in range(r.n_channels)]),
                dt=2.0,
                n_base=5,
            )
            for r in recs
        ])
        y = np.asarray(labels)
        res_raw = _cv_knn_lda(F_raw, y, n_splits=5, k=5)
        res_sg = _cv_knn_lda(F_sg, y, n_splits=5, k=5)

        F_vis = F_sg if use_filter else F_raw
        pc1, pc2, var = _pca_2d(F_vis)

        bar_labels = ["k-NN (Raw)", "LDA (Raw)", "k-NN (SG 11,2)", "LDA (SG 11,2)"]
        bar_vals = [res_raw["knn"][0], res_raw["lda"][0], res_sg["knn"][0], res_sg["lda"][0]]

        report = "\n".join([
            "=== Pork Adulteration (7 komposisi, 420 rekaman, 8 MOS) ===",
            "Skema validasi : Stratified 5-fold CV (StandardScaler di dalam Pipeline)",
            "Fitur          : 5 fitur waktu/kanal (40 dimensi)",
            f"Tanpa filter   : k-NN = {res_raw['knn'][0]:.1f}% +/- {res_raw['knn'][1]:.1f}% | "
            f"LDA = {res_raw['lda'][0]:.1f}% +/- {res_raw['lda'][1]:.1f}%",
            f"Savitzky-Golay : k-NN = {res_sg['knn'][0]:.1f}% +/- {res_sg['knn'][1]:.1f}% | "
            f"LDA = {res_sg['lda'][0]:.1f}% +/- {res_sg['lda'][1]:.1f}%",
            "",
            "Catatan Bab 5:",
            "Kuantisasi ADC kasar membuat pola tangga kecil ikut terhaluskan pada SG,",
            "sehingga pengaruh filter pada k-NN vs LDA harus diukur, bukan diasumsikan.",
        ])
        return {
            "task": "pork",
            "scatter_title": f"PCA 2D Pork ({'Savitzky-Golay (11,2)' if use_filter else 'Raw features'})",
            "scatter_xlabel": f"PC1 ({var[0]:.1f}%)",
            "scatter_ylabel": f"PC2 ({var[1]:.1f}%)",
            "scatter_diagonal": False,
            "scatter": _pack_scatter(pc1, pc2, labels),
            "bar_title": "Akurasi 5-fold Stratified CV (%)",
            "bar_xlabel": "Model & Pra-pemrosesan",
            "bar_ylabel": "Akurasi (%)",
            "bar_horizontal": False,
            "bar_labels": bar_labels,
            "bar_values": bar_vals,
            "report": report,
        }

    # ------------------------------------------------------------------
    # 2. MIXED EXPLOSIVES (Binary, 420 records, Time vs K DFT bins)
    # ------------------------------------------------------------------
    if key == "explosives":
        recs = loaders.load_explosives(root, include_temp=False)
        labels = [r.label for r in recs]
        y = np.asarray([r.meta["binary"] for r in recs], dtype=np.int64)

        # 4 time-domain features per channel (peak, area, max_slope, steady_state)
        F_time = []
        X_clean = []
        for r in recs:
            Xc = (
                np.column_stack([dsp.savgol_filter(r.X[:, ch], 11, 2) for ch in range(r.n_channels)])
                if use_filter
                else r.X
            )
            X_clean.append(Xc)
            row = []
            for ch in range(r.n_channels):
                yb = dsp.baseline_correct(Xc[:, ch], n_base=10, mode="difference")
                rf = dsp.response_features(yb, dt=1.0)
                row.extend([rf["peak"], rf["area"], rf["max_slope"], rf["steady_state"]])
            F_time.append(row)
        F_time = np.asarray(F_time, dtype=np.float64)
        res_time = _cv_knn_lda(F_time, y, n_splits=5, k=5)

        # Sweep K DFT bins per channel (Fig. 3.4)
        ks = [2, 4, 8, 12, 16, 24, 32]
        dft_accs = []
        # Precompute FFT magnitudes up to 32 bins
        dft_full = []
        for Xc in X_clean:
            ch_mags = []
            for ch in range(Xc.shape[1]):
                yb = dsp.baseline_correct(Xc[:, ch], n_base=10, mode="difference")
                spec = np.abs(np.fft.rfft(yb))[:32]
                ch_mags.append(spec)
            dft_full.append(np.asarray(ch_mags))
        dft_full = np.asarray(dft_full)  # (N, C, 32)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for K in ks:
            Fk = dft_full[:, :, :K].reshape(len(recs), -1)
            knn = Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))])
            acc = float(np.mean(cross_val_score(knn, Fk, y, cv=cv, scoring="accuracy")) * 100.0)
            dft_accs.append(acc)

        F32 = dft_full[:, :, :32].reshape(len(recs), -1)
        pc1, pc2, var = _pca_2d(F32)

        bar_labels = ["Time (k-NN)", "Time (LDA)"] + [f"DFT K={k}" for k in ks]
        bar_vals = [res_time["knn"][0], res_time["lda"][0]] + dft_accs

        report = "\n".join([
            "=== Mixed Explosives (Biner, 420 rekaman, 6 MOX) ===",
            "Skema validasi : Stratified 5-fold CV (StandardScaler di dalam Pipeline)",
            f"4 Fitur waktu/kanal : k-NN = {res_time['knn'][0]:.1f}% +/- {res_time['knn'][1]:.1f}% | "
            f"LDA = {res_time['lda'][0]:.1f}% +/- {res_time['lda'][1]:.1f}%",
            "Deskriptor Fourier (k-NN, k=5):",
            "  " + " | ".join(f"K={k}: {a:.1f}%" for k, a in zip(ks, dft_accs)),
            "",
            "Catatan Bab 3 & 5:",
            "Magnitudo koefisien DFT pertama merangkum luas & laju naik-turun kurva transien.",
        ])
        return {
            "task": "explosives",
            "scatter_title": "PCA 2D Explosives (32 bin DFT / kanal)",
            "scatter_xlabel": f"PC1 ({var[0]:.1f}%)",
            "scatter_ylabel": f"PC2 ({var[1]:.1f}%)",
            "scatter_diagonal": False,
            "scatter": _pack_scatter(pc1, pc2, labels),
            "bar_title": "Akurasi 5-fold CV: Fitur Waktu vs Deskriptor Fourier (%)",
            "bar_xlabel": "Fitur",
            "bar_ylabel": "Akurasi (%)",
            "bar_horizontal": False,
            "bar_labels": bar_labels,
            "bar_values": bar_vals,
            "report": report,
        }

    # ------------------------------------------------------------------
    # 3. CALIBRATION CHEMICALS (14 chemicals, 2 batches, Drift & Silhouette)
    # ------------------------------------------------------------------
    if key == "calibration":
        recs = loaders.load_calibration(root, include_env=False)
        valid_recs = []
        sat_dropped = 0
        for r in recs:
            sat_frac = float(np.mean(r.X < -1000.0))
            if sat_frac > 0.01:
                sat_dropped += 1
                continue
            valid_recs.append(r)

        feats_list = []
        labels = []
        batches = []
        for r in valid_recs:
            Xc = r.X.copy()
            if use_filter:
                # Fast vectorized spike replacement + SG smoothing
                Xc = np.where(Xc < -1000.0, np.nan, Xc)
                for ch in range(Xc.shape[1]):
                    col = Xc[:, ch]
                    if np.any(~np.isfinite(col)):
                        med = float(np.nanmedian(col)) if np.any(np.isfinite(col)) else 0.0
                        col = np.where(np.isfinite(col), col, med)
                    Xc[:, ch] = dsp.savgol_filter(col, 11, 2)
            feats_list.append(_five_time_features(Xc, dt=1.0, n_base=20))
            labels.append(r.label)
            batches.append(0 if "batch1" in r.meta["batch"] else 1)

        F = np.asarray(feats_list, dtype=np.float64)
        y = np.asarray(labels)
        b_arr = np.asarray(batches, dtype=np.int64)

        b1 = b_arr == 0
        b2 = b_arr == 1
        res_b1 = _cv_knn_lda(F[b1], y[b1], n_splits=5, k=5)

        # Cross-batch: train Batch 1 -> test Batch 2
        lda_cross = Pipeline([("sc", StandardScaler()), ("clf", LinearDiscriminantAnalysis())])
        lda_cross.fit(F[b1], y[b1])
        acc_cross_raw = float(accuracy_score(y[b2], lda_cross.predict(F[b2])) * 100.0)

        # Reference-gas drift correction (Exercise 2, p. 35)
        ref_key = ref_chemical.strip().lower()
        ref_b1 = b1 & (np.char.lower(y) == ref_key)
        ref_b2 = b2 & (np.char.lower(y) == ref_key)
        acc_cross_corr = acc_cross_raw
        F_corr = F.copy()
        if np.any(ref_b1) and np.any(ref_b2):
            mu1 = np.mean(F[ref_b1], axis=0)
            mu2 = np.mean(F[ref_b2], axis=0)
            ratio = np.where(np.abs(mu2) > 1e-6, mu1 / mu2, 1.0)
            ratio = np.clip(ratio, 0.1, 10.0)
            F_corr[b2] = F[b2] * ratio
            lda_corr = Pipeline([("sc", StandardScaler()), ("clf", LinearDiscriminantAnalysis())])
            lda_corr.fit(F_corr[b1], y[b1])
            acc_cross_corr = float(accuracy_score(y[b2], lda_corr.predict(F_corr[b2])) * 100.0)

        # Between-batch Silhouette per chemical (Fig. 5.3)
        F_sc = StandardScaler().fit_transform(F)
        chem_sils: List[Tuple[str, float]] = []
        for chem in sorted(set(labels)):
            m = y == chem
            if len(np.unique(b_arr[m])) == 2 and int(np.sum(m)) >= 4:
                s = float(silhouette_score(F_sc[m], b_arr[m]))
                chem_sils.append((chem, s))
        chem_sils.sort(key=lambda pair: pair[1])

        # PCA on standardized features (clip extreme outliers only for clean visual bounds)
        pc1, pc2, var = _pca_2d(F_corr if (use_filter and ref_key != "none") else F)
        top8 = sorted(set(labels))[:8]
        keep_vis = [i for i, lbl in enumerate(labels) if lbl in top8]

        report = "\n".join([
            f"=== Calibration Chemicals (14 bahan, {len(valid_recs)} valid / {len(recs)} total) ===",
            f"Data saturasi dibuang (>1% sampel < -1000) : {sat_dropped} berkas",
            f"Batch 1 (Des 2021): {int(np.sum(b1))} rekaman | Batch 2 (Apr 2022): {int(np.sum(b2))} rekaman",
            f"Dalam Batch 1 (5-fold CV) : k-NN = {res_b1['knn'][0]:.1f}% +/- {res_b1['knn'][1]:.1f}% | "
            f"LDA = {res_b1['lda'][0]:.1f}% +/- {res_b1['lda'][1]:.1f}%",
            f"Lintas-batch (Latih B1 -> Uji B2) tanpa koreksi : LDA = {acc_cross_raw:.1f}%",
            f"Lintas-batch + koreksi gas acuan ({ref_key})    : LDA = {acc_cross_corr:.1f}%",
            "",
            "Drift antar-batch terendah (kandidat gas kalibrasi):",
            *[f"  - {c:<20}: silhouette = {s:.3f}" for c, s in chem_sils[:4]],
            "Drift antar-batch tertinggi:",
            *[f"  - {c:<20}: silhouette = {s:.3f}" for c, s in chem_sils[-3:][::-1]],
        ])
        return {
            "task": "calibration",
            "scatter_title": "PCA 2D Calibration: Batch 1 (o) vs Batch 2 (^)",
            "scatter_xlabel": f"PC1 ({var[0]:.1f}%)",
            "scatter_ylabel": f"PC2 ({var[1]:.1f}%)",
            "scatter_diagonal": False,
            "scatter": _pack_scatter(
                pc1[keep_vis],
                pc2[keep_vis],
                [labels[i] for i in keep_vis],
                shapes=[int(b_arr[i]) for i in keep_vis],
            ),
            "bar_title": "Koefisien Silhouette antar-Batch per Bahan Kimia (tinggi = drift besar)",
            "bar_xlabel": "Silhouette antar-batch",
            "bar_ylabel": "Bahan kimia",
            "bar_horizontal": True,
            "bar_labels": [c for c, _ in chem_sils],
            "bar_values": [s for _, s in chem_sils],
            "report": report,
        }

    # ------------------------------------------------------------------
    # 4. BEEF CUTS (4 quality classes, Random CV leakage vs Leave-One-Cut-Out)
    # ------------------------------------------------------------------
    if key == "beef":
        recs = loaders.load_beef(root)
        X_all = []
        y_all = []
        g_all = []
        ma = dsp.moving_average_kernel(15)
        for cut_idx, r in enumerate(recs):
            Xc = r.X.copy()
            if use_filter:
                for ch in range(r.n_channels):
                    Xc[:, ch] = dsp.convolve(Xc[:, ch], ma, mode="same")
            # Subsample every 5 minutes for fast, representative interactive CV
            step = 5
            X_all.append(Xc[::step])
            y_all.append(r.meta["quality"][::step])
            g_all.append(np.full(len(Xc[::step]), cut_idx, dtype=np.int64))

        F = np.vstack(X_all)
        y = np.concatenate(y_all)
        groups = np.concatenate(g_all)

        res_rand = _cv_knn_lda(F, y, n_splits=5, k=5)

        logo = LeaveOneGroupOut()
        knn = Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))])
        lda = Pipeline([("sc", StandardScaler()), ("clf", LinearDiscriminantAnalysis())])
        s_knn_loco = cross_val_score(knn, F, y, cv=logo, groups=groups, scoring="accuracy") * 100.0
        s_lda_loco = cross_val_score(lda, F, y, cv=logo, groups=groups, scoring="accuracy") * 100.0

        # Subsample points for crisp scatter plot
        vis_step = max(1, len(F) // 600)
        pc1, pc2, var = _pca_2d(F[::vis_step])
        lbl_vis = [f"Kelas {int(v)}" for v in y[::vis_step]]

        bar_labels = ["k-NN (Acak)", "LDA (Acak)", "k-NN (LOCO)", "LDA (LOCO)"]
        bar_vals = [
            res_rand["knn"][0],
            res_rand["lda"][0],
            float(np.mean(s_knn_loco)),
            float(np.mean(s_lda_loco)),
        ]
        report = "\n".join([
            f"=== Beef Cuts Spoilage (12 potongan, 4 kelas kualitas, {len(F)} sampel) ===",
            f"Pra-pemrosesan : {'Moving Average 15 menit' if use_filter else 'Sinyal mentah'}",
            f"Lipatan acak 5-fold (KEBOCORAN) : k-NN = {res_rand['knn'][0]:.1f}% +/- {res_rand['knn'][1]:.1f}% | "
            f"LDA = {res_rand['lda'][0]:.1f}% +/- {res_rand['lda'][1]:.1f}%",
            f"Leave-One-Cut-Out (JUJUR)       : k-NN = {np.mean(s_knn_loco):.1f}% +/- {np.std(s_knn_loco):.1f}% | "
            f"LDA = {np.mean(s_lda_loco):.1f}% +/- {np.std(s_lda_loco):.1f}%",
            "",
            "Pelajaran Bab 5:",
            "Lipatan acak menaruh sampel berjarak beberapa menit dari potongan sama ke latih & uji.",
            "Validasi Leave-One-Cut-Out memisahkan unit eksperimen dan memberi estimasi jujur.",
        ])
        return {
            "task": "beef",
            "scatter_title": "PCA 2D Beef Cuts (4 Kelas Kualitas)",
            "scatter_xlabel": f"PC1 ({var[0]:.1f}%)",
            "scatter_ylabel": f"PC2 ({var[1]:.1f}%)",
            "scatter_diagonal": False,
            "scatter": _pack_scatter(pc1, pc2, lbl_vis),
            "bar_title": "Perbandingan Validasi: Lipatan Acak vs Leave-One-Cut-Out (%)",
            "bar_xlabel": "Skema Validasi",
            "bar_ylabel": "Akurasi (%)",
            "bar_horizontal": False,
            "bar_labels": bar_labels,
            "bar_values": bar_vals,
            "report": report,
        }

    # ------------------------------------------------------------------
    # 5. NH3/H2 MIXTURE REGRESSION (35 mixtures, Ridge Leave-One-Out)
    # ------------------------------------------------------------------
    if key == "nh3h2":
        recs = loaders.load_nh3h2(root)
        F_rows = []
        Y_true = []
        for r in recs:
            row = []
            for ch in range(r.n_channels):
                col = dsp.savgol_filter(r.X[:, ch], 21, 2) if use_filter else r.X[:, ch]
                yb = dsp.baseline_correct(col, n_base=20, mode="difference")
                peak = float(np.max(np.abs(yb)))
                area = float(0.5 * np.sum(yb[:-1] + yb[1:]))
                row.extend([np.log1p(max(0.0, peak)), area])
            F_rows.append(row)
            Y_true.append([r.meta["nh3_ppm"], r.meta["h2_ppm"]])

        F = np.asarray(F_rows, dtype=np.float64)
        Y = np.asarray(Y_true, dtype=np.float64)

        loo = LeaveOneOut()
        Y_pred = np.zeros_like(Y)
        for tr, te in loo.split(F):
            model = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))])
            model.fit(F[tr], Y[tr])
            Y_pred[te] = model.predict(F[te])

        r2_nh3 = float(r2_score(Y[:, 0], Y_pred[:, 0]))
        r2_h2 = float(r2_score(Y[:, 1], Y_pred[:, 1]))
        rmse_nh3 = float(np.sqrt(mean_squared_error(Y[:, 0], Y_pred[:, 0])))
        rmse_h2 = float(np.sqrt(mean_squared_error(Y[:, 1], Y_pred[:, 1])))

        xs = np.concatenate([Y[:, 0], Y[:, 1]])
        ys = np.concatenate([Y_pred[:, 0], Y_pred[:, 1]])
        lbls = [f"NH3 (R2={r2_nh3:.3f})"] * len(Y) + [f"H2 (R2={r2_h2:.3f})"] * len(Y)
        shapes = [0] * len(Y) + [1] * len(Y)

        report = "\n".join([
            f"=== NH3/H2 Gas Mixture Regression ({len(recs)} campuran, 10 kanal) ===",
            "Skema validasi : Leave-One-Out CV (Ridge alpha=1.0 + StandardScaler)",
            f"Pra-pemrosesan : {'Savitzky-Golay (21, 2)' if use_filter else 'Mentah'} -> fitur log(1+puncak) & luas",
            f"NH3 : R^2 = {r2_nh3:.4f} | RMSE = {rmse_nh3:.2f} ppm",
            f"H2  : R^2 = {r2_h2:.4f} | RMSE = {rmse_h2:.2f} ppm",
            "",
            "Catatan Bab 5:",
            "Dengan hanya 35 titik campuran, hasil LOO sangat baik namun tetap perlu validasi independen.",
        ])
        return {
            "task": "nh3h2",
            "scatter_title": "Regresi Konsentrasi NH3 & H2 (Ridge, Leave-One-Out)",
            "scatter_xlabel": "True concentration (ppm)",
            "scatter_ylabel": "Predicted concentration (ppm)",
            "scatter_diagonal": True,
            "scatter": _pack_scatter(xs, ys, lbls, shapes=shapes),
            "bar_title": "Ringkasan Kesalahan Regresi (RMSE ppm)",
            "bar_xlabel": "Gas Target",
            "bar_ylabel": "RMSE (ppm)",
            "bar_horizontal": False,
            "bar_labels": ["NH3 RMSE (ppm)", "H2 RMSE (ppm)"],
            "bar_values": [rmse_nh3, rmse_h2],
            "report": report,
        }

    # ------------------------------------------------------------------
    # 6. STAIRCASE THERMAL MODULATION OB (11 odors, 99 records)
    # ------------------------------------------------------------------
    if key == "ob":
        recs = loaders.load_ob(root)
        labels = [r.label for r in recs]
        y = np.asarray(labels)
        F_raw = np.vstack([r.X.ravel() for r in recs])
        F_der = np.vstack([
            np.column_stack([dsp.savgol_filter(r.X[:, ch], 5, 2, d=1, dt=0.2) for ch in range(r.n_channels)]).ravel()
            for r in recs
        ])
        res_raw = _cv_knn_lda(F_raw, y, n_splits=5, k=3)
        res_der = _cv_knn_lda(F_der, y, n_splits=5, k=3)
        pc1, pc2, var = _pca_2d(F_der if use_filter else F_raw)

        report = "\n".join([
            "=== Staircase Thermal Modulation OB (11 bau, 99 rekaman, 30 MOS x 15 V) ===",
            "Skema validasi : Stratified 5-fold CV (Latihan 3 Bab 5)",
            f"Fitur mentah 450-D       : k-NN = {res_raw['knn'][0]:.1f}% +/- {res_raw['knn'][1]:.1f}% | "
            f"LDA = {res_raw['lda'][0]:.1f}% +/- {res_raw['lda'][1]:.1f}%",
            f"Turunan SG dR/dV (5,2,1) : k-NN = {res_der['knn'][0]:.1f}% +/- {res_der['knn'][1]:.1f}% | "
            f"LDA = {res_der['lda'][0]:.1f}% +/- {res_der['lda'][1]:.1f}%",
        ])
        return {
            "task": "ob",
            "scatter_title": f"PCA 2D Staircase OB ({'SG Derivative dR/dV' if use_filter else 'Raw 450-D'})",
            "scatter_xlabel": f"PC1 ({var[0]:.1f}%)",
            "scatter_ylabel": f"PC2 ({var[1]:.1f}%)",
            "scatter_diagonal": False,
            "scatter": _pack_scatter(pc1, pc2, labels),
            "bar_title": "Akurasi 5-fold Stratified CV (%)",
            "bar_xlabel": "Fitur & Model",
            "bar_ylabel": "Akurasi (%)",
            "bar_horizontal": False,
            "bar_labels": ["k-NN (Raw)", "LDA (Raw)", "k-NN (SG dR/dV)", "LDA (SG dR/dV)"],
            "bar_values": [res_raw["knn"][0], res_raw["lda"][0], res_der["knn"][0], res_der["lda"][0]],
            "report": report,
        }

    # ------------------------------------------------------------------
    # 7. FRUIT / VEGETABLE QUALITY (Non-uniform sampling + maturity)
    # ------------------------------------------------------------------
    if key == "fruit":
        recs = loaders.load_fruit(root)
        valid = [r for r in recs if r.label.lower() in ("unripe", "ripe", "rotten") and r.n_samples >= 5]
        # Keep classes with >= 2 units so StratifiedKFold has zero singleton warnings
        lbl_norm = [r.label.capitalize() for r in valid]
        uniq_c, cnt_c = np.unique(lbl_norm, return_counts=True)
        keep_lbls = {u for u, cnt in zip(uniq_c, cnt_c) if cnt >= 2}
        valid = [r for r, l in zip(valid, lbl_norm) if l in keep_lbls]
        labels = [r.label.capitalize() for r in valid]
        F = np.vstack([_five_time_features(r.X, dt=1.0 / max(r.fs, 1e-6), n_base=3) for r in valid])
        y = np.asarray(labels)
        res = _cv_knn_lda(F, y, n_splits=5, k=5)
        pc1, pc2, var = _pca_2d(F)

        comm_counts: Dict[str, int] = {}
        for r in recs:
            c = r.meta.get("commodity", "unknown")
            comm_counts[c] = comm_counts.get(c, 0) + 1
        c_names = sorted(comm_counts.keys())

        report = "\n".join([
            f"=== Fruit & Vegetable Quality ({len(recs)} unit total, {len(valid)} berlabel valid) ===",
            "Catatan: cuplikan tidak seragam (sesi ~67 s terpisah jeda ~1 hari); fitur dihitung di domain waktu.",
            f"Klasifikasi kematangan (5-fold CV): k-NN = {res['knn'][0]:.1f}% +/- {res['knn'][1]:.1f}% | "
            f"LDA = {res['lda'][0]:.1f}% +/- {res['lda'][1]:.1f}%",
        ])
        return {
            "task": "fruit",
            "scatter_title": "PCA 2D Fruit & Vegetable Maturity",
            "scatter_xlabel": f"PC1 ({var[0]:.1f}%)",
            "scatter_ylabel": f"PC2 ({var[1]:.1f}%)",
            "scatter_diagonal": False,
            "scatter": _pack_scatter(pc1, pc2, labels),
            "bar_title": "Jumlah Unit Rekaman per Komoditas",
            "bar_xlabel": "Jumlah Unit",
            "bar_ylabel": "Komoditas",
            "bar_horizontal": True,
            "bar_labels": c_names,
            "bar_values": [float(comm_counts[c]) for c in c_names],
            "report": report,
        }

    raise ValueError(f"Unknown ML task: {task!r}")


# ---------------------------------------------------------------------------
# Chapter 6: Python vs Rust Benchmark (Table 6.3)
# ---------------------------------------------------------------------------

def run_benchmark(n: int = 4096, n_dft: int = 512, repeats: int = 3) -> Dict[str, Any]:
    """Benchmark Python/NumPy vs Rust (PyO3) matching Table 6.3 of the module."""
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 1.0, size=n)
    x_dft = x[:n_dft]
    h = dsp.moving_average_kernel(101)
    b, a = dsp.butter(4, 0.1, fs=1.0, kind="lowpass")

    py_eng = backend.get_backend("python")
    has_rs = backend.has_rust_backend()
    rs_eng = backend.get_backend("rust") if has_rs else None

    cases = [
        ("Convolve M=101", lambda e: e.convolve(x, h, "same")),
        ("FFT radix-2", lambda e: e.fft(x)),
        (f"DFT O(N^2) N={n_dft}", lambda e: e.dft(x_dft)),
        ("lfilter IIR 4", lambda e: e.lfilter(b, a, x)),
        ("filtfilt IIR 4", lambda e: e.filtfilt(b, a, x)),
        ("Median k=9", lambda e: e.median_filter(x, 9)),
        ("Hampel k=9", lambda e: e.hampel(x, 9, 3.0)),
    ]

    def _bench(fn, eng) -> float:
        fn(eng)  # warmup
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn(eng)
        return (time.perf_counter() - t0) * 1000.0 / repeats

    rows = []
    lines = [
        f"Benchmark DSP (N={n}, DFT N={n_dft}, rata-rata {repeats}x run)",
        f"Status Rust PyO3: {'AKTIF (enose_dsp terpasang)' if has_rs else 'BELUM TERPASANG (tampilkan Python/NumPy saja)'}",
        "",
        f"{'Operasi':<22} {'Python (ms)':>13} {'Rust (ms)':>13} {'Rasio':>10}",
        "-" * 62,
    ]
    labels = []
    py_times = []
    rs_times = []
    for name, fn in cases:
        t_py = _bench(fn, py_eng)
        t_rs = _bench(fn, rs_eng) if rs_eng is not None else float("nan")
        ratio = (t_py / t_rs) if (rs_eng is not None and t_rs > 0) else float("nan")
        rows.append({"name": name, "py_ms": t_py, "rs_ms": t_rs, "ratio": ratio})
        labels.append(name)
        py_times.append(t_py)
        rs_times.append(t_rs if np.isfinite(t_rs) else 0.0)
        rs_s = f"{t_rs:13.3f}" if np.isfinite(t_rs) else f"{'(belum)':>13}"
        rat_s = f"{ratio:9.1f}x" if np.isfinite(ratio) else f"{'-':>10}"
        lines.append(f"{name:<22} {t_py:13.3f} {rs_s} {rat_s}")

    if not has_rs:
        lines.extend([
            "",
            "Untuk mengaktifkan Rust (PyO3) dan melihat speedup 27x-91x pada lfilter/filtfilt/Median/Hampel:",
            "  1. Pasang workload 'Desktop development with C++' di Visual Studio Installer.",
            "  2. cd rust\\enose-dsp && ..\\..\\.venv\\Scripts\\maturin.exe build --release -F python",
            "  3. ..\\..\\.venv\\Scripts\\pip.exe install --force-reinstall ..\\target\\wheels\\enose_dsp-*.whl",
        ])

    return {
        "has_rust": has_rs,
        "rows": rows,
        "labels": labels,
        "py_ms": py_times,
        "rs_ms": rs_times,
        "report": "\n".join(lines),
    }


def generate_module_figures(datasets_dir: Path | str, out_dir: Path | str) -> List[Path]:
    """Generate reproducible module figures in-process (safe in frozen PyInstaller builds)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(datasets_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    def _mm(y: np.ndarray) -> np.ndarray:
        lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
        return (y - lo) / (hi - lo) if hi > lo else np.zeros_like(y)

    specs = [
        ("beef", "Beef cuts spoilage", "time (min)", 1.0 / 60.0),
        ("pork", "Pork adulteration", "sample", 0.5),
        ("nh3h2", "NH3/H2 mixture", "sample", 1.0),
        ("explosives", "Mixed explosives", "time (s)", 1.0),
        ("polymer", "Polymer vapour array", "time (h)", 1.0 / 3600.0),
        ("ob", "Staircase thermal mod.", "heater voltage (V)", 1.0),
        ("calibration", "Calibration chemicals", "time (s)", 1.0),
        ("fruit", "Fruit/vegetable quality", "time (h)", 1.0 / 3600.0),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.2), constrained_layout=True)
    for ax, (key, title, xlabel, xscale) in zip(axes.ravel(), specs):
        recs = (
            loaders.load_calibration(root, max_files=3)
            if key == "calibration"
            else loaders.DATASET_LOADERS[key](root)
        )
        rec = recs[0]
        x_axis = rec.time * xscale
        for ch in range(min(6, rec.n_channels)):
            ax.plot(x_axis, _mm(rec.X[:, ch]), linewidth=0.9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("min-max scaled")
    axes[1, 0].set_ylabel("min-max scaled")
    fig.suptitle("One recording from each dataset (first six channels, scaled to [0, 1])", fontsize=11)
    p1 = out / "fig1_2_overview.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    expl_recs = loaders.load_explosives(root)
    expl = next((r for r in expl_recs if r.meta.get("binary") == 1), expl_recs[0])
    ch = expl.channels.index("MOX4") if "MOX4" in expl.channels else 0
    y = expl.X[:, ch]
    b, a = dsp.butter(4, 0.03, fs=expl.fs, kind="lowpass")
    y_causal = dsp.lfilter(b, a, y)
    y_zp = dsp.filtfilt(b, a, y)
    fig, ax = plt.subplots(figsize=(8.5, 3.8), constrained_layout=True)
    ax.plot(expl.time, y, color="#94a3b8", lw=1.0, label="raw MOX4")
    ax.plot(expl.time, y_causal, color="#ea580c", lw=1.4, label="lfilter (causal, Butter 4, fc=0.03 Hz)")
    ax.plot(expl.time, y_zp, color="#1d4ed8", lw=1.5, label="filtfilt (zero phase)")
    ax.set_title("Phase matters: causal filtering vs zero-phase filtfilt")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("counts")
    ax.legend()
    ax.grid(True, alpha=0.3)
    p2 = out / "fig4_2_phase_filtfilt.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)
    return saved
