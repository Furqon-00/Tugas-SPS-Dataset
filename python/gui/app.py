"""Unified PySide6 + QML Desktop Dashboard Backend for E-Nose Signal Lab.

Fulfills and extends the Table 6.2 `com.its.enose 1.0` contract across 5 tabs:
  1. Dataset & Inspeksi (Ch. 1)
  2. Filter & Signal Lab (Ch. 4 & 6)
  3. Konvolusi, Dinamika & STFT (Ch. 2 & 3)
  4. ML, PCA & Keputusan (Ch. 5)
  5. Benchmark & Utilitas (Ch. 6 & 7)
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Resolve project, QML, sample_data, and Datasets paths (works both in dev and PyInstaller exe)
def _resolve_paths() -> tuple[Path, Path, Path, Path]:
    if getattr(sys, "frozen", False):
        bundle_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        exe_dir = Path(sys.executable).resolve().parent
        qml_dir = bundle_root / "qml"
        if not qml_dir.exists():
            qml_dir = exe_dir / "qml"

        # Walk upward from exe_dir to locate sps-enose project root (containing sample_data)
        project_root = exe_dir
        for cand in [exe_dir, *exe_dir.parents]:
            if (cand / "sample_data").is_dir():
                project_root = cand
                break
        sample_dir = project_root / "sample_data"
        if not sample_dir.is_dir() and (bundle_root / "sample_data").is_dir():
            sample_dir = bundle_root / "sample_data"

        # Walk upward to locate the 8 raw dataset folders
        datasets_dir = project_root.parent
        for cand in [exe_dir, *exe_dir.parents]:
            if any("pork" in p.name.lower() for p in cand.iterdir() if p.is_dir()):
                datasets_dir = cand
                break
        return project_root, qml_dir, sample_dir, datasets_dir

    this_dir = Path(__file__).resolve().parent
    python_dir = this_dir.parent
    project_root = python_dir.parent
    if str(python_dir) not in sys.path:
        sys.path.insert(0, str(python_dir))
    return project_root, project_root / "qml", project_root / "sample_data", project_root.parent


_PROJECT_ROOT, _QML_DIR, _SAMPLE_DATA_DIR, _DEFAULT_DATASETS_DIR = _resolve_paths()

from PySide6.QtCore import QObject, Property, QTimer, Signal, Slot, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine, QmlElement
from PySide6.QtQuick import QQuickWindow

from enose_sps import analysis, dsp, loaders, pipeline
from enose_sps.backend import has_rust_backend

QML_IMPORT_NAME = "com.its.enose"
QML_IMPORT_MAJOR_VERSION = 1

_INITIAL_FILE = ""
_INITIAL_TAB = int(os.environ.get("ENOSE_TAB", "0") or "0")
_SCREENSHOT_PATH = os.environ.get("ENOSE_SCREENSHOT", "")
_AUTO_ML_TASK = os.environ.get("ENOSE_AUTO_ML", "")
_AUTO_BENCH = os.environ.get("ENOSE_AUTO_BENCH", "") == "1"


def _minmax_list(col: np.ndarray) -> List[float]:
    fin = col[np.isfinite(col)]
    if len(fin) == 0:
        return [0.0] * len(col)
    lo = float(np.min(fin))
    hi = float(np.max(fin))
    if hi <= lo:
        return [0.0] * len(col)
    return ((col - lo) / (hi - lo)).tolist()


def _url_to_local(url: str) -> str:
    if url.startswith("file://"):
        return QUrl(url).toLocalFile()
    return url


@QmlElement
class Backend(QObject):
    """Unified QML Backend fulfilling Table 6.2 + all 5 SPS dashboard tabs."""

    metaChanged = Signal()
    dataChanged = Signal()
    recordListChanged = Signal()
    inspectChanged = Signal()
    advChanged = Signal()
    mlChanged = Signal()
    benchChanged = Signal()

    # Internal thread-safe result signals
    _mlDone = Signal(object)
    _benchDone = Signal(object)
    _figDone = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._mlDone.connect(self._apply_ml_result)
        self._benchDone.connect(self._apply_bench_result)
        self._figDone.connect(self._apply_fig_result)

        self._datasets_dir = _DEFAULT_DATASETS_DIR
        self._sample_dir = _SAMPLE_DATA_DIR
        self._status = "Siap. Pilih dataset atau buka berkas CSV terpadu."
        self._file_name = "(no file)"
        self._feature_text = ""

        # Active recording
        self._active_rec: Optional[loaders.Recording] = None
        self._active_ch = 0
        self._channels: List[str] = []
        self._fs = 1.0
        self._time = np.array([], dtype=np.float64)
        self._X = np.zeros((0, 0), dtype=np.float64)

        # Dataset browser cache
        self._cur_dataset_key = "explosives"
        self._cur_full_raw = False
        self._record_names: List[str] = []
        self._record_paths: List[Path] = []
        self._raw_cache: Dict[str, List[loaders.Recording]] = {}
        self._cur_raw_recs: List[loaders.Recording] = []

        # Compute engine
        self._engines = ["Python (NumPy)"]
        if has_rust_backend():
            self._engines.append("Rust (PyO3)")
        self._engine = "python"
        self._backend_name = self._engines[0]

        # Tab 1: Inspection state
        self._inspect_report = "Pilih rekaman dari daftar di atas untuk melihat inspeksi kualitas & gangguan."
        self._multi_chan_data: List[List[float]] = []
        self._multi_chan_labels: List[str] = []
        self._dt_axis: List[float] = []
        self._dt_values: List[float] = []

        # Tab 2: Core Filter & Signal Lab state (Table 6.2)
        self._arr: Dict[str, List[float]] = {
            "time": [],
            "raw": [],
            "filt": [],
            "causal": [],
            "specF": [],
            "specX": [],
            "specY": [],
            "respF": [],
            "respDb": [],
            "respGd": [],
        }

        # Tab 3: Convolution, Dynamics, Welch, STFT, Goertzel state
        self._auto_tau = 6.0
        self._adv_summary = "Pilih rekaman untuk melihat deteksi onset, kompensasi τ, Welch PSD, STFT & Goertzel."
        self._adv: Dict[str, Any] = {
            "signal": [],
            "comp": [],
            "onsetXs": [],
            "onsetYs": [],
            "centralDiff": [],
            "sgDiff": [],
            "onsetThresh": float("nan"),
            "xcorrLags": [],
            "xcorrVals": [],
            "welchF": [],
            "welchP": [],
            "stftRows": 0,
            "stftCols": 0,
            "stftVals": [],
            "stftTMin": 0.0,
            "stftTMax": 1.0,
            "stftFMax": 0.5,
        }

        # Tab 4: ML, PCA & Decision state
        self._ml_busy = False
        self._ml_report = "Pilih tugas dataset Bab 5 di atas lalu klik 'Jalankan Analisis ML & PCA'."
        self._ml: Dict[str, Any] = {
            "scatter_title": "PCA 2D / Scatter",
            "scatter_xlabel": "PC1",
            "scatter_ylabel": "PC2",
            "scatter_x": [],
            "scatter_y": [],
            "scatter_groups": [],
            "scatter_group_names": [],
            "scatter_shapes": [],
            "scatter_diagonal": False,
            "bar_title": "Perbandingan Metrik / Silhouette",
            "bar_xlabel": "",
            "bar_ylabel": "",
            "bar_horizontal": False,
            "bar_labels": [],
            "bar_values": [],
        }

        # Tab 5: Benchmark & Utilities state
        self._bench_busy = False
        self._bench_report = (
            "Klik 'Jalankan Benchmark Tabel 6.3' untuk mengukur waktu komputasi Python/NumPy "
            "vs Rust (PyO3) pada N=4096 sampel."
        )
        self._bench_labels: List[str] = []
        self._bench_py_ms: List[float] = []
        self._bench_rs_ms: List[float] = []

    # -----------------------------------------------------------------------
    # Table 6.2 & Header Properties
    # -----------------------------------------------------------------------
    @Property(str, notify=metaChanged)
    def status(self) -> str:
        return self._status

    @Property(str, notify=metaChanged)
    def fileName(self) -> str:
        return self._file_name

    @Property(str, notify=metaChanged)
    def activeDataset(self) -> str:
        return self._active_rec.dataset if self._active_rec is not None else self._cur_dataset_key

    @Property(str, notify=dataChanged)
    def featureText(self) -> str:
        return self._feature_text

    @Property(str, notify=metaChanged)
    def backendName(self) -> str:
        return self._backend_name

    @Property("QVariantList", notify=metaChanged)
    def engines(self) -> List[str]:
        return self._engines

    @Property("QVariantList", notify=metaChanged)
    def channels(self) -> List[str]:
        return self._channels

    @Property(float, notify=metaChanged)
    def fs(self) -> float:
        return self._fs

    @Property("QVariantList", notify=recordListChanged)
    def recordNames(self) -> List[str]:
        return self._record_names

    @Property("QVariantList", notify=dataChanged)
    def timeAxis(self) -> List[float]:
        return self._arr["time"]

    @Property("QVariantList", notify=dataChanged)
    def rawData(self) -> List[float]:
        return self._arr["raw"]

    @Property("QVariantList", notify=dataChanged)
    def filtData(self) -> List[float]:
        return self._arr["filt"]

    @Property("QVariantList", notify=dataChanged)
    def causalData(self) -> List[float]:
        return self._arr["causal"]

    @Property("QVariantList", notify=dataChanged)
    def specF(self) -> List[float]:
        return self._arr["specF"]

    @Property("QVariantList", notify=dataChanged)
    def specX(self) -> List[float]:
        return self._arr["specX"]

    @Property("QVariantList", notify=dataChanged)
    def specY(self) -> List[float]:
        return self._arr["specY"]

    @Property("QVariantList", notify=dataChanged)
    def respF(self) -> List[float]:
        return self._arr["respF"]

    @Property("QVariantList", notify=dataChanged)
    def respDb(self) -> List[float]:
        return self._arr["respDb"]

    @Property("QVariantList", notify=dataChanged)
    def respGd(self) -> List[float]:
        return self._arr["respGd"]

    # -----------------------------------------------------------------------
    # Tab 1: Inspection Properties
    # -----------------------------------------------------------------------
    @Property(str, notify=inspectChanged)
    def inspectReport(self) -> str:
        return self._inspect_report

    @Property("QVariantList", notify=inspectChanged)
    def multiChanData(self) -> List[List[float]]:
        return self._multi_chan_data

    @Property("QVariantList", notify=inspectChanged)
    def multiChanLabels(self) -> List[str]:
        return self._multi_chan_labels

    @Property("QVariantList", notify=inspectChanged)
    def dtAxis(self) -> List[float]:
        return self._dt_axis

    @Property("QVariantList", notify=inspectChanged)
    def dtValues(self) -> List[float]:
        return self._dt_values

    # -----------------------------------------------------------------------
    # Tab 3: Convolution, Dynamics, Welch & STFT Properties
    # -----------------------------------------------------------------------
    @Property(float, notify=advChanged)
    def autoTau(self) -> float:
        return self._auto_tau

    @Property(str, notify=advChanged)
    def advSummary(self) -> str:
        return self._adv_summary

    @Property("QVariantList", notify=advChanged)
    def advSignal(self) -> List[float]:
        return self._adv["signal"]

    @Property("QVariantList", notify=advChanged)
    def advComp(self) -> List[float]:
        return self._adv["comp"]

    @Property("QVariantList", notify=advChanged)
    def onsetXs(self) -> List[float]:
        return self._adv["onsetXs"]

    @Property("QVariantList", notify=advChanged)
    def onsetYs(self) -> List[float]:
        return self._adv["onsetYs"]

    @Property("QVariantList", notify=advChanged)
    def centralDiff(self) -> List[float]:
        return self._adv["centralDiff"]

    @Property("QVariantList", notify=advChanged)
    def sgDiff(self) -> List[float]:
        return self._adv["sgDiff"]

    @Property(float, notify=advChanged)
    def onsetThresh(self) -> float:
        return float(self._adv["onsetThresh"])

    @Property("QVariantList", notify=advChanged)
    def xcorrLags(self) -> List[float]:
        return self._adv["xcorrLags"]

    @Property("QVariantList", notify=advChanged)
    def xcorrVals(self) -> List[float]:
        return self._adv["xcorrVals"]

    @Property("QVariantList", notify=advChanged)
    def welchF(self) -> List[float]:
        return self._adv["welchF"]

    @Property("QVariantList", notify=advChanged)
    def welchP(self) -> List[float]:
        return self._adv["welchP"]

    @Property(int, notify=advChanged)
    def stftRows(self) -> int:
        return int(self._adv["stftRows"])

    @Property(int, notify=advChanged)
    def stftCols(self) -> int:
        return int(self._adv["stftCols"])

    @Property("QVariantList", notify=advChanged)
    def stftVals(self) -> List[float]:
        return self._adv["stftVals"]

    @Property(float, notify=advChanged)
    def stftTMin(self) -> float:
        return float(self._adv["stftTMin"])

    @Property(float, notify=advChanged)
    def stftTMax(self) -> float:
        return float(self._adv["stftTMax"])

    @Property(float, notify=advChanged)
    def stftFMax(self) -> float:
        return float(self._adv["stftFMax"])

    # -----------------------------------------------------------------------
    # Tab 4: ML & PCA Properties
    # -----------------------------------------------------------------------
    @Property(bool, notify=mlChanged)
    def mlBusy(self) -> bool:
        return self._ml_busy

    @Property(str, notify=mlChanged)
    def mlReport(self) -> str:
        return self._ml_report

    @Property(str, notify=mlChanged)
    def mlScatterTitle(self) -> str:
        return self._ml["scatter_title"]

    @Property(str, notify=mlChanged)
    def mlScatterXLabel(self) -> str:
        return self._ml["scatter_xlabel"]

    @Property(str, notify=mlChanged)
    def mlScatterYLabel(self) -> str:
        return self._ml["scatter_ylabel"]

    @Property("QVariantList", notify=mlChanged)
    def mlScatterX(self) -> List[float]:
        return self._ml["scatter_x"]

    @Property("QVariantList", notify=mlChanged)
    def mlScatterY(self) -> List[float]:
        return self._ml["scatter_y"]

    @Property("QVariantList", notify=mlChanged)
    def mlScatterGroups(self) -> List[int]:
        return self._ml["scatter_groups"]

    @Property("QVariantList", notify=mlChanged)
    def mlScatterGroupNames(self) -> List[str]:
        return self._ml["scatter_group_names"]

    @Property("QVariantList", notify=mlChanged)
    def mlScatterShapes(self) -> List[int]:
        return self._ml["scatter_shapes"]

    @Property(bool, notify=mlChanged)
    def mlScatterDiagonal(self) -> bool:
        return bool(self._ml["scatter_diagonal"])

    @Property(str, notify=mlChanged)
    def mlBarTitle(self) -> str:
        return self._ml["bar_title"]

    @Property(str, notify=mlChanged)
    def mlBarXLabel(self) -> str:
        return self._ml["bar_xlabel"]

    @Property(str, notify=mlChanged)
    def mlBarYLabel(self) -> str:
        return self._ml["bar_ylabel"]

    @Property(bool, notify=mlChanged)
    def mlBarHorizontal(self) -> bool:
        return bool(self._ml["bar_horizontal"])

    @Property("QVariantList", notify=mlChanged)
    def mlBarLabels(self) -> List[str]:
        return self._ml["bar_labels"]

    @Property("QVariantList", notify=mlChanged)
    def mlBarValues(self) -> List[float]:
        return self._ml["bar_values"]

    # -----------------------------------------------------------------------
    # Tab 5: Benchmark Properties
    # -----------------------------------------------------------------------
    @Property(bool, notify=benchChanged)
    def benchBusy(self) -> bool:
        return self._bench_busy

    @Property(str, notify=benchChanged)
    def benchReport(self) -> str:
        return self._bench_report

    @Property("QVariantList", notify=benchChanged)
    def benchLabels(self) -> List[str]:
        return self._bench_labels

    @Property("QVariantList", notify=benchChanged)
    def benchPyMs(self) -> List[float]:
        return self._bench_py_ms

    @Property("QVariantList", notify=benchChanged)
    def benchRsMs(self) -> List[float]:
        return self._bench_rs_ms

    # -----------------------------------------------------------------------
    # Internal Recording Activation & Inspection
    # -----------------------------------------------------------------------
    def _activate_recording(self, rec: loaders.Recording, display_name: str) -> None:
        self._active_rec = rec
        self._time = np.asarray(rec.time, dtype=np.float64)
        self._X = np.asarray(rec.X, dtype=np.float64)
        self._channels = list(rec.channels)
        self._fs = float(rec.fs) if rec.fs > 0 else 1.0
        self._file_name = display_name
        self._arr["time"] = self._time.tolist()

        # Run Ch. 1 inspection automatically
        insp = analysis.inspect_recording(rec)
        self._inspect_report = insp["report_text"]
        self._dt_axis = insp["dt_axis"].tolist()
        self._dt_values = insp["dt_values"].tolist()

        n_show = min(6, rec.n_channels)
        self._multi_chan_data = [_minmax_list(self._X[:, i]) for i in range(n_show)]
        self._multi_chan_labels = list(self._channels[:n_show])

        self._status = (
            f"{self._file_name} | dataset={rec.dataset} | N={rec.n_samples} x {rec.n_channels} | "
            f"fs={self._fs:.4g} Hz | engine: {self._backend_name}"
        )
        self.metaChanged.emit()
        self.inspectChanged.emit()

    # -----------------------------------------------------------------------
    # Slots: Startup, Dataset Selection & File I/O
    # -----------------------------------------------------------------------
    @Slot()
    def triggerAutoTasks(self) -> None:
        if _AUTO_ML_TASK:
            QTimer.singleShot(150, lambda: self.runMlTask(_AUTO_ML_TASK, True, "tetrahydrofuran"))
        if _AUTO_BENCH:
            QTimer.singleShot(150, self.runBenchmarkTask)

    @Slot(result=str)
    def initialFile(self) -> str:
        return _INITIAL_FILE

    @Slot(result=int)
    def initialTab(self) -> int:
        return _INITIAL_TAB

    @Slot(result=str)
    def screenshotPath(self) -> str:
        # Handled cleanly in main() via QQuickWindow.grabWindow()
        return ""

    @Slot(str, result=str)
    def normalizePath(self, url: str) -> str:
        return _url_to_local(url)

    @Slot(str)
    def saveGrabbedPath(self, url: str) -> None:
        if url.startswith("ERROR: "):
            self._status = f"Gagal menyimpan tangkapan layar ke {url[7:]}"
        else:
            self._status = f"Tangkapan layar disimpan ke {_url_to_local(url)}"
        self.metaChanged.emit()

    @Slot(str, result=bool)
    def saveFullCsv(self, url: str) -> bool:
        """Export active multi-channel recording as unified CSV."""
        try:
            if self._active_rec is None:
                self._status = "Tidak ada rekaman aktif untuk diekspor."
                self.metaChanged.emit()
                return False
            local = _url_to_local(url)
            loaders.save_unified_csv(self._active_rec, local)
            self._status = f"Rekaman multi-kanal ({self._active_rec.n_channels} kanal) diekspor ke {local}"
            self.metaChanged.emit()
            return True
        except Exception as exc:
            self._status = f"Gagal ekspor CSV terpadu: {exc}"
            self.metaChanged.emit()
            return False

    @Slot(str)
    def setEngine(self, label: str) -> None:
        if "rust" in label.lower() and has_rust_backend():
            self._engine = "rust"
            self._backend_name = "Rust (PyO3)"
        else:
            self._engine = "python"
            self._backend_name = "Python (NumPy)"
        self.metaChanged.emit()

    @Slot(str, bool)
    def selectDataset(self, key: str, full_raw: bool) -> None:
        self._cur_dataset_key = key
        self._cur_full_raw = full_raw
        self._record_paths = []
        self._cur_raw_recs = []

        if not full_raw:
            sub = self._sample_dir / key
            if sub.exists():
                files = sorted(sub.glob("*.csv"))
                self._record_paths = files
                self._record_names = [f.name for f in files]
                self.recordListChanged.emit()
                return

        # Load directly from raw 8-dataset folder (cached per dataset key)
        try:
            if key not in self._raw_cache:
                loader_fn = loaders.DATASET_LOADERS[key]
                self._status = f"Memuat dataset mentah '{key}'..."
                self.metaChanged.emit()
                if key == "calibration":
                    # Load first 60 recordings across batches for responsive browsing; ML loads full
                    self._raw_cache[key] = loaders.load_calibration(self._datasets_dir, max_files=60)
                else:
                    self._raw_cache[key] = loader_fn(self._datasets_dir)
            recs = self._raw_cache[key]
            self._cur_raw_recs = recs
            self._record_names = [
                f"{r.name} ({r.label})" if r.label else r.name for r in recs
            ]
        except Exception as exc:
            self._record_names = []
            self._status = f"Gagal memuat dataset '{key}': {exc}"
            self.metaChanged.emit()
        self.recordListChanged.emit()

    @Slot(int, result=bool)
    def loadRecordIndex(self, idx: int) -> bool:
        try:
            if not self._cur_full_raw and 0 <= idx < len(self._record_paths):
                fp = self._record_paths[idx]
                rec = loaders.load_unified_csv(fp)
                self._activate_recording(rec, fp.name)
                return True
            if 0 <= idx < len(self._cur_raw_recs):
                rec = self._cur_raw_recs[idx]
                self._activate_recording(rec, f"{rec.name} [{rec.dataset}]")
                return True
            return False
        except Exception as exc:
            self._status = f"Gagal membuka rekaman #{idx}: {exc}"
            self.metaChanged.emit()
            return False

    @Slot(str, result=bool)
    def openFile(self, url: str) -> bool:
        try:
            local = _url_to_local(url)
            rec = loaders.load_unified_csv(local)
            self._activate_recording(rec, Path(local).name)
            return True
        except Exception as exc:
            self._status = f"Error loading file: {exc}"
            self.metaChanged.emit()
            return False

    @Slot(str, result=bool)
    def saveCsv(self, url: str) -> bool:
        """Export current channel (raw after baseline + filtered) as unified CSV (Ex. 3, p. 31)."""
        try:
            if self._active_rec is None or not self._arr["filt"]:
                self._status = "Tidak ada sinyal terfilter untuk diekspor."
                self.metaChanged.emit()
                return False
            local = _url_to_local(url)
            ch_name = (
                self._channels[self._active_ch]
                if self._active_ch < len(self._channels)
                else f"ch{self._active_ch}"
            )
            X_out = np.column_stack([
                np.asarray(self._arr["raw"], dtype=np.float64),
                np.asarray(self._arr["filt"], dtype=np.float64),
            ])
            rec_out = loaders.Recording(
                dataset=self._active_rec.dataset,
                name=f"{self._active_rec.name}_filtered",
                time=self._time,
                X=X_out,
                channels=[f"{ch_name}_raw", f"{ch_name}_filtered"],
                fs=self._fs,
                label=self._active_rec.label,
            )
            loaders.save_unified_csv(rec_out, local)
            self._status = f"Sinyal terfilter diekspor ke {local}"
            self.metaChanged.emit()
            return True
        except Exception as exc:
            self._status = f"Gagal ekspor CSV: {exc}"
            self.metaChanged.emit()
            return False

    # -----------------------------------------------------------------------
    # Slots: Tab 2 Filter & Signal Lab (Table 6.2 + Extended)
    # -----------------------------------------------------------------------
    @Slot(int, str, str, int, float, int, float, bool, str)
    def process(
        self,
        ch: int,
        baseline: str,
        filt: str,
        size: int,
        cutoff: float,
        order: int,
        sigma: float,
        zp: bool,
        win: str,
    ) -> None:
        self.processExtended(ch, baseline, 10, filt, size, cutoff, min(0.95, cutoff + 0.25), order, sigma, zp, win, False)

    @Slot(int, str, int, str, int, float, float, int, float, bool, str, bool)
    def processExtended(
        self,
        ch: int,
        baseline: str,
        n_base: int,
        filt: str,
        size: int,
        cutoff: float,
        cutoff2: float,
        order: int,
        sigma: float,
        zp: bool,
        win: str,
        show_causal: bool,
    ) -> None:
        if self._X.size == 0 or ch < 0 or ch >= self._X.shape[1]:
            return
        self._active_ch = ch
        try:
            col = self._X[:, ch].copy()
            if not np.all(np.isfinite(col)):
                med = float(np.nanmedian(col)) if np.any(np.isfinite(col)) else 0.0
                col = np.where(np.isfinite(col), col, med)

            out = pipeline.run(
                col,
                self._fs,
                baseline=baseline,
                n_base=n_base,
                filt=filt,
                size=size,
                cutoff=cutoff,
                cutoff2=cutoff2,
                order=order,
                sigma=sigma,
                zero_phase=zp,
                spec_window=win,
                backend=self._engine,
            )

            causal_list: List[float] = []
            if show_causal and zp:
                out_c = pipeline.run(
                    col,
                    self._fs,
                    baseline=baseline,
                    n_base=n_base,
                    filt=filt,
                    size=size,
                    cutoff=cutoff,
                    cutoff2=cutoff2,
                    order=order,
                    sigma=sigma,
                    zero_phase=False,
                    spec_window=win,
                    backend=self._engine,
                )
                causal_list = out_c["filtered"].tolist()

            self._arr["time"] = self._time.tolist()
            self._arr["raw"] = out["raw"].tolist()
            self._arr["filt"] = out["filtered"].tolist()
            self._arr["causal"] = causal_list
            self._arr["specF"] = out["spec_f"].tolist()
            self._arr["specX"] = out["spec_raw_db"].tolist()
            self._arr["specY"] = out["spec_filt_db"].tolist()
            self._arr["respF"] = out["resp_f"].tolist()
            self._arr["respDb"] = out["resp_db"].tolist()
            self._arr["respGd"] = out["resp_gd"].tolist()

            lines = [f"{k:<22} {v:10.5g}" for k, v in out["features"].items()]
            snr_str = f"{out['snr_db']:.3f}" if np.isfinite(out["snr_db"]) else "inf"
            lines.append(f"{'SNR (raw vs filt) dB':<22} {snr_str:>10}")
            lines.append(f"{'filter taps b / a':<22} {len(out['b'])} / {len(out['a'])}")
            lines.append(f"{'compute time (ms)':<22} {out['compute_ms']:10.3f}")
            self._feature_text = "\n".join(lines)

            ch_name = self._channels[ch] if ch < len(self._channels) else str(ch)
            self._status = f"{self._file_name} | channel {ch_name} | filter={filt} | engine: {self._backend_name}"
            self.metaChanged.emit()
            self.dataChanged.emit()
        except Exception as exc:
            self._status = f"Process error: {exc}"
            self.metaChanged.emit()

    # -----------------------------------------------------------------------
    # Slots: Tab 3 Convolution, Dynamics, Welch, STFT & Goertzel
    # -----------------------------------------------------------------------
    @Slot(int, int, float, float, int, int, int, int, float, float)
    def computeAdvanced(
        self,
        ch: int,
        sg_win: int,
        mad_k: float,
        tau: float,
        tmpl_start: int,
        tmpl_len: int,
        welch_seg: int,
        stft_win: int,
        stft_overlap: float,
        goertzel_norm: float,
    ) -> None:
        if self._X.size == 0 or ch < 0 or ch >= self._X.shape[1]:
            return
        try:
            col = self._X[:, ch].copy()
            if not np.all(np.isfinite(col)):
                med = float(np.nanmedian(col)) if np.any(np.isfinite(col)) else 0.0
                col = np.where(np.isfinite(col), col, med)

            n = len(col)
            dt = 1.0 / self._fs
            # 1. Onset detection (Ch. 2.4)
            det = dsp.detect_onsets(col, fs=self._fs, sg_window=sg_win, sg_poly=2, mad_thresh=mad_k)
            on_idx = det["onset_indices"]
            onset_xs = [float(self._time[i]) for i in on_idx if i < n]
            onset_ys = [float(col[i]) for i in on_idx if i < n]

            # 2. Dynamic compensation (Ch. 2.6)
            self._auto_tau = dsp.estimate_tau(col, dt=dt)
            comp = dsp.compensate_first_order(col, tau=tau, dt=dt, sg_window=sg_win, sg_poly=2)

            # 3. Normalized cross-correlation / matched filter (Ch. 2.5)
            s0 = min(max(0, tmpl_start), max(0, n - 4))
            tlen = min(max(4, tmpl_len), max(4, n - s0))
            tmpl = col[s0:s0 + tlen] - float(np.mean(col[s0:s0 + tlen]))
            xc_sig = col - float(np.mean(col))
            lags, rxy = dsp.xcorr(xc_sig, tmpl)

            # 4. Welch PSD (Ch. 3.4)
            seg_eff = min(max(8, welch_seg), n)
            wf, wp = dsp.welch(col, fs=self._fs, nperseg=seg_eff, noverlap=seg_eff // 2, win="hann")

            # 5. Goertzel single-bin DFT (Ch. 3.2.1)
            f_target = goertzel_norm * (0.5 * self._fs)
            k_bin = f_target * n / self._fs
            gz = dsp.goertzel(col - float(np.mean(col)), k_bin)
            gz_mag = abs(gz)
            gz_db = 20.0 * np.log10(max(gz_mag, 1e-12))

            # 6. STFT spectrogram (Ch. 3.5 & Ex. 4 p. 31)
            sw = min(max(8, stft_win), n)
            hop = max(1, int(round(sw * (1.0 - min(0.95, max(0.05, stft_overlap))))))
            if n >= sw:
                st_t, st_f, S = dsp.stft(col - float(np.mean(col)), fs=self._fs, win_len=sw, hop=hop, win="hann")
                S_db = 20.0 * np.log10(np.maximum(np.abs(S), 1e-12))  # (frames, freq_bins)
                # Transpose to (freq_bins, frames) row-major for HeatmapPlot
                mat = S_db.T
                stft_rows, stft_cols = mat.shape
                stft_vals = mat.ravel().tolist()
                stft_tmin = float(st_t[0]) if len(st_t) else 0.0
                stft_tmax = float(st_t[-1]) if len(st_t) else 1.0
                stft_fmax = float(st_f[-1]) if len(st_f) else 0.5 * self._fs
            else:
                stft_rows, stft_cols, stft_vals = 0, 0, []
                stft_tmin, stft_tmax, stft_fmax = 0.0, 1.0, 0.5 * self._fs

            self._adv = {
                "signal": col.tolist(),
                "comp": comp.tolist(),
                "onsetXs": onset_xs,
                "onsetYs": onset_ys,
                "centralDiff": det["central_diff"].tolist(),
                "sgDiff": det["sg_diff"].tolist(),
                "onsetThresh": float(det["threshold"]),
                "xcorrLags": lags.astype(np.float64).tolist(),
                "xcorrVals": rxy.tolist(),
                "welchF": wf.tolist(),
                "welchP": wp.tolist(),
                "stftRows": stft_rows,
                "stftCols": stft_cols,
                "stftVals": stft_vals,
                "stftTMin": stft_tmin,
                "stftTMax": stft_tmax,
                "stftFMax": stft_fmax,
            }

            self._adv_summary = "\n".join([
                f"Onset terdeteksi : {len(onset_xs)} titik (ambang={det['threshold']:.4g})",
                f"Estimasi tau auto: {self._auto_tau:.2f} s | aktif: {tau:.1f} s",
                f"Matched filter   : templat [{s0}:{s0 + tlen}], max r = {float(np.max(rxy)):.3f}",
                f"Welch PSD        : nperseg={seg_eff}, peak f = {float(wf[np.argmax(wp)]):.4f} Hz",
                f"Goertzel target  : f={f_target:.4f} Hz (k={k_bin:.2f})",
                f"  |X(k)|         : {gz_mag:.4g} ({gz_db:.1f} dB)",
                f"STFT grid        : {stft_rows} bin freq x {stft_cols} frame",
            ])
            self.advChanged.emit()
        except Exception as exc:
            self._adv_summary = f"Error analisis lanjut: {exc}"
            self.advChanged.emit()

    # -----------------------------------------------------------------------
    # Slots: Tab 4 Async ML & PCA (Bab 5)
    # -----------------------------------------------------------------------
    @Slot(str, bool, str)
    def runMlTask(self, task: str, use_filter: bool, ref_chem: str) -> None:
        if self._ml_busy:
            return
        self._ml_busy = True
        self._ml_report = f"Sedang menjalankan eksperimen Bab 5 untuk '{task}'..."
        self.mlChanged.emit()

        def _worker() -> None:
            try:
                res = analysis.run_ml_experiment(
                    self._datasets_dir, task=task, use_filter=use_filter, ref_chemical=ref_chem
                )
                self._mlDone.emit({"ok": True, "data": res})
            except Exception as exc:
                self._mlDone.emit({"ok": False, "error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_ml_result(self, payload: Dict[str, Any]) -> None:
        self._ml_busy = False
        if not payload.get("ok"):
            self._ml_report = f"Gagal menjalankan analisis ML: {payload.get('error')}"
            self.mlChanged.emit()
            return
        d = payload["data"]
        sc = d["scatter"]
        self._ml = {
            "scatter_title": d["scatter_title"],
            "scatter_xlabel": d["scatter_xlabel"],
            "scatter_ylabel": d["scatter_ylabel"],
            "scatter_x": sc["x"],
            "scatter_y": sc["y"],
            "scatter_groups": sc["groups"],
            "scatter_group_names": sc["group_names"],
            "scatter_shapes": sc["shapes"],
            "scatter_diagonal": d["scatter_diagonal"],
            "bar_title": d["bar_title"],
            "bar_xlabel": d["bar_xlabel"],
            "bar_ylabel": d["bar_ylabel"],
            "bar_horizontal": d["bar_horizontal"],
            "bar_labels": d["bar_labels"],
            "bar_values": d["bar_values"],
        }
        self._ml_report = d["report"]
        self._status = f"Analisis ML '{d['task']}' selesai."
        self.metaChanged.emit()
        self.mlChanged.emit()

    # -----------------------------------------------------------------------
    # Slots: Tab 5 Async Benchmark & Reproducible Figures (Bab 6 & 7)
    # -----------------------------------------------------------------------
    @Slot()
    def runBenchmarkTask(self) -> None:
        if self._bench_busy:
            return
        self._bench_busy = True
        self._bench_report = "Menjalankan benchmark Tabel 6.3 (N=4096, DFT N=512)..."
        self.benchChanged.emit()

        def _worker() -> None:
            try:
                res = analysis.run_benchmark(n=4096, n_dft=512, repeats=3)
                self._benchDone.emit({"ok": True, "data": res})
            except Exception as exc:
                self._benchDone.emit({"ok": False, "error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_bench_result(self, payload: Dict[str, Any]) -> None:
        self._bench_busy = False
        if not payload.get("ok"):
            self._bench_report = f"Benchmark error: {payload.get('error')}"
            self.benchChanged.emit()
            return
        d = payload["data"]
        self._bench_labels = d["labels"]
        self._bench_py_ms = d["py_ms"]
        self._bench_rs_ms = d["rs_ms"]
        self._bench_report = d["report"]
        self._status = "Benchmark Tabel 6.3 selesai."
        self.metaChanged.emit()
        self.benchChanged.emit()

    @Slot()
    def runMakeFigures(self) -> None:
        if self._bench_busy:
            return
        self._bench_busy = True
        self._bench_report = "Menghasilkan ulang figur modul ke folder ebook/ ..."
        self.benchChanged.emit()

        def _worker() -> None:
            try:
                out_dir = _PROJECT_ROOT / "ebook"
                saved = analysis.generate_module_figures(self._datasets_dir, out_dir)
                names = "\n".join(f"  - {p}" for p in saved)
                self._figDone.emit(f"Figur berhasil diperbarui di {out_dir}:\n{names}")
            except Exception as exc:
                self._figDone.emit(f"Gagal menghasilkan figur: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_fig_result(self, msg: str) -> None:
        self._bench_busy = False
        self._bench_report = msg
        self._status = "Generasi figur selesai."
        self.metaChanged.emit()
        self.benchChanged.emit()


def main() -> int:
    global _INITIAL_FILE, _INITIAL_TAB
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--tab" and i + 1 < len(args):
            _INITIAL_TAB = int(args[i + 1])
            i += 2
        elif not args[i].startswith("--") and not _INITIAL_FILE:
            _INITIAL_FILE = str(Path(args[i]).resolve())
            i += 1
        else:
            i += 1

    os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Fusion")
    if _SCREENSHOT_PATH and os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        os.environ.setdefault("QT_QUICK_BACKEND", "software")
        if os.name == "nt":
            os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

    app = QGuiApplication(sys.argv)
    engine = QQmlApplicationEngine()
    qml_path = _QML_DIR / "Main.qml"
    engine.load(QUrl.fromLocalFile(str(qml_path)))
    if not engine.rootObjects():
        return 1

    root_win = engine.rootObjects()[0]

    if _SCREENSHOT_PATH:
        delay_ms = int(os.environ.get("ENOSE_SCREENSHOT_DELAY", "600"))

        def _capture_and_quit() -> None:
            if isinstance(root_win, QQuickWindow):
                img = root_win.grabWindow()
                img.save(_SCREENSHOT_PATH)
            app.quit()

        QTimer.singleShot(delay_ms, _capture_and_quit)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
