"""Loaders for all eight public e-nose datasets plus unified CSV I/O.

Each recording is returned as a `Recording` dataclass with uniform attributes:
`dataset`, `name`, `time`, `X` (N x C), `channels`, `fs`, `label`, `meta`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import h5py
import numpy as np
import openpyxl
import pandas as pd


CALIBRATION_CHEM_MAP: Dict[str, str] = {
    "bingtong": "acetone",
    "jiaben": "toluene",
    "jiaquan": "formaldehyde",
    "yisuanyizhi": "ethyl acetate",
    "yisuan": "acetic acid",
    "yichun": "ethanol",
    "anqi": "ammonia",
    "zhengjiwan": "n-hexane",
    "yiquan": "acetaldehyde",
    "zhengdingan": "n-butylamine",
    "silvyixi": "tetrachloroethylene",
    "siqingfunan": "tetrahydrofuran",
    "ben": "benzene",
    "yibingcun": "isopropanol",
}


@dataclass
class Recording:
    dataset: str
    name: str
    time: np.ndarray
    X: np.ndarray
    channels: List[str]
    fs: float
    label: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.X.shape[1]) if self.X.ndim == 2 else 0


def _winpath(p: Path) -> str:
    """Use Windows extended-length prefix for paths exceeding MAX_PATH (260 chars)."""
    s = os.path.abspath(str(p))
    if os.name == "nt" and len(s) >= 240 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def _find_subdir(root: Path, keywords: Sequence[str]) -> Path:
    root = Path(root)
    for child in sorted(root.iterdir()):
        if child.is_dir():
            low = child.name.lower()
            if all(kw.lower() in low for kw in keywords):
                return child
    raise FileNotFoundError(f"Could not find dataset folder matching {keywords} in {root}")


# ---------------------------------------------------------------------------
# Unified CSV I/O (Section 1.5, Code 1.1)
# ---------------------------------------------------------------------------

def save_unified_csv(rec: Recording, path: Path | str) -> Path:
    """Write a Recording to the unified CSV format with metadata header."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header_meta = (
        f"# dataset={rec.dataset}; name={rec.name}; label={rec.label}; fs={rec.fs:.10g}\n"
    )
    cols = ["time_s"] + list(rec.channels)
    with open(_winpath(out), "w", encoding="utf-8", newline="") as f:
        f.write(header_meta)
        f.write(",".join(cols) + "\n")
        for i in range(rec.n_samples):
            t_val = f"{rec.time[i]:.10g}"
            row_vals = [f"{float(v):.10g}" for v in rec.X[i]]
            f.write(t_val + "," + ",".join(row_vals) + "\n")
    return out


def load_unified_csv(path: Path | str) -> Recording:
    """Read a unified CSV file back into a Recording."""
    p = Path(path)
    dataset = "unknown"
    name = p.stem
    label = ""
    fs = 1.0
    header: Optional[List[str]] = None
    times: List[float] = []
    rows: List[List[float]] = []

    with open(_winpath(p), "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                for part in s[1:].split(";"):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        k, v = k.strip(), v.strip()
                        if k == "dataset":
                            dataset = v
                        elif k == "name":
                            name = v
                        elif k == "label":
                            label = v
                        elif k == "fs":
                            try:
                                parsed = float(v)
                                if parsed > 0:
                                    fs = parsed
                            except ValueError:
                                pass
                continue
            if header is None:
                header = [c.strip() for c in s.split(",")]
                continue
            parts = s.split(",")
            if len(parts) < len(header):
                continue
            try:
                times.append(float(parts[0]))
                rows.append([float(x) for x in parts[1:len(header)]])
            except ValueError:
                continue

    if header is None or len(header) < 2:
        raise ValueError(f"Invalid unified CSV (missing header): {p}")
    X = np.asarray(rows, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(0, len(header) - 1)
    return Recording(
        dataset=dataset,
        name=name,
        time=np.asarray(times, dtype=np.float64),
        X=X,
        channels=header[1:],
        fs=fs,
        label=label,
        meta={"source": str(p)},
    )


# ---------------------------------------------------------------------------
# 1. Beef cuts spoilage (12 sheets, 11 MOS sensors, Ts = 60 s)
# ---------------------------------------------------------------------------

def load_beef(root: Path | str) -> List[Recording]:
    folder = _find_subdir(Path(root), ["beef", "cuts"])
    xlsx = next(folder.glob("*.xlsx"))
    wb = openpyxl.load_workbook(_winpath(xlsx), read_only=True, data_only=True)
    recs: List[Recording] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows_iter = ws.iter_rows(values_only=True)
            header = [str(c).strip() if c is not None else "" for c in next(rows_iter)]
            sensor_idx = [i for i, h in enumerate(header) if h.upper().startswith("MQ")]
            channels = [header[i] for i in sensor_idx]
            minutes: List[float] = []
            tvc_vals: List[float] = []
            qual_vals: List[int] = []
            data_rows: List[List[float]] = []

            for r in rows_iter:
                if r is None or r[0] is None:
                    continue
                try:
                    m_val = float(r[0])
                    tvc = float(r[1]) if r[1] is not None else float("nan")
                    lbl = r[2]
                    if lbl is None or isinstance(lbl, str):
                        if tvc < 3.0:
                            q = 1
                        elif tvc < 4.0:
                            q = 2
                        elif tvc < 5.0:
                            q = 3
                        else:
                            q = 4
                    else:
                        q = int(round(float(lbl)))
                    s_row = [float(r[i]) for i in sensor_idx]
                except (TypeError, ValueError):
                    continue
                minutes.append(m_val)
                tvc_vals.append(tvc)
                qual_vals.append(q)
                data_rows.append(s_row)

            if not data_rows:
                continue
            time_s = (np.asarray(minutes, dtype=np.float64) - minutes[0]) * 60.0
            recs.append(
                Recording(
                    dataset="beef",
                    name=sheet_name.replace(" ", "_"),
                    time=time_s,
                    X=np.asarray(data_rows, dtype=np.float64),
                    channels=channels,
                    fs=1.0 / 60.0,
                    label=sheet_name,
                    meta={
                        "tvc": np.asarray(tvc_vals, dtype=np.float64),
                        "quality": np.asarray(qual_vals, dtype=np.int64),
                    },
                )
            )
    finally:
        wb.close()
    return recs


# ---------------------------------------------------------------------------
# 2. Pork adulteration (420 CSVs, 8 MOS + Temp/RH, Ts = 2 s -> fs = 0.5 Hz)
# ---------------------------------------------------------------------------

def load_pork(root: Path | str, include_env: bool = False) -> List[Recording]:
    folder = _find_subdir(Path(root), ["pork"])
    data_dir = folder / "Data_Pork_Adulteration"
    if not data_dir.exists():
        data_dir = folder
    all_channels = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138", "Temp", "RH"]
    n_cols = 10 if include_env else 8
    channels = all_channels[:n_cols]

    recs: List[Recording] = []
    for fp in sorted(data_dir.glob("S*.csv")):
        if fp.name.startswith("._"):
            continue
        arr = np.loadtxt(_winpath(fp), delimiter=",", dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        X = arr[:, :n_cols]
        stem = fp.stem
        comp = stem.split("_")[0]
        rep = int(stem.split("_")[1]) if "_" in stem and stem.split("_")[1].isdigit() else 0
        t = np.arange(len(X), dtype=np.float64) * 2.0
        recs.append(
            Recording(
                dataset="pork",
                name=stem,
                time=t,
                X=X,
                channels=list(channels),
                fs=0.5,
                label=comp,
                meta={"pork_pct": int(comp[1:]) if comp[1:].isdigit() else -1, "repeat": rep},
            )
        )
    return recs


# ---------------------------------------------------------------------------
# 3. NH3/H2 mixture (35 mixtures, 10 normalized channels, N = 1501, fs = 1.0)
# ---------------------------------------------------------------------------

def load_nh3h2(root: Path | str) -> List[Recording]:
    folder = _find_subdir(Path(root), ["nh3h2"])
    csv_path = next(folder.glob("*.csv"))
    df = pd.read_csv(_winpath(csv_path))
    feat_cols = [c for c in df.columns if c.lower().startswith("feature")]
    channels = [f"F{i + 1:02d}" for i in range(len(feat_cols))]

    recs: List[Recording] = []
    for lbl, grp in df.groupby("Label", sort=True):
        X = grp[feat_cols].to_numpy(dtype=np.float64)
        gas_a = float(grp["Gas A"].iloc[0])
        gas_b = float(grp["Gas B"].iloc[0])
        t = np.arange(len(X), dtype=np.float64)
        recs.append(
            Recording(
                dataset="nh3h2",
                name=f"mix_{int(lbl):02d}_NH3_{int(gas_a)}_H2_{int(gas_b)}",
                time=t,
                X=X,
                channels=list(channels),
                fs=1.0,
                label=f"NH3={int(gas_a)},H2={int(gas_b)}",
                meta={"mix_id": int(lbl), "nh3_ppm": gas_a, "h2_ppm": gas_b},
            )
        )
    return recs


# ---------------------------------------------------------------------------
# 4. Mixed explosives (420 records, 6 MOX + Temp, N = 300, fs = 1.0 Hz)
# ---------------------------------------------------------------------------

def load_explosives(root: Path | str, include_temp: bool = True) -> List[Recording]:
    folder = _find_subdir(Path(root), ["explosives"])
    sub = folder / "mixed_explosives_dataset"
    if not sub.exists():
        sub = folder
    h5_path = next(sub.glob("*.h5"))
    lbl_path = next(sub.glob("*labels*.txt"))

    with open(_winpath(lbl_path), "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f if line.strip()]

    with h5py.File(_winpath(h5_path), "r") as hf:
        key = list(hf.keys())[0]
        raw = np.asarray(hf[key][:], dtype=np.float64)  # (420, 7, 300)

    all_channels = ["MOX1", "MOX2", "MOX3", "MOX4", "MOX5", "MOX6", "Temp"]
    n_ch = 7 if include_temp else 6
    channels = all_channels[:n_ch]

    recs: List[Recording] = []
    n_rec = min(raw.shape[0], len(labels))
    for i in range(n_rec):
        X = raw[i, :n_ch, :].T.copy()  # (300, C)
        t = np.arange(X.shape[0], dtype=np.float64)
        recs.append(
            Recording(
                dataset="explosives",
                name=f"expl_{i:03d}",
                time=t,
                X=X,
                channels=list(channels),
                fs=1.0,
                label=labels[i],
                meta={"index": i, "binary": 1 if labels[i].lower() == "explosives" else 0},
            )
        )
    return recs


# ---------------------------------------------------------------------------
# 5. Polymer vapour array (1 record, 56 sensors = 8 IDA x 7, N = 3800, Ts = 30 s)
# ---------------------------------------------------------------------------

def load_polymer(root: Path | str) -> List[Recording]:
    folder = _find_subdir(Path(root), ["spiking", "vapor"])
    xlsx = next(folder.glob("*.xlsx"))
    wb = openpyxl.load_workbook(_winpath(xlsx), read_only=True, data_only=True)
    try:
        ws = wb[wb.sheetnames[0]]
        rows_iter = ws.iter_rows(values_only=True)
        row_ida = list(next(rows_iter))
        row_sen = list(next(rows_iter))

        channels: List[str] = []
        current_ida = 1
        for i in range(len(row_sen)):
            ida_cell = row_ida[i] if i < len(row_ida) else None
            if ida_cell is not None and str(ida_cell).strip():
                digits = "".join(ch for ch in str(ida_cell) if ch.isdigit())
                if digits:
                    current_ida = int(digits)
            sen_cell = str(row_sen[i]).strip() if row_sen[i] is not None else f"{(i % 7) + 1}"
            s_digits = "".join(ch for ch in sen_cell if ch.isdigit()) or str((i % 7) + 1)
            channels.append(f"IDA{current_ida}-S{s_digits}")

        data_rows: List[List[float]] = []
        for r in rows_iter:
            if r is None or r[0] is None:
                continue
            try:
                data_rows.append([float(v) for v in r[:len(channels)]])
            except (TypeError, ValueError):
                continue
    finally:
        wb.close()

    X = np.asarray(data_rows, dtype=np.float64)
    t = np.arange(X.shape[0], dtype=np.float64) * 30.0
    return [
        Recording(
            dataset="polymer",
            name="polymer_array_31h",
            time=t,
            X=X,
            channels=channels,
            fs=1.0 / 30.0,
            label="47_cycles",
            meta={"cycles": 47, "ts_s": 30.0},
        )
    ]


# ---------------------------------------------------------------------------
# 6. Staircase thermal modulation OB (99 records, 30 MOS x 15 heater voltages)
# ---------------------------------------------------------------------------

def load_ob(root: Path | str) -> List[Recording]:
    folder = _find_subdir(Path(root), ["staircase", "thermal"])
    data_df = pd.read_excel(_winpath(folder / "data.xlsx"), header=None)
    label_df = pd.read_excel(_winpath(folder / "label.xlsx"), header=None)
    arr = data_df.to_numpy(dtype=np.float64)  # (99, 450)
    labels = label_df.iloc[:, 0].to_numpy()

    # 30 sensors x 15 heater voltage steps (2.6 V to 5.4 V, step 0.2 V)
    n_steps = 15
    n_sensors = arr.shape[1] // n_steps
    voltages = np.linspace(2.6, 5.4, n_steps)
    channels = [f"S{i + 1:02d}" for i in range(n_sensors)]

    recs: List[Recording] = []
    for idx in range(arr.shape[0]):
        # Reshape (n_sensors, n_steps) -> transpose to (n_steps, n_sensors)
        X = arr[idx].reshape(n_sensors, n_steps).T.copy()
        lbl = f"odor_{int(labels[idx]):02d}"
        recs.append(
            Recording(
                dataset="ob",
                name=f"ob_{idx + 1:03d}_{lbl}",
                time=voltages.copy(),
                X=X,
                channels=list(channels),
                fs=5.0,  # 1 / 0.2 V
                label=lbl,
                meta={"odor_id": int(labels[idx]), "axis_unit": "heater_voltage_V"},
            )
        )
    return recs


# ---------------------------------------------------------------------------
# 7. Calibration chemicals (418 records, 39 gas + 7 env, 2 batches, fs = 1 Hz)
# ---------------------------------------------------------------------------

def load_calibration(
    root: Path | str,
    include_env: bool = False,
    max_files: Optional[int] = None,
) -> List[Recording]:
    folder = _find_subdir(Path(root), ["calibration", "silhouette"])
    ds_root = folder / "data" / "dataset"
    if not ds_root.exists():
        ds_root = folder

    # jiaozhun = Batch 1 (Dec 2021), jiaozhdf = Batch 2 (Apr 2022)
    batch_dirs = [
        ("batch1_202112", ds_root / "jiaozhun"),
        ("batch2_202204", ds_root / "jiaozhdf"),
    ]
    gas_channels = [f"G{i + 1:02d}" for i in range(39)]
    env_channels = [f"E{i + 1:02d}" for i in range(7)]
    channels = gas_channels + env_channels if include_env else gas_channels

    recs: List[Recording] = []
    for batch_name, bdir in batch_dirs:
        if not bdir.exists():
            continue
        for fp in sorted(bdir.glob("*.txt")):
            if max_files is not None and len(recs) >= max_files:
                return recs
            rows_num: List[List[float]] = []
            with open(_winpath(fp), "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    toks = line.strip().split()
                    if len(toks) < 51:
                        continue
                    try:
                        # cols 5..12 = 7 environmental; cols 12..51 = 39 gas sensors
                        gas = [float(v) for v in toks[12:51]]
                        if include_env:
                            env = [float(v) for v in toks[5:12]]
                            rows_num.append(gas + env)
                        else:
                            rows_num.append(gas)
                    except ValueError:
                        continue
            if len(rows_num) < 10:
                continue
            X = np.asarray(rows_num, dtype=np.float64)
            parts = fp.stem.split("-")
            pinyin = parts[1] if len(parts) > 1 else "unknown"
            chem = CALIBRATION_CHEM_MAP.get(pinyin, pinyin)
            conc = parts[2] if len(parts) > 2 else ""
            t = np.arange(X.shape[0], dtype=np.float64)
            recs.append(
                Recording(
                    dataset="calibration",
                    name=fp.stem,
                    time=t,
                    X=X,
                    channels=list(channels),
                    fs=1.0,
                    label=chem,
                    meta={
                        "batch": batch_name,
                        "pinyin": pinyin,
                        "concentration": conc,
                        "has_saturation": bool(np.any(X < -1000.0)),
                    },
                )
            )
    return recs


# ---------------------------------------------------------------------------
# 8. Fruit/vegetable quality (10 commodities, 3 MOS + 6 NIR, non-uniform time)
# ---------------------------------------------------------------------------

def load_fruit(root: Path | str) -> List[Recording]:
    folder = _find_subdir(Path(root), ["fruits", "vegetables"])
    ds_root = folder / "Dataset"
    if not ds_root.exists():
        ds_root = folder

    recs: List[Recording] = []
    for category_dir in sorted(p for p in ds_root.iterdir() if p.is_dir()):
        for comm_dir in sorted(p for p in category_dir.iterdir() if p.is_dir()):
            commodity = comm_dir.name
            gas_files = {
                "MQ4": next(comm_dir.glob("mq4-*.csv"), None),
                "MQ135": next(comm_dir.glob("mq135-*.csv"), None),
                "TGS2602": next(comm_dir.glob("tgs2602-*.csv"), None),
            }
            per_unit: Dict[str, Dict[str, List[tuple[float, float, str]]]] = {}

            for sensor_name, fp in gas_files.items():
                if fp is None:
                    continue
                df = pd.read_csv(_winpath(fp))
                ts = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
                if "label" in df.columns:
                    lbl_col = df["label"].fillna("unknown")
                elif "level" in df.columns:
                    lbl_col = df["level"].fillna("unknown")
                else:
                    lbl_col = ["unknown"] * len(df)
                for val_raw, t_val, lbl in zip(df["value"], ts, lbl_col):
                    if pd.isna(t_val) or not isinstance(val_raw, str) or ":" not in val_raw:
                        continue
                    unit, num_s = val_raw.split(":", 1)
                    unit = unit.strip()
                    try:
                        num = float(num_s.strip())
                    except ValueError:
                        continue
                    per_unit.setdefault(unit, {}).setdefault(sensor_name, []).append(
                        (t_val.timestamp(), num, str(lbl).strip())
                    )

            for unit, sens_map in sorted(per_unit.items()):
                # Align on MQ4 timestamps (or the sensor with most entries)
                ref_key = "MQ4" if "MQ4" in sens_map else max(sens_map, key=lambda k: len(sens_map[k]))
                ref_rows = sorted(sens_map[ref_key], key=lambda item: item[0])
                if len(ref_rows) < 2:
                    continue
                t0 = ref_rows[0][0]
                t_ref = np.asarray([r[0] - t0 for r in ref_rows], dtype=np.float64)
                lbls = [r[2] for r in ref_rows]

                channels = ["MQ4", "MQ135", "TGS2602"]
                cols: List[np.ndarray] = []
                for ch in channels:
                    if ch in sens_map and len(sens_map[ch]) >= 2:
                        s_rows = sorted(sens_map[ch], key=lambda item: item[0])
                        ts_ch = np.asarray([r[0] - t0 for r in s_rows], dtype=np.float64)
                        vs_ch = np.asarray([r[1] for r in s_rows], dtype=np.float64)
                        cols.append(np.interp(t_ref, ts_ch, vs_ch))
                    else:
                        cols.append(np.full_like(t_ref, np.nan))

                X = np.column_stack(cols)
                dt_med = float(np.median(np.diff(t_ref))) if len(t_ref) > 1 else 60.0
                fs_est = 1.0 / dt_med if dt_med > 0 else 1.0
                recs.append(
                    Recording(
                        dataset="fruit",
                        name=f"{commodity.lower()}_{unit}",
                        time=t_ref,
                        X=X,
                        channels=channels,
                        fs=fs_est,
                        label=lbls[-1],
                        meta={
                            "commodity": commodity,
                            "category": category_dir.name,
                            "unit": unit,
                            "labels_per_sample": lbls,
                            "non_uniform": True,
                        },
                    )
                )
    return recs


DATASET_LOADERS = {
    "beef": load_beef,
    "pork": load_pork,
    "nh3h2": load_nh3h2,
    "explosives": load_explosives,
    "polymer": load_polymer,
    "ob": load_ob,
    "calibration": load_calibration,
    "fruit": load_fruit,
}
