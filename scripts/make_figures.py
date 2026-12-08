"""Reproducible figure & dataset summary generator for Modul SPS Lanjut (Code 6.5).

Example:
    python scripts/make_figures.py .. ebook
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PYTHON_DIR = _SCRIPT_DIR.parent / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from enose_sps import dsp, loaders


def _minmax(y: np.ndarray) -> np.ndarray:
    lo, hi = np.nanmin(y), np.nanmax(y)
    return (y - lo) / (hi - lo) if hi > lo else np.zeros_like(y)


def plot_overview(datasets_dir: Path, out_dir: Path) -> None:
    """Reproduce Fig. 1.2: one recording from each of the 8 datasets (first 6 channels scaled [0,1])."""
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
        if key == "calibration":
            recs = loaders.load_calibration(datasets_dir, max_files=3)
        else:
            recs = loaders.DATASET_LOADERS[key](datasets_dir)
        rec = recs[0]
        x_axis = rec.time * xscale
        for ch in range(min(6, rec.n_channels)):
            ax.plot(x_axis, _minmax(rec.X[:, ch]), linewidth=0.9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("min-max scaled")
    axes[1, 0].set_ylabel("min-max scaled")
    fig.suptitle("One recording from each dataset (first six channels, scaled to [0, 1])", fontsize=11)
    fig.savefig(out_dir / "fig1_2_overview.png", dpi=150)
    plt.close(fig)


def plot_filter_comparison(datasets_dir: Path, out_dir: Path) -> None:
    """Reproduce Fig. 4.2: causal lfilter vs zero-phase filtfilt on an explosives MOX4 signal."""
    recs = loaders.load_explosives(datasets_dir)
    expl = next((r for r in recs if r.meta.get("binary") == 1), recs[0])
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
    fig.savefig(out_dir / "fig4_2_phase_filtfilt.png", dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate reproducible figures for sps-enose.")
    parser.add_argument("datasets_dir", type=Path, help="Path to folder containing the 8 dataset folders")
    parser.add_argument("output_dir", type=Path, help="Output folder for PNG figures (e.g., ebook)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Generating Fig 1.2 (overview of 8 datasets)...")
    plot_overview(args.datasets_dir, args.output_dir)
    print("Generating Fig 4.2 (causal vs zero-phase Butterworth on explosives)...")
    plot_filter_comparison(args.datasets_dir, args.output_dir)
    print(f"Saved figures into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
