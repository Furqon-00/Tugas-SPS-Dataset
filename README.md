# sps-enose — E-Nose Signal Lab

Implementasi lengkap proyek pendamping **Modul SPS Lanjut: Pengolahan Sinyal Electronic Nose** (Konvolusi, DFT/FFT, dan Filter Digital Lanjut dengan Python, Rust, dan Qt).

## Struktur Direktori

```text
sps-enose/
├── .venv/                   # Virtual environment Python 3.12
├── requirements.txt         # Daftar dependensi Python terkunci
├── python/
│   ├── enose_sps/           # dsp.py, loaders.py, pipeline.py, backend.py
│   ├── gui/app.py           # Backend PySide6 untuk antarmuka QML
│   └── tests/test_dsp.py    # Uji silang NumPy vs SciPy vs Rust (pytest)
├── rust/
│   ├── Cargo.toml           # Workspace Rust (enose-dsp + enose-gui)
│   ├── enose-dsp/           # Crate DSP murni + CLI (enose-cli) + PyO3
│   └── enose-gui/           # Backend native cxx-qt untuk QML yang sama
├── qml/                     # Main.qml, Plot.qml (antarmuka Qt Quick bersama)
├── scripts/                 # export_unified.py, make_figures.py
├── sample_data/             # Rekaman CSV terpadu dari 8 dataset
└── ebook/                   # Output figur reproduksibel
```

## Menjalankan Dashboard Utuh (5 Tab — PySide6 + QML)

Cara paling cepat (klik ganda atau jalankan dari folder `sps-enose`):

```powershell
# Opsi A: Jalankan aplikasi desktop standalone hasil build (tanpa perlu aktifkan .venv)
.\dist\ENoseSignalLab\ENoseSignalLab.exe

# Opsi B: Peluncur cepat Windows via .venv
.\run_dashboard.bat

# Opsi C: Rebuild executable standalone kapan saja
.\build_dashboard.ps1
```

Dashboard terdiri atas 5 tab terpadu:
1. **Dataset & Inspeksi (Bab 1)** — Pemilih langsung 8 dataset (`sample_data` / `Full Raw`), overlay multi-kanal, plot $\Delta t$, deteksi saturasi / *sample-and-hold* / kuantisasi.
2. **Filter & Signal Lab (Bab 4 & 6)** — Baseline (`none/difference/relative/fractional`), 12 filter (termasuk FIR Band-pass & Band-stop), overlay kausal vs fasa nol (`filtfilt`), FFT, $|H(f)|$ & *Group Delay*, 9 fitur transien, serta ekspor CSV.
3. **Konvolusi, Dinamika & STFT (Bab 2–3)** — Deteksi onset ($k \cdot \text{MAD}$), turunan beda pusat vs SG, kompensasi orde-1 ($\hat{c} = y + \tau\dot{y}$), korelasi silang (*matched filter*), PSD Welch, Goertzel, dan **Spektrogram STFT**.
4. **ML, PCA & Keputusan (Bab 5)** — Eksperimen reproduksibel untuk Pork, Explosives (Waktu vs $K$-bin DFT), Calibration (Drift lintas-batch + Silhouette + koreksi gas acuan), Beef (Lipatan acak vs *Leave-One-Cut-Out*), NH3/H2 (Ridge LOO), OB, dan Fruit.
5. **Benchmark & Utilitas (Bab 6–7)** — Benchmark Tabel 6.3 Python vs Rust, ekspor CSV/PNG, regenerasi figur `ebook/`, dan daftar periksa proyek.

## Perintah Cepat Lainnya (Windows PowerShell)

Jalankan dari dalam folder `sps-enose`:

```powershell
# 1) Aktifkan lingkungan virtual Python
.\.venv\Scripts\Activate.ps1

# 2) Jalankan uji pytest (NumPy vs SciPy vs Rust)
cd python
..\.venv\Scripts\python.exe -m pytest -q tests
cd ..

# 3) Ekspor contoh CSV terpadu dari 8 dataset (folder induk '..' berisi 8 dataset)
.\.venv\Scripts\python.exe scripts\export_unified.py .. sample_data --max-per-dataset 14

# 4) Bangun & uji Rust DSP + CLI
cd rust
cargo build --release -p enose-dsp
cargo run --release --bin enose-cli -- ..\sample_data\pork\S000_10_S000.csv 0 butter_lowpass 21 0.2 4
cd ..

# 5) Bangun ekstensi Python PyO3 dari Rust
cd rust\enose-dsp
..\..\.venv\Scripts\maturin.exe build --release -F python
..\..\.venv\Scripts\pip.exe install --force-reinstall ..\target\wheels\enose_dsp-*.whl
cd ..\..

# 6) Jalankan GUI Python (PySide6 + QML, mendukung mesin Python & Rust PyO3)
.\.venv\Scripts\python.exe python\gui\app.py sample_data\explosives\expl_003_Explosives.csv

# 7) (Opsional) GUI Rust native (memerlukan Qt 6 MSVC + variabel QMAKE)
# $env:QMAKE = "C:\Qt\6.x.x\msvc2022_64\bin\qmake.exe"
# cargo run --release -p enose-gui --manifest-path rust\Cargo.toml -- sample_data\calibration\20211210-anqi-100ppm-1_ammonia.csv
```
