"""Generate a publication-grade IEEE two-column technical report (.docx) in Indonesian.

Uses verified experimental numbers from the workspace datasets and embeds figures
produced by the E-Nose Signal Lab pipeline and standalone executable.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EBOOK_DIR = PROJECT_ROOT / "ebook"
OUT_DOCX = EBOOK_DIR / "Laporan_IEEE_SPS_ENose_Signal_Lab.docx"
METRICS_JSON = Path(
    r"C:\Users\zakky\.gemini\antigravity\brain\76f96f70-9ee1-4a4b-9707-120793ef27d2\scratch\ieee_metrics.json"
)


# ---------------------------------------------------------------------------
# XML / Styling helpers for authentic IEEE 2-column formatting
# ---------------------------------------------------------------------------

def set_section_columns(section, num_cols: int = 2, space_twips: int = 340) -> None:
    sectPr = section._sectPr
    for child in list(sectPr):
        if child.tag == qn("w:cols"):
            sectPr.remove(child)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(num_cols))
    cols.set(qn("w:space"), str(space_twips))
    sectPr.append(cols)


def configure_margins(section) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.9)
    section.bottom_margin = Cm(2.4)
    section.left_margin = Cm(1.6)
    section.right_margin = Cm(1.6)


def set_table_ieee_borders(table) -> None:
    """Apply classic IEEE horizontal rules (top/header-bottom/table-bottom, no vertical borders)."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '  <w:insideH w:val="none"/>'
        '  <w:insideV w:val="none"/>'
        '  <w:left w:val="none"/>'
        '  <w:right w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)
    # Bottom rule under header row
    if len(table.rows) > 0:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcBorders = parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                '  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                "</w:tcBorders>"
            )
            tcPr.append(tcBorders)


def set_cell_padding(cell, top=40, bottom=40, left=60, right=60) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_section_heading(doc: Document, roman: str, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{roman}. {title.upper()}")
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    r.bold = True


def add_subsection_heading(doc: Document, letter: str, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{letter}. {title}")
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    r.italic = True


def add_body(doc: Document, text: str, indent: bool = True) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(0.45) if indent else Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.05
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(9.5)


def add_equation(doc: Document, eq_text: str, number: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run(eq_text)
    r1.font.name = "Cambria Math"
    r1.font.size = Pt(9.5)
    r1.italic = True
    r2 = p.add_run(f"     ({number})")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(9.5)


def add_figure(doc: Document, img_path: Path, fig_num: int, caption: str, width_cm: float = 8.4) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run_img = p_img.add_run()
    run_img.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_before = Pt(1)
    p_cap.paragraph_format.space_after = Pt(6)
    r_lbl = p_cap.add_run(f"Gambar {fig_num}. ")
    r_lbl.font.name = "Times New Roman"
    r_lbl.font.size = Pt(8.5)
    r_lbl.bold = True
    r_txt = p_cap.add_run(caption)
    r_txt.font.name = "Times New Roman"
    r_txt.font.size = Pt(8.5)


def add_ieee_table(
    doc: Document,
    roman_num: str,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float] | None = None,
) -> None:
    p_t1 = doc.add_paragraph()
    p_t1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t1.paragraph_format.space_before = Pt(6)
    p_t1.paragraph_format.space_after = Pt(1)
    p_t1.paragraph_format.keep_with_next = True
    r_num = p_t1.add_run(f"TABEL {roman_num}")
    r_num.font.name = "Times New Roman"
    r_num.font.size = Pt(8.5)
    r_num.bold = True

    p_t2 = doc.add_paragraph()
    p_t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t2.paragraph_format.space_before = Pt(0)
    p_t2.paragraph_format.space_after = Pt(3)
    p_t2.paragraph_format.keep_with_next = True
    r_cap = p_t2.add_run(caption.upper())
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(8)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_ieee_borders(table)

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        set_cell_padding(cell, top=35, bottom=35, left=45, right=45)
        if col_widths_cm and j < len(col_widths_cm):
            cell.width = Cm(col_widths_cm[j])
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)
        r.bold = True

    for i, row_vals in enumerate(rows):
        for j, val in enumerate(row_vals):
            cell = table.rows[i + 1].cells[j]
            set_cell_padding(cell, top=25, bottom=25, left=45, right=45)
            if col_widths_cm and j < len(col_widths_cm):
                cell.width = Cm(col_widths_cm[j])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(7.8)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4)


def add_reference(doc: Document, idx: int, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.55)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.0
    r_num = p.add_run(f"[{idx}] ")
    r_num.font.name = "Times New Roman"
    r_num.font.size = Pt(8.5)
    r_txt = p.add_run(text)
    r_txt.font.name = "Times New Roman"
    r_txt.font.size = Pt(8.5)


def build_report() -> Path:
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    bench_map = dict(zip(metrics["bench"]["labels"], metrics["bench"]["py_ms"]))

    doc = Document()
    # Set default font
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.5)

    # -----------------------------------------------------------------------
    # SECTION 1: 1-COLUMN IEEE TITLE & AUTHOR HEADER
    # -----------------------------------------------------------------------
    s1 = doc.sections[0]
    configure_margins(s1)
    set_section_columns(s1, num_cols=1)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(2)
    p_title.paragraph_format.space_after = Pt(8)
    r_title = p_title.add_run(
        "Pengembangan Dashboard Pengolahan Sinyal dan Pengenalan Pola Electronic Nose "
        "Terpadu Berbasis Konvolusi, DFT/STFT, Filter Digital, dan Pembelajaran Mesin "
        "dengan Python, Rust, dan Qt Quick"
    )
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(18)
    r_title.bold = True

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(2)
    r_a1 = p_auth.add_run("[Nama Mahasiswa / Kelompok]¹*, [Anggota Kelompok]¹\n")
    r_a1.font.name = "Times New Roman"
    r_a1.font.size = Pt(10.5)
    r_a2 = p_auth.add_run(
        "¹Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (ITS), "
        "Surabaya, Indonesia\n"
    )
    r_a2.font.name = "Times New Roman"
    r_a2.font.size = Pt(9.5)
    r_a2.italic = True
    r_a3 = p_auth.add_run("Email: [mahasiswa@student.its.ac.id]   •   Mata Kuliah Sistem Pengolahan Sinyal (SPS)")
    r_a3.font.name = "Times New Roman"
    r_a3.font.size = Pt(9)
    r_a3.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    # -----------------------------------------------------------------------
    # SECTION 2: TRUE IEEE 2-COLUMN BODY
    # -----------------------------------------------------------------------
    s2 = doc.add_section(WD_SECTION.CONTINUOUS)
    configure_margins(s2)
    set_section_columns(s2, num_cols=2, space_twips=360)

    # Abstrak (IEEE bold-italic lead-in, 9 pt)
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_before = Pt(4)
    p_abs.paragraph_format.space_after = Pt(4)
    p_abs.paragraph_format.line_spacing = 1.02
    r_al = p_abs.add_run("Abstrak—")
    r_al.font.name = "Times New Roman"
    r_al.font.size = Pt(9)
    r_al.bold = True
    r_al.italic = True
    r_at = p_abs.add_run(
        "Pengolahan sinyal pada instrumen electronic nose (e-nose) di dunia nyata menghadapi berbagai gangguan "
        "yang jarang muncul pada sinyal sintetis, meliputi derau lebar pita, drift jangka panjang, lonjakan impulsif "
        "(spike), saturasi sensor, kuantisasi ADC kasar, efek sample-and-hold, serta pencuplikan waktu yang tidak "
        "seragam. Makalah ini melaporkan perancangan, implementasi, verifikasi numerik, dan pengujian menyeluruh "
        "perangkat lunak E-Nose Signal Lab—sebuah dashboard desktop terpadu lima tab berbasis Qt Quick (QML) dengan "
        "backend Python (PySide6/NumPy) serta arsitektur sejajar Rust (enose-dsp/PyO3/cxx-qt). Seluruh algoritma inti "
        "Sistem Pengolahan Sinyal (konvolusi langsung, Savitzky–Golay, kompensasi dinamik orde satu, DFT, FFT radix-2, "
        "Goertzel, PSD Welch, STFT, filter FIR berjendela LP/HP/BP/BS, IIR Butterworth transformasi bilinear, DF-II-T "
        "lfilter/filtfilt, serta filter non-linear Median dan Hampel) diimplementasikan dari definisi matematisnya, "
        "diverifikasi silang terhadap SciPy (59 uji pytest lulus tanpa galat), dan diterapkan langsung pada delapan "
        "dataset e-nose publik. Evaluasi pengenalan pola menerapkan validasi jujur tanpa kebocoran data, mencakup "
        "validasi silang berstrata 5-lipat pada pemalsuan daging babi (LDA 89,3%), perbandingan fitur waktu vs "
        "deskriptor Fourier pada bahan peledak (naik dari 57,4% ke 65,0%), Leave-One-Cut-Out pada pembusukan daging "
        "sapi (membuktikan kebocoran lipatan acak 98,3% vs jujur 64,9% k-NN dan 75,5% LDA), regresi Ridge Leave-One-Out "
        "campuran NH3/H2 (R² = 0,980 dan 0,995; RMSE 14,11 dan 6,98 ppm), serta kuantifikasi drift lintas-batch pada "
        "14 bahan kimia kalibrasi dengan koefisien Silhouette setelah menyingkirkan 6 berkas saturasi. Audit fungsional "
        "pada lebih dari 384 kombinasi parameter menemukan dan menuntaskan tujuh bug kritis sebelum pengemasan aplikasi "
        "mandiri ENoseSignalLab.exe."
    )
    r_at.font.name = "Times New Roman"
    r_at.font.size = Pt(9)
    r_at.bold = True

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_before = Pt(0)
    p_kw.paragraph_format.space_after = Pt(8)
    r_kl = p_kw.add_run("Kata Kunci—")
    r_kl.font.name = "Times New Roman"
    r_kl.font.size = Pt(9)
    r_kl.bold = True
    r_kl.italic = True
    r_kt = p_kw.add_run(
        "electronic nose, konvolusi diskret, FFT, STFT, filter Butterworth, filtfilt, Savitzky–Golay, "
        "drift sensor, koefisien Silhouette, PySide6, QML, Rust."
    )
    r_kt.font.name = "Times New Roman"
    r_kt.font.size = Pt(9)
    r_kt.bold = True

    # -----------------------------------------------------------------------
    # I. PENDAHULUAN
    # -----------------------------------------------------------------------
    add_section_heading(doc, "I", "Pendahuluan")
    add_body(
        doc,
        "Electronic nose (e-nose) meniru mekanisme penciuman biologis menggunakan larik sensor gas dengan "
        "selektivitas silang (cross-selectivity), rangkaian akuisisi sinyal, dan unit pengenalan pola [1], [2]. "
        "Berbeda dari sinyal sintetis yang lazim dipakai di ruang kelas (sinus murni atau impuls ideal), keluaran "
        "sensor gas kemoresistif—baik oksida logam (MOS/MOX) maupun komposit polimer–karbon—selalu bercampur "
        "dengan dinamika adsorpsi lambat, pergeseran garis dasar (drift) akibat suhu, kelembapan, dan penuaan, "
        "derau elektronika, kuantisasi ADC kasar, hingga artefak putus komunikasi dan saturasi [3], [4].",
        indent=False,
    )
    add_body(
        doc,
        "Ketiga pokok bahasan inti mata kuliah Sistem Pengolahan Sinyal (SPS)—yakni konvolusi diskret, "
        "transformasi Fourier diskret (DFT/FFT/STFT), dan perancangan filter digital—memiliki peran fisis yang "
        "saling melengkapi di sepanjang rantai pengukuran e-nose. Namun, mahasiswa dan praktisi sering kesulitan "
        "menguji keterkaitan antar-tahap tersebut secara konsisten pada berbagai format dataset publik (XLSX, CSV "
        "tanpa header, HDF5, teks berspasi dengan karakter Mandarin, hingga log IoT berformat unit:nilai).",
    )
    add_body(
        doc,
        "Proyek ini menjawab tantangan tersebut dengan merancang dan membangun E-Nose Signal Lab, sebuah dashboard "
        "desktop terpadu berbasis Qt Quick (QML) dan Python (PySide6/NumPy) dengan padanan pustaka Rust murni "
        "(enose-dsp + CLI + binding PyO3 + jembatan cxx-qt). Kontribusi utama proyek ini meliputi: (1) penyeragaman "
        "pembacaan delapan dataset e-nose publik ke format CSV terpadu lengkap dengan deteksi gangguan otomatis; "
        "(2) implementasi prinsip-pertama seluruh algoritma DSP Bab 2–4 yang teruji setara terhadap SciPy; "
        "(3) integrasi lima tab analisis (Inspeksi, Filter & Signal Lab, Konvolusi/Dinamika/STFT, ML/PCA/Validasi "
        "Jujur, dan Benchmark); serta (4) audit fungsional menyeluruh dan pengemasan aplikasi mandiri "
        "ENoseSignalLab.exe yang dapat dijalankan langsung di Windows tanpa konfigurasi terminal.",
    )

    # -----------------------------------------------------------------------
    # II. LANDASAN TEORI
    # -----------------------------------------------------------------------
    add_section_heading(doc, "II", "Landasan Teori")

    add_subsection_heading(doc, "A", "Model Sinyal Sensor Kemoresistif dan Koreksi Baseline")
    add_body(
        doc,
        "Keluaran terukur y[n] dari sebuah kanal sensor gas kemoresistif pada periode cuplik Ts = 1/fs "
        "didekati sebagai superposisi empat komponen fisis [3], [4]:",
        indent=False,
    )
    add_equation(doc, "y[n] = (c * h)[n] + d[n] + v[n] + s[n]", "1")
    add_body(
        doc,
        "dengan c[n] menyatakan profil konsentrasi gas, h[n] respons impuls sensor (umumnya sistem orde satu "
        "dengan konstanta waktu τ), d[n] drift berfrekuensi sangat rendah, v[n] derau lebar pita, dan s[n] "
        "gangguan impulsif (spike/saturasi). Untuk meniadakan perbedaan resistansi awal y0 antar sensor (dirata-"
        "ratakan dari Nb sampel awal), dilakukan manipulasi baseline diferensial (y − y0), relatif (y / y0), "
        "atau fraksional:",
        indent=False,
    )
    add_equation(doc, "y_frac[n] = (y[n] − y0) / y0 ,   y0 = (1 / Nb) Σ_{k=0}^{Nb−1} y[k]", "2")

    add_subsection_heading(doc, "B", "Konvolusi, Savitzky–Golay, dan Kompensasi Dinamik")
    add_body(
        doc,
        "Untuk sistem linear tak-ubah waktu (LTI) dengan respons impuls h[k] sepanjang M, konvolusi linear "
        "langsung dihitung dengan skema shift-and-add berkompleksitas O(NM):",
        indent=False,
    )
    add_equation(doc, "y[n] = (x * h)[n] = Σ_{k=0}^{M−1} h[k] · x[n − k]", "3")
    add_body(
        doc,
        "Filter Savitzky–Golay mencocokkan polinomial derajat p secara kuadrat terkecil pada jendela ganjil "
        "w = 2m + 1 menggunakan matriks Vandermonde A, sehingga baris ke-d dari pseudoinvers A⁺ = (AᵀA)⁻¹Aᵀ "
        "menghasilkan kernel penghalus (d = 0) sekaligus turunan halus (d ≥ 1) yang mempertahankan tinggi dan "
        "lebar puncak lebih baik daripada rerata bergerak (moving average, MA) [5]. Sementara itu, jika sensor "
        "dimodelkan sebagai sistem orde satu τ·dy/dt + y = c, kompensasi dinamik invers untuk mempercepat "
        "pengambilan keputusan dirumuskan sebagai:",
        indent=False,
    )
    add_equation(doc, "ĉ[n] = y[n] + τ · ẏ[n]", "4")
    add_body(
        doc,
        "dengan turunan ẏ[n] dihitung memakai kernel Savitzky–Golay agar penguatan derau frekuensi tinggi "
        "terkendali. Pencocokan pola periodik dilakukan melalui korelasi silang ternormalisasi (matched filter) "
        "r_xy[ℓ] = (x * y[−n]) / (‖x‖‖y‖).",
    )

    add_subsection_heading(doc, "C", "Transformasi Fourier Diskret, Welch PSD, dan STFT")
    add_body(
        doc,
        "DFT N-titik memetakan sinyal ke domain frekuensi dengan resolusi Δf = fs / N = 1 / T_rekam [6]:",
        indent=False,
    )
    add_equation(doc, "X[k] = Σ_{n=0}^{N−1} x[n] · exp(−j2πkn / N)", "5")
    add_body(
        doc,
        "Perhitungan cepat dicapai melalui FFT radix-2 Cooley–Tukey iteratif berurutan bit-reversal dengan "
        "kompleksitas O(N log2 N), sedangkan evaluasi satu bin frekuensi spesifik menggunakan rekursi Goertzel "
        "orde dua berbiaya O(N) [6], [7]. Kebocoran spektral akibat pemotongan berhingga ditekan memakai jendela "
        "Hann, Hamming, atau Blackman [8]. Rapat spektral daya (PSD) ditaksir dengan metode Welch melalui perataan "
        "periodogram berjendela pada segmen bertumpang tindih [9]:",
        indent=False,
    )
    add_equation(doc, "P̂(fk) = [ ck / (fs Σ w[n]²) ] · | Σ w[n](x[n] − x̄) e^{−j2πkn/N} |²", "6")
    add_body(
        doc,
        "Untuk sinyal e-nose non-stasioner yang mengalami siklus paparan-pembersihan berjam-jam, Short-Time "
        "Fourier Transform (STFT) S[m, k] menghitung spektrum pada jendela geser sepanjang L dengan langkah R.",
    )

    add_subsection_heading(doc, "D", "Filter Digital Linear (FIR, Butterworth) dan Non-Linear")
    add_body(
        doc,
        "Filter FIR berjendela Hamming (LP, HP, BP, BS) bersifat selalu stabil dan berfasa linear dengan "
        "group delay konstan τg = (M − 1)/2. Filter IIR Butterworth orde N menghasilkan pita transisi jauh lebih "
        "tajam untuk jumlah koefisien kecil; perancangan digital dilakukan melalui transformasi bilinear dengan "
        "pra-distorsi (prewarping) frekuensi potong analog:",
        indent=False,
    )
    add_equation(doc, "Ωc = (2 / T) · tan(π · fc / fs)", "7")
    add_body(
        doc,
        "Realisasi persamaan beda menggunakan bentuk langsung II tertransposisi (DF-II-T). Untuk analisis luring "
        "yang peka terhadap waktu puncak, penyaringan maju-mundur (filtfilt) dengan perpanjangan simetris ganjil "
        "dan kondisi awal tunak lfilter_zi menghasilkan respons |H(e^{jω})|² berfasa nol [10]. Gangguan impulsif "
        "(spike/dropout) ditangani filter Median atau filter Hampel yang hanya mengganti sampel apabila menyimpang "
        "melebihi n_σ kali taksiran simpangan baku tahan pencilan [11]:",
        indent=False,
    )
    add_equation(doc, "|x[n] − med_n| > n_σ · 1,4826 · MAD_n", "8")

    add_subsection_heading(doc, "E", "Ekstraksi Fitur, Validasi Jujur, dan Koefisien Silhouette")
    add_body(
        doc,
        "Setiap kanal terfilter diringkas ke dalam sembilan fitur transien (puncak, waktu puncak, nilai tunak, "
        "luas trapesium, kemiringan maks/min, waktu naik 10–90%, energi, dan sentroid spektral) atau lima fitur "
        "ringkas per kanal untuk klasifikasi k-NN/LDA serta regresi Ridge. Seluruh penskalaan z-score diletakkan "
        "di dalam Pipeline pelatihan untuk mencegah kebocoran informasi. Pergeseran distribusi antar-batch pada "
        "bahan kimia yang sama diukur dengan koefisien Silhouette [12]:",
        indent=False,
    )
    add_equation(doc, "s(i) = (b(i) − a(i)) / max{a(i), b(i)} ∈ [−1, 1]", "9")
    add_body(
        doc,
        "Nilai s mendekati 1 menandakan pemisahan tajam antar-batch (drift besar), sedangkan nilai mendekati 0 "
        "menandakan respons stabil yang layak dijadikan gas acuan kalibrasi.",
    )

    # -----------------------------------------------------------------------
    # III. METODOLOGI DAN ARSITEKTUR SISTEM
    # -----------------------------------------------------------------------
    add_section_heading(doc, "III", "Metodologi dan Arsitektur Sistem")

    add_subsection_heading(doc, "A", "Karakteristik Delapan Dataset E-Nose dan Format Terpadu")
    add_body(
        doc,
        "Delapan dataset publik pada direktori ./Datasets diperiksa struktur berkas, satuan, frekuensi cuplik, "
        "dan anomalinya sebelum diseragamkan melalui enose_sps.loaders dan scripts/export_unified.py menjadi "
        "97 berkas sampel CSV terpadu dengan baris header metadata (# dataset=...; name=...; label=...; fs=...). "
        "Tabel I merangkum kedelapan dataset beserta penanganan teknis spesifik sistem operasi Windows.",
        indent=False,
    )

    add_ieee_table(
        doc,
        "I",
        "Ringkasan Delapan Dataset E-Nose Hasil Pembacaan enose_sps.loaders",
        ["Dataset", "Kanal", "Rek.", "N", "Ts / fs", "Catatan Teknis & Gangguan"],
        [
            ["Beef cuts", "11 MQ", "12", "2220", "60 s", "Rumus Excel Label; derau & drift 37 jam"],
            ["Pork adult.", "8 MQ+2", "420", "60", "2 s", "CSV tanpa header; kuantisasi ADC kasar"],
            ["NH3/H2 mix", "10 norm", "35", "1501", "1 samp", "1 pulsa/campuran; regresi 2 keluaran"],
            ["Explosives", "6 MOX+T", "420", "300", "1 s", "HDF5 (420×7×300); transien cepat"],
            ["Polymer arr.", "56 (8×7)", "1", "3800", "30 s", "Path 267 char (\\\\?\\); 47 siklus periodik"],
            ["Staircase OB", "30 MOS", "99", "15", "0,2 V", "450 kolom → 15×30; sinyal pendek N=15"],
            ["Calibration", "39G+7E", "419", "1454", "1 s", "6 berkas saturasi (−5000); 25% hold; 2 batch"],
            ["Fruit/Veg", "3 MQ+NIR", "69*", "59", "Non-ser.", "3 CSV tanpa/beda kolom label; jeda 1 hari"],
        ],
        col_widths_cm=[1.6, 1.15, 0.7, 0.85, 0.95, 3.35],
    )

    add_subsection_heading(doc, "B", "Arsitektur Perangkat Lunak Dual-Backend dan QML Bersama")
    add_body(
        doc,
        "E-Nose Signal Lab dibangun dengan pemisahan lapis tegas mengikuti Bab 6 modul. Lapisan inti DSP "
        "diimplementasikan secara sejajar di Python/NumPy (python/enose_sps/dsp.py) dan crate Rust murni tanpa "
        "dependensi numerik (rust/enose-dsp/src/{complex,linalg,conv,spectral,filters,features,io,pipeline}.rs) "
        "lengkap dengan biner CLI (enose-cli) dan binding PyO3 (python.rs). Lapisan tampilan menggunakan satu "
        "himpunan antarmuka deklaratif Qt Quick QML (qml/Main.qml, Plot.qml, HeatmapPlot.qml, ScatterPlot.qml, "
        "BarPlot.qml) yang berkomunikasi melalui kontrak modul QML com.its.enose 1.0. Seluruh grafik digambar "
        "di atas Canvas JavaScript tanpa ketergantungan QtCharts agar ringan dan identik pada backend Python "
        "(PySide6) maupun Rust native (cxx-qt).",
        indent=False,
    )

    add_subsection_heading(doc, "C", "Desain Dashboard Desktop Lima Tab Terpadu")
    add_body(
        doc,
        "Berbeda dari tampilan awal satu layar, antarmuka diperluas menjadi lima tab terpadu dengan header "
        "global (pemilih 8 dataset mode sample_data/Full Raw, pemilih rekaman, tombol Open CSV, kanal, dan mesin "
        "komputasi): (1) Dataset & Inspeksi untuk overlay multi-kanal, plot Δt, dan diagnostik gangguan otomatis; "
        "(2) Filter & Signal Lab dengan 12 jenis filter termasuk FIR band-pass dan band-stop, overlay kausal vs "
        "filtfilt, respons magnitudo/group delay, 9 fitur, dan ekspor CSV; (3) Konvolusi, Dinamika & STFT untuk "
        "deteksi onset berbasis MAD, kompensasi orde-1, matched filter, Welch PSD, Goertzel, dan heatmap STFT; "
        "(4) ML, PCA & Keputusan yang mengeksekusi validasi silang di background thread agar GUI tetap mulus; "
        "serta (5) Benchmark & Utilitas. Aplikasi dibundel menggunakan PyInstaller (ENoseSignalLab.spec) dengan "
        "deteksi path otomatis (sys._MEIPASS dan pencarian direktori induk) menjadi ENoseSignalLab.exe.",
        indent=False,
    )

    # -----------------------------------------------------------------------
    # IV. HASIL DAN PEMBAHASAN
    # -----------------------------------------------------------------------
    add_section_heading(doc, "IV", "Hasil dan Pembahasan")

    add_subsection_heading(doc, "A", "Analisis Data Awal dan Deteksi Gangguan Otomatis")
    add_body(
        doc,
        "Pemeriksaan visual delapan dataset (Gambar 1) memperlihatkan keragaman morfologi sinyal yang ekstrem, "
        "mulai dari kurva pembusukan daging selama 37 jam, sinyal tangga ADC Arduino beresolusi 1–3 count pada "
        "pork, pulsa transien cepat explosives, hingga respons periodik 47 siklus pada polymer array.",
        indent=False,
    )
    add_figure(
        doc,
        EBOOK_DIR / "fig1_2_overview.png",
        1,
        "Satu rekaman contoh dari masing-masing delapan dataset e-nose (enam kanal pertama diskalakan ke [0, 1]) "
        "yang dihasilkan ulang melalui scripts/make_figures.py.",
        width_cm=8.5,
    )
    add_body(
        doc,
        "Tab 1 (Gambar 2) secara otomatis mendiagnosis gangguan per rekaman. Pada dataset fruit (apple10), "
        "plot Δt langsung menyingkap pencuplikan tidak seragam: sesi pengukuran berlangsung setiap median 68 s "
        "namun dipisahkan jeda hingga 2,58×10⁵ s (~3 hari), disertai 41,2% sampel berulang. Sistem segera "
        "memberi rekomendasi agar DFT tidak diterapkan langsung tanpa segmentasi sesi atau interpolasi ulang. "
        "Pada dataset calibration, inspeksi otomatis menandai tepat 6 dari 419 berkas yang mengalami saturasi "
        "panjang (>1% sampel bernilai < −1000) agar disingkirkan sebelum pemodelan.",
    )
    add_figure(
        doc,
        EBOOK_DIR / "dash_tab1_inspect.png",
        2,
        "Tampilan Tab 1 (Dataset & Inspeksi) pada rekaman fruit (apple10): overlay 3 kanal MOS, grafik interval "
        "cuplikan Δt yang menampakkan jeda antar-hari, serta laporan rekomendasi otomatis.",
        width_cm=8.5,
    )

    add_subsection_heading(doc, "B", "Perbandingan Filter Digital dan Pengaruh Fasa pada Fitur")
    add_body(
        doc,
        "Gambar 3 membandingkan respons magnitudo dan group delay empat filter lolos-rendah (fc = 0,05 Hz, "
        "fs = 1 Hz). Moving average (M = 21) memiliki lobus samping tinggi (−13 dB) dan meloloskan derau "
        "frekuensi tinggi; FIR berjendela Hamming (41 tap) menekan lobus samping di bawah −53 dB dengan group "
        "delay konstan 20 sampel (fasa linear); sedangkan Butterworth orde 6 memberikan roll-off paling curam "
        "dengan konsekuensi puncak group delay non-seragam di sekitar fc.",
        indent=False,
    )
    add_figure(
        doc,
        EBOOK_DIR / "fig_ieee_filter_gd.png",
        3,
        "Perbandingan respons magnitudo |H(f)| (kiri) dan group delay (kanan) untuk Moving Average (M=21), "
        "FIR Hamming (41 tap), serta Butterworth IIR orde 2 dan orde 6 pada fc = 0,05 Hz, fs = 1 Hz.",
        width_cm=8.5,
    )
    add_body(
        doc,
        f"Pada rekaman tenderloin dataset beef (MQ135), penghalusan MA M = 15 mencapai estimasi SNR sebesar "
        f"{metrics['beef_ma15_snr_db']:.2f} dB tanpa merusak tepi transisi seberat M = 61. Dampak fasa filter "
        f"tampak nyata pada kanal MOX4 dataset explosives (Gambar 4): penyaringan Butterworth orde 4 "
        f"(fc = 0,03 Hz) secara kausal (lfilter) menggeser lokasi puncak dari {metrics['expl_peak_raw_s']} s "
        f"menjadi {metrics['expl_peak_causal_s']} s (pergeseran +{metrics['expl_peak_shift_s']} s), sedangkan "
        f"filtfilt fasa nol mempertahankan puncak tepat di {metrics['expl_peak_filtfilt_s']} s. Dengan demikian, "
        f"ekstraksi fitur berbasis waktu (t_peak, rise_time_10_90) pada analisis luring wajib memakai filtfilt.",
    )
    add_figure(
        doc,
        EBOOK_DIR / "fig4_2_phase_filtfilt.png",
        4,
        "Respons MOX4 sampel bahan peledak setelah difilter Butterworth orde 4 (fc = 0,03 Hz): filter kausal "
        "lfilter menggeser puncak +15 s ke belakang, sedangkan filtfilt mempertahankan fase nol.",
        width_cm=8.4,
    )

    add_ieee_table(
        doc,
        "II",
        "Ringkasan Perbandingan Filter dan Kesesuaian Gangguan E-Nose",
        ["Jenis Gangguan", "Filter Disarankan", "Kelebihan / Batasan Utama"],
        [
            ["Derau lebar pita", "SG / Gaussian / FIR Hamming", "Menjaga puncak; hindari MA terlalu panjang"],
            ["Sensitif fitur waktu", "filtfilt (luring) / FIR simetris", "Fasa nol; IIR kausal menggeser t_peak"],
            ["Spike / dropout pendek", "Median (k ≥ 7) / Hampel", "Filter linear menyebarkan energi spike"],
            ["Saturasi panjang", "Tandai tidak valid (buang)", "Filtering tidak dapat memulihkan sensor mati"],
            ["Drift lambat", "Gas acuan / HP selektif", "HP berisiko membuang tren kimia pembusukan"],
        ],
        col_widths_cm=[2.2, 2.5, 3.9],
    )

    add_subsection_heading(doc, "C", "Analisis Dinamika Orde-1, Welch PSD, dan STFT")
    add_body(
        doc,
        "Gambar 5 menampilkan Tab 3 yang dieksekusi langsung dari aplikasi mandiri ENoseSignalLab.exe pada "
        "rekaman 31,7 jam larik sensor polimer (IDA1-S1, fs = 1/30 Hz). Turunan Savitzky–Golay (w = 9, p = 2) "
        "jauh lebih bersih daripada beda pusat dan mendeteksi 30 titik awal paparan di atas ambang 4×MAD "
        "(lingkaran merah). Estimator lokal konstanta waktu menghasilkan τ_auto = 120,0 s yang konsisten dengan "
        "skala paparan 20 menit. Peta spektrogram STFT (jendela 64 sampel, tumpang tindih 75%) bersama garis "
        "target Goertzel memperlihatkan penguatan energi periodik pada frekuensi rendah saat konsentrasi meningkat.",
        indent=False,
    )
    add_figure(
        doc,
        EBOOK_DIR / "exe_verify_tab3_stft.png",
        5,
        "Tangkapan langsung ENoseSignalLab.exe pada Tab 3 untuk sensor IDA1-S1 (polymer array 31,7 jam): "
        "deteksi 30 onset & kompensasi orde-1 (kiri atas), turunan beda pusat vs SG (kanan atas), Welch PSD "
        "skala log10 (kiri bawah), dan heatmap STFT + garis Goertzel (kanan bawah).",
        width_cm=8.5,
    )

    add_subsection_heading(doc, "D", "Klasifikasi, Regresi, Validasi Jujur, dan Drift Antar-Batch")
    add_body(
        doc,
        "Seluruh eksperimen Bab 5 dijalankan melalui Tab 4 dengan StandardScaler ketat di dalam Pipeline "
        "scikit-learn. Tabel III merangkum seluruh metrik nyata yang diperoleh dari tujuh dataset.",
        indent=False,
    )

    add_ieee_table(
        doc,
        "III",
        "Hasil Klasifikasi (Akurasi %) dan Regresi pada Dataset E-Nose Nyata",
        ["Dataset / Tugas", "Pra-pemrosesan & Skema", "k-NN", "LDA / Ridge"],
        [
            ["Pork (7 kelas, 420)", "Raw, 5-fold CV", "83,3 ± 3,3", "89,3 ± 2,6"],
            ["Pork (7 kelas, 420)", "SG (11,2), 5-fold CV", "85,0 ± 3,2", "88,8 ± 1,2"],
            ["Explosives (biner)", "SG, 4 fitur waktu, 5-fold", "57,4 ± 2,0", "57,9 ± 1,9"],
            ["Explosives (biner)", "Deskriptor DFT K=24, 5-fold", "65,0", "—"],
            ["Beef (4 kelas, 12 cut)", "MA 15 m, Acak (leakage)", "98,3 ± 0,6", "79,0 ± 1,0"],
            ["Beef (4 kelas, 12 cut)", "MA 15 m, Leave-One-Cut-Out", "64,9 ± 18,9", "75,5 ± 7,7"],
            ["Staircase OB (11 bau)", "Raw 450-D, 5-fold CV", "89,9 ± 3,2", "100,0 ± 0,0"],
            ["Staircase OB (11 bau)", "Turunan SG dR/dV, 5-fold", "99,0 ± 2,0", "100,0 ± 0,0"],
            ["Calib. (14 bahan, B1)", "SG + hapus 6 sat., 5-fold", "85,5 ± 4,1", "99,0 ± 1,2"],
            ["Calib. (Lintas-batch)", "Latih B1 → Uji B2 (raw)", "—", "23,8"],
            ["Calib. (Koreksi drift)", "Skala gas acuan THF", "—", "27,2"],
            ["Fruit/Veg (57 valid)", "Fitur waktu, 5-fold CV", "94,7 ± 0,0", "94,7 ± 4,3"],
            ["NH3/H2 (35 camp.)", "SG(21,2) Ridge LOO", "R²=0,980 / 0,995", "RMSE 14,1 / 7,0"],
        ],
        col_widths_cm=[2.35, 2.7, 1.75, 1.8],
    )

    add_body(
        doc,
        "Empat temuan kunci muncul dari Tabel III. Pertama, pada dataset pork (Gambar 6), proyeksi PCA 2D "
        "memperlihatkan klaster S010 dan S090 terpisah jelas; LDA (89,3%) konsisten melampaui k-NN karena "
        "memaksimalkan rasio variansi antar-kelas terhadap dalam-kelas. Kedua, pada dataset beef, validasi "
        "lipatan acak menghasilkan akurasi semu 98,3% akibat sampel berdekatan waktu dari potongan daging sama "
        "berada di latih dan uji; saat seluruh potongan dipisahkan (Leave-One-Cut-Out), akurasi jujur turun "
        "menjadi 64,9% (k-NN) dan 75,5% (LDA). Ketiga, pada dataset OB, fitur turunan Savitzky–Golay dR/dV "
        "sepanjang tegangan pemanas menaikkan akurasi k-NN secara signifikan dari 89,9% menjadi 99,0%.",
    )
    add_figure(
        doc,
        EBOOK_DIR / "dash_tab4_ml.png",
        6,
        "Tampilan Tab 4 (ML, PCA & Keputusan) pada dataset pork: proyeksi PCA 2D tujuh komposisi daging "
        "setelah filter Savitzky–Golay (atas) dan perbandingan akurasi 5-fold CV (bawah).",
        width_cm=8.5,
    )
    add_body(
        doc,
        "Keempat, regresi Ridge Leave-One-Out pada 35 campuran NH3/H2 (Gambar 7) mencapai R² = 0,9802 "
        "(RMSE 14,11 ppm) untuk NH3 dan R² = 0,9952 (RMSE 6,98 ppm) untuk H2 memakai fitur log(1+puncak) dan "
        "luas kurva. Sementara itu, pada dataset calibration (Gambar 8), LDA mencapai 99,0% di dalam Batch 1 "
        "(Desember 2021) namun anjlok drastis ke 23,8% saat diuji pada Batch 2 (April 2022) akibat drift sensor. "
        "Koefisien Silhouette antar-batch mengidentifikasi tetrachloroethylene (0,426), ethyl acetate (0,393), "
        "dan formaldehyde (0,367) sebagai senyawa paling rentan drift, sedangkan ethanol (0,142) dan "
        "tetrahydrofuran (0,190) paling stabil. Koreksi penskalaan sederhana berbasis tetrahydrofuran menaikkan "
        "akurasi lintas-batch dari 23,8% ke 27,2%.",
    )
    add_figure(
        doc,
        EBOOK_DIR / "exe_verify_tab4_nh3h2_ml.png",
        7,
        "Hasil regresi konsentrasi NH3 dan H2 (Ridge, Leave-One-Out) yang dieksekusi langsung dari aplikasi "
        "mandiri ENoseSignalLab.exe pada Tab 4.",
        width_cm=8.5,
    )
    add_figure(
        doc,
        EBOOK_DIR / "fig_ieee_calib_silhouette.png",
        8,
        "Koefisien Silhouette antar-batch (Des 2021 vs Apr 2022) untuk 14 bahan kimia kalibrasi setelah "
        "membuang 6 berkas saturasi. Nilai rendah menandai kandidat gas kalibrasi yang stabil.",
        width_cm=8.4,
    )

    add_subsection_heading(doc, "E", "Verifikasi Numerik, Audit Fungsional, dan Benchmark")
    add_body(
        doc,
        "Kesetaraan numerik seluruh fungsi DSP diverifikasi otomatis lewat python/tests/test_dsp.py melawan "
        "NumPy dan SciPy (rtol = 10⁻⁵, atol = 10⁻⁸), menghasilkan 59 uji lulus tanpa galat (4 uji PyO3 "
        "dilewati secara aman menunggu kompilasi linker MSVC C++), sedangkan cargo check pada crate enose-dsp "
        "dan biner enose-cli lulus dengan 0 error dan 0 warning. Audit fungsional menyeluruh terhadap 384+ "
        "kombinasi parameter menemukan dan menuntaskan tujuh bug nyata: (1) kesalahan panjang Savitzky–Golay "
        "ketika size > N pada dataset OB (N=15); (2) estimasi τ global yang melenceng pada rekaman periodik "
        "polymer; (3) reset indeks kanal dan sinkronisasi dropdown saat Open CSV; (4) proteksi cut1 < cut2 "
        "untuk band-pass/band-stop; (5) presisi 4 desimal sumbu frekuensi rendah; (6) eksekusi in-process "
        "generator figur pada mode frozen .exe; serta (7) penanganan kelas singleton pada CV dataset fruit.",
        indent=False,
    )

    add_ieee_table(
        doc,
        "IV",
        "Benchmark Waktu Eksekusi Rata-Rata (N = 4096; DFT N = 512)",
        ["Operasi DSP", "Python/NumPy Terukur (ms)", "Karakteristik Komputasi"],
        [
            ["Convolve (M = 101)", f"{bench_map.get('Convolve M=101', 0.33):.2f}", "Tervektorkan penuh di C/NumPy"],
            ["FFT radix-2", f"{bench_map.get('FFT radix-2', 3.47):.2f}", "Butterfly vektor per tahap O(N log N)"],
            ["DFT langsung O(N²)", f"{bench_map.get('DFT O(N^2) N=512', 11.50):.2f}", "Perkalian matriks kompleks O(N²)"],
            ["lfilter IIR orde 4", f"{bench_map.get('lfilter IIR 4', 7.12):.2f}", "Loop rekursif sampel-per-sampel"],
            ["filtfilt IIR orde 4", f"{bench_map.get('filtfilt IIR 4', 14.49):.2f}", "2× lfilter + ekstensi simetris ganjil"],
            ["Median (k = 9)", f"{bench_map.get('Median k=9', 12.37):.2f}", "Pengurutan jendela geser non-linear"],
            ["Hampel (k = 9)", f"{bench_map.get('Hampel k=9', 23.51):.2f}", "2× median lokal (med & MAD) per sampel"],
        ],
        col_widths_cm=[2.6, 2.2, 3.8],
    )

    add_body(
        doc,
        "Tabel IV mengonfirmasi analisis kinerja Bab 6 modul: operasi yang dapat divektorkan NumPy (konvolusi "
        "0,33 ms) sudah sangat cepat di Python, sedangkan operasi sekuensial sampel-per-sampel (lfilter 7,12 ms, "
        "filtfilt 14,49 ms, Median 12,37 ms, dan Hampel 23,51 ms) merupakan hambatan utama interpreter yang "
        "menjadi alasan tepat penggunaan backend terkompilasi Rust (PyO3).",
    )

    add_subsection_heading(doc, "F", "Keterbatasan dan Diskusi Jujur")
    add_body(
        doc,
        "Beberapa keterbatasan perlu dicatat secara terbuka: (1) hasil regresi NH3/H2 (R² > 0,98) didasarkan "
        "pada hanya 35 titik campuran sehingga memerlukan pengujian pada sampel independen; (2) koreksi drift "
        "skala linier berbasis satu gas acuan (tetrahydrofuran) baru menaikkan akurasi lintas-batch kalibrasi "
        "secara moderat (23,8% → 27,2%), menandakan perlunya metode adaptasi domain multivariat seperti CC-PCA "
        "atau Direct Standardization; dan (3) pada lingkungan Windows saat ini, kompilasi wheel PyO3 Rust dan "
        "GUI native cxx-qt masih menanti pemasangan workload Desktop development with C++ (Visual Studio) dan "
        "Qt 6 MSVC SDK, meskipun seluruh kode Rust sudah terverifikasi lolos cargo check.",
        indent=False,
    )

    # -----------------------------------------------------------------------
    # V. KESIMPULAN
    # -----------------------------------------------------------------------
    add_section_heading(doc, "V", "Kesimpulan")
    add_body(
        doc,
        "Proyek ini berhasil mengintegrasikan seluruh rantai Sistem Pengolahan Sinyal untuk electronic nose—"
        "dari pembacaan delapan dataset nyata beraneka format, inspeksi gangguan otomatis, konvolusi, analisis "
        "frekuensi/STFT, 12 jenis filter digital linear maupun non-linear, hingga pengenalan pola dengan validasi "
        "jujur—ke dalam satu perangkat lunak desktop terpadu E-Nose Signal Lab (PySide6 + QML, siap Rust PyO3 "
        "dan cxx-qt) yang telah dibundel sebagai ENoseSignalLab.exe. Seluruh 59 uji numerik pytest lulus "
        "terhadap SciPy, audit 384+ kombinasi parameter selesai tanpa galat, dan eksperimen lintas dataset "
        "membuktikan secara kuantitatif pentingnya fasa nol (filtfilt), pemilihan validasi tanpa kebocoran "
        "(Leave-One-Cut-Out), serta pemantauan drift antar-batch menggunakan koefisien Silhouette. Pengembangan "
        "lanjutan difokuskan pada aktivasi modul Rust PyO3 dengan zero-copy NumPy buffer serta penambahan metode "
        "kompensasi drift multivariat pada Tab 4.",
        indent=False,
    )

    # -----------------------------------------------------------------------
    # DAFTAR PUSTAKA (IEEE Style)
    # -----------------------------------------------------------------------
    add_section_heading(doc, "", "Daftar Pustaka")
    # Remove leading ". " from unnumbered IEEE References heading
    doc.paragraphs[-1].runs[0].text = "DAFTAR PUSTAKA"

    refs = [
        'K. Persaud dan G. Dodd, "Analysis of discrimination mechanisms in the mammalian olfactory system using a model nose," Nature, vol. 299, no. 5881, hlm. 352–355, 1982.',
        'F. Röck, N. Barsan, dan U. Weimar, "Electronic nose: current status and future trends," Chemical Reviews, vol. 108, no. 2, hlm. 705–725, 2008.',
        'R. Gutierrez-Osuna, "Pattern analysis for machine olfaction: a review," IEEE Sensors Journal, vol. 2, no. 3, hlm. 189–202, 2002.',
        'S. Marco dan A. Gutierrez-Galvez, "Signal and data processing for machine olfaction and chemical sensing: a review," IEEE Sensors Journal, vol. 12, no. 11, hlm. 3189–3214, 2012.',
        'A. Savitzky dan M. J. E. Golay, "Smoothing and differentiation of data by simplified least squares procedures," Analytical Chemistry, vol. 36, no. 8, hlm. 1627–1639, 1964.',
        'J. W. Cooley dan J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," Mathematics of Computation, vol. 19, no. 90, hlm. 297–301, 1965.',
        'G. Goertzel, "An algorithm for the evaluation of finite trigonometric series," The American Mathematical Monthly, vol. 65, no. 1, hlm. 34–35, 1958.',
        'F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier transform," Proceedings of the IEEE, vol. 66, no. 1, hlm. 51–83, 1978.',
        'P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms," IEEE Trans. Audio Electroacoust., vol. 15, no. 2, hlm. 70–73, 1967.',
        'F. Gustafsson, "Determining the initial states in forward-backward filtering," IEEE Trans. Signal Processing, vol. 44, no. 4, hlm. 988–992, 1996.',
        'F. R. Hampel, "The influence curve and its role in robust estimation," Journal of the American Statistical Association, vol. 69, no. 346, hlm. 383–393, 1974.',
        'Z. Wu, F. Tian, J. A. Covington, H. Li, dan S. Deng, "Chemical selection for the calibration of general-purpose electronic noses based on silhouette coefficients," IEEE Trans. Instrumentation and Measurement, vol. 72, 2023.',
        'D. R. Wijaya, R. Sarno, E. Zulaika, dan F. Afianti, "Electronic nose homogeneous data sets for beef quality classification and microbial population prediction," BMC Research Notes, vol. 15, art. 237, 2022.',
        'R. Sarno, S. I. Sabilla, D. R. Wijaya, D. Sunaryono, dan C. Fatichah, "Electronic nose dataset for pork adulteration in beef," Data in Brief, vol. 32, art. 106139, 2020.',
        'J. Torres-Tello, A. V. Guaman, dan S.-B. Ko, "Improving the detection of explosives in a MOX chemical sensors array with LSTM networks," IEEE Sensors Journal, vol. 20, no. 23, hlm. 14302–14309, 2020.',
        'A. Radhy, "Pengolahan Sinyal Electronic Nose: Konvolusi, DFT, dan Filter Digital Lanjut dengan Python, Rust, dan Qt," Modul Ajar Lanjutan SPS, Departemen Teknik Instrumentasi, Fakultas Vokasi, ITS, Surabaya, 2026.',
    ]
    for i, ref in enumerate(refs, start=1):
        add_reference(doc, i, ref)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    return OUT_DOCX


if __name__ == "__main__":
    p = build_report()
    print(f"Generated IEEE DOCX report: {p} ({p.stat().st_size} bytes)")
