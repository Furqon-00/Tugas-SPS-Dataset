//! cxx-qt QObject bridge fulfilling the Table 6.2 QML Backend contract (Code 6.4).

use std::env;
use std::path::Path;
use std::pin::Pin;
use std::sync::OnceLock;

use cxx_qt_lib::{QList, QString, QStringList};
use enose_dsp::io::{load_unified_csv, UnifiedRecording};
use enose_dsp::pipeline::{run, PipelineConfig};

static INITIAL_FILE: OnceLock<String> = OnceLock::new();

pub fn set_initial_file(path: String) {
    let _ = INITIAL_FILE.set(path);
}

#[cxx_qt::bridge]
pub mod qobject {
    unsafe extern "C++" {
        include!("cxx-qt-lib/qlist.h");
        type QList_f64 = cxx_qt_lib::QList<f64>;

        include!("cxx-qt-lib/qstring.h");
        type QString = cxx_qt_lib::QString;

        include!("cxx-qt-lib/qstringlist.h");
        type QStringList = cxx_qt_lib::QStringList;
    }

    #[auto_cxx_name]
    unsafe extern "RustQt" {
        #[qobject]
        #[qml_element]
        #[qproperty(QString, status)]
        #[qproperty(QString, file_name)]
        #[qproperty(QString, feature_text)]
        #[qproperty(QString, backend_name)]
        #[qproperty(QStringList, engines)]
        #[qproperty(QStringList, channels)]
        #[qproperty(f64, fs)]
        #[qproperty(QList_f64, time_axis)]
        #[qproperty(QList_f64, raw_data)]
        #[qproperty(QList_f64, filt_data)]
        #[qproperty(QList_f64, spec_f)]
        #[qproperty(QList_f64, spec_x)]
        #[qproperty(QList_f64, spec_y)]
        #[qproperty(QList_f64, resp_f)]
        #[qproperty(QList_f64, resp_db)]
        type Backend = super::BackendRust;

        #[qinvokable]
        fn open_file(self: Pin<&mut Backend>, url: &QString) -> bool;

        #[qinvokable]
        #[allow(clippy::too_many_arguments)]
        fn process(
            self: Pin<&mut Backend>,
            channel: i32,
            baseline: &QString,
            filter: &QString,
            size: i32,
            cutoff: f64,
            order: i32,
            sigma: f64,
            zero_phase: bool,
            spec_window: &QString,
        );

        #[qinvokable]
        fn set_engine(self: Pin<&mut Backend>, name: &QString);

        #[qinvokable]
        fn initial_file(self: &Backend) -> QString;

        #[qinvokable]
        fn screenshot_path(self: &Backend) -> QString;
    }
}

pub struct BackendRust {
    status: QString,
    file_name: QString,
    feature_text: QString,
    backend_name: QString,
    engines: QStringList,
    channels: QStringList,
    fs: f64,
    time_axis: QList<f64>,
    raw_data: QList<f64>,
    filt_data: QList<f64>,
    spec_f: QList<f64>,
    spec_x: QList<f64>,
    spec_y: QList<f64>,
    resp_f: QList<f64>,
    resp_db: QList<f64>,
    recording: Option<UnifiedRecording>,
}

impl Default for BackendRust {
    fn default() -> Self {
        let mut engines = QStringList::default();
        engines.append(QString::from("Rust (native)"));
        Self {
            status: QString::from("Ready. Open a unified CSV file."),
            file_name: QString::from("(no file)"),
            feature_text: QString::default(),
            backend_name: QString::from("Rust (native)"),
            engines,
            channels: QStringList::default(),
            fs: 1.0,
            time_axis: QList::default(),
            raw_data: QList::default(),
            filt_data: QList::default(),
            spec_f: QList::default(),
            spec_x: QList::default(),
            spec_y: QList::default(),
            resp_f: QList::default(),
            resp_db: QList::default(),
            recording: None,
        }
    }
}

fn vec_to_qlist(vals: &[f64]) -> QList<f64> {
    let mut out = QList::default();
    for &v in vals {
        out.append(v);
    }
    out
}

fn normalize_local_path(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("file:///") {
        // Windows file:///C:/... vs Linux file:///home/...
        if rest.as_bytes().get(1) == Some(&b':') {
            return rest.to_string();
        }
        return format!("/{rest}");
    }
    if let Some(rest) = raw.strip_prefix("file://") {
        return rest.to_string();
    }
    raw.to_string()
}

impl qobject::Backend {
    pub fn open_file(mut self: Pin<&mut Self>, url: &QString) -> bool {
        let local = normalize_local_path(&url.to_string());
        match load_unified_csv(&local) {
            Ok(rec) => {
                let fname = Path::new(&local)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&rec.name)
                    .to_string();
                let mut ch_list = QStringList::default();
                for ch in &rec.channels {
                    ch_list.append(QString::from(ch.as_str()));
                }
                let fs_val = rec.fs;
                let status = format!(
                    "{fname} | N={} | fs={fs_val:.4} Hz | engine: Rust (native)",
                    rec.time_axis.len()
                );
                self.as_mut().rust_mut().recording = Some(rec);
                self.as_mut().set_file_name(QString::from(fname.as_str()));
                self.as_mut().set_channels(ch_list);
                self.as_mut().set_fs(fs_val);
                self.as_mut().set_status(QString::from(status.as_str()));
                true
            }
            Err(e) => {
                let msg = format!("Error loading file: {e}");
                self.as_mut().set_status(QString::from(msg.as_str()));
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process(
        mut self: Pin<&mut Self>,
        channel: i32,
        baseline: &QString,
        filter: &QString,
        size: i32,
        cutoff: f64,
        order: i32,
        sigma: f64,
        zero_phase: bool,
        spec_window: &QString,
    ) {
        let rec_opt = self.as_ref().rust().recording.clone();
        let Some(rec) = rec_opt else { return };
        let ch = channel.max(0) as usize;
        if ch >= rec.columns.len() {
            return;
        }
        let base_s = baseline.to_string();
        let filt_s = filter.to_string();
        let win_s = spec_window.to_string();
        let cfg = PipelineConfig {
            fs: rec.fs,
            baseline: &base_s,
            n_base: 10,
            filter: &filt_s,
            size: size.max(1) as usize,
            cutoff,
            order: order.max(1) as usize,
            sigma,
            zero_phase,
            spec_window: &win_s,
        };

        match run(&rec.columns[ch], &cfg) {
            Ok(out) => {
                self.as_mut().set_time_axis(vec_to_qlist(&rec.time_axis));
                self.as_mut().set_raw_data(vec_to_qlist(&out.raw));
                self.as_mut().set_filt_data(vec_to_qlist(&out.filtered));
                self.as_mut().set_spec_f(vec_to_qlist(&out.spec_f));
                self.as_mut().set_spec_x(vec_to_qlist(&out.spec_raw_db));
                self.as_mut().set_spec_y(vec_to_qlist(&out.spec_filt_db));
                self.as_mut().set_resp_f(vec_to_qlist(&out.resp_f));
                self.as_mut().set_resp_db(vec_to_qlist(&out.resp_db));

                let mut lines: Vec<String> = out
                    .features
                    .as_pairs()
                    .iter()
                    .map(|(k, v)| format!("{k:<22} {v:10.5}"))
                    .collect();
                let snr_str = if out.snr_db.is_finite() {
                    format!("{:.3}", out.snr_db)
                } else {
                    "inf".to_string()
                };
                lines.push(format!("{:<22} {:>10}", "SNR (raw vs filt) dB", snr_str));
                lines.push(format!(
                    "{:<22} {} / {}",
                    "filter taps b / a",
                    out.b.len(),
                    out.a.len()
                ));
                lines.push(format!("{:<22} {:10.3}", "compute time (ms)", out.compute_ms));
                let ftxt = lines.join("\n");
                self.as_mut().set_feature_text(QString::from(ftxt.as_str()));

                let fname = self.as_ref().file_name().to_string();
                let status = format!(
                    "{fname} | channel {} | engine: Rust (native)",
                    rec.channels[ch]
                );
                self.as_mut().set_status(QString::from(status.as_str()));
            }
            Err(e) => {
                let msg = format!("Process error: {e}");
                self.as_mut().set_status(QString::from(msg.as_str()));
            }
        }
    }

    pub fn set_engine(self: Pin<&mut Self>, _name: &QString) {
        // Native Rust GUI always runs the compiled enose-dsp engine.
    }

    pub fn initial_file(&self) -> QString {
        QString::from(INITIAL_FILE.get().map(|s| s.as_str()).unwrap_or(""))
    }

    pub fn screenshot_path(&self) -> QString {
        let p = env::var("ENOSE_SCREENSHOT").unwrap_or_default();
        QString::from(p.as_str())
    }
}
