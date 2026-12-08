use std::fs;
use std::path::Path;

use cxx_qt_build::{CxxQtBuilder, QmlModule};

fn main() {
    let qml_src = Path::new("../../qml");
    let qml_dst = Path::new("qml");
    fs::create_dir_all(qml_dst).expect("Failed to create local qml directory");

    for fname in ["Main.qml", "Plot.qml", "HeatmapPlot.qml", "ScatterPlot.qml", "BarPlot.qml"] {
        let from = qml_src.join(fname);
        let to = qml_dst.join(fname);
        println!("cargo:rerun-if-changed={}", from.display());
        fs::copy(&from, &to).unwrap_or_else(|e| {
            panic!("Failed to copy {} -> {}: {e}", from.display(), to.display())
        });
    }

    CxxQtBuilder::new_qml_module(
        QmlModule::new("com.its.enose")
            .version(1, 0)
            .qml_files([
                "qml/Main.qml",
                "qml/Plot.qml",
                "qml/HeatmapPlot.qml",
                "qml/ScatterPlot.qml",
                "qml/BarPlot.qml",
            ]),
    )
    .files(["src/backend.rs"])
    .build();
}
