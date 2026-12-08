mod backend;

use std::env;
use std::path::Path;

use cxx_qt_lib::{QGuiApplication, QQmlApplicationEngine, QUrl};

fn main() {
    if let Some(arg) = env::args().nth(1) {
        let abs = Path::new(&arg)
            .canonicalize()
            .unwrap_or_else(|_| Path::new(&arg).to_path_buf());
        backend::set_initial_file(abs.to_string_lossy().into_owned());
    }

    let mut app = QGuiApplication::new();
    let mut engine = QQmlApplicationEngine::new();
    if let Some(engine) = engine.as_mut() {
        engine.load(&QUrl::from("qrc:/qt/qml/com/its/enose/qml/Main.qml"));
    }
    if let Some(app) = app.as_mut() {
        app.exec();
    }
}
