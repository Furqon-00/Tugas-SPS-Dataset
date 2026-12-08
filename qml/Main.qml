import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import com.its.enose 1.0

ApplicationWindow {
    id: win
    visible: true
    width: 1360
    height: 860
    title: "E-Nose Signal Lab — Unified SPS Dashboard"
    color: "#f1f5f9"

    readonly property var filterEntries: [
        { label: "None (raw)", key: "none" },
        { label: "Moving average", key: "moving_average" },
        { label: "Gaussian", key: "gaussian" },
        { label: "Savitzky-Golay", key: "savgol" },
        { label: "FIR window low-pass", key: "fir_lowpass" },
        { label: "FIR window high-pass", key: "fir_highpass" },
        { label: "FIR window band-pass", key: "fir_bandpass" },
        { label: "FIR window band-stop", key: "fir_bandstop" },
        { label: "Butterworth IIR low-pass", key: "butter_lowpass" },
        { label: "Butterworth IIR high-pass", key: "butter_highpass" },
        { label: "Median (non-linear)", key: "median" },
        { label: "Hampel (non-linear)", key: "hampel" }
    ]

    readonly property var datasetEntries: [
        { label: "Beef cuts (12)", key: "beef" },
        { label: "Pork adulteration", key: "pork" },
        { label: "NH3/H2 mixture", key: "nh3h2" },
        { label: "Mixed explosives", key: "explosives" },
        { label: "Polymer array (31.7h)", key: "polymer" },
        { label: "Staircase OB", key: "ob" },
        { label: "Calibration chemicals", key: "calibration" },
        { label: "Fruit/veg quality", key: "fruit" }
    ]

    readonly property var mlTaskEntries: [
        { label: "Pork (7 komposisi, PCA + k-NN/LDA)", key: "pork" },
        { label: "Explosives (Waktu vs K-bin DFT)", key: "explosives" },
        { label: "Calibration (14 bahan, Drift & Silhouette)", key: "calibration" },
        { label: "Beef (Lipatan Acak vs Leave-One-Cut-Out)", key: "beef" },
        { label: "NH3/H2 (Regresi Ridge Leave-One-Out)", key: "nh3h2" },
        { label: "Staircase OB (Raw vs Turunan SG dR/dV)", key: "ob" },
        { label: "Fruit/Veg (Kematangan & Cuplikan Non-Seragam)", key: "fruit" }
    ]

    property string fkey: filterEntries[filterBox.currentIndex].key

    Backend {
        id: backend
        onRecordListChanged: {
            if (recBox.count > 0 && recBox.currentIndex < 0) {
                recBox.currentIndex = 0;
            }
        }
    }

    FileDialog {
        id: openDialog
        title: "Open Unified E-Nose CSV"
        nameFilters: ["CSV files (*.csv)", "All files (*)"]
        onAccepted: {
            if (backend.openFile(selectedFile.toString())) {
                chanBox.currentIndex = 0;
                win.syncDatasetDropdown();
                triggerAllSignalUpdates();
            }
        }
    }

    FileDialog {
        id: saveCsvDialog
        title: "Export Filtered Signal to Unified CSV"
        fileMode: FileDialog.SaveFile
        defaultSuffix: "csv"
        nameFilters: ["CSV files (*.csv)"]
        onAccepted: backend.saveCsv(selectedFile.toString())
    }

    FileDialog {
        id: saveFullCsvDialog
        title: "Export Full Multi-Channel Recording to Unified CSV"
        fileMode: FileDialog.SaveFile
        defaultSuffix: "csv"
        nameFilters: ["CSV files (*.csv)"]
        onAccepted: backend.saveFullCsv(selectedFile.toString())
    }

    FileDialog {
        id: savePngDialog
        title: "Save Current Dashboard View as PNG"
        fileMode: FileDialog.SaveFile
        defaultSuffix: "png"
        nameFilters: ["PNG image (*.png)"]
        onAccepted: {
            var p = selectedFile.toString();
            var localPath = backend.normalizePath(p);
            win.contentItem.grabToImage(function(res) {
                var ok = res.saveToFile(localPath);
                backend.saveGrabbedPath(ok ? localPath : ("ERROR: " + localPath));
            });
        }
    }

    function syncDatasetDropdown() {
        var dsKey = backend.activeDataset;
        for (var i = 0; i < win.datasetEntries.length; i++) {
            if (win.datasetEntries[i].key === dsKey) {
                datasetBox.currentIndex = i;
                break;
            }
        }
    }

    function triggerAllSignalUpdates() {
        debounceFilter.restart();
        debounceAdv.restart();
    }

    Timer {
        id: debounceFilter
        interval: 80
        repeat: false
        onTriggered: {
            if (backend.channels && backend.channels.length > 0) {
                backend.processExtended(
                    Math.max(0, chanBox.currentIndex),
                    baseBox.currentText,
                    nBaseBox.value,
                    win.fkey,
                    sizeBox.value,
                    cutSlider.value,
                    cut2Slider.value,
                    orderBox.value,
                    sigmaSlider.value,
                    phaseBox.checked,
                    winBox.currentText,
                    causalOverlayBox.checked
                );
            }
        }
    }

    Timer {
        id: debounceAdv
        interval: 120
        repeat: false
        onTriggered: {
            if (backend.channels && backend.channels.length > 0) {
                backend.computeAdvanced(
                    Math.max(0, chanBox.currentIndex),
                    sgWinBox.value,
                    madSlider.value,
                    tauSlider.value,
                    tmplStartBox.value,
                    tmplLenBox.value,
                    welchSegBox.value,
                    stftWinBox.value,
                    stftOverlapSlider.value,
                    goertzelFreqSlider.value
                );
            }
        }
    }

    Timer {
        id: shotTimer
        interval: 450
        repeat: false
        onTriggered: {
            var outPath = backend.screenshotPath();
            if (outPath && outPath.length > 0) {
                win.contentItem.grabToImage(function(result) {
                    result.saveToFile(outPath);
                    Qt.quit();
                });
            }
        }
    }

    Component.onCompleted: {
        var initTab = backend.initialTab();
        if (initTab >= 0 && initTab < navTabs.count) {
            navTabs.currentIndex = initTab;
        }
        backend.selectDataset(win.datasetEntries[datasetBox.currentIndex].key, false);
        var initPath = backend.initialFile();
        if (initPath && initPath.length > 0) {
            if (backend.openFile(initPath)) {
                chanBox.currentIndex = 0;
                win.syncDatasetDropdown();
                triggerAllSignalUpdates();
            }
        } else if (backend.loadRecordIndex(0)) {
            triggerAllSignalUpdates();
        }
        backend.triggerAutoTasks();
        var sp = backend.screenshotPath();
        if (sp && sp.length > 0) {
            shotTimer.start();
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ===================================================================
        // TOP HEADER BAR (Shared across all 5 tabs)
        // ===================================================================
        Rectangle {
            Layout.fillWidth: true
            height: 50
            color: "#1e3a5f"

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 8

                Label {
                    text: "E-Nose Signal Lab"
                    color: "#ffffff"
                    font.bold: true
                    font.pixelSize: 15
                }

                Rectangle { width: 1; height: 24; color: "#475569" }

                Label { text: "Dataset"; color: "#cbd5e1"; font.pixelSize: 11 }
                ComboBox {
                    id: datasetBox
                    model: win.datasetEntries.map(function(e) { return e.label; })
                    currentIndex: 3
                    implicitWidth: 160
                    onActivated: {
                        backend.selectDataset(win.datasetEntries[currentIndex].key, fullSourceCheck.checked);
                        recBox.currentIndex = 0;
                        if (backend.loadRecordIndex(0)) {
                            chanBox.currentIndex = 0;
                            triggerAllSignalUpdates();
                        }
                    }
                }

                CheckBox {
                    id: fullSourceCheck
                    text: "Full Raw"
                    checked: false
                    palette.windowText: "#e2e8f0"
                    onToggled: {
                        backend.selectDataset(win.datasetEntries[datasetBox.currentIndex].key, checked);
                        recBox.currentIndex = 0;
                        if (backend.loadRecordIndex(0)) {
                            chanBox.currentIndex = 0;
                            triggerAllSignalUpdates();
                        }
                    }
                }

                ComboBox {
                    id: recBox
                    model: backend.recordNames
                    implicitWidth: 205
                    onActivated: {
                        if (backend.loadRecordIndex(currentIndex)) {
                            chanBox.currentIndex = 0;
                            triggerAllSignalUpdates();
                        }
                    }
                }

                Button {
                    text: "Open CSV..."
                    onClicked: openDialog.open()
                }

                Item { Layout.fillWidth: true }

                Label { text: "Channel"; color: "#cbd5e1"; font.pixelSize: 11 }
                ComboBox {
                    id: chanBox
                    model: backend.channels
                    implicitWidth: 100
                    onActivated: triggerAllSignalUpdates()
                }

                Label { text: "Engine"; color: "#cbd5e1"; font.pixelSize: 11 }
                ComboBox {
                    id: engineBox
                    model: backend.engines
                    implicitWidth: 138
                    onActivated: {
                        backend.setEngine(currentText);
                        debounceFilter.restart();
                    }
                }
            }
        }

        // ===================================================================
        // NAVIGATION TAB BAR
        // ===================================================================
        TabBar {
            id: navTabs
            Layout.fillWidth: true
            background: Rectangle { color: "#e2e8f0" }

            TabButton { text: "1. Dataset && Inspeksi (Bab 1)" }
            TabButton { text: "2. Filter && Signal Lab (Bab 4 && 6)" }
            TabButton { text: "3. Konvolusi, Dinamika && STFT (Bab 2-3)" }
            TabButton { text: "4. ML, PCA && Keputusan (Bab 5)" }
            TabButton { text: "5. Benchmark && Utilitas (Bab 6-7)" }
        }

        // ===================================================================
        // TAB CONTENTS
        // ===================================================================
        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: 8
            currentIndex: navTabs.currentIndex

            // ---------------------------------------------------------------
            // TAB 1: DATASET & INSPEKSI (Bab 1)
            // ---------------------------------------------------------------
            RowLayout {
                spacing: 8

                Rectangle {
                    Layout.preferredWidth: 420
                    Layout.fillHeight: true
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    border.width: 1
                    radius: 4
                    clip: true

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 10
                        spacing: 8

                        Label {
                            text: "Laporan Inspeksi Kualitas & Gangguan Data"
                            font.bold: true
                            font.pixelSize: 13
                            color: "#0f172a"
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Button {
                                text: "Export CSV Terpadu (Semua Kanal)"
                                onClicked: saveFullCsvDialog.open()
                            }
                            Button {
                                text: "Simpan PNG"
                                onClicked: savePngDialog.open()
                            }
                        }

                        ScrollView {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            TextArea {
                                readOnly: true
                                wrapMode: TextArea.Wrap
                                text: backend.inspectReport
                                font.family: "Consolas, monospace"
                                font.pixelSize: 10
                                background: Rectangle {
                                    color: "#f8fafc"
                                    border.color: "#e2e8f0"
                                }
                            }
                        }
                    }
                }

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    Plot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredHeight: 420
                        title: "Multi-Kanal Rekaman Aktif (hingga 6 kanal, ternormalisasi [0, 1])"
                        xLabel: "time / axis"
                        yLabel: "min-max scaled"
                        xs: backend.timeAxis
                        multiYs: backend.multiChanData
                        multiLabels: backend.multiChanLabels
                    }

                    Plot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredHeight: 240
                        title: "Interval Cuplikan Δt antar-Sampel (deteksi cuplikan non-seragam)"
                        xLabel: "index sampel"
                        yLabel: "Δt"
                        legend2: "Δt[n]"
                        color2: "#0891b2"
                        xs: backend.dtAxis
                        ys2: backend.dtValues
                    }
                }
            }

            // ---------------------------------------------------------------
            // TAB 2: FILTER & SIGNAL LAB (Bab 4 & 6 — extended core UI)
            // ---------------------------------------------------------------
            RowLayout {
                spacing: 8

                Rectangle {
                    Layout.preferredWidth: 295
                    Layout.fillHeight: true
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    border.width: 1
                    radius: 4
                    clip: true

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 10
                        spacing: 6

                        Label { text: "1 Baseline manipulation"; font.bold: true; color: "#0f172a" }
                        RowLayout {
                            Layout.fillWidth: true
                            ComboBox {
                                id: baseBox
                                Layout.fillWidth: true
                                model: ["none", "difference", "relative", "fractional"]
                                onActivated: debounceFilter.restart()
                            }
                            SpinBox {
                                id: nBaseBox
                                from: 1
                                to: 200
                                value: 10
                                implicitWidth: 82
                                onValueModified: debounceFilter.restart()
                            }
                        }

                        Label { text: "2 Filter"; font.bold: true; color: "#0f172a"; Layout.topMargin: 2 }
                        ComboBox {
                            id: filterBox
                            Layout.fillWidth: true
                            model: win.filterEntries.map(function(e) { return e.label; })
                            currentIndex: 8
                            onActivated: {
                                if (cut2Slider.value <= cutSlider.value + 0.02) {
                                    cutSlider.value = Math.min(cutSlider.value, 0.40);
                                    cut2Slider.value = Math.min(0.95, cutSlider.value + 0.25);
                                }
                                debounceFilter.restart();
                            }
                        }

                        Label {
                            text: "Window / taps: " + sizeBox.value
                            font.pixelSize: 11
                            visible: ["moving_average", "gaussian", "savgol", "fir_lowpass", "fir_highpass", "fir_bandpass", "fir_bandstop", "median", "hampel"].indexOf(win.fkey) >= 0
                        }
                        SpinBox {
                            id: sizeBox
                            Layout.fillWidth: true
                            from: 3
                            to: 201
                            stepSize: 2
                            value: 21
                            visible: ["moving_average", "gaussian", "savgol", "fir_lowpass", "fir_highpass", "fir_bandpass", "fir_bandstop", "median", "hampel"].indexOf(win.fkey) >= 0
                            onValueModified: debounceFilter.restart()
                        }

                        Label {
                            text: "Cut-off 1: " + cutSlider.value.toFixed(3) + " x Nyq = "
                                  + (cutSlider.value * backend.fs * 0.5).toFixed(4) + " Hz"
                            font.pixelSize: 11
                            visible: ["fir_lowpass", "fir_highpass", "fir_bandpass", "fir_bandstop", "butter_lowpass", "butter_highpass"].indexOf(win.fkey) >= 0
                        }
                        Slider {
                            id: cutSlider
                            Layout.fillWidth: true
                            from: 0.01
                            to: 0.90
                            stepSize: 0.01
                            value: 0.10
                            visible: ["fir_lowpass", "fir_highpass", "fir_bandpass", "fir_bandstop", "butter_lowpass", "butter_highpass"].indexOf(win.fkey) >= 0
                            onMoved: {
                                if (cut2Slider.value <= value + 0.02) cut2Slider.value = Math.min(0.96, value + 0.05);
                                debounceFilter.restart();
                            }
                        }

                        Label {
                            text: "Cut-off 2: " + cut2Slider.value.toFixed(3) + " x Nyq = "
                                  + (cut2Slider.value * backend.fs * 0.5).toFixed(4) + " Hz"
                            font.pixelSize: 11
                            visible: ["fir_bandpass", "fir_bandstop"].indexOf(win.fkey) >= 0
                        }
                        Slider {
                            id: cut2Slider
                            Layout.fillWidth: true
                            from: 0.05
                            to: 0.96
                            stepSize: 0.01
                            value: 0.45
                            visible: ["fir_bandpass", "fir_bandstop"].indexOf(win.fkey) >= 0
                            onMoved: {
                                if (value <= cutSlider.value + 0.02) cutSlider.value = Math.max(0.01, value - 0.05);
                                debounceFilter.restart();
                            }
                        }

                        Label {
                            text: "Order / poly degree"
                            font.pixelSize: 11
                            visible: ["butter_lowpass", "butter_highpass", "savgol"].indexOf(win.fkey) >= 0
                        }
                        SpinBox {
                            id: orderBox
                            Layout.fillWidth: true
                            from: 1
                            to: 8
                            value: 4
                            visible: ["butter_lowpass", "butter_highpass", "savgol"].indexOf(win.fkey) >= 0
                            onValueModified: debounceFilter.restart()
                        }

                        Label {
                            text: "Sigma / n_sigma: " + sigmaSlider.value.toFixed(2)
                            font.pixelSize: 11
                            visible: ["gaussian", "hampel"].indexOf(win.fkey) >= 0
                        }
                        Slider {
                            id: sigmaSlider
                            Layout.fillWidth: true
                            from: 0.5
                            to: 12.0
                            stepSize: 0.25
                            value: 3.0
                            visible: ["gaussian", "hampel"].indexOf(win.fkey) >= 0
                            onMoved: debounceFilter.restart()
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            CheckBox {
                                id: phaseBox
                                text: "Zero phase"
                                checked: true
                                visible: ["moving_average", "gaussian", "fir_lowpass", "fir_highpass", "fir_bandpass", "fir_bandstop", "butter_lowpass", "butter_highpass"].indexOf(win.fkey) >= 0
                                onToggled: debounceFilter.restart()
                            }
                            CheckBox {
                                id: causalOverlayBox
                                text: "+ Causal overlay"
                                checked: false
                                visible: phaseBox.visible && phaseBox.checked
                                onToggled: debounceFilter.restart()
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "3 Window"; font.bold: true; color: "#0f172a" }
                            ComboBox {
                                id: winBox
                                Layout.fillWidth: true
                                model: ["hann", "hamming", "blackman", "rect"]
                                onActivated: debounceFilter.restart()
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            CheckBox {
                                id: showGdCheck
                                text: "Tampilkan Group Delay"
                                checked: false
                            }
                            Button {
                                text: "Export CSV"
                                onClicked: saveCsvDialog.open()
                            }
                        }

                        Label { text: "Features of the filtered signal"; font.bold: true; color: "#0f172a" }
                        ScrollView {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            TextArea {
                                readOnly: true
                                text: backend.featureText
                                font.family: "Consolas, monospace"
                                font.pixelSize: 10
                                background: Rectangle {
                                    color: "#f8fafc"
                                    border.color: "#e2e8f0"
                                }
                            }
                        }
                    }
                }

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    Plot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredHeight: 370
                        title: "Time domain"
                        xLabel: "time (s)"
                        yLabel: "signal"
                        legend1: "after baseline"
                        legend2: phaseBox.checked ? "filtered (filtfilt)" : "filtered (causal)"
                        legend3: causalOverlayBox.checked ? "causal (lfilter)" : ""
                        color1: "#94a3b8"
                        color2: "#1d4ed8"
                        color3: "#ea580c"
                        xs: backend.timeAxis
                        ys1: backend.rawData
                        ys2: backend.filtData
                        ys3: causalOverlayBox.checked ? backend.causalData : []
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredHeight: 280
                        spacing: 8

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: "Amplitude spectrum (FFT, " + winBox.currentText + " window)"
                            xLabel: "frequency (Hz)"
                            yLabel: "|X| (dB)"
                            legend1: "before"
                            legend2: "after"
                            color1: "#94a3b8"
                            color2: "#1d4ed8"
                            xs: backend.specF
                            ys1: backend.specX
                            ys2: backend.specY
                        }

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: showGdCheck.checked ? "Filter group delay (samples)" : "Filter magnitude response"
                            xLabel: "frequency (Hz)"
                            yLabel: showGdCheck.checked ? "delay (samples)" : "dB"
                            legend2: showGdCheck.checked ? "tau_g(f)" : "|H(f)|"
                            color2: showGdCheck.checked ? "#0f766e" : "#1d4ed8"
                            xs: backend.respF
                            ys1: []
                            ys2: showGdCheck.checked ? backend.respGd : backend.respDb
                        }
                    }
                }
            }

            // ---------------------------------------------------------------
            // TAB 3: KONVOLUSI, DINAMIKA & SPEKTRUM LANJUT (Bab 2 & Bab 3)
            // ---------------------------------------------------------------
            RowLayout {
                spacing: 8

                Rectangle {
                    Layout.preferredWidth: 275
                    Layout.fillHeight: true
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    border.width: 1
                    radius: 4
                    clip: true

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 10
                        spacing: 6

                        Label { text: "Bab 2: Turunan & Deteksi Onset"; font.bold: true; color: "#0f172a" }
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "SG window"; font.pixelSize: 11 }
                            SpinBox {
                                id: sgWinBox
                                from: 5; to: 51; stepSize: 2; value: 9
                                Layout.fillWidth: true
                                onValueModified: debounceAdv.restart()
                            }
                        }
                        Label { text: "Ambang MAD: " + madSlider.value.toFixed(1) + "x MAD"; font.pixelSize: 11 }
                        Slider {
                            id: madSlider
                            Layout.fillWidth: true
                            from: 2.0; to: 8.0; stepSize: 0.5; value: 4.0
                            onMoved: debounceAdv.restart()
                        }

                        Label { text: "Bab 2: Kompensasi Orde-1 (τ)"; font.bold: true; color: "#0f172a"; Layout.topMargin: 4 }
                        Label { text: "τ = " + tauSlider.value.toFixed(1) + " s (auto ≈ " + backend.autoTau.toFixed(1) + " s)"; font.pixelSize: 11 }
                        Slider {
                            id: tauSlider
                            Layout.fillWidth: true
                            from: 0.5; to: 60.0; stepSize: 0.5; value: 6.0
                            onMoved: debounceAdv.restart()
                        }

                        Label { text: "Bab 2: Matched Filter (Templat)"; font.bold: true; color: "#0f172a"; Layout.topMargin: 4 }
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "Start"; font.pixelSize: 11 }
                            SpinBox {
                                id: tmplStartBox
                                from: 0; to: 3500; stepSize: 10; value: 0
                                Layout.fillWidth: true
                                onValueModified: debounceAdv.restart()
                            }
                            Label { text: "Len"; font.pixelSize: 11 }
                            SpinBox {
                                id: tmplLenBox
                                from: 8; to: 400; stepSize: 10; value: 40
                                Layout.fillWidth: true
                                onValueModified: debounceAdv.restart()
                            }
                        }

                        Label { text: "Bab 3: Welch, STFT & Goertzel"; font.bold: true; color: "#0f172a"; Layout.topMargin: 4 }
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "Welch seg"; font.pixelSize: 11 }
                            SpinBox {
                                id: welchSegBox
                                from: 16; to: 512; stepSize: 16; value: 128
                                Layout.fillWidth: true
                                onValueModified: debounceAdv.restart()
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "STFT win"; font.pixelSize: 11 }
                            SpinBox {
                                id: stftWinBox
                                from: 16; to: 256; stepSize: 16; value: 64
                                Layout.fillWidth: true
                                onValueModified: debounceAdv.restart()
                            }
                        }
                        Label { text: "STFT overlap: " + Math.round(stftOverlapSlider.value * 100) + "%"; font.pixelSize: 11 }
                        Slider {
                            id: stftOverlapSlider
                            Layout.fillWidth: true
                            from: 0.25; to: 0.90; stepSize: 0.05; value: 0.75
                            onMoved: debounceAdv.restart()
                        }
                        Label {
                            text: "Goertzel target: " + (goertzelFreqSlider.value * backend.fs * 0.5).toFixed(4) + " Hz"
                            font.pixelSize: 11
                        }
                        Slider {
                            id: goertzelFreqSlider
                            Layout.fillWidth: true
                            from: 0.01; to: 0.95; stepSize: 0.01; value: 0.15
                            onMoved: debounceAdv.restart()
                        }

                        ScrollView {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            TextArea {
                                readOnly: true
                                text: backend.advSummary
                                font.family: "Consolas, monospace"
                                font.pixelSize: 10
                                background: Rectangle {
                                    color: "#f8fafc"
                                    border.color: "#e2e8f0"
                                }
                            }
                        }
                    }
                }

                GridLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    columns: 2
                    rowSpacing: 8
                    columnSpacing: 8

                    Plot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        title: "Deteksi Onset & Kompensasi Orde-1 (ĉ = y + τ dy/dt)"
                        xLabel: "time (s)"
                        yLabel: "signal"
                        legend1: "terukur y"
                        legend2: "kompensasi ĉ"
                        color1: "#64748b"
                        color2: "#ea580c"
                        xs: backend.timeAxis
                        ys1: backend.advSignal
                        ys2: backend.advComp
                        markerXs: backend.onsetXs
                        markerYs: backend.onsetYs
                    }

                    Plot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        title: "Turunan: Beda Pusat vs Savitzky-Golay (d=1)"
                        xLabel: "time (s)"
                        yLabel: "dy/dt"
                        legend1: "beda pusat"
                        legend2: "SG deriv"
                        refLineY: backend.onsetThresh
                        refLineLabel: madSlider.value.toFixed(1) + "·MAD"
                        color1: "#cbd5e1"
                        color2: "#1d4ed8"
                        xs: backend.timeAxis
                        ys1: backend.centralDiff
                        ys2: backend.sgDiff
                    }

                    Plot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        title: showXcorrCheck.checked ? "Matched Filter: Korelasi Silang Ternormalisasi" : "Welch PSD (log10)"
                        xLabel: showXcorrCheck.checked ? "lag (sampel)" : "frequency (Hz)"
                        yLabel: showXcorrCheck.checked ? "r_xy ternormalisasi" : "PSD (units^2/Hz)"
                        legend2: showXcorrCheck.checked ? "xcorr" : "Welch PSD"
                        color2: showXcorrCheck.checked ? "#7c3aed" : "#0f766e"
                        yLog: !showXcorrCheck.checked
                        xs: showXcorrCheck.checked ? backend.xcorrLags : backend.welchF
                        ys2: showXcorrCheck.checked ? backend.xcorrVals : backend.welchP

                        CheckBox {
                            id: showXcorrCheck
                            anchors.right: parent.right
                            anchors.top: parent.top
                            anchors.margins: 2
                            text: "Matched Filter (xcorr)"
                            checked: false
                        }
                    }

                    HeatmapPlot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        title: "STFT Spectrogram |S[m, k]| (dB) + garis Goertzel"
                        xLabel: "time (s)"
                        yLabel: "frequency (Hz)"
                        rows: backend.stftRows
                        cols: backend.stftCols
                        values: backend.stftVals
                        tMin: backend.stftTMin
                        tMax: backend.stftTMax
                        fMin: 0
                        fMax: backend.stftFMax
                        targetFreq: goertzelFreqSlider.value * backend.fs * 0.5
                    }
                }
            }

            // ---------------------------------------------------------------
            // TAB 4: ML, PCA & KEPUTUSAN (Bab 5)
            // ---------------------------------------------------------------
            RowLayout {
                spacing: 8

                Rectangle {
                    Layout.preferredWidth: 320
                    Layout.fillHeight: true
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    border.width: 1
                    radius: 4
                    clip: true

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 10
                        spacing: 8

                        Label { text: "Eksperimen ML & Validasi Jujur (Bab 5)"; font.bold: true; font.pixelSize: 13; color: "#0f172a" }

                        Label { text: "Pilih Tugas Dataset"; font.pixelSize: 11 }
                        ComboBox {
                            id: mlTaskBox
                            Layout.fillWidth: true
                            model: win.mlTaskEntries.map(function(e) { return e.label; })
                            currentIndex: 0
                        }

                        CheckBox {
                            id: mlFilterCheck
                            text: "Gunakan pra-pemrosesan filter (SG / MA / Hampel)"
                            checked: true
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            visible: win.mlTaskEntries[mlTaskBox.currentIndex].key === "calibration"
                            Label { text: "Gas acuan drift:"; font.pixelSize: 11 }
                            ComboBox {
                                id: refGasBox
                                Layout.fillWidth: true
                                model: ["tetrahydrofuran", "ethanol", "ammonia", "tetrachloroethylene", "none"]
                            }
                        }

                        Button {
                            Layout.fillWidth: true
                            text: backend.mlBusy ? "Menghitung PCA && Cross-Validation..." : "Jalankan Analisis ML && PCA"
                            enabled: !backend.mlBusy
                            highlighted: true
                            onClicked: {
                                backend.runMlTask(
                                    win.mlTaskEntries[mlTaskBox.currentIndex].key,
                                    mlFilterCheck.checked,
                                    refGasBox.currentText
                                );
                            }
                        }

                        Label { text: "Ringkasan Hasil & Validasi"; font.bold: true; color: "#0f172a" }
                        ScrollView {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            TextArea {
                                readOnly: true
                                wrapMode: TextArea.Wrap
                                text: backend.mlReport
                                font.family: "Consolas, monospace"
                                font.pixelSize: 10
                                background: Rectangle {
                                    color: "#f8fafc"
                                    border.color: "#e2e8f0"
                                }
                            }
                        }
                    }
                }

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    ScatterPlot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredHeight: 390
                        title: backend.mlScatterTitle
                        xLabel: backend.mlScatterXLabel
                        yLabel: backend.mlScatterYLabel
                        xs: backend.mlScatterX
                        ys: backend.mlScatterY
                        groups: backend.mlScatterGroups
                        groupNames: backend.mlScatterGroupNames
                        shapes: backend.mlScatterShapes
                        drawDiagonal: backend.mlScatterDiagonal
                    }

                    BarPlot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredHeight: 280
                        title: backend.mlBarTitle
                        xLabel: backend.mlBarXLabel
                        yLabel: backend.mlBarYLabel
                        horizontal: backend.mlBarHorizontal
                        labels: backend.mlBarLabels
                        values: backend.mlBarValues
                    }
                }
            }

            // ---------------------------------------------------------------
            // TAB 5: BENCHMARK & UTILITAS (Bab 6 & Bab 7)
            // ---------------------------------------------------------------
            RowLayout {
                spacing: 8

                Rectangle {
                    Layout.preferredWidth: 380
                    Layout.fillHeight: true
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    border.width: 1
                    radius: 4
                    clip: true

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 10
                        spacing: 8

                        Label { text: "Benchmark Python vs Rust (Tabel 6.3)"; font.bold: true; font.pixelSize: 13; color: "#0f172a" }
                        Button {
                            Layout.fillWidth: true
                            text: backend.benchBusy ? "Menjalankan Benchmark (N=4096)..." : "Jalankan Benchmark Tabel 6.3"
                            enabled: !backend.benchBusy
                            highlighted: true
                            onClicked: backend.runBenchmarkTask()
                        }

                        Label { text: "Utilitas Ekspor & Reproduksibilitas (Bab 6-7)"; font.bold: true; color: "#0f172a"; Layout.topMargin: 4 }
                        RowLayout {
                            Layout.fillWidth: true
                            Button {
                                Layout.fillWidth: true
                                text: "Export Filtered CSV"
                                onClicked: saveCsvDialog.open()
                            }
                            Button {
                                Layout.fillWidth: true
                                text: "Simpan Tangkapan PNG"
                                onClicked: savePngDialog.open()
                            }
                        }
                        Button {
                            Layout.fillWidth: true
                            text: "Re-Generate Figur Modul (ebook/*.png)"
                            enabled: !backend.benchBusy
                            onClicked: backend.runMakeFigures()
                        }

                        ScrollView {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            TextArea {
                                readOnly: true
                                wrapMode: TextArea.Wrap
                                text: backend.benchReport
                                font.family: "Consolas, monospace"
                                font.pixelSize: 10
                                background: Rectangle {
                                    color: "#f8fafc"
                                    border.color: "#e2e8f0"
                                }
                            }
                        }
                    }
                }

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    BarPlot {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        title: "Waktu Eksekusi Rata-Rata (ms) — N = 4096 (DFT N = 512)"
                        xLabel: "Waktu eksekusi (ms, lebih kecil lebih cepat)"
                        horizontal: true
                        labels: backend.benchLabels
                        values: backend.benchPyMs
                        values2: backend.benchRsMs
                        legend1: "Python / NumPy (ms)"
                        legend2: "Rust / PyO3 (ms)"
                        color1: "#2563eb"
                        color2: "#16a34a"
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 170
                        color: "#ffffff"
                        border.color: "#cbd5e1"
                        border.width: 1
                        radius: 4

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 10
                            spacing: 4
                            Label { text: "Daftar Periksa Proyek SPS (Bab 7.3)"; font.bold: true; color: "#0f172a" }
                            Label { text: "• Uji kesetaraan numerik NumPy vs SciPy (pytest): 51+ uji otomatis tersedia di python/tests/test_dsp.py"; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            Label { text: "• Data tidak valid (saturasi < -1000, cuplikan non-seragam, sample-and-hold): terdeteksi otomatis di Tab 1 & Tab 4"; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            Label { text: "• Validasi jujur (StandardScaler dalam Pipeline, Leave-One-Cut-Out beef, lintas-batch calibration + Silhouette): siap di Tab 4"; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true }
                            Label { text: "• Satu antarmuka QML bersama (com.its.enose 1.0) untuk PySide6 (Python + PyO3) & siap cxx-qt (Rust native)"; font.pixelSize: 11; wrapMode: Text.Wrap; Layout.fillWidth: true }
                        }
                    }
                }
            }
        }

        // ===================================================================
        // BOTTOM STATUS BAR
        // ===================================================================
        Rectangle {
            Layout.fillWidth: true
            height: 24
            color: "#e2e8f0"
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10
                anchors.rightMargin: 10
                Label {
                    text: backend.status
                    font.pixelSize: 11
                    color: "#334155"
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                Label {
                    text: backend.fileName + " | fs=" + backend.fs.toFixed(4) + " Hz | " + backend.backendName
                    font.pixelSize: 11
                    color: "#475569"
                }
            }
        }
    }
}
