import QtQuick

Item {
    id: root
    property string title: "STFT Spectrogram"
    property string xLabel: "time (s)"
    property string yLabel: "frequency (Hz)"
    property int rows: 0
    property int cols: 0
    // Flat row-major array of length rows * cols (row = freq bin 0..rows-1, col = time frame 0..cols-1)
    property var values: []
    property real tMin: 0
    property real tMax: 1
    property real fMin: 0
    property real fMax: 0.5
    property real targetFreq: NaN

    onValuesChanged: canvas.requestPaint()
    onRowsChanged: canvas.requestPaint()
    onColsChanged: canvas.requestPaint()
    onTargetFreqChanged: canvas.requestPaint()

    Rectangle {
        anchors.fill: parent
        color: "#ffffff"
        border.color: "#cbd5e1"
        border.width: 1
        radius: 4
    }

    Canvas {
        id: canvas
        anchors.fill: parent
        anchors.margins: 4

        function colorRamp(t) {
            // Smooth navy -> cyan -> yellow spectrogram palette
            var c = Math.max(0, Math.min(1, t));
            var r, g, b;
            if (c < 0.35) {
                var u = c / 0.35;
                r = Math.round(15 + u * 20);
                g = Math.round(23 + u * 85);
                b = Math.round(68 + u * 115);
            } else if (c < 0.7) {
                var u2 = (c - 0.35) / 0.35;
                r = Math.round(35 + u2 * 85);
                g = Math.round(108 + u2 * 95);
                b = Math.round(183 - u2 * 55);
            } else {
                var u3 = (c - 0.7) / 0.3;
                r = Math.round(120 + u3 * 133);
                g = Math.round(203 + u3 * 42);
                b = Math.round(128 - u3 * 88);
            }
            return "rgb(" + r + "," + g + "," + b + ")";
        }

        onPaint: {
            var ctx = getContext("2d");
            var W = width;
            var H = height;
            ctx.clearRect(0, 0, W, H);

            var padL = 56, padR = 54, padT = 26, padB = 34;
            var plotW = Math.max(10, W - padL - padR);
            var plotH = Math.max(10, H - padT - padB);

            ctx.fillStyle = "#0f172a";
            ctx.font = "bold 12px sans-serif";
            ctx.textAlign = "left";
            ctx.fillText(root.title, padL, 16);

            var vals = root.values || [];
            if (root.rows < 1 || root.cols < 1 || vals.length < root.rows * root.cols) {
                ctx.fillStyle = "#64748b";
                ctx.font = "12px sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("Signal too short for current STFT window", padL + plotW / 2, padT + plotH / 2);
                return;
            }

            var vMin = Infinity, vMax = -Infinity;
            for (var i = 0; i < vals.length; i++) {
                var v = vals[i];
                if (isFinite(v)) {
                    if (v < vMin) vMin = v;
                    if (v > vMax) vMax = v;
                }
            }
            if (!isFinite(vMin) || !isFinite(vMax) || vMax <= vMin) {
                vMin = -80; vMax = 0;
            }
            // Clamp dynamic range to 80 dB below peak for crisp contrast
            vMin = Math.max(vMin, vMax - 80);

            var cellW = plotW / root.cols;
            var cellH = plotH / root.rows;
            for (var r = 0; r < root.rows; r++) {
                var py = padT + plotH - (r + 1) * cellH;
                for (var c = 0; c < root.cols; c++) {
                    var val = vals[r * root.cols + c];
                    var norm = (val - vMin) / (vMax - vMin);
                    ctx.fillStyle = colorRamp(norm);
                    ctx.fillRect(padL + c * cellW, py, Math.ceil(cellW) + 0.5, Math.ceil(cellH) + 0.5);
                }
            }

            // Target Goertzel frequency overlay line
            if (isFinite(root.targetFreq) && root.fMax > root.fMin) {
                var fracF = (root.targetFreq - root.fMin) / (root.fMax - root.fMin);
                if (fracF >= 0 && fracF <= 1) {
                    var fy = padT + plotH * (1 - fracF);
                    ctx.save();
                    ctx.strokeStyle = "#f97316";
                    ctx.lineWidth = 1.6;
                    ctx.setLineDash([6, 4]);
                    ctx.beginPath();
                    ctx.moveTo(padL, fy);
                    ctx.lineTo(padL + plotW, fy);
                    ctx.stroke();
                    ctx.restore();
                }
            }

            ctx.strokeStyle = "#64748b";
            ctx.lineWidth = 1;
            ctx.strokeRect(padL, padT, plotW, plotH);

            // Axes ticks
            ctx.fillStyle = "#475569";
            ctx.font = "10px sans-serif";
            var ticks = 4;
            for (var ti = 0; ti <= ticks; ti++) {
                var f = ti / ticks;
                var yPos = padT + plotH * (1 - f);
                var fv = root.fMin + f * (root.fMax - root.fMin);
                ctx.textAlign = "right";
                ctx.fillText(fv.toFixed(root.fMax < 0.2 ? 3 : 2), padL - 5, yPos + 3);

                var xPos = padL + plotW * f;
                var tv = root.tMin + f * (root.tMax - root.tMin);
                ctx.textAlign = "center";
                ctx.fillText(tv.toFixed(root.tMax < 20 ? 1 : 0), xPos, padT + plotH + 14);
            }

            // Colorbar
            var cbX = padL + plotW + 10;
            var cbW = 12;
            var steps = 40;
            for (var s = 0; s < steps; s++) {
                var sf = s / steps;
                ctx.fillStyle = colorRamp(sf);
                ctx.fillRect(cbX, padT + plotH * (1 - (s + 1) / steps), cbW, plotH / steps + 1);
            }
            ctx.strokeStyle = "#64748b";
            ctx.strokeRect(cbX, padT, cbW, plotH);
            ctx.fillStyle = "#475569";
            ctx.textAlign = "left";
            ctx.fillText(vMax.toFixed(0), cbX + cbW + 3, padT + 8);
            ctx.fillText(((vMax + vMin) / 2).toFixed(0), cbX + cbW + 3, padT + plotH / 2 + 3);
            ctx.fillText(vMin.toFixed(0) + " dB", cbX + cbW + 3, padT + plotH);

            // Axis labels
            ctx.fillStyle = "#334155";
            ctx.font = "11px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(root.xLabel, padL + plotW / 2, H - 4);

            ctx.save();
            ctx.translate(12, padT + plotH / 2);
            ctx.rotate(-Math.PI / 2);
            ctx.fillText(root.yLabel, 0, 0);
            ctx.restore();
        }
    }
}
