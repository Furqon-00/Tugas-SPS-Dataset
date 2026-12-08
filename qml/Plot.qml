import QtQuick

Item {
    id: root
    property string title: ""
    property string xLabel: ""
    property string yLabel: ""
    property string legend1: ""
    property string legend2: ""
    property string legend3: ""
    property color color1: "#94a3b8"
    property color color2: "#1d4ed8"
    property color color3: "#ea580c"
    property var xs: []
    property var ys1: []
    property var ys2: []
    property var ys3: []
    // Optional multi-channel overlay (list of arrays)
    property var multiYs: []
    property var multiLabels: []
    // Optional marker points (e.g., detected onsets)
    property var markerXs: []
    property var markerYs: []
    property color markerColor: "#dc2626"
    // Optional horizontal threshold line
    property real refLineY: NaN
    property string refLineLabel: ""
    property bool yLog: false

    readonly property var palette: [
        "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4f46e5"
    ]

    onXsChanged: canvas.requestPaint()
    onYs1Changed: canvas.requestPaint()
    onYs2Changed: canvas.requestPaint()
    onYs3Changed: canvas.requestPaint()
    onMultiYsChanged: canvas.requestPaint()
    onMarkerXsChanged: canvas.requestPaint()
    onMarkerYsChanged: canvas.requestPaint()
    onRefLineYChanged: canvas.requestPaint()
    onYLogChanged: canvas.requestPaint()
    onTitleChanged: canvas.requestPaint()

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

        onPaint: {
            var ctx = getContext("2d");
            var W = width;
            var H = height;
            ctx.clearRect(0, 0, W, H);

            var padL = 58, padR = 16, padT = 26, padB = 34;
            var plotW = Math.max(10, W - padL - padR);
            var plotH = Math.max(10, H - padT - padB);

            ctx.fillStyle = "#0f172a";
            ctx.font = "bold 12px sans-serif";
            ctx.textAlign = "left";
            ctx.fillText(root.title, padL, 16);

            var xArr = root.xs || [];
            var y1 = root.ys1 || [];
            var y2 = root.ys2 || [];
            var y3 = root.ys3 || [];
            var mYs = root.multiYs || [];
            var n = xArr.length;
            if (n < 2) {
                ctx.fillStyle = "#64748b";
                ctx.font = "12px sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("No data loaded", padL + plotW / 2, padT + plotH / 2);
                return;
            }

            function txY(v) {
                if (!root.yLog) return v;
                return (v > 0) ? Math.log(v) / Math.LN10 : NaN;
            }

            var xMin = xArr[0], xMax = xArr[n - 1];
            if (xMax <= xMin) xMax = xMin + 1;

            var yMin = Infinity, yMax = -Infinity;
            function scan(arr) {
                for (var i = 0; i < arr.length; i++) {
                    var v = txY(arr[i]);
                    if (isFinite(v)) {
                        if (v < yMin) yMin = v;
                        if (v > yMax) yMax = v;
                    }
                }
            }
            scan(y1);
            scan(y2);
            scan(y3);
            for (var s = 0; s < mYs.length; s++) scan(mYs[s] || []);
            if (isFinite(root.refLineY)) {
                var rv = txY(root.refLineY);
                if (isFinite(rv)) {
                    if (rv < yMin) yMin = rv;
                    if (rv > yMax) yMax = rv;
                }
            }
            if (!isFinite(yMin) || !isFinite(yMax)) { yMin = -1; yMax = 1; }
            if (Math.abs(yMax - yMin) < 1e-9) { yMin -= 1; yMax += 1; }
            var yPad = 0.08 * (yMax - yMin);
            yMin -= yPad;
            yMax += yPad;

            function mapX(v) { return padL + ((v - xMin) / (xMax - xMin)) * plotW; }
            function mapY(v) { return padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH; }

            // Grid and ticks
            ctx.strokeStyle = "#e2e8f0";
            ctx.lineWidth = 1;
            ctx.fillStyle = "#475569";
            ctx.font = "10px sans-serif";
            var ticks = 5;
            for (var t = 0; t <= ticks; t++) {
                var frac = t / ticks;
                var gy = padT + plotH * (1 - frac);
                ctx.beginPath();
                ctx.moveTo(padL, gy);
                ctx.lineTo(padL + plotW, gy);
                ctx.stroke();

                var yv = yMin + frac * (yMax - yMin);
                ctx.textAlign = "right";
                var yTxt = root.yLog ? ("1e" + yv.toFixed(1)) : yv.toFixed(Math.abs(yv) >= 100 ? 0 : 2);
                ctx.fillText(yTxt, padL - 6, gy + 3);

                var gx = padL + plotW * frac;
                ctx.beginPath();
                ctx.moveTo(gx, padT);
                ctx.lineTo(gx, padT + plotH);
                ctx.stroke();

                var xv = xMin + frac * (xMax - xMin);
                ctx.textAlign = "center";
                var xDec = (Math.abs(xMax) < 0.1) ? 4 : (Math.abs(xMax) < 2 ? 2 : (Math.abs(xMax) < 20 ? 1 : 0));
                ctx.fillText(xv.toFixed(xDec), gx, padT + plotH + 14);
            }

            ctx.strokeStyle = "#94a3b8";
            ctx.strokeRect(padL, padT, plotW, plotH);

            ctx.fillStyle = "#334155";
            ctx.font = "11px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(root.xLabel, padL + plotW / 2, H - 4);

            ctx.save();
            ctx.translate(12, padT + plotH / 2);
            ctx.rotate(-Math.PI / 2);
            ctx.fillText(root.yLabel, 0, 0);
            ctx.restore();

            function drawSeries(arr, col, lw) {
                var m = Math.min(xArr.length, arr.length);
                if (m < 2) return;
                var step = Math.max(1, Math.floor(m / 1800));
                ctx.strokeStyle = col;
                ctx.lineWidth = lw;
                ctx.beginPath();
                var started = false;
                for (var i = 0; i < m; i += step) {
                    var v = txY(arr[i]);
                    if (!isFinite(v)) { started = false; continue; }
                    var px = mapX(xArr[i]);
                    var py = mapY(v);
                    if (!started) { ctx.moveTo(px, py); started = true; }
                    else { ctx.lineTo(px, py); }
                }
                ctx.stroke();
            }

            // Clip to plot region
            ctx.save();
            ctx.beginPath();
            ctx.rect(padL, padT, plotW, plotH);
            ctx.clip();

            for (var c = 0; c < mYs.length; c++) {
                drawSeries(mYs[c] || [], root.palette[c % root.palette.length], 1.3);
            }
            drawSeries(y1, root.color1, 1.3);
            drawSeries(y3, root.color3, 1.5);
            drawSeries(y2, root.color2, 1.8);

            // Optional reference line
            if (isFinite(root.refLineY)) {
                var rvy = txY(root.refLineY);
                if (isFinite(rvy)) {
                    var pyRef = mapY(rvy);
                    ctx.save();
                    ctx.strokeStyle = "#dc2626";
                    ctx.lineWidth = 1.2;
                    ctx.setLineDash([5, 4]);
                    ctx.beginPath();
                    ctx.moveTo(padL, pyRef);
                    ctx.lineTo(padL + plotW, pyRef);
                    ctx.stroke();
                    ctx.restore();
                }
            }

            // Optional marker points (e.g., detected onsets)
            var mxs = root.markerXs || [];
            var mys = root.markerYs || [];
            var nm = Math.min(mxs.length, mys.length);
            if (nm > 0) {
                ctx.strokeStyle = root.markerColor;
                ctx.fillStyle = "#ffffff";
                ctx.lineWidth = 1.6;
                for (var mi = 0; mi < nm; mi++) {
                    var mv = txY(mys[mi]);
                    if (!isFinite(mv)) continue;
                    var mx = mapX(mxs[mi]);
                    var my = mapY(mv);
                    ctx.beginPath();
                    ctx.arc(mx, my, 4, 0, 2 * Math.PI);
                    ctx.fill();
                    ctx.stroke();
                }
            }
            ctx.restore();

            // Legend (inside top-right corner of plot box)
            var lx = padL + plotW - 8;
            var ly = padT + 14;
            ctx.font = "11px sans-serif";
            ctx.textAlign = "right";
            if (mYs.length > 0 && root.multiLabels && root.multiLabels.length > 0) {
                for (var ml = Math.min(mYs.length, root.multiLabels.length) - 1; ml >= 0; ml--) {
                    var lbl = "— " + root.multiLabels[ml];
                    ctx.fillStyle = root.palette[ml % root.palette.length];
                    ctx.fillText(lbl, lx, ly);
                    lx -= ctx.measureText(lbl).width + 10;
                }
            } else {
                if (root.refLineLabel !== "" && isFinite(root.refLineY)) {
                    var rl = "-- " + root.refLineLabel;
                    ctx.fillStyle = "#dc2626";
                    ctx.fillText(rl, lx, ly);
                    lx -= ctx.measureText(rl).width + 10;
                }
                if (root.legend3 !== "" && y3.length > 0) {
                    var l3 = "— " + root.legend3;
                    ctx.fillStyle = root.color3;
                    ctx.fillText(l3, lx, ly);
                    lx -= ctx.measureText(l3).width + 10;
                }
                if (root.legend2 !== "" && y2.length > 0) {
                    var l2 = "— " + root.legend2;
                    ctx.fillStyle = root.color2;
                    ctx.fillText(l2, lx, ly);
                    lx -= ctx.measureText(l2).width + 10;
                }
                if (root.legend1 !== "" && y1.length > 0) {
                    ctx.fillStyle = root.color1;
                    ctx.fillText("— " + root.legend1, lx, ly);
                }
            }
        }
    }
}
