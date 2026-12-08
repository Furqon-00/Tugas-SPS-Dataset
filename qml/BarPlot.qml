import QtQuick

Item {
    id: root
    property string title: ""
    property string xLabel: ""
    property string yLabel: ""
    property bool horizontal: false
    property var labels: []
    property var values: []
    property var values2: []
    property string legend1: ""
    property string legend2: ""
    property color color1: "#2563eb"
    property color color2: "#16a34a"

    onLabelsChanged: canvas.requestPaint()
    onValuesChanged: canvas.requestPaint()
    onValues2Changed: canvas.requestPaint()
    onHorizontalChanged: canvas.requestPaint()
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

            var lbls = root.labels || [];
            var v1 = root.values || [];
            var v2 = root.values2 || [];
            var has2 = v2.length === v1.length && v2.length > 0 && v2.some(function(x){ return x > 0; });
            var n = Math.min(lbls.length, v1.length);

            var padL = root.horizontal ? 128 : 52;
            var padR = 26, padT = 26, padB = root.horizontal ? 32 : 44;
            var plotW = Math.max(10, W - padL - padR);
            var plotH = Math.max(10, H - padT - padB);

            ctx.fillStyle = "#0f172a";
            ctx.font = "bold 12px sans-serif";
            ctx.textAlign = "left";
            ctx.fillText(root.title, 12, 16);

            if (n < 1) {
                ctx.fillStyle = "#64748b";
                ctx.font = "12px sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("No chart data yet", padL + plotW / 2, padT + plotH / 2);
                return;
            }

            var vMax = 0.0;
            for (var i = 0; i < n; i++) {
                if (isFinite(v1[i]) && v1[i] > vMax) vMax = v1[i];
                if (has2 && isFinite(v2[i]) && v2[i] > vMax) vMax = v2[i];
            }
            if (vMax <= 0) vMax = 1.0;
            vMax *= 1.15;

            ctx.strokeStyle = "#e2e8f0";
            ctx.lineWidth = 1;
            ctx.fillStyle = "#475569";
            ctx.font = "10px sans-serif";

            if (root.horizontal) {
                for (var g = 0; g <= 4; g++) {
                    var gx = padL + plotW * (g / 4);
                    ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH); ctx.stroke();
                    ctx.textAlign = "center";
                    var xv = vMax * (g / 4);
                    ctx.fillText(xv.toFixed(vMax < 2 ? 2 : 0), gx, padT + plotH + 14);
                }
                var slotH = plotH / n;
                var barH = Math.max(4, slotH * (has2 ? 0.36 : 0.65));
                for (var r = 0; r < n; r++) {
                    var cy = padT + (n - 1 - r) * slotH + slotH / 2;
                    ctx.fillStyle = "#1e293b";
                    ctx.textAlign = "right";
                    var nm = String(lbls[r]);
                    if (nm.length > 18) nm = nm.slice(0, 17) + "…";
                    ctx.fillText(nm, padL - 6, cy + 3);

                    var w1 = Math.max(0, (v1[r] / vMax) * plotW);
                    ctx.fillStyle = root.color1;
                    var y1Top = has2 ? (cy - barH - 1) : (cy - barH / 2);
                    ctx.fillRect(padL, y1Top, w1, barH);
                    ctx.fillStyle = "#334155";
                    ctx.textAlign = "left";
                    ctx.fillText(v1[r].toFixed(vMax < 2 ? 2 : 1), padL + w1 + 4, y1Top + barH * 0.8);

                    if (has2) {
                        var w2 = Math.max(0, (v2[r] / vMax) * plotW);
                        ctx.fillStyle = root.color2;
                        ctx.fillRect(padL, cy + 1, w2, barH);
                        ctx.fillStyle = "#15803d";
                        ctx.fillText(v2[r].toFixed(2), padL + w2 + 4, cy + 1 + barH * 0.8);
                    }
                }
            } else {
                for (var gyi = 0; gyi <= 4; gyi++) {
                    var frac = gyi / 4;
                    var gy = padT + plotH * (1 - frac);
                    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + plotW, gy); ctx.stroke();
                    ctx.textAlign = "right";
                    var yv = vMax * frac;
                    ctx.fillText(yv.toFixed(vMax < 2 ? 2 : 0), padL - 6, gy + 3);
                }
                var slotW = plotW / n;
                var barW = Math.max(6, Math.min(44, slotW * (has2 ? 0.36 : 0.58)));
                for (var c = 0; c < n; c++) {
                    var cx = padL + c * slotW + slotW / 2;
                    var h1 = Math.max(0, (v1[c] / vMax) * plotH);
                    var x1 = has2 ? (cx - barW - 1) : (cx - barW / 2);
                    ctx.fillStyle = root.color1;
                    ctx.fillRect(x1, padT + plotH - h1, barW, h1);
                    ctx.fillStyle = "#1e293b";
                    ctx.textAlign = "center";
                    ctx.fillText(v1[c].toFixed(vMax < 2 ? 2 : 1), x1 + barW / 2, padT + plotH - h1 - 4);

                    if (has2) {
                        var h2 = Math.max(0, (v2[c] / vMax) * plotH);
                        ctx.fillStyle = root.color2;
                        ctx.fillRect(cx + 1, padT + plotH - h2, barW, h2);
                    }

                    ctx.fillStyle = "#334155";
                    var clbl = String(lbls[c]);
                    if (clbl.length > 12) clbl = clbl.slice(0, 11) + "…";
                    ctx.fillText(clbl, cx, padT + plotH + 15);
                }
            }

            ctx.strokeStyle = "#94a3b8";
            ctx.strokeRect(padL, padT, plotW, plotH);

            if (root.legend1 !== "" || root.legend2 !== "") {
                var lx = padL + plotW - 8;
                ctx.font = "11px sans-serif";
                ctx.textAlign = "right";
                if (has2 && root.legend2 !== "") {
                    ctx.fillStyle = root.color2;
                    ctx.fillText("■ " + root.legend2, lx, 16);
                    lx -= ctx.measureText("■ " + root.legend2).width + 12;
                }
                if (root.legend1 !== "") {
                    ctx.fillStyle = root.color1;
                    ctx.fillText("■ " + root.legend1, lx, 16);
                }
            }

            ctx.fillStyle = "#334155";
            ctx.font = "11px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(root.xLabel, padL + plotW / 2, H - 4);
        }
    }
}
