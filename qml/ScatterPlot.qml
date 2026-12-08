import QtQuick

Item {
    id: root
    property string title: "PCA / Scatter"
    property string xLabel: "PC1"
    property string yLabel: "PC2"
    property var xs: []
    property var ys: []
    property var groups: []
    property var groupNames: []
    property var shapes: []
    property bool drawDiagonal: false

    readonly property var palette: [
        "#2563eb", "#ea580c", "#16a34a", "#dc2626", "#7c3aed",
        "#0891b2", "#ca8a04", "#db2777", "#4f46e5", "#0d9488",
        "#65a30d", "#9333ea"
    ]

    onXsChanged: canvas.requestPaint()
    onYsChanged: canvas.requestPaint()
    onGroupsChanged: canvas.requestPaint()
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

            var padL = 56, padR = 130, padT = 26, padB = 34;
            var plotW = Math.max(10, W - padL - padR);
            var plotH = Math.max(10, H - padT - padB);

            ctx.fillStyle = "#0f172a";
            ctx.font = "bold 12px sans-serif";
            ctx.textAlign = "left";
            ctx.fillText(root.title, padL, 16);

            var xArr = root.xs || [];
            var yArr = root.ys || [];
            var gArr = root.groups || [];
            var sArr = root.shapes || [];
            var n = Math.min(xArr.length, yArr.length);
            if (n < 1) {
                ctx.fillStyle = "#64748b";
                ctx.font = "12px sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("Click 'Jalankan Analisis' to compute PCA / ML", padL + plotW / 2, padT + plotH / 2);
                return;
            }

            // Compute robust visual bounds (clip extreme >5*IQR only if >20 pts)
            var xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
            for (var i = 0; i < n; i++) {
                var xv = xArr[i], yv = yArr[i];
                if (isFinite(xv) && isFinite(yv)) {
                    if (xv < xMin) xMin = xv;
                    if (xv > xMax) xMax = xv;
                    if (yv < yMin) yMin = yv;
                    if (yv > yMax) yMax = yv;
                }
            }
            if (root.drawDiagonal) {
                var lo = Math.min(xMin, yMin);
                var hi = Math.max(xMax, yMax);
                xMin = yMin = lo;
                xMax = yMax = hi;
            }
            if (Math.abs(xMax - xMin) < 1e-9) { xMin -= 1; xMax += 1; }
            if (Math.abs(yMax - yMin) < 1e-9) { yMin -= 1; yMax += 1; }
            var xPad = 0.08 * (xMax - xMin);
            var yPad = 0.08 * (yMax - yMin);
            xMin -= xPad; xMax += xPad;
            yMin -= yPad; yMax += yPad;

            function mapX(v) { return padL + ((v - xMin) / (xMax - xMin)) * plotW; }
            function mapY(v) { return padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH; }

            // Grid
            ctx.strokeStyle = "#e2e8f0";
            ctx.lineWidth = 1;
            ctx.fillStyle = "#475569";
            ctx.font = "10px sans-serif";
            for (var t = 0; t <= 4; t++) {
                var frac = t / 4;
                var gy = padT + plotH * (1 - frac);
                ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + plotW, gy); ctx.stroke();
                ctx.textAlign = "right";
                var yvTick = yMin + frac * (yMax - yMin);
                ctx.fillText(yvTick.toFixed(Math.abs(yvTick) >= 50 ? 0 : 1), padL - 6, gy + 3);

                var gx = padL + plotW * frac;
                ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH); ctx.stroke();
                ctx.textAlign = "center";
                var xvTick = xMin + frac * (xMax - xMin);
                ctx.fillText(xvTick.toFixed(Math.abs(xvTick) >= 50 ? 0 : 1), gx, padT + plotH + 14);
            }

            ctx.strokeStyle = "#94a3b8";
            ctx.strokeRect(padL, padT, plotW, plotH);

            // Optional y = x reference line for regression
            if (root.drawDiagonal) {
                ctx.save();
                ctx.strokeStyle = "#64748b";
                ctx.lineWidth = 1.2;
                ctx.setLineDash([5, 4]);
                ctx.beginPath();
                ctx.moveTo(mapX(xMin), mapY(xMin));
                ctx.lineTo(mapX(xMax), mapY(xMax));
                ctx.stroke();
                ctx.restore();
            }

            // Scatter points
            for (var p = 0; p < n; p++) {
                if (!isFinite(xArr[p]) || !isFinite(yArr[p])) continue;
                var px = mapX(xArr[p]);
                var py = mapY(yArr[p]);
                var g = (p < gArr.length) ? gArr[p] : 0;
                var shp = (p < sArr.length) ? sArr[p] : 0;
                ctx.fillStyle = root.palette[Math.abs(g) % root.palette.length];
                ctx.globalAlpha = 0.82;
                ctx.beginPath();
                if (shp === 1) {
                    // Triangle (Batch 2 or Gas B)
                    ctx.moveTo(px, py - 4);
                    ctx.lineTo(px - 3.8, py + 3.2);
                    ctx.lineTo(px + 3.8, py + 3.2);
                    ctx.closePath();
                } else {
                    ctx.arc(px, py, 3.3, 0, 2 * Math.PI);
                }
                ctx.fill();
            }
            ctx.globalAlpha = 1.0;

            // Legend column on the right
            var gNames = root.groupNames || [];
            var lx = padL + plotW + 10;
            var ly = padT + 10;
            ctx.font = "10px sans-serif";
            ctx.textAlign = "left";
            var maxLeg = Math.min(gNames.length, 14);
            for (var li = 0; li < maxLeg; li++) {
                ctx.fillStyle = root.palette[li % root.palette.length];
                ctx.beginPath();
                ctx.arc(lx + 4, ly + li * 16, 3.5, 0, 2 * Math.PI);
                ctx.fill();
                ctx.fillStyle = "#1e293b";
                var nm = String(gNames[li]);
                if (nm.length > 17) nm = nm.slice(0, 16) + "…";
                ctx.fillText(nm, lx + 12, ly + li * 16 + 3);
            }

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
