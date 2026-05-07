#!/usr/bin/env bash

set -e

echo "Creating web app structure..."

mkdir -p web_app/src/components
mkdir -p web_app/src/utils
mkdir -p web_app/public
mkdir -p scripts

cat > web_app/package.json <<'EOF'
{
  "name": "adas-pedestrian-warning-web-app",
  "version": "1.0.0",
  "private": true,
  "type": "module",
  "scripts": {
    "dev": "vite --host 0.0.0.0 --port 5173",
    "build": "vite build",
    "preview": "vite preview --host 0.0.0.0 --port 4173"
  },
  "dependencies": {
    "@vitejs/plugin-react": "latest",
    "vite": "latest",
    "react": "latest",
    "react-dom": "latest",
    "lucide-react": "latest"
  },
  "devDependencies": {}
}
EOF

cat > web_app/index.html <<'EOF'
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>ADAS Pedestrian Warning Prototype</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.jsx"></script>
  </body>
</html>
EOF

cat > web_app/.env.example <<'EOF'
VITE_DETECTOR_WS_URL=ws://127.0.0.1:8765
EOF

cat > web_app/src/main.jsx <<'EOF'
import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import "./styles.css";

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
EOF

cat > web_app/src/utils/risk.js <<'EOF'
export const IPHONE_12_PRO_WIDE_PRESET = {
  name: "iPhone 12 Pro Wide 1x",
  assumedPersonHeightM: 1.7,
  verticalFovDeg: 43
};

export function focalLengthPixelsFromVerticalFov(imageHeight, verticalFovDeg) {
  const fovRad = (verticalFovDeg * Math.PI) / 180;
  return (imageHeight / 2) / Math.tan(fovRad / 2);
}

export function estimateDistanceFromBoxHeight({
  bbox,
  imageHeight,
  preset = IPHONE_12_PRO_WIDE_PRESET
}) {
  if (!bbox || bbox.length !== 4 || !imageHeight) return null;

  const [, y1, , y2] = bbox;
  const bboxHeight = Math.max(1, y2 - y1);

  const focalPx = focalLengthPixelsFromVerticalFov(
    imageHeight,
    preset.verticalFovDeg
  );

  const distanceM = (preset.assumedPersonHeightM * focalPx) / bboxHeight;

  return {
    distanceM,
    bboxHeight,
    bboxHeightRatio: bboxHeight / imageHeight
  };
}

export function getRiskLevel(distanceM) {
  if (distanceM == null || Number.isNaN(distanceM)) {
    return {
      level: "NO PERSON",
      action: "No pedestrian detected",
      severity: "safe"
    };
  }

  if (distanceM <= 8) {
    return {
      level: "BRAKE NOW",
      action: "Pedestrian appears dangerously close",
      severity: "danger"
    };
  }

  if (distanceM <= 15) {
    return {
      level: "WARNING",
      action: "Pedestrian close, prepare to brake",
      severity: "warning"
    };
  }

  return {
    level: "MONITOR",
    action: "Pedestrian detected ahead",
    severity: "monitor"
  };
}

export function selectBestPedestrian(detections) {
  const persons = detections.filter((d) => d.label === "person");

  if (persons.length === 0) return null;

  return persons
    .slice()
    .sort((a, b) => b.confidence - a.confidence)[0];
}
EOF

cat > web_app/src/components/VideoCanvas.jsx <<'EOF'
import React, { useEffect, useRef } from "react";

export default function VideoCanvas({
  videoRef,
  canvasRef,
  detections,
  riskInfo
}) {
  const overlayRef = useRef(null);

  useEffect(() => {
    const video = videoRef.current;
    const canvas = overlayRef.current;
    if (!video || !canvas) return;

    const ctx = canvas.getContext("2d");

    function draw() {
      const width = video.videoWidth || 1280;
      const height = video.videoHeight || 720;

      canvas.width = width;
      canvas.height = height;

      ctx.clearRect(0, 0, width, height);

      for (const det of detections) {
        const [x1, y1, x2, y2] = det.bbox;
        const isPerson = det.label === "person";

        ctx.strokeStyle = isPerson ? "#ef4444" : "#06b6d4";
        ctx.lineWidth = isPerson ? 4 : 2;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        ctx.fillStyle = isPerson ? "#ef4444" : "#06b6d4";
        ctx.font = "18px Arial";
        ctx.fillText(
          `${det.label} ${(det.confidence * 100).toFixed(0)}%`,
          x1,
          Math.max(22, y1 - 8)
        );
      }

      if (riskInfo && riskInfo.bestPerson) {
        const [x1, y1, x2, y2] = riskInfo.bestPerson.bbox;
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 4;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }

      requestAnimationFrame(draw);
    }

    draw();
  }, [videoRef, detections, riskInfo]);

  return (
    <div className="video-stage">
      <video
        ref={videoRef}
        className="video-feed"
        autoPlay
        playsInline
        muted
      />
      <canvas ref={overlayRef} className="overlay-canvas" />
      <canvas ref={canvasRef} className="hidden-canvas" />
    </div>
  );
}
EOF

cat > web_app/src/components/AnalyticsPanel.jsx <<'EOF'
import React from "react";

export default function AnalyticsPanel({
  model,
  connected,
  running,
  inferenceMs,
  detections,
  riskInfo,
  stats
}) {
  const personCount = detections.filter((d) => d.label === "person").length;

  return (
    <aside className="panel">
      <h2>ADAS Warning Panel</h2>

      <div className={`status-card ${riskInfo?.severity || "safe"}`}>
        <div className="status-label">Current Status</div>
        <div className="status-value">{riskInfo?.level || "NO PERSON"}</div>
        <div className="status-action">
          {riskInfo?.action || "No pedestrian detected"}
        </div>
      </div>

      <div className="metric-grid">
        <div className="metric">
          <span>Model</span>
          <strong>{model}</strong>
        </div>

        <div className="metric">
          <span>Server</span>
          <strong>{connected ? "Connected" : "Disconnected"}</strong>
        </div>

        <div className="metric">
          <span>Camera</span>
          <strong>{running ? "Running" : "Stopped"}</strong>
        </div>

        <div className="metric">
          <span>Inference</span>
          <strong>{inferenceMs ? `${inferenceMs.toFixed(1)} ms` : "-"}</strong>
        </div>

        <div className="metric">
          <span>Persons</span>
          <strong>{personCount}</strong>
        </div>

        <div className="metric">
          <span>Distance</span>
          <strong>
            {riskInfo?.distanceM
              ? `${riskInfo.distanceM.toFixed(1)} m approx.`
              : "-"}
          </strong>
        </div>

        <div className="metric">
          <span>Detection Rate</span>
          <strong>{`${(stats.detectionRate * 100).toFixed(1)}%`}</strong>
        </div>

        <div className="metric">
          <span>Frames</span>
          <strong>{stats.totalFrames}</strong>
        </div>
      </div>

      <p className="note">
        Distance is estimated using an iPhone 12 Pro Wide-camera preset and
        pedestrian bounding-box height. It is intended for warning-level
        classification, not certified metric measurement.
      </p>
    </aside>
  );
}
EOF

cat > web_app/src/App.jsx <<'EOF'
import React, { useEffect, useRef, useState } from "react";
import VideoCanvas from "./components/VideoCanvas.jsx";
import AnalyticsPanel from "./components/AnalyticsPanel.jsx";
import {
  estimateDistanceFromBoxHeight,
  getRiskLevel,
  selectBestPedestrian
} from "./utils/risk.js";

const WS_URL = import.meta.env.VITE_DETECTOR_WS_URL || "ws://127.0.0.1:8765";

const MODELS = ["yolo", "detr", "faster_rcnn"];

export default function App() {
  const videoRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const wsRef = useRef(null);
  const intervalRef = useRef(null);
  const frameIdRef = useRef(0);

  const [model, setModel] = useState("yolo");
  const [running, setRunning] = useState(false);
  const [connected, setConnected] = useState(false);
  const [detections, setDetections] = useState([]);
  const [inferenceMs, setInferenceMs] = useState(null);
  const [riskInfo, setRiskInfo] = useState(null);
  const [cameraDevices, setCameraDevices] = useState([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState("");
  const [stats, setStats] = useState({
    totalFrames: 0,
    detectedFrames: 0,
    detectionRate: 0
  });

  useEffect(() => {
    async function loadDevices() {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videos = devices.filter((d) => d.kind === "videoinput");
        setCameraDevices(videos);
      } catch (err) {
        console.error(err);
      }
    }

    loadDevices();
  }, []);

  function connectSocket() {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) return;

    const ws = new WebSocket(WS_URL);

    ws.onopen = () => {
      setConnected(true);
    };

    ws.onclose = () => {
      setConnected(false);
    };

    ws.onerror = () => {
      setConnected(false);
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);

        const nextDetections = data.detections || [];
        setDetections(nextDetections);
        setInferenceMs(data.inference_ms ?? null);

        const video = videoRef.current;
        const imageHeight = video?.videoHeight || 720;

        const bestPerson = selectBestPedestrian(nextDetections);
        const distanceInfo = bestPerson
          ? estimateDistanceFromBoxHeight({
              bbox: bestPerson.bbox,
              imageHeight
            })
          : null;

        const distanceM = distanceInfo?.distanceM ?? null;
        const level = getRiskLevel(distanceM);

        setRiskInfo({
          ...level,
          distanceM,
          bestPerson,
          bboxHeightRatio: distanceInfo?.bboxHeightRatio ?? null
        });

        setStats((prev) => {
          const totalFrames = prev.totalFrames + 1;
          const detectedFrames =
            prev.detectedFrames + (bestPerson ? 1 : 0);

          return {
            totalFrames,
            detectedFrames,
            detectionRate: detectedFrames / totalFrames
          };
        });
      } catch (err) {
        console.error(err);
      }
    };

    wsRef.current = ws;
  }

  async function startCamera() {
    connectSocket();

    const constraints = {
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: selectedDeviceId ? undefined : { ideal: "environment" },
        deviceId: selectedDeviceId ? { exact: selectedDeviceId } : undefined
      },
      audio: false
    };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    videoRef.current.srcObject = stream;

    await videoRef.current.play();

    setRunning(true);

    intervalRef.current = window.setInterval(captureAndSendFrame, 150);
  }

  function stopCamera() {
    if (intervalRef.current) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }

    const stream = videoRef.current?.srcObject;
    if (stream) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
    }

    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    setRunning(false);
    setConnected(false);
  }

  function captureAndSendFrame() {
    const video = videoRef.current;
    const canvas = captureCanvasRef.current;
    const ws = wsRef.current;

    if (!video || !canvas || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (!video.videoWidth || !video.videoHeight) return;

    const width = video.videoWidth;
    const height = video.videoHeight;

    canvas.width = width;
    canvas.height = height;

    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, width, height);

    const dataUrl = canvas.toDataURL("image/jpeg", 0.75);
    const imageB64 = dataUrl.split(",")[1];

    const payload = {
      frame_id: frameIdRef.current++,
      detector: model,
      image_b64: imageB64
    };

    ws.send(JSON.stringify(payload));
  }

  function resetStats() {
    setStats({
      totalFrames: 0,
      detectedFrames: 0,
      detectionRate: 0
    });
  }

  return (
    <main className="app">
      <header className="topbar">
        <div>
          <h1>Real-Time Pedestrian Warning ADAS Prototype</h1>
          <p>
            Phone camera, webcam, or external camera live pedestrian warning
            using YOLO, DETR, or Faster R-CNN.
          </p>
        </div>

        <div className="controls">
          <label>
            Model
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              disabled={running}
            >
              {MODELS.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>

          <label>
            Camera
            <select
              value={selectedDeviceId}
              onChange={(e) => setSelectedDeviceId(e.target.value)}
              disabled={running}
            >
              <option value="">Default back/environment camera</option>
              {cameraDevices.map((device, index) => (
                <option key={device.deviceId} value={device.deviceId}>
                  {device.label || `Camera ${index + 1}`}
                </option>
              ))}
            </select>
          </label>

          {!running ? (
            <button onClick={startCamera}>Start camera</button>
          ) : (
            <button className="danger-button" onClick={stopCamera}>
              Stop camera
            </button>
          )}

          <button className="secondary-button" onClick={resetStats}>
            Reset stats
          </button>
        </div>
      </header>

      <section className="layout">
        <VideoCanvas
          videoRef={videoRef}
          canvasRef={captureCanvasRef}
          detections={detections}
          riskInfo={riskInfo}
        />

        <AnalyticsPanel
          model={model}
          connected={connected}
          running={running}
          inferenceMs={inferenceMs}
          detections={detections}
          riskInfo={riskInfo}
          stats={stats}
        />
      </section>
    </main>
  );
}
EOF

cat > web_app/src/styles.css <<'EOF'
* {
  box-sizing: border-box;
}

body {
  margin: 0;
  background: #0f172a;
  color: #e5e7eb;
  font-family: Arial, Helvetica, sans-serif;
}

.app {
  min-height: 100vh;
  padding: 20px;
}

.topbar {
  display: flex;
  justify-content: space-between;
  gap: 20px;
  align-items: flex-start;
  margin-bottom: 18px;
}

.topbar h1 {
  margin: 0 0 6px;
  font-size: 28px;
}

.topbar p {
  margin: 0;
  color: #cbd5e1;
  max-width: 780px;
}

.controls {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  justify-content: flex-end;
  align-items: end;
}

label {
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 13px;
  color: #cbd5e1;
}

select,
button {
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 10px 12px;
  background: #111827;
  color: #e5e7eb;
}

button {
  cursor: pointer;
  background: #2563eb;
  border-color: #2563eb;
  font-weight: 700;
}

button:hover {
  filter: brightness(1.08);
}

button:disabled,
select:disabled {
  opacity: 0.65;
  cursor: not-allowed;
}

.danger-button {
  background: #dc2626;
  border-color: #dc2626;
}

.secondary-button {
  background: #334155;
  border-color: #475569;
}

.layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 360px;
  gap: 18px;
}

.video-stage {
  position: relative;
  width: 100%;
  background: #020617;
  border: 1px solid #334155;
  border-radius: 18px;
  overflow: hidden;
  min-height: 480px;
}

.video-feed,
.overlay-canvas {
  width: 100%;
  height: 100%;
  min-height: 480px;
  object-fit: contain;
  display: block;
}

.overlay-canvas {
  position: absolute;
  inset: 0;
  pointer-events: none;
}

.hidden-canvas {
  display: none;
}

.panel {
  background: #111827;
  border: 1px solid #334155;
  border-radius: 18px;
  padding: 18px;
}

.panel h2 {
  margin: 0 0 14px;
  font-size: 20px;
}

.status-card {
  border-radius: 16px;
  padding: 16px;
  margin-bottom: 18px;
  border: 1px solid #334155;
}

.status-card.safe {
  background: #064e3b;
}

.status-card.monitor {
  background: #1e3a8a;
}

.status-card.warning {
  background: #92400e;
}

.status-card.danger {
  background: #991b1b;
}

.status-label {
  color: #cbd5e1;
  font-size: 13px;
}

.status-value {
  font-size: 28px;
  font-weight: 800;
  margin-top: 6px;
}

.status-action {
  margin-top: 8px;
  color: #f8fafc;
}

.metric-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 10px;
}

.metric {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  background: #020617;
  border: 1px solid #1f2937;
  border-radius: 12px;
  padding: 12px;
}

.metric span {
  color: #94a3b8;
}

.metric strong {
  text-align: right;
}

.note {
  color: #94a3b8;
  font-size: 13px;
  line-height: 1.45;
  margin-top: 18px;
}

@media (max-width: 1050px) {
  .topbar {
    flex-direction: column;
  }

  .layout {
    grid-template-columns: 1fr;
  }

  .panel {
    order: -1;
  }
}
EOF

cat > scripts/run_web_app.sh <<'EOF'
#!/usr/bin/env bash

set -e

cd web_app

if [ ! -d "node_modules" ]; then
  npm install
fi

npm run dev
EOF

cat > scripts/run_detector_server.sh <<'EOF'
#!/usr/bin/env bash

set -e

cd detector_server
python server.py
EOF

chmod +x scripts/run_web_app.sh
chmod +x scripts/run_detector_server.sh

cat > web_app/README.md <<'EOF'
# ADAS Pedestrian Warning Web App

This web app uses a phone camera, webcam, or external camera as a dashcam-style input.

It sends frames to the existing detector server over WebSocket and receives detections from YOLO, DETR, or Faster R-CNN.

## Start detector server

From the project root:

```bash
./scripts/run_detector_server.sh