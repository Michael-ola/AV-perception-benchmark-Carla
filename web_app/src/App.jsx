import React, { useEffect, useRef, useState } from "react";
import VideoCanvas from "./components/VideoCanvas.jsx";
import AnalyticsPanel from "./components/AnalyticsPanel.jsx";
import {
  estimateDistanceFromBoxHeight,
  getRiskLevel,
  selectBestPedestrian
} from "./utils/risk.js";

function getDefaultWebSocketUrl() {
  const envUrl = import.meta.env.VITE_DETECTOR_WS_URL;
  if (envUrl) return envUrl;

  const host = window.location.hostname || "127.0.0.1";

  if (window.location.protocol === "https:") {
    return `wss://${host}:8765`;
  }

  return `ws://${host}:8765`;
}

const WS_URL = getDefaultWebSocketUrl();

const MODELS = ["yolo", "detr", "faster_rcnn"];

export default function App() {
  const videoRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const wsRef = useRef(null);
  const intervalRef = useRef(null);
  const frameIdRef = useRef(0);

  const lastSpokenLevelRef = useRef("");
  const lastSpeakTimeRef = useRef(0);

  const [model, setModel] = useState("yolo");
  const [running, setRunning] = useState(false);
  const [connected, setConnected] = useState(false);
  const [detections, setDetections] = useState([]);
  const [inferenceMs, setInferenceMs] = useState(null);
  const [riskInfo, setRiskInfo] = useState(null);
  const [cameraDevices, setCameraDevices] = useState([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState("");
  const [cameraError, setCameraError] = useState("");
  const [serverError, setServerError] = useState("");
  const [voiceEnabled, setVoiceEnabled] = useState(true);

  const [stats, setStats] = useState({
    totalFrames: 0,
    detectedFrames: 0,
    detectionRate: 0
  });

  useEffect(() => {
    async function loadDevices() {
      try {
        if (!navigator.mediaDevices?.enumerateDevices) return;

        const devices = await navigator.mediaDevices.enumerateDevices();
        const videos = devices.filter((d) => d.kind === "videoinput");
        setCameraDevices(videos);
      } catch (err) {
        console.error(err);
      }
    }

    loadDevices();
  }, []);

  function speakWarning(nextRiskInfo) {
    if (!voiceEnabled) return;
    if (!("speechSynthesis" in window)) return;
    if (!nextRiskInfo) return;

    const level = nextRiskInfo.level;
    const now = Date.now();

    if (level !== "WARNING" && level !== "BRAKE NOW") return;

    const cooldownMs = level === "BRAKE NOW" ? 3500 : 5000;
    const sameLevel = lastSpokenLevelRef.current === level;
    const recentlySpoken = now - lastSpeakTimeRef.current < cooldownMs;

    if (sameLevel && recentlySpoken) return;

    if (window.speechSynthesis.speaking) return;

    let message = "";

    if (level === "BRAKE NOW") {
      message = "Brake now. Pedestrian dangerously close.";
    } else if (level === "WARNING") {
      message = "Warning. Pedestrian close ahead.";
    }

    if (!message) return;

    const utterance = new SpeechSynthesisUtterance(message);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    window.speechSynthesis.speak(utterance);

    lastSpokenLevelRef.current = level;
    lastSpeakTimeRef.current = now;
  }
  function connectSocket() {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) return;

    setServerError("");

    const ws = new WebSocket(WS_URL);

    ws.onopen = () => {
      setConnected(true);
      setServerError("");
    };

    ws.onclose = () => {
      setConnected(false);
    };

    ws.onerror = () => {
      setConnected(false);
      setServerError(
        `Could not connect to detector server at ${WS_URL}. If using phone over HTTPS, use a secure WSS detector URL.`
      );
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);

        if (data.error) {
          setServerError(data.error);
        }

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

        const nextRiskInfo = {
          ...level,
          distanceM,
          bestPerson,
          bboxHeightRatio: distanceInfo?.bboxHeightRatio ?? null
        };

        setRiskInfo(nextRiskInfo);
        speakWarning(nextRiskInfo);

        setStats((prev) => {
          const totalFrames = prev.totalFrames + 1;
          const detectedFrames = prev.detectedFrames + (bestPerson ? 1 : 0);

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
    try {
      setCameraError("");
      setServerError("");

      if (!window.isSecureContext) {
        throw new Error(
          "Camera access requires HTTPS on phones and shared-network devices. Use https://localhost on the PC or https://YOUR_PC_IP:5173 on your phone."
        );
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera API is not available in this browser.");
      }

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

      if (!videoRef.current) {
        throw new Error("Video element was not ready.");
      }

      videoRef.current.srcObject = stream;
      await videoRef.current.play();

      setRunning(true);

      intervalRef.current = window.setInterval(captureAndSendFrame, 150);
    } catch (err) {
      console.error(err);

      const message =
        err?.message ||
        "Could not start camera. Check browser camera permission and HTTPS.";

      setCameraError(message);
      stopCamera();
    }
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

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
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

    lastSpokenLevelRef.current = "";
    lastSpeakTimeRef.current = 0;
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

          <label className="checkbox-label">
            Voice warning
            <input
              type="checkbox"
              checked={voiceEnabled}
              onChange={(e) => setVoiceEnabled(e.target.checked)}
            />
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

      {(cameraError || serverError) && (
        <section className="error-box">
          {cameraError && <p>{cameraError}</p>}
          {serverError && <p>{serverError}</p>}
          <p>
            For phone camera testing, open the app with HTTPS. If using HTTPS,
            the detector WebSocket should also use WSS or a secure tunnel.
          </p>
        </section>
      )}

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