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
