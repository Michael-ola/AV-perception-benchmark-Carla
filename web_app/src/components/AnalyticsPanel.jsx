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
