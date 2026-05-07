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
