# ADAS Pedestrian Warning Web App

This web app uses a phone camera, webcam, or external camera as a dashcam-style input.

It sends frames to the existing detector server over WebSocket and receives detections from YOLO, DETR, or Faster R-CNN.

## Start detector server

From the project root:

```bash
./scripts/run_detector_server.sh
