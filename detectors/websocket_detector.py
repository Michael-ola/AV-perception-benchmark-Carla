from __future__ import annotations

import base64
import json
import queue
import threading
import time
from typing import List, Optional

import cv2
import numpy as np
from websocket import create_connection

from detectors.base_detector import BaseDetector, Detection


class WebSocketDetector(BaseDetector):
    name = "remote"

    def __init__(
        self,
        server_url: str,
        remote_detector_name: str,
        jpeg_quality: int = 80,
        timeout: float = 10.0,
    ) -> None:
        self.server_url = server_url
        self.remote_detector_name = remote_detector_name
        self.jpeg_quality = jpeg_quality
        self.timeout = timeout

        self._send_queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._latest_detections: List[Detection] = []
        self._latest_frame_id: Optional[int] = None
        self._latest_inference_ms: Optional[float] = None
        self._latest_error: Optional[str] = None
        self._connected = False

        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

        time.sleep(0.2)
        print(
            f"[WebSocketDetector] Started async client for {server_url} "
            f"using detector='{remote_detector_name}'"
        )

    def _encode_frame(self, frame: np.ndarray) -> str:
        ok, buf = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)],
        )
        if not ok:
            raise RuntimeError("Failed to JPEG-encode frame for WebSocket detector.")
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    def _worker_loop(self) -> None:
        ws = None
        try:
            ws = create_connection(self.server_url, timeout=self.timeout)
            self._connected = True
            print(f"[WebSocketDetector] Connected to {self.server_url}")

            while not self._stop_event.is_set():
                try:
                    payload = self._send_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                try:
                    ws.send(json.dumps(payload))
                    raw = ws.recv()
                    response = json.loads(raw)

                    detections: List[Detection] = []
                    for det in response.get("detections", []):
                        detections.append(
                            Detection(
                                label=det["label"],
                                confidence=float(det["confidence"]),
                                bbox=tuple(det["bbox"]),
                            )
                        )

                    with self._lock:
                        self._latest_detections = detections
                        self._latest_frame_id = response.get("frame_id")
                        self._latest_inference_ms = response.get("inference_ms")
                        self._latest_error = response.get("error")

                except Exception as e:
                    with self._lock:
                        self._latest_error = str(e)

        except Exception as e:
            with self._lock:
                self._latest_error = f"Connection error: {e}"
        finally:
            self._connected = False
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

    def detect(self, frame: np.ndarray, frame_id: int | None = None) -> List[Detection]:
        try:
            image_b64 = self._encode_frame(frame)
            payload = {
                "frame_id": frame_id,
                "detector": self.remote_detector_name,
                "image_b64": image_b64,
            }

            if self._send_queue.full():
                try:
                    self._send_queue.get_nowait()
                except queue.Empty:
                    pass

            try:
                self._send_queue.put_nowait(payload)
            except queue.Full:
                pass

        except Exception as e:
            with self._lock:
                self._latest_error = str(e)

        with self._lock:
            return list(self._latest_detections)

    def get_latest_metadata(self) -> dict:
        with self._lock:
            return {
                "connected": self._connected,
                "latest_frame_id": self._latest_frame_id,
                "latest_inference_ms": self._latest_inference_ms,
                "latest_error": self._latest_error,
            }

    def close(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)