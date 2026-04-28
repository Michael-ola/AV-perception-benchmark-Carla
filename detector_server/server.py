from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Dict

import cv2
import numpy as np
import websockets
from websockets.server import WebSocketServerProtocol

import config
from models.factory import build_model_service
from models.base_model import BaseModelService


MODEL_CACHE: Dict[str, BaseModelService] = {}


def get_model(detector_name: str) -> BaseModelService:
    detector_name = detector_name.lower()
    if detector_name not in MODEL_CACHE:
        MODEL_CACHE[detector_name] = build_model_service(detector_name)
    return MODEL_CACHE[detector_name]


def decode_image(image_b64: str) -> np.ndarray:
    image_bytes = base64.b64decode(image_b64)
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Failed to decode incoming JPEG image.")
    return frame


async def handle_connection(websocket: WebSocketServerProtocol) -> None:
    print("[Server] Client connected")

    try:
        async for message in websocket:
            try:
                payload = json.loads(message)

                frame_id = payload.get("frame_id")
                detector_name = payload.get("detector", "yolo")
                image_b64 = payload["image_b64"]

                frame = decode_image(image_b64)
                model = get_model(detector_name)

                t0 = time.time()
                detections = model.detect(frame)
                inference_ms = (time.time() - t0) * 1000.0

                response = {
                    "frame_id": frame_id,
                    "detector": detector_name,
                    "inference_ms": round(inference_ms, 3),
                    "detections": [
                        {
                            "label": det.label,
                            "confidence": float(det.confidence),
                            "bbox": [int(v) for v in det.bbox],
                        }
                        for det in detections
                    ],
                }

                await websocket.send(json.dumps(response))

            except Exception as e:
                error_response = {
                    "error": str(e),
                    "detections": [],
                }
                await websocket.send(json.dumps(error_response))

    except websockets.ConnectionClosed:
        print("[Server] Client disconnected")


async def main() -> None:
    print(f"[Server] Starting on ws://{config.HOST}:{config.PORT}")
    async with websockets.serve(
        handle_connection,
        config.HOST,
        config.PORT,
        max_size=50_000_000,
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())