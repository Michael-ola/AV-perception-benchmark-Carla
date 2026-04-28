import numpy as np
from typing import Optional


def depth_to_array(depth_image) -> np.ndarray:
    """
    Convert CARLA depth image to meters
    """
    depth = np.frombuffer(depth_image.raw_data, dtype=np.uint8)
    depth = depth.reshape((depth_image.height, depth_image.width, 4))

    # Convert RGB to depth (CARLA encoding)
    normalized = (
        depth[:, :, 2].astype(np.float32) +
        depth[:, :, 1].astype(np.float32) * 256 +
        depth[:, :, 0].astype(np.float32) * 256 * 256
    ) / (256**3 - 1)

    depth_meters = 1000.0 * normalized  # CARLA max depth ~1000m
    return depth_meters


def get_bbox_distance(depth_map: np.ndarray, bbox) -> Optional[float]:
    """
    Estimate distance to object using depth inside bounding box
    """
    x1, y1, x2, y2 = bbox

    h, w = depth_map.shape

    # clamp bbox to image bounds
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    # crop region
    region = depth_map[y1:y2, x1:x2]

    if region.size == 0:
        return None

    # remove invalid / zero values
    valid = region[region > 0]

    if valid.size == 0:
        return None

    # use median for robustness
    return float(np.median(valid))