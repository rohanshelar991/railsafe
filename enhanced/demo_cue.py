from __future__ import annotations

import cv2
import numpy as np


def locate_green_demo_target(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find the green target cue in the designated crash-demo clip only.

    This is a color heuristic for the tabletop demonstration, not a YOLO
    object detection or a general tree detector.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (32, 55, 35), (90, 255, 255))
    height, width = mask.shape
    mask[:int(height * 0.25), :] = 0
    mask[int(height * 0.82):, :] = 0
    mask[:, :int(width * 0.50)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [
        index for index in range(1, count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= 300
        and int(stats[index, cv2.CC_STAT_WIDTH]) >= 12
        and int(stats[index, cv2.CC_STAT_HEIGHT]) >= 12
    ]
    if not candidates:
        return None
    target = max(candidates, key=lambda index: int(stats[index, cv2.CC_STAT_AREA]))
    return tuple(int(value) for value in stats[target, :4])
