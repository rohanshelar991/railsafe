from __future__ import annotations

import time

import cv2
import numpy as np


def enhance_low_light(frame: np.ndarray, brightness: int = 0, contrast: float = 1.25) -> tuple[np.ndarray, float]:
    """Apply optional brightness, contrast and CLAHE enhancement; return frame and processing ms."""
    started = time.perf_counter()
    adjusted = cv2.convertScaleAbs(frame, alpha=float(contrast), beta=int(brightness))
    lab = cv2.cvtColor(adjusted, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    enhanced = cv2.cvtColor(cv2.merge((lightness, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
    return enhanced, (time.perf_counter() - started) * 1000
