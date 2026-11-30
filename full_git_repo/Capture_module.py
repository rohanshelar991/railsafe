from pathlib import Path

import cv2


class VideoFile:
    """Read frames from a video file only; device indexes are not accepted."""

    def __init__(self, path: str | Path):
        if not isinstance(path, (str, Path)) or not Path(path).is_file():
            raise ValueError(f"Video file does not exist: {path}")
        self.video = cv2.VideoCapture(str(path))
        if not self.video.isOpened():
            raise ValueError(f"Cannot open video file: {path}")

    def __del__(self):
        self.video.release()

    def get_frame(self):
        # Grab a single frame of video
        ret, frame = self.video.read()
        return frame
