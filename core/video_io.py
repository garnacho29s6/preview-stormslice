"""Video file reader with ffmpeg fallback.

Some macOS OpenCV wheels (e.g. opencv-python-headless 5.x) are built without the FFMPEG backend and
cannot open .mp4 files. `open_video()` returns a normal `cv2.VideoCapture` when it works, otherwise a
small cv2-compatible shim decoding frames through the `ffmpeg` binary (BGR24, same as OpenCV).
Only file paths use the fallback; camera indices and network URLs always go to OpenCV.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


class FFmpegCapture:
    """Minimal subset of cv2.VideoCapture: isOpened/read/grab/set(POS_FRAMES)/get/release."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._proc: subprocess.Popen | None = None
        self._pos = 0
        self.width = self.height = 0
        self.fps = 25.0
        self.frame_count = -1
        self._opened = False
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not Path(self.path).is_file():
            return
        self._ffmpeg = ffmpeg
        info = subprocess.run([ffmpeg, "-hide_banner", "-i", self.path], capture_output=True, text=True).stderr
        m = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", info)
        if not m:
            return
        self.width, self.height = int(m.group(1)), int(m.group(2))
        f = re.search(r"(\d+(?:\.\d+)?)\s*fps", info)
        if f:
            self.fps = float(f.group(1))
        d = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
        if d:
            secs = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3))
            self.frame_count = int(round(secs * self.fps))
        self._start(0)
        self._opened = True

    def _start(self, frame_index: int) -> None:
        self._stop()
        cmd = [self._ffmpeg, "-loglevel", "error"]
        if frame_index > 0:
            cmd += ["-ss", f"{frame_index / self.fps:.4f}"]
        cmd += ["-i", self.path, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._pos = frame_index

    def _stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2)
            except Exception:
                pass
            self._proc = None

    def isOpened(self) -> bool:  # noqa: N802 (cv2 naming)
        return self._opened

    def read(self):
        if not self.grab():
            return False, None
        return self.retrieve()

    def grab(self) -> bool:
        self._last = None
        if not self._opened or self._proc is None:
            return False
        n = self.width * self.height * 3
        raw = self._proc.stdout.read(n)
        if len(raw) < n:
            return False
        self._pos += 1
        self._last = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3).copy()
        return True

    def retrieve(self):
        return (True, self._last) if getattr(self, "_last", None) is not None else (False, None)

    def set(self, prop: int, value: float) -> bool:
        if prop == cv2.CAP_PROP_POS_FRAMES and self._opened:
            self._start(int(value))
            return True
        return False

    def get(self, prop: int) -> float:
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_COUNT: float(self.frame_count),
                cv2.CAP_PROP_FRAME_WIDTH: float(self.width), cv2.CAP_PROP_FRAME_HEIGHT: float(self.height),
                cv2.CAP_PROP_POS_FRAMES: float(self._pos),
                cv2.CAP_PROP_POS_MSEC: self._pos / self.fps * 1000.0}.get(prop, 0.0)

    def release(self) -> None:
        self._stop()
        self._opened = False


def open_video(source):
    """cv2.VideoCapture for cameras/URLs/working files; ffmpeg shim for local files OpenCV cannot decode."""
    cap = cv2.VideoCapture(source)
    if cap.isOpened() or not isinstance(source, (str, Path)) or not Path(str(source)).is_file():
        return cap
    cap.release()
    return FFmpegCapture(source)
