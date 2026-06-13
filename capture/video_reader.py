"""In-memory video frame reader for MP4 files.

No frames are written to disk. SAM receives the MP4 path directly;
YOLO and CLIP receive PIL Images from this reader.

Usage::

    from capture.video_reader import VideoFrameReader, cam_data_from_video

    reader = VideoFrameReader("/path/to/IOI_09.mp4", start=10, end=50)
    pil_img = reader.read_pil(0)   # frame 0 within the range (global frame 10)
    print(len(reader))             # 40 frames

    cam_data = cam_data_from_video("/path/to/IOI_09.mp4", start=10, end=50)
"""
import logging
import os
from typing import Any, Dict

import numpy as np

logger = logging.getLogger(__name__)


class VideoFrameReader:
    """Random-access frame reader for MP4 videos. No disk I/O for frames.

    Keeps a single persistent ``cv2.VideoCapture`` and decodes **forward**:
    when the requested frame is at or after the current position it reads
    sequentially (no seek), and only seeks when asked for an earlier frame.
    For 4K H.264/H.265 with a large GOP this avoids the per-frame
    seek-from-keyframe re-decode that made sequential access quadratic.

    Frames returned are byte-identical to the previous open/seek/read/close
    implementation: same decoder, same color order (BGR), same dtype.

    Not thread-safe (single shared capture + position cursor). The ma_2d /
    overlay paths read frames serially per source, so this is the common case.
    """

    def __init__(self, video_path: str, start: int = None, end: int = None):
        import cv2

        self.video_path = os.path.abspath(video_path)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        self.start = max(0, min(start or 0, total))
        self.end = max(self.start, min(end or total, total))
        self.n_frames = self.end - self.start
        # Persistent capture for sequential forward decode. Lazily opened on
        # first read; ``_cap_pos`` is the global index of the NEXT frame the
        # capture will return (i.e. one past the last decoded frame).
        self._cap = None
        self._cap_pos = -1
        # Optional in-memory decode cache (F3, SW-343). Off by default so the
        # streaming callers (ma_2d overlay, etc.) keep their tiny footprint.
        # When enabled, a decoded frame is memoised by local index so that
        # multiple consumers of the *same* frame within one camera (e.g. the
        # SAM JPEG-extraction forward pass and the init-frame YOLO sweep) share
        # a single decode instead of re-decoding (and back-seeking) the 4K
        # frames. Cached arrays are byte-identical to a fresh decode; reads
        # return a copy so a consumer that mutates BGR in place cannot corrupt
        # the cache.
        self._decode_cache = None
        logger.info(
            "VideoFrameReader: '%s' frames [%d:%d] (%d of %d frames, %dx%d, %.1f fps)",
            os.path.basename(video_path), self.start, self.end,
            self.n_frames, total, self.width, self.height, self.fps,
        )

    def __len__(self) -> int:
        return self.n_frames

    def _ensure_cap(self):
        import cv2
        if self._cap is None:
            self._cap = cv2.VideoCapture(self.video_path)
            if not self._cap.isOpened():
                raise RuntimeError(f"Cannot open video: {self.video_path}")
            self._cap_pos = 0
        return self._cap

    def enable_decode_cache(self):
        """Memoise decoded frames in memory (F3, SW-343).

        Idempotent. Once enabled, every :meth:`read_bgr` (and therefore
        :meth:`read_rgb` / :meth:`read_pil`) for a given local index is decoded
        at most once; later reads of the same index are served from memory.
        Intended for the per-camera init phase where the same frames feed
        several consumers. The cache lives as long as the reader; for a 60f
        clip at 4K this is ~1.5 GB, which is why it is opt-in.
        """
        if self._decode_cache is None:
            self._decode_cache = {}

    def read_bgr(self, local_idx: int) -> np.ndarray:
        """Read frame as BGR numpy array (cv2 convention).

        Decodes forward from the persistent capture; seeks only when the
        requested global index is behind the current cursor.
        """
        import cv2

        if local_idx < 0 or local_idx >= self.n_frames:
            raise IndexError(f"Frame index {local_idx} out of range [0, {self.n_frames})")

        # Decode cache hit: return a copy so callers can't mutate the cached
        # array. Byte-identical to a fresh decode.
        if self._decode_cache is not None and local_idx in self._decode_cache:
            return self._decode_cache[local_idx].copy()

        global_idx = self.start + local_idx
        cap = self._ensure_cap()

        # Seek only when going backward (or cursor unknown). Forward access
        # reads sequentially, skipping intervening frames without seeking.
        if global_idx < self._cap_pos:
            cap.set(cv2.CAP_PROP_POS_FRAMES, global_idx)
            self._cap_pos = global_idx
        elif global_idx > self._cap_pos:
            # Skip-decode forward to the target (grab() decodes without copy).
            while self._cap_pos < global_idx:
                if not cap.grab():
                    raise RuntimeError(
                        f"Failed to advance to frame {global_idx} in '{self.video_path}'")
                self._cap_pos += 1

        ret, frame = cap.read()
        if not ret:
            raise RuntimeError(f"Failed to read frame {global_idx} from '{self.video_path}'")
        self._cap_pos += 1
        if self._decode_cache is not None:
            self._decode_cache[local_idx] = frame.copy()
        return frame

    def close(self):
        """Release the persistent capture, if open."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            self._cap_pos = -1
        # Drop any memoised frames so the reader stops pinning ~GBs of RGB.
        # A subsequent read just re-decodes (still correct).
        if self._decode_cache is not None:
            self._decode_cache = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def read_rgb(self, local_idx: int) -> np.ndarray:
        """Read frame as RGB numpy array."""
        import cv2
        return cv2.cvtColor(self.read_bgr(local_idx), cv2.COLOR_BGR2RGB)

    def read_pil(self, local_idx: int):
        """Read frame as PIL Image (RGB)."""
        from PIL import Image
        return Image.fromarray(self.read_rgb(local_idx))


def cam_data_from_video(video_path: str, start: int = None, end: int = None) -> Dict[str, Any]:
    """Build a cam_data dict from an MP4 video -- no disk I/O.

    Args:
        video_path: Path to MP4 video file.
        start: First frame index (0-based, inclusive). None = 0.
        end: Last frame index (0-based, exclusive). None = all frames.

    Returns:
        Dict compatible with ``process_multi_video_auto`` / ``FrameSource`` factory.
    """
    cam_name = os.path.splitext(os.path.basename(video_path))[0]
    reader = VideoFrameReader(video_path, start=start, end=end)

    return {
        'cam_name': np.array(cam_name),
        'video_path': np.array(os.path.abspath(video_path)),
        'frame_reader': reader,
    }
