from dataclasses import dataclass
import logging
import threading
import time
import cv2
import numpy as np

from app.config import StreamConfig

logger = logging.getLogger(__name__)


@dataclass
class FramePacket:
    frame: np.ndarray
    frame_id: int
    timestamp: float


class FrameGrabber:
    def __init__(self, config: StreamConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None

        self._latest_packet: FramePacket | None = None
        self._last_returned_id: int = -1
        self._frame_counter: int = 0
        self._dropped_stale_frames: int = 0
        self._reconnect_count: int = 0
        self._connected: bool = False

    def _open_capture(self) -> cv2.VideoCapture:
        # CAP_FFMPEG works well for RTSP/HTTP/MP4; TCP transport is often more reliable over unstable networks
        if isinstance(self.config.source, str) and self.config.source.startswith("rtsp://"):
            cap = cv2.VideoCapture(self.config.source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(self.config.source)
        return cap

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:
                logger.debug("Error releasing VideoCapture: %s", exc)
            finally:
                self._cap = None
        with self._lock:
            self._connected = False

    def start(self) -> "FrameGrabber":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, name="FrameGrabberThread", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._release_capture()

    def _reader_loop(self) -> None:
        backoff = self.config.reconnect_delay_sec
        failures = 0

        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                self._release_capture()
                cap = self._open_capture()
                if not cap.isOpened():
                    cap.release()
                    failures += 1
                    logger.warning(
                        "Unable to open stream '%s' (attempt %d). Retrying in %.1fs...",
                        self.config.source,
                        failures,
                        backoff,
                    )
                    self._stop_event.wait(backoff)
                    backoff = min(backoff * 1.5, self.config.max_reconnect_delay_sec)
                    continue

                self._cap = cap
                failures = 0
                backoff = self.config.reconnect_delay_sec
                with self._lock:
                    self._connected = True
                    self._reconnect_count += 1
                logger.info("Connected to stream '%s' (connection #%d).", self.config.source, self._reconnect_count)

            ok, frame = self._cap.read()
            if not ok or frame is None:
                failures += 1
                logger.warning("Frame read failed on '%s' (failure count: %d).", self.config.source, failures)

                if not self.config.is_live_stream and not (
                    isinstance(self.config.source, str) and self.config.source.startswith("rtsp://")
                ):
                    # End of local file
                    logger.info("Reached end of video file '%s'.", self.config.source)
                    self._release_capture()
                    break

                if failures >= self.config.max_consecutive_failures:
                    logger.error("Max consecutive read failures reached. Reconnecting stream...")
                    self._release_capture()
                    failures = 0
                    self._stop_event.wait(backoff)
                    backoff = min(backoff * 1.5, self.config.max_reconnect_delay_sec)
                else:
                    time.sleep(0.05)
                continue

            failures = 0
            now = time.monotonic()
            with self._lock:
                if self._latest_packet is not None and self._latest_packet.frame_id > self._last_returned_id:
                    self._dropped_stale_frames += 1
                self._frame_counter += 1
                self._latest_packet = FramePacket(
                    frame=frame,
                    frame_id=self._frame_counter,
                    timestamp=now,
                )

        self._release_capture()

    def get_latest_frame(self, timeout: float = 1.0) -> FramePacket | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                pkt = self._latest_packet
                if pkt is not None and pkt.frame_id != self._last_returned_id:
                    self._last_returned_id = pkt.frame_id
                    return FramePacket(
                        frame=pkt.frame.copy(),
                        frame_id=pkt.frame_id,
                        timestamp=pkt.timestamp,
                    )
            if self._stop_event.is_set():
                return None
            time.sleep(0.005)
        return None

    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            return {
                "connected": self._connected,
                "total_frames_read": self._frame_counter,
                "dropped_stale_frames": self._dropped_stale_frames,
                "reconnect_count": self._reconnect_count,
            }