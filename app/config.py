from dataclasses import dataclass


@dataclass
class StreamConfig:
    source: str | int  # File path (e.g. "data/sample.mp4"), RTSP URL ("rtsp://..."), or webcam index (0)
    reconnect_delay_sec: float = 1.0
    max_reconnect_delay_sec: float = 10.0
    max_consecutive_failures: int = 15
    read_timeout_sec: float = 2.0
    is_live_stream: bool = False  # True for RTSP/webcam, False for replayable video files