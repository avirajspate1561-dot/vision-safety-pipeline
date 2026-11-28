from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    model_path: str
    tracker_cfg: str
    active_zones: int
    total_alerts: int


class DetectionItem(BaseModel):
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: list[int] = Field(..., min_length=4, max_length=4)


class AlertRecord(BaseModel):
    alert_id: str
    zone_name: str
    track_id: int
    class_name: str
    confidence: float
    frame_id: int
    consecutive_frames: int
    snapshot_path: str | None = None


class ImageInferenceResponse(BaseModel):
    frame_id: int
    width: int
    height: int
    inference_ms: float
    fps: float
    detections: list[DetectionItem]
    alerts: list[AlertRecord]


class PolygonZoneInput(BaseModel):
    name: str
    points: list[tuple[int, int]] = Field(..., min_length=3)
    target_classes: list[str] | None = Field(default_factory=lambda: ["person"])
    min_consecutive_frames: int = Field(default=6, ge=1)
    cooldown_sec: float = Field(default=8.0, ge=0.0)
    use_bottom_center: bool = True


class VideoJobRequest(BaseModel):
    source: str
    is_live_stream: bool = False
    max_frames: int | None = Field(default=300, ge=1)
    classes: list[int] | None = Field(default_factory=lambda: [0])
    zones: list[PolygonZoneInput] | None = None


class VideoJobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    source: str
    frames_processed: int = 0
    alerts_triggered: int = 0
    error: str | None = None