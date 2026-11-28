from dataclasses import dataclass, field
import time
import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        # Useful for ground-plane / floor zone checks (e.g., person feet position)
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))


@dataclass
class TrackingResult:
    frame_id: int
    inference_ms: float
    fps: float
    objects: list[TrackedObject] = field(default_factory=list)


class ObjectTracker:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        tracker_cfg: str = "bytetrack.yaml",
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.5,
        classes: list[int] | None = None,
        device: str | None = None,
    ) -> None:
        self.model = YOLO(model_path)
        self.tracker_cfg = tracker_cfg
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes
        self.device = device
        self._last_time: float | None = None
        self._smoothed_fps: float = 0.0

    def _update_fps(self) -> float:
        now = time.monotonic()
        if self._last_time is not None:
            dt = now - self._last_time
            if dt > 0:
                inst_fps = 1.0 / dt
                self._smoothed_fps = inst_fps if self._smoothed_fps == 0.0 else (0.85 * self._smoothed_fps + 0.15 * inst_fps)
        self._last_time = now
        return round(self._smoothed_fps, 2)

    def track_frame(self, frame: np.ndarray, frame_id: int) -> TrackingResult:
        t0 = time.perf_counter()
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_cfg,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0
        fps = self._update_fps()

        objects: list[TrackedObject] = []
        if results and len(results) > 0:
            r = results[0]
            names = r.names or self.model.names
            boxes = r.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                track_ids = (
                    boxes.id.cpu().numpy().astype(int)
                    if boxes.id is not None
                    else np.full(len(boxes), -1, dtype=int)
                )

                for box, conf, cls_id, tid in zip(xyxy, confs, cls_ids, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    label = names.get(int(cls_id), str(cls_id)) if isinstance(names, dict) else names[int(cls_id)]
                    objects.append(
                        TrackedObject(
                            track_id=int(tid),
                            class_id=int(cls_id),
                            class_name=str(label),
                            confidence=float(conf),
                            bbox=(x1, y1, x2, y2),
                        )
                    )

        return TrackingResult(
            frame_id=frame_id,
            inference_ms=round(inference_ms, 2),
            fps=fps,
            objects=objects,
        )

    @staticmethod
    def annotate_frame(frame: np.ndarray, result: TrackingResult) -> np.ndarray:
        annotated = frame.copy()
        for obj in result.objects:
            x1, y1, x2, y2 = obj.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
            tag = f"ID:{obj.track_id} {obj.class_name} {obj.confidence:.2f}"
            cv2.putText(
                annotated,
                tag,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 0),
                2,
            )

        hud = f"Frame: {result.frame_id} | Inf: {result.inference_ms:.1f}ms | FPS: {result.fps:.1f} | Tracks: {len(result.objects)}"
        cv2.putText(annotated, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
        return annotated