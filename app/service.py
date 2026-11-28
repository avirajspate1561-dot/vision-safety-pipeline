import logging
import os
import threading
import uuid
import cv2
import numpy as np

from app.config import StreamConfig
from app.frame_grabber import FrameGrabber
from app.queue_store import RedisQueueStore
from app.schemas import AlertRecord, DetectionItem, ImageInferenceResponse, PolygonZoneInput, VideoJobResponse
from app.tracker import ObjectTracker
from app.zone_monitor import PolygonZone, ZoneMonitor

logger = logging.getLogger(__name__)


class VisionPipelineService:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        tracker_cfg: str = "bytetrack.yaml",
        conf_threshold: float = 0.4,
        snapshot_dir: str = "outputs/snapshots",
        redis_url: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.tracker_cfg = tracker_cfg
        self.conf_threshold = conf_threshold
        self.snapshot_dir = snapshot_dir
        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")

        self.tracker: ObjectTracker | None = None
        self.store = RedisQueueStore(redis_url=self.redis_url)
        self.default_zones: list[PolygonZone] = [
            PolygonZone(
                name="restricted_zone_default",
                points=[(150, 150), (500, 150), (550, 450), (120, 450)],
                target_classes={"person"},
                min_consecutive_frames=6,
                cooldown_sec=8.0,
                use_bottom_center=True,
            )
        ]

    def startup(self) -> None:
        self.store.connect()
        logger.info("Loading ObjectTracker with model='%s' and tracker='%s'...", self.model_path, self.tracker_cfg)
        self.tracker = ObjectTracker(
            model_path=self.model_path,
            tracker_cfg=self.tracker_cfg,
            conf_threshold=self.conf_threshold,
        )

    def shutdown(self) -> None:
        logger.info("Shutting down VisionPipelineService...")
        self.tracker = None

    def _record_alerts(self, raw_alerts) -> list[AlertRecord]:
        created = [
            AlertRecord(
                alert_id=str(uuid.uuid4())[:8],
                zone_name=a.zone_name,
                track_id=a.track_id,
                class_name=a.class_name,
                confidence=a.confidence,
                frame_id=a.frame_id,
                consecutive_frames=a.consecutive_frames,
                snapshot_path=a.snapshot_path,
            )
            for a in raw_alerts
        ]
        self.store.push_alerts(created)
        return created

    def infer_image_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: float | None = None,
        classes: list[int] | None = None,
        annotate: bool = False,
    ) -> tuple[ImageInferenceResponse, bytes | None]:
        if self.tracker is None:
            raise RuntimeError("Tracker is not initialized.")

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode uploaded image bytes.")

        prev_conf = self.tracker.conf_threshold
        prev_classes = self.tracker.classes
        try:
            if conf_threshold is not None:
                self.tracker.conf_threshold = conf_threshold
            if classes is not None:
                self.tracker.classes = classes
            res = self.tracker.track_frame(frame, frame_id=1)
        finally:
            self.tracker.conf_threshold = prev_conf
            self.tracker.classes = prev_classes

        monitor = ZoneMonitor(zones=self.default_zones, snapshot_dir=self.snapshot_dir)
        vis = self.tracker.annotate_frame(frame, res)
        zone_res = monitor.evaluate(res.objects, frame_id=res.frame_id, annotated_frame=vis if annotate else None)
        alert_records = self._record_alerts(zone_res.new_alerts)

        encoded_img: bytes | None = None
        if annotate:
            vis = monitor.draw_zones(vis, zone_res.active_intruders)
            ok, buf = cv2.imencode(".jpg", vis)
            if ok:
                encoded_img = buf.tobytes()

        h, w, _ = frame.shape
        detections = [
            DetectionItem(
                track_id=obj.track_id,
                class_id=obj.class_id,
                class_name=obj.class_name,
                confidence=round(obj.confidence, 4),
                bbox=list(obj.bbox),
            )
            for obj in res.objects
        ]

        return (
            ImageInferenceResponse(
                frame_id=res.frame_id,
                width=w,
                height=h,
                inference_ms=res.inference_ms,
                fps=res.fps,
                detections=detections,
                alerts=alert_records,
            ),
            encoded_img,
        )

    @staticmethod
    def _build_zones(zone_inputs: list[PolygonZoneInput] | None, fallback: list[PolygonZone]) -> list[PolygonZone]:
        if not zone_inputs:
            return fallback
        return [
            PolygonZone(
                name=z.name,
                points=z.points,
                target_classes=set(z.target_classes) if z.target_classes is not None else None,
                min_consecutive_frames=z.min_consecutive_frames,
                cooldown_sec=z.cooldown_sec,
                use_bottom_center=z.use_bottom_center,
            )
            for z in zone_inputs
        ]

    def submit_video_job(
        self,
        source: str,
        is_live_stream: bool = False,
        max_frames: int | None = 300,
        classes: list[int] | None = None,
        zones: list[PolygonZoneInput] | None = None,
    ) -> VideoJobResponse:
        job_id = str(uuid.uuid4())[:8]
        job = VideoJobResponse(job_id=job_id, status="queued", source=source)
        payload = {
            "source": source,
            "is_live_stream": is_live_stream,
            "max_frames": max_frames,
            "classes": classes,
            "zones": [z.model_dump() for z in zones] if zones else None,
        }
        self.store.enqueue_job(job, payload)

        # If Redis isn't up, run in a background thread so local testing still completes jobs
        if not self.store.is_connected:
            threading.Thread(target=self.process_job, args=(job_id, payload), daemon=True).start()

        return job

    def process_job(self, job_id: str, payload: dict) -> None:
        self.store.update_job(job_id, status="running")
        grabber: FrameGrabber | None = None
        try:
            source = payload["source"]
            is_live_stream = bool(payload.get("is_live_stream", False))
            max_frames = payload.get("max_frames", 300)
            classes = payload.get("classes")
            zone_dicts = payload.get("zones")
            zone_inputs = [PolygonZoneInput(**z) for z in zone_dicts] if zone_dicts else None

            job_tracker = ObjectTracker(
                model_path=self.model_path,
                tracker_cfg=self.tracker_cfg,
                conf_threshold=self.conf_threshold,
                classes=classes,
            )
            active_zones = self._build_zones(zone_inputs, self.default_zones)
            monitor = ZoneMonitor(zones=active_zones, snapshot_dir=self.snapshot_dir)

            cfg = StreamConfig(source=source, is_live_stream=is_live_stream)
            grabber = FrameGrabber(cfg).start()

            processed = 0
            triggered = 0

            while True:
                if max_frames is not None and processed >= max_frames:
                    break
                pkt = grabber.get_latest_frame(timeout=2.0)
                if pkt is None:
                    if not grabber.stats()["connected"]:
                        break
                    continue

                res = job_tracker.track_frame(pkt.frame, pkt.frame_id)
                vis = job_tracker.annotate_frame(pkt.frame, res)
                zone_res = monitor.evaluate(res.objects, frame_id=pkt.frame_id, annotated_frame=vis)
                new_recs = self._record_alerts(zone_res.new_alerts)

                processed += 1
                triggered += len(new_recs)
                self.store.update_job(job_id, frames_processed=processed, alerts_triggered=triggered)

            self.store.update_job(job_id, status="completed", frames_processed=processed, alerts_triggered=triggered)
        except Exception as exc:
            logger.exception("Video job %s failed: %s", job_id, exc)
            self.store.update_job(job_id, status="failed", error=str(exc))
        finally:
            if grabber is not None:
                grabber.stop()

    def get_job(self, job_id: str) -> VideoJobResponse | None:
        return self.store.get_job(job_id)

    def list_alerts(self, limit: int = 50) -> list[AlertRecord]:
        return self.store.list_alerts(limit=limit)

    def total_alerts(self) -> int:
        return self.store.total_alerts_count()