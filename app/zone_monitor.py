from dataclasses import dataclass, field
from pathlib import Path
import time
import cv2
import numpy as np

from app.tracker import TrackedObject


@dataclass
class PolygonZone:
    name: str
    points: list[tuple[int, int]]  # Ordered vertices [(x1, y1), (x2, y2), ...]
    target_classes: set[str] | None = None  # e.g. {"person"}, or None for all tracked classes
    min_consecutive_frames: int = 8
    cooldown_sec: float = 10.0
    use_bottom_center: bool = True

    def polygon_array(self) -> np.ndarray:
        return np.array(self.points, dtype=np.int32).reshape((-1, 1, 2))

    def contains(self, obj: TrackedObject) -> bool:
        if self.target_classes is not None and obj.class_name not in self.target_classes:
            return False
        pt = obj.bottom_center if self.use_bottom_center else obj.center
        dist = cv2.pointPolygonTest(self.polygon_array(), (float(pt[0]), float(pt[1])), measureDist=False)
        return dist >= 0.0


@dataclass
class IntrusionAlert:
    zone_name: str
    track_id: int
    class_name: str
    confidence: float
    frame_id: int
    consecutive_frames: int
    triggered_at: float
    snapshot_path: str | None = None


@dataclass
class ZoneEvalResult:
    active_intruders: dict[str, set[int]] = field(default_factory=dict)  # zone_name -> set of track_ids currently in zone
    new_alerts: list[IntrusionAlert] = field(default_factory=list)


class ZoneMonitor:
    def __init__(self, zones: list[PolygonZone], snapshot_dir: str = "outputs/snapshots") -> None:
        self.zones = zones
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        # (zone_name, track_id) -> consecutive frame count inside zone
        self._streak_counts: dict[tuple[str, int], int] = {}
        # (zone_name, track_id) -> monotonic timestamp of last emitted alert
        self._last_alert_time: dict[tuple[str, int], float] = {}

    def evaluate(
        self,
        objects: list[TrackedObject],
        frame_id: int,
        annotated_frame: np.ndarray | None = None,
        now: float | None = None,
    ) -> ZoneEvalResult:
        ts = time.monotonic() if now is None else now
        result = ZoneEvalResult()

        for zone in self.zones:
            result.active_intruders[zone.name] = set()
            matched_ids: set[int] = set()

            for obj in objects:
                if obj.track_id < 0:
                    continue
                if zone.contains(obj):
                    key = (zone.name, obj.track_id)
                    matched_ids.add(obj.track_id)
                    result.active_intruders[zone.name].add(obj.track_id)

                    streak = self._streak_counts.get(key, 0) + 1
                    self._streak_counts[key] = streak

                    last_fired = self._last_alert_time.get(key, -1e9)
                    cooldown_elapsed = (ts - last_fired) >= zone.cooldown_sec

                    if streak >= zone.min_consecutive_frames and cooldown_elapsed:
                        self._last_alert_time[key] = ts
                        snap_file: str | None = None
                        if annotated_frame is not None:
                            filename = f"{zone.name}_id{obj.track_id}_f{frame_id}_{int(time.time())}.jpg"
                            out_path = self.snapshot_dir / filename
                            cv2.imwrite(str(out_path), annotated_frame)
                            snap_file = str(out_path)

                        result.new_alerts.append(
                            IntrusionAlert(
                                zone_name=zone.name,
                                track_id=obj.track_id,
                                class_name=obj.class_name,
                                confidence=round(obj.confidence, 3),
                                frame_id=frame_id,
                                consecutive_frames=streak,
                                triggered_at=ts,
                                snapshot_path=snap_file,
                            )
                        )

            # Reset streaks for tracks in this zone that left or weren't detected this frame
            stale_keys = [k for k in self._streak_counts if k[0] == zone.name and k[1] not in matched_ids]
            for k in stale_keys:
                self._streak_counts[k] = 0

        return result

    def draw_zones(self, frame: np.ndarray, active_intruders: dict[str, set[int]] | None = None) -> np.ndarray:
        out = frame.copy()
        active_intruders = active_intruders or {}
        for zone in self.zones:
            has_intrusion = len(active_intruders.get(zone.name, set())) > 0
            color = (0, 0, 255) if has_intrusion else (0, 165, 255)  # Red when active, orange otherwise
            poly = zone.polygon_array()

            overlay = out.copy()
            cv2.fillPoly(overlay, [poly], color)
            cv2.addWeighted(overlay, 0.20, out, 0.80, 0, out)
            cv2.polylines(out, [poly], isClosed=True, color=color, thickness=2)

            x0, y0 = zone.points[0]
            label = f"ZONE: {zone.name}" + (" [ALERT]" if has_intrusion else "")
            cv2.putText(out, label, (x0, max(20, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return out