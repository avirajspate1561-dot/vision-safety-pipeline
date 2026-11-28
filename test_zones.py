import logging
import cv2

from app.config import StreamConfig
from app.frame_grabber import FrameGrabber
from app.tracker import ObjectTracker
from app.zone_monitor import PolygonZone, ZoneMonitor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    stream_cfg = StreamConfig(source="data/sample.mp4", is_live_stream=False)
    grabber = FrameGrabber(stream_cfg).start()

    tracker = ObjectTracker(model_path="yolov8n.pt", conf_threshold=0.4, classes=[0])

    # Example polygon (x, y) vertices — tune to your video resolution/scene
    restricted_zone = PolygonZone(
        name="restricted_bay_a",
        points=[(200, 180), (620, 180), (700, 500), (150, 500)],
        target_classes={"person"},
        min_consecutive_frames=6,
        cooldown_sec=8.0,
        use_bottom_center=True,
    )
    monitor = ZoneMonitor(zones=[restricted_zone], snapshot_dir="outputs/snapshots")

    total_alerts = 0

    try:
        while True:
            pkt = grabber.get_latest_frame(timeout=2.0)
            if pkt is None:
                if not grabber.stats()["connected"]:
                    break
                continue

            tracking_res = tracker.track_frame(pkt.frame, pkt.frame_id)
            vis = tracker.annotate_frame(pkt.frame, tracking_res)
            vis = monitor.draw_zones(vis)

            zone_res = monitor.evaluate(
                objects=tracking_res.objects,
                frame_id=pkt.frame_id,
                annotated_frame=vis,
            )

            # Re-draw zone highlight if an active intrusion occurred on this frame
            if any(zone_res.active_intruders.values()):
                vis = monitor.draw_zones(vis, zone_res.active_intruders)

            for alert in zone_res.new_alerts:
                total_alerts += 1
                logging.warning(
                    "ALERT #%d | zone=%s | track_id=%d | class=%s | conf=%.2f | streak=%d | snap=%s",
                    total_alerts,
                    alert.zone_name,
                    alert.track_id,
                    alert.class_name,
                    alert.confidence,
                    alert.consecutive_frames,
                    alert.snapshot_path,
                )

            cv2.imshow("Vision Safety Pipeline — Block 3", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        grabber.stop()
        cv2.destroyAllWindows()
        logging.info("Pipeline finished. Total deduplicated alerts emitted: %d", total_alerts)


if __name__ == "__main__":
    main()