import logging
import time
import cv2

from app.config import StreamConfig
from app.frame_grabber import FrameGrabber
from app.tracker import ObjectTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    stream_cfg = StreamConfig(source="data/sample.mp4", is_live_stream=False)
    grabber = FrameGrabber(stream_cfg).start()

    # Use classes=[0] for person-only tracking, or None for all COCO classes
    tracker = ObjectTracker(model_path="yolov8n.pt", conf_threshold=0.4, classes=[0])
    seen_ids: set[int] = set()
    latencies: list[float] = []

    try:
        while True:
            pkt = grabber.get_latest_frame(timeout=2.0)
            if pkt is None:
                if not grabber.stats()["connected"]:
                    break
                continue

            res = tracker.track_frame(pkt.frame, pkt.frame_id)
            latencies.append(res.inference_ms)
            for obj in res.objects:
                if obj.track_id >= 0:
                    seen_ids.add(obj.track_id)

            vis = tracker.annotate_frame(pkt.frame, res)
            cv2.imshow("YOLOv8 + ByteTrack", vis)

            if res.frame_id % 25 == 0:
                avg_ms = sum(latencies[-25:]) / len(latencies[-25:])
                print(
                    f"Frame={res.frame_id} | avg_inf={avg_ms:.1f}ms | fps={res.fps:.1f} | "
                    f"active_tracks={len(res.objects)} | unique_ids={len(seen_ids)}"
                )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        grabber.stop()
        cv2.destroyAllWindows()
        if latencies:
            print(
                f"Done. Total frames={len(latencies)} | Mean latency={sum(latencies)/len(latencies):.1f}ms | "
                f"Unique IDs={sorted(seen_ids)}"
            )


if __name__ == "__main__":
    main()