import logging
import time
import cv2

from app.config import StreamConfig
from app.frame_grabber import FrameGrabber

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    # Replace "data/sample.mp4" with an RTSP URL or webcam index (0) to test live streams
    cfg = StreamConfig(source="data/sample.mp4", is_live_stream=False)
    grabber = FrameGrabber(cfg).start()

    start_t = time.monotonic()
    consumed = 0

    try:
        while time.monotonic() - start_t < 10.0:
            pkt = grabber.get_latest_frame(timeout=1.0)
            if pkt is None:
                continue
            consumed += 1
            # Simulate model inference time
            time.sleep(0.03)
            if consumed % 30 == 0:
                h, w, _ = pkt.frame.shape
                print(f"Consumed={consumed} | latest_id={pkt.frame_id} | res={w}x{h} | stats={grabber.stats()}")
    finally:
        grabber.stop()
        cv2.destroyAllWindows()
        print("Final stats:", grabber.stats())


if __name__ == "__main__":
    main()