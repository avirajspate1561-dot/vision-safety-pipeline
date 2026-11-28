import logging
import os
import signal
import time

from app.service import VisionPipelineService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    running = True

    def _handle_stop(signum, frame):
        nonlocal running
        logger.info("Received signal %s; stopping worker...", signum)
        running = False

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    service = VisionPipelineService(
        model_path=os.getenv("MODEL_PATH", "yolov8n.pt"),
        tracker_cfg=os.getenv("TRACKER_CFG", "bytetrack.yaml"),
        conf_threshold=float(os.getenv("CONF_THRESHOLD", "0.4")),
        snapshot_dir=os.getenv("SNAPSHOT_DIR", "outputs/snapshots"),
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    )
    service.startup()
    logger.info("Vision worker started and waiting for jobs...")

    try:
        while running:
            dequeued = service.store.dequeue_job(timeout_sec=2)
            if dequeued is None:
                continue
            job_id, payload = dequeued
            logger.info("Processing video job %s...", job_id)
            service.process_job(job_id, payload)
            logger.info("Completed video job %s.", job_id)
    finally:
        service.shutdown()
        time.sleep(0.2)
        logger.info("Vision worker exited cleanly.")


if __name__ == "__main__":
    main()