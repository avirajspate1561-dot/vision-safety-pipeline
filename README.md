# Real-Time Video Analytics & Safety Zone Monitoring Pipeline

A production-oriented computer vision service for real-time object detection, multi-object tracking, and polygon ROI intrusion detection with temporal persistence, alert cooldown deduplication, snapshot evidence capture, ONNX Runtime benchmarking, and asynchronous job processing.

---

## Architecture

```text
+-------------------+       +------------------------+       +-----------------------+
|  RTSP / Video /   | ----> |  Threaded FrameGrabber | ----> |  YOLOv8 + ByteTrack   |
|  Image Upload     |       |  (Latest-Frame Buffer) |       |  (ObjectTracker)      |
+-------------------+       +------------------------+       +-----------+-----------+
                                                                         |
                                                                         v
+-------------------+       +------------------------+       +-----------------------+
|  Snapshots &      | <---- |  ZoneMonitor (Polygon  | <---- |  Tracked Objects      |
|  Alert Events     |       |  ROI + Persistence +   |       |  (track_id, bbox,     |
+---------+---------+       |  Cooldowns)            |       |   bottom_center)      |
          |                 +------------------------+       +-----------------------+
          v
+-------------------+       +------------------------+       +-----------------------+
|  FastAPI Service  | <---> |  Redis Queue & State   | <---> |  Dedicated Worker     |
|  (/health, /infer,|       |  (In-Memory Fallback)  |       |  (app/worker.py)      |
|  /jobs, /alerts)  |       +------------------------+       +-----------------------+

Key Engineering Highlights
Decoupled Stream Ingestion (app/frame_grabber.py): Dedicated reader thread with latest-frame overwrite semantics prevents RTSP/video decode buffers from backing up and introducing stale-frame lag. Includes bounded exponential backoff for live stream reconnects.

Detection + Multi-Object Tracking (app/tracker.py): Combines YOLOv8 inference with ByteTrack (persist=True) to maintain consistent track_ids across frames and compute ground-plane bottom_center anchor points.

Production Zone Intrusion Logic (app/zone_monitor.py):

Polygon ROI: Arbitrary convex/concave polygons via cv2.pointPolygonTest.

Temporal Persistence: Requires an object to remain inside a zone for min_consecutive_frames before firing, filtering detector jitter and edge-grazing false positives.

Cooldown Deduplication: Suppresses duplicate alerts per (zone_name, track_id) for cooldown_sec seconds and captures annotated JPEG snapshots to outputs/snapshots/.

Runtime Optimization (benchmark_onnx.py): Exports YOLOv8 weights to simplified static ONNX (yolov8n.onnx) and benchmarks PyTorch vs. ONNX Runtime latency (mean, P50, P95) and throughput (FPS).

Asynchronous REST API & Worker (app/main.py, app/worker.py, app/queue_store.py): FastAPI loads weights once during lifespan startup, exposes synchronous image inference and non-blocking 202 Accepted video jobs backed by Redis (with automatic in-memory fallback), and ships with Dockerfile + docker-compose.yml.

Project Structure


vision-safety-pipeline/
├── app/
│   ├── __init__.py
│   ├── config.py           # Stream & pipeline configuration dataclasses
│   ├── frame_grabber.py    # Threaded video/RTSP reader with latest-frame buffer
│   ├── tracker.py          # YOLOv8 + ByteTrack wrapper & frame annotation
│   ├── zone_monitor.py     # Polygon ROI, streak persistence, cooldowns & snapshots
│   ├── schemas.py          # Pydantic request/response models
│   ├── queue_store.py      # Redis job queue & alert store (with in-memory fallback)
│   ├── service.py          # Stateful orchestration layer
│   ├── worker.py           # Standalone background job consumer
│   └── main.py             # FastAPI REST endpoints
├── data/                   # Input test videos/images
├── outputs/snapshots/      # Saved alert evidence snapshots
├── benchmark_onnx.py       # PyTorch vs. ONNX export & latency/FPS benchmark
├── test_grabber.py         # Stream ingestion smoke test
├── test_tracker.py         # Detection + ByteTrack smoke test
├── test_zones.py           # End-to-end zone intrusion & snapshot test
├── Dockerfile              # Multi-service container image
├── docker-compose.yml      # API + Worker + Redis orchestration
└── requirements.txt


Quickstart (Local)


python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Start FastAPI server
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2. Optional: Start dedicated worker process (when using Redis)
python -m app.worker

# 3. Run PyTorch vs. ONNX latency benchmark
python benchmark_onnx.py


Containerized DeploymentBashdocker compose up --build
REST API EndpointsMethodEndpointDescriptionGET/healthService readiness, loaded model/tracker config, active zones, alert countPOST/infer/imageSynchronous image detection/tracking & zone evaluation (?annotate=true returns JPEG)POST/jobs/videoEnqueues an async video/stream analysis job (202 Accepted)GET/jobs/{job_id}Polls job status (queued, running, completed, failed), frame count, and alert countGET/alertsLists recent deduplicated zone intrusion alerts with snapshot pathsInference Benchmark (PyTorch vs. ONNX)Benchmarked across 60 frames (640x640 input) on AMD Ryzen 7 5825U (torch 2.15.0+cpu, ONNX Runtime 1.32.0 CPUExecutionProvider):RuntimeMean Latency (ms)P50 (ms)P95 (ms)Throughput (FPS)PyTorch (yolov8n.pt)55.6155.6358.0817.98ONNX Runtime (yolov8n.onnx)47.5647.5150.0921.02Mean Latency Speedup: 1.17x (-8.05 ms mean latency, -7.99 ms P95 tail latency, +3.04 FPS throughput gain on CPU).