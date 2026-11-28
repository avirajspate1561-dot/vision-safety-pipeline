from contextlib import asynccontextmanager
import json
import logging
from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile

from app.schemas import HealthResponse, ImageInferenceResponse, VideoJobRequest, VideoJobResponse
from app.service import VisionPipelineService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

pipeline_service = VisionPipelineService(
    model_path="yolov8n.pt",
    tracker_cfg="bytetrack.yaml",
    conf_threshold=0.4,
    snapshot_dir="outputs/snapshots",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline_service.startup()
    yield
    pipeline_service.shutdown()


app = FastAPI(
    title="Vision AI Safety & Zone Monitoring API",
    version="0.1.0",
    description="Real-time object detection, ByteTrack multi-object tracking, and polygon ROI zone intrusion service.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok" if pipeline_service.tracker is not None else "initializing",
        model_path=pipeline_service.model_path,
        tracker_cfg=pipeline_service.tracker_cfg,
        active_zones=len(pipeline_service.default_zones),
        total_alerts=pipeline_service.total_alerts(),
    )


@app.post("/infer/image")
async def infer_image(
    file: UploadFile = File(...),
    conf: float | None = Form(default=None),
    classes_json: str | None = Form(default=None),
    annotate: bool = Query(default=False),
):
    parsed_classes: list[int] | None = None
    if classes_json:
        try:
            parsed_classes = [int(x) for x in json.loads(classes_json)]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid classes_json: {exc}") from exc

    raw_bytes = await file.read()
    try:
        payload, annotated_bytes = pipeline_service.infer_image_bytes(
            image_bytes=raw_bytes,
            conf_threshold=conf,
            classes=parsed_classes,
            annotate=annotate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if annotate and annotated_bytes is not None:
        return Response(
            content=annotated_bytes,
            media_type="image/jpeg",
            headers={
                "X-Inference-Ms": str(payload.inference_ms),
                "X-Detections-Count": str(len(payload.detections)),
            },
        )

    return ImageInferenceResponse(**payload.model_dump())


@app.post("/jobs/video", response_model=VideoJobResponse, status_code=202)
def create_video_job(req: VideoJobRequest) -> VideoJobResponse:
    return pipeline_service.submit_video_job(
        source=req.source,
        is_live_stream=req.is_live_stream,
        max_frames=req.max_frames,
        classes=req.classes,
        zones=req.zones,
    )


@app.get("/jobs/{job_id}", response_model=VideoJobResponse)
def get_video_job(job_id: str) -> VideoJobResponse:
    job = pipeline_service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.get("/alerts")
def get_alerts(limit: int = Query(default=50, ge=1, le=500)):
    records = pipeline_service.list_alerts(limit=limit)
    return {"count": len(records), "alerts": [r.model_dump() for r in records]}