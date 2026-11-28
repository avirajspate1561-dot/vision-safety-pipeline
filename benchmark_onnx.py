import time
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def load_test_frames(video_path: str, max_frames: int = 120, fallback_shape: tuple[int, int] = (640, 640)) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    p = Path(video_path)
    if p.exists():
        cap = cv2.VideoCapture(str(p))
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
        cap.release()

    if not frames:
        h, w = fallback_shape
        rng = np.random.default_rng(42)
        for _ in range(min(max_frames, 60)):
            frames.append(rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8))
    return frames


def run_benchmark(model: YOLO, frames: list[np.ndarray], warmup: int = 10, conf: float = 0.4, classes: list[int] | None = None) -> dict[str, float]:
    # Warm-up passes to stabilize caches and runtime initialization
    for i in range(min(warmup, len(frames))):
        model.predict(source=frames[i], conf=conf, classes=classes, verbose=False)

    latencies_ms: list[float] = []
    t_start = time.perf_counter()

    for frame in frames:
        t0 = time.perf_counter()
        model.predict(source=frame, conf=conf, classes=classes, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    total_sec = time.perf_counter() - t_start
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "frames": float(len(frames)),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "effective_fps": float(len(frames) / total_sec) if total_sec > 0 else 0.0,
    }


def main() -> None:
    pt_weights = "yolov8n.pt"
    video_source = "data/sample.mp4"
    imgsz = 640
    conf = 0.4
    classes = [0]  # Track/detect 'person' class; set to None for all classes

    frames = load_test_frames(video_source, max_frames=120)
    print(f"Loaded {len(frames)} benchmark frames from '{video_source}' (or synthetic fallback).")

    pt_model = YOLO(pt_weights)
    onnx_path = pt_model.export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False)
    onnx_model = YOLO(onnx_path)

    pt_stats = run_benchmark(pt_model, frames, warmup=10, conf=conf, classes=classes)
    onnx_stats = run_benchmark(onnx_model, frames, warmup=10, conf=conf, classes=classes)

    speedup = pt_stats["mean_ms"] / onnx_stats["mean_ms"] if onnx_stats["mean_ms"] > 0 else 0.0

    print("\n=== BENCHMARK SUMMARY (PyTorch vs. ONNX) ===")
    print(f"{'Runtime':<12} | {'Mean (ms)':<10} | {'P50 (ms)':<9} | {'P95 (ms)':<9} | {'FPS':<8}")
    print("-" * 62)
    print(f"{'PyTorch':<12} | {pt_stats['mean_ms']:<10.2f} | {pt_stats['p50_ms']:<9.2f} | {pt_stats['p95_ms']:<9.2f} | {pt_stats['effective_fps']:<8.2f}")
    print(f"{'ONNX':<12} | {onnx_stats['mean_ms']:<10.2f} | {onnx_stats['p50_ms']:<9.2f} | {onnx_stats['p95_ms']:<9.2f} | {onnx_stats['effective_fps']:<8.2f}")
    print("-" * 62)
    print(f"Mean latency speedup (PyTorch / ONNX): {speedup:.2f}x | Exported artifact: {onnx_path}")


if __name__ == "__main__":
    main()