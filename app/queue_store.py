import json
import logging
import threading
import time
from typing import Any

import redis

from app.schemas import AlertRecord, VideoJobResponse

logger = logging.getLogger(__name__)


class RedisQueueStore:
    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        queue_key: str = "vision:jobs:queue",
        job_prefix: str = "vision:jobs:",
        alerts_key: str = "vision:alerts",
        alerts_channel: str = "vision:alerts:channel",
    ) -> None:
        self.redis_url = redis_url
        self.queue_key = queue_key
        self.job_prefix = job_prefix
        self.alerts_key = alerts_key
        self.alerts_channel = alerts_channel

        self._client: redis.Redis | None = None
        self._redis_available: bool = False

        # Fallback in-memory state if Redis isn't running locally
        self._lock = threading.Lock()
        self._mem_queue: list[str] = []
        self._mem_jobs: dict[str, dict[str, Any]] = {}
        self._mem_alerts: list[dict[str, Any]] = []

    def connect(self) -> None:
        try:
            client = redis.Redis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=2.0)
            client.ping()
            self._client = client
            self._redis_available = True
            logger.info("Connected to Redis at %s", self.redis_url)
        except Exception as exc:
            self._client = None
            self._redis_available = False
            logger.warning("Redis unavailable (%s); falling back to in-memory queue/store.", exc)

    @property
    def is_connected(self) -> bool:
        if not self._redis_available or self._client is None:
            return False
        try:
            self._client.ping()
            return True
        except Exception:
            self._redis_available = False
            return False

    def enqueue_job(self, job: VideoJobResponse, payload: dict[str, Any]) -> None:
        job_data = job.model_dump()
        job_data["payload"] = payload
        raw = json.dumps(job_data)

        if self.is_connected and self._client is not None:
            self._client.set(f"{self.job_prefix}{job.job_id}", raw)
            self._client.lpush(self.queue_key, job.job_id)
            return

        with self._lock:
            self._mem_jobs[job.job_id] = job_data
            self._mem_queue.append(job.job_id)

    def dequeue_job(self, timeout_sec: int = 2) -> tuple[str, dict[str, Any]] | None:
        if self.is_connected and self._client is not None:
            item = self._client.brpop(self.queue_key, timeout=timeout_sec)
            if not item:
                return None
            _, job_id = item
            raw = self._client.get(f"{self.job_prefix}{job_id}")
            if not raw:
                return job_id, {}
            data = json.loads(raw)
            return job_id, data.get("payload", {})

        with self._lock:
            if not self._mem_queue:
                time.sleep(min(timeout_sec, 0.5))
                return None
            job_id = self._mem_queue.pop(0)
            data = self._mem_jobs.get(job_id, {})
            return job_id, data.get("payload", {})

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        frames_processed: int | None = None,
        alerts_triggered: int | None = None,
        error: str | None = None,
    ) -> None:
        if self.is_connected and self._client is not None:
            key = f"{self.job_prefix}{job_id}"
            raw = self._client.get(key)
            if not raw:
                return
            data = json.loads(raw)
            if status is not None:
                data["status"] = status
            if frames_processed is not None:
                data["frames_processed"] = frames_processed
            if alerts_triggered is not None:
                data["alerts_triggered"] = alerts_triggered
            if error is not None:
                data["error"] = error
            self._client.set(key, json.dumps(data))
            return

        with self._lock:
            data = self._mem_jobs.get(job_id)
            if not data:
                return
            if status is not None:
                data["status"] = status
            if frames_processed is not None:
                data["frames_processed"] = frames_processed
            if alerts_triggered is not None:
                data["alerts_triggered"] = alerts_triggered
            if error is not None:
                data["error"] = error

    def get_job(self, job_id: str) -> VideoJobResponse | None:
        if self.is_connected and self._client is not None:
            raw = self._client.get(f"{self.job_prefix}{job_id}")
            if not raw:
                return None
            data = json.loads(raw)
            data.pop("payload", None)
            return VideoJobResponse(**data)

        with self._lock:
            data = self._mem_jobs.get(job_id)
            if not data:
                return None
            clean = {k: v for k, v in data.items() if k != "payload"}
            return VideoJobResponse(**clean)

    def push_alerts(self, records: list[AlertRecord]) -> None:
        if not records:
            return
        serialized = [json.dumps(r.model_dump()) for r in records]

        if self.is_connected and self._client is not None:
            for item in serialized:
                self._client.lpush(self.alerts_key, item)
                self._client.publish(self.alerts_channel, item)
            return

        with self._lock:
            for r in records:
                self._mem_alerts.append(r.model_dump())

    def list_alerts(self, limit: int = 50) -> list[AlertRecord]:
        if self.is_connected and self._client is not None:
            raw_items = self._client.lrange(self.alerts_key, 0, max(0, limit - 1))
            return [AlertRecord(**json.loads(item)) for item in raw_items]

        with self._lock:
            recent = list(reversed(self._mem_alerts[-limit:]))
            return [AlertRecord(**item) for item in recent]

    def total_alerts_count(self) -> int:
        if self.is_connected and self._client is not None:
            return int(self._client.llen(self.alerts_key))
        with self._lock:
            return len(self._mem_alerts)