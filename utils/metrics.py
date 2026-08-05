import threading
import time


class InferenceMetrics:
    """
    线程安全的推理计数器
    用法：
        metrics = InferenceMetrics()
        metrics.record_start()
        try:
            ... 推理 ...
            metrics.record_success()
        except Exception:
            metrics.record_failure()
        stats = metrics.snapshot()
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._total = 0           # 总请求数（含失败）
        self._success = 0         # 成功推理数
        self._failure = 0         # 失败数
        self._total_latency_ms = 0.0   # 累计推理耗时（毫秒）
        self._last_latency_ms = 0.0    # 最近一次延迟（毫秒）
        self._start_ts = time.time()   # 服务启动时间，算 uptime

    def record(self, latency_ms: float, success: bool):
        """记录一次推理结果"""
        with self._lock:
            self._total += 1
            if success:
                self._success += 1
                self._total_latency_ms += latency_ms
                self._last_latency_ms = latency_ms
            else:
                self._failure += 1

    def snapshot(self) -> dict:
        """返回当前指标的快照（线程安全）"""
        with self._lock:
            avg = (self._total_latency_ms / self._success) if self._success > 0 else 0.0
            uptime = time.time() - self._start_ts
            # QPS 估算：成功请求数 / 运行时长
            qps = (self._success / uptime) if uptime > 0 else 0.0
            return {
                "total_requests": self._total,
                "successful_requests": self._success,
                "failed_requests": self._failure,
                "total_inference_time_ms": round(self._total_latency_ms, 2),
                "avg_latency_ms": round(avg, 2),
                "last_latency_ms": round(self._last_latency_ms, 2),
                "uptime_seconds": round(uptime, 2),
                "qps_estimate": round(qps, 4),
            }


# 全局单例，main.py 直接 import 使用
metrics = InferenceMetrics()
