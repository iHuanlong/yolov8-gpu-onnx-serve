"""
YOLOv8 TensorRT 服务压测脚本

用法:
    python benchmark.py --users 10        # 10 并发用户
    python benchmark.py --users 50 --duration 60  # 50 并发，持续 60 秒
    python benchmark.py --users 1 10 50   # 逐步加压 1→10→50

指标:
    - QPS (每秒请求数)
    - P50/P95/P99 延迟
    - 成功率
    - GPU 利用率 (需要另开终端跑 nvidia-smi dmon)
"""
import argparse
import io
import threading
import time
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

URL = "http://127.0.0.1:9000/detect"
TEST_IMAGE = "test.jpg"


def load_image():
    with open(TEST_IMAGE, "rb") as f:
        return f.read()


def send_request(img_bytes):
    """发送一次检测请求，返回 (成功, 延迟ms)"""
    files = {"file": ("test.jpg", io.BytesIO(img_bytes), "image/jpeg")}
    t0 = time.perf_counter()
    try:
        resp = requests.post(URL, files=files, timeout=30)
        latency = (time.perf_counter() - t0) * 1000
        if resp.status_code == 200 and "detections" in resp.json():
            return True, latency
        return False, latency
    except Exception:
        latency = (time.perf_counter() - t0) * 1000
        return False, latency


def run_benchmark(users, duration, img_bytes):
    """运行一轮压测"""
    latencies = []
    success = 0
    fail = 0
    stop_event = threading.Event()

    def worker():
        local_success = 0
        local_fail = 0
        local_latencies = []
        while not stop_event.is_set():
            ok, lat = send_request(img_bytes)
            local_latencies.append(lat)
            if ok:
                local_success += 1
            else:
                local_fail += 1
        return local_success, local_fail, local_latencies

    print(f"\n{'='*60}")
    print(f"压测开始: {users} 并发用户, 持续 {duration} 秒")
    print(f"{'='*60}")

    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=users) as pool:
        futures = [pool.submit(worker) for _ in range(users)]

        # 实时进度
        while time.perf_counter() - t_start < duration:
            elapsed = time.perf_counter() - t_start
            print(f"\r  进度: {elapsed:.0f}/{duration}s", end="", flush=True)
            time.sleep(1)

        stop_event.set()
        print(f"\r  完成, 收集结果...                    ")

        for f in as_completed(futures):
            s, fl, lats = f.result()
            success += s
            fail += fl
            latencies.extend(lats)

    t_total = time.perf_counter() - t_start

    # 计算统计指标
    total = success + fail
    qps = total / t_total if t_total > 0 else 0
    success_rate = (success / total * 100) if total > 0 else 0

    if latencies:
        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95)]
        p99 = latencies[int(len(latencies) * 0.99)]
        avg = statistics.mean(latencies)
        min_lat = min(latencies)
        max_lat = max(latencies)
    else:
        p50 = p95 = p99 = avg = min_lat = max_lat = 0

    print(f"\n{'='*60}")
    print(f"压测结果: {users} 并发用户")
    print(f"{'='*60}")
    print(f"  总请求数:      {total}")
    print(f"  成功:          {success}")
    print(f"  失败:          {fail}")
    print(f"  成功率:        {success_rate:.1f}%")
    print(f"  持续时间:      {t_total:.1f}s")
    print(f"  QPS:           {qps:.2f}")
    print(f"  平均延迟:      {avg:.1f} ms")
    print(f"  最小延迟:      {min_lat:.1f} ms")
    print(f"  最大延迟:      {max_lat:.1f} ms")
    print(f"  P50 延迟:      {p50:.1f} ms")
    print(f"  P95 延迟:      {p95:.1f} ms")
    print(f"  P99 延迟:      {p99:.1f} ms")
    print(f"{'='*60}\n")

    return {
        "users": users,
        "qps": qps,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "success_rate": success_rate,
    }


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 服务压测工具")
    parser.add_argument(
        "--users", type=int, nargs="+", default=[1, 4, 8, 16],
        help="并发用户数列表, 默认: 1 4 8 16",
    )
    parser.add_argument(
        "--duration", type=int, default=15,
        help="每轮压测持续时间(秒), 默认: 15",
    )
    args = parser.parse_args()

    img_bytes = load_image()

    # 预热
    print("预热中...")
    for _ in range(3):
        send_request(img_bytes)
    print("预热完成")

    results = []
    for users in args.users:
        result = run_benchmark(users, args.duration, img_bytes)
        results.append(result)
        time.sleep(3)  # 间隔休息

    # 汇总对比
    print(f"\n{'='*60}")
    print("汇总对比")
    print(f"{'='*60}")
    print(f"{'并发':>6} | {'QPS':>8} | {'P50(ms)':>8} | {'P95(ms)':>8} | {'P99(ms)':>8} | {'成功率':>6}")
    print("-" * 60)
    for r in results:
        print(
            f"{r['users']:>6} | {r['qps']:>8.2f} | {r['p50']:>8.1f} | "
            f"{r['p95']:>8.1f} | {r['p99']:>8.1f} | {r['success_rate']:>5.1f}%"
        )
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
