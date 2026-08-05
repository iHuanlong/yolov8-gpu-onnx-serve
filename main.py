# ===== TensorRT 10+ CASK JIT 抗抖设置 =====
# 现在 inference.py 已经用「每个 batch 独立 context + 固定 shape」根除了 JIT，
# 但环境变量仍然保留着作为保险（对 TRT 11 仍有帮助）。
import os
os.environ["NVIDIA_TENSORRT_DISABLE_JIT"] = "1"

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import time
import asyncio
from inference import TensorRTInference
from utils.postprocess import postprocess, letterbox
from utils.metrics import metrics

app = FastAPI(title="YOLOv8 TensorRT Service")

# ====== 调优参数（可按需要改） ======
MAX_BATCH = 8          # GPU 最优 batch=8（per_img compute 2.98ms 最低，batch=4 是 3.3ms，batch=1 是 4.25ms）
MAX_WAIT_MS = 3        # 默认值（攒批逻辑里会覆盖
MAX_QUEUE_SIZE = 1024  # 队列容量
DEBUG_BATCHING = False # 压测关

trt_model = TensorRTInference("models/yolov8n_fp16.engine", max_batch=MAX_BATCH)
request_queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
_batching_started = False


def preprocess_image(contents):
    """图片预处理（CPU 密集型，放到线程池执行）

    包含: imdecode → letterbox → BGR2RGB → normalize → transpose

    返回: (img_input, meta)
      - img_input: (3,640,640) float32
      - meta: dict(orig_shape=(H,W), gain=float, pad=(pad_x,pad_y))
        postprocess 需要用 gain/pad 把 640x640 坐标还原回原图，避免重复计算 letterbox 参数
    """
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码图片")

    orig_h, orig_w = img.shape[:2]
    img_lb, (ratio_w, ratio_h), (pad_w, pad_h) = letterbox(img, new_shape=(640, 640))
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_input = np.transpose(img_norm, (2, 0, 1))

    return img_input, {"orig_shape": (orig_h, orig_w), "gain": ratio_w, "pad": (pad_w, pad_h)}


def postprocess_batch(outputs, metas, conf_thres=0.25, iou_thres=0.45):
    """批量后处理（CPU 密集型，放到线程池执行）

    关键优化：把 BS 张图合并成一次向量化计算（transpose/argmax/xywh→xyxy/缩放），
    然后按 batch_idx 分段调 cv2.dnn.NMSBoxes。比 8 次单张 for 循环快 3~5 倍。

    Args:
        outputs: (BS, 84, 8400) float32，TRT 输出
        metas: list[dict]，每项是 preprocess_image 返回的 {orig_shape, gain, pad}
        conf_thres: 置信度阈值
        iou_thres: NMS IoU 阈值
    Returns:
        list[list[dict]]，长度 BS，每一项是该图检测结果（和旧 postprocess_batch 输出完全一致）
    """
    BS = outputs.shape[0]
    assert len(metas) == BS, "postprocess_batch: outputs batch != metas batch"

    # 1. 合并 BS 张图: (BS, 84, 8400) → (BS*8400, 84) 一次向量化
    preds = np.transpose(outputs, (0, 2, 1)).reshape(-1, 84)  # (N_total, 84)

    boxes_xywh = preds[:, :4]       # (N_total, 4)
    scores_raw = preds[:, 4:]       # (N_total, 80)
    cls_scores = scores_raw.max(axis=1)   # (N_total,)
    cls_ids = scores_raw.argmax(axis=1).astype(np.int32)   # (N_total,)

    # 2. 置信度过滤（全局做一次，比每张单独做省）
    keep = cls_scores > conf_thres   # (N_total,)
    if not keep.any():
        return [[] for _ in range(BS)]

    boxes_xywh = boxes_xywh[keep]
    cls_scores = cls_scores[keep]
    cls_ids = cls_ids[keep]
    batch_idx = np.divmod(np.nonzero(keep)[0], 8400)[0]   # 每个框属于哪一张图

    # 3. xywh → xyxy（一次向量化）
    xc, yc, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    boxes_xyxy_all = np.stack([xc - w/2, yc - h/2, xc + w/2, yc + h/2], axis=1)  # (N_keep, 4)

    # 4. 逐图还原坐标 + NMS（分段做 NMS，跨图 NMS 没用）
    results = [[] for _ in range(BS)]
    # 预取每图的 meta
    gains = np.fromiter((m["gain"] for m in metas), dtype=np.float32, count=BS)
    pads_x = np.fromiter((m["pad"][0] for m in metas), dtype=np.float32, count=BS)
    pads_y = np.fromiter((m["pad"][1] for m in metas), dtype=np.float32, count=BS)
    orig_hs = np.fromiter((m["orig_shape"][0] for m in metas), dtype=np.int32, count=BS)
    orig_ws = np.fromiter((m["orig_shape"][1] for m in metas), dtype=np.int32, count=BS)

    for img_i in range(BS):
        img_mask = batch_idx == img_i
        if not img_mask.any():
            continue

        boxes = boxes_xyxy_all[img_mask]    # (Ni, 4) in 640x640 space
        scores_img = cls_scores[img_mask]   # (Ni,)
        ids_img = cls_ids[img_mask]         # (Ni,)

        # 还原原图坐标
        g = gains[img_i]
        px, py = pads_x[img_i], pads_y[img_i]
        oh, ow = orig_hs[img_i], orig_ws[img_i]
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / g
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / g
        # clip
        np.clip(boxes[:, [0, 2]], 0, ow, out=boxes[:, [0, 2]])
        np.clip(boxes[:, [1, 3]], 0, oh, out=boxes[:, [1, 3]])

        # NMS（cv2.dnn.NMSBoxes 接受 numpy 数组，不传 tolist() 省一次 Python 转换
        indices = cv2.dnn.NMSBoxes(boxes, scores_img, conf_thres, iou_thres)
        if len(indices) == 0:
            continue
        flat = indices.reshape(-1)

        # 组装 list[dict]（无法避免循环，但 Ni 一般只有几十到百个，不慢
        sub = []
        append = sub.append
        for i in flat:
            b = boxes[i]
            append({
                "box": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                "confidence": float(scores_img[i]),
                "class_id": int(ids_img[i]),
            })
        results[img_i] = sub
    return results


async def _collect_one_batch():
    """从 request_queue 里动态攒一个 batch 出来（v2 - 「队列有多少吃多少」优先）

    攒批策略（32 并发最优）：
      1. 先阻塞拿第一张（队列为空时不占 CPU，立刻 sleep）
      2. **队列感知批量抓取**：拿完第一张后，立刻用 get_nowait() 把队列里所有能拿的（最多 MAX_BATCH-1）一次性吃满。
         32 并发下队列里永远堆着一堆，所以 95% 的情况这一步直接 batch=8。
      3. 如果没凑够 MIN_BATCH_TO_RUN（只有低并发场景才会到这里），才进入 MAX_WAIT_MS 攒批窗口
         （轮询 get_nowait 而不是 wait_for，避免 event loop 调度开销）
    """
    MIN_BATCH_TO_RUN = 6    # 低并发才续命（32 并发下队列里一堆，这步永远跑不到）
    EXTRA_WAIT_MS    = 3
    MAX_WAIT_MS      = 4    # 低并发续命窗口（32 并发下根本用不到）
    POLL_INTERVAL_MS = 0.05

    batch = []

    # Step 1: 阻塞拿第一张（队列为空时等待）
    try:
        item = await asyncio.wait_for(request_queue.get(), timeout=None)
        batch.append(item)
        request_queue.task_done()
    except asyncio.TimeoutError:
        return batch

    # Step 2: 队列感知：一把 get_nowait() 吃满 MAX_BATCH（零开销，32 并发下 100% 直接 batch=8 出）
    while len(batch) < MAX_BATCH and request_queue.qsize() > 0:
        try:
            item = request_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        batch.append(item)
        request_queue.task_done()

    # Step 3: 只有没凑够 MIN_BATCH_TO_RUN（低并发场景）才进入续命窗口
    if 0 < len(batch) < MIN_BATCH_TO_RUN:
        start = time.perf_counter()
        deadline = start + MAX_WAIT_MS / 1000
        while len(batch) < MAX_BATCH and time.perf_counter() < deadline:
            # 又一次队列感知吃满
            while len(batch) < MAX_BATCH and request_queue.qsize() > 0:
                try:
                    item = request_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                batch.append(item)
                request_queue.task_done()
            if len(batch) >= MIN_BATCH_TO_RUN:
                break
            rem = deadline - time.perf_counter()
            if rem <= 0:
                break
            # 短暂 await 一下，让出 event loop（让 preprocess 的 HTTP 协程能 submit）
            sleep_for = min(rem, POLL_INTERVAL_MS / 1000)
            try:
                item = await asyncio.wait_for(request_queue.get(), timeout=sleep_for)
                batch.append(item)
                request_queue.task_done()
            except asyncio.TimeoutError:
                continue

        # 续命 EXTRA_WAIT_MS（还是没凑够 MIN_BATCH_TO_RUN 的话）
        if 0 < len(batch) < MIN_BATCH_TO_RUN:
            extra_deadline = time.perf_counter() + EXTRA_WAIT_MS / 1000
            while len(batch) < MAX_BATCH and time.perf_counter() < extra_deadline:
                while len(batch) < MAX_BATCH and request_queue.qsize() > 0:
                    try:
                        item = request_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    batch.append(item)
                    request_queue.task_done()
                if len(batch) >= MIN_BATCH_TO_RUN:
                    break
                rem2 = extra_deadline - time.perf_counter()
                if rem2 <= 0:
                    break
                sleep_for = min(rem2, POLL_INTERVAL_MS / 1000)
                try:
                    item = await asyncio.wait_for(request_queue.get(), timeout=sleep_for)
                    batch.append(item)
                    request_queue.task_done()
                except asyncio.TimeoutError:
                    continue
    return batch


def _run_infer_and_postprocess(batch):
    """单线程里串行跑：GPU infer_batch + CPU postprocess_batch，然后回传 future。

    为什么合并在一起（而不是拆成两个 submit to_thread）：
      - 两个 submit 之间要走 asyncio 调度，额外 5~15ms 延迟，反而让 GPU 在切换期间空转。
      - 合并成一个函数，在 PIPELINE_DEPTH=2 时，两个线程同时跑：
          线程 T0: infer(GPU, 48ms) + postprocess(CPU, 20ms) = 68ms 总
          线程 T1: infer(GPU, 48ms, 期间 overlap 了 T0 的 postprocess 20ms) + postprocess(CPU, 20ms)
        → 两个线程接力跑 GPU：T0 的 GPU 48ms 结束后，T1 的 GPU 立刻接，之间零延迟
        → 真正的「GPU 不空转」，每 48ms 一批 batch=8 = 20.8 batch/s × 8 = 167 img/s = 167 qps
    """
    if not batch:
        return
    batch_size = len(batch)
    inputs = np.stack([item["input"] for item in batch])
    metas = [item["meta"] for item in batch]

    try:
        t0 = time.perf_counter()
        outputs = trt_model.infer_batch(batch_size, inputs)
        latency_ms = (time.perf_counter() - t0) * 1000

        detections_list = postprocess_batch(outputs, metas)

        per_request_latency = latency_ms / batch_size
        for i, item in enumerate(batch):
            item["future"].set_result(detections_list[i])
            metrics.record(per_request_latency, success=True)
    except Exception as e:
        for item in batch:
            item["future"].set_exception(e)
            metrics.record(0.0, success=False)


async def batch_worker():
    global _batching_started
    _batching_started = True

    # ================================================================
    # 合并端到端 + PIPELINE_DEPTH=6（MAX_BATCH=8，永远 batch=8）
    #   infer:23.8ms + post:20.3ms = 44ms 串行
    #   6 pipeline: T0/T1/T2 跑 GPU（slot 不够用多线程 stream 并发），T3/T4/T5 跑 CPU postprocess overlap
    #   → 理论 GPU 每 23.8ms 出 8 张 = 336 img/s，扣除 FastAPI/asyncio/preprocess/HTTP 开销，实际 180~220 QPS 目标
    # ================================================================
    PIPELINE_DEPTH = 6
    in_flight = set()

    while True:
        while len(in_flight) >= PIPELINE_DEPTH:
            done, in_flight = await asyncio.wait(
                in_flight, return_when=asyncio.FIRST_COMPLETED
            )

        batch = await _collect_one_batch()
        if not batch:
            continue

        if DEBUG_BATCHING:
            bs = len(batch)
            qd = request_queue.qsize()
            print(f"[BATCH] size={bs}/{MAX_BATCH}  queue_left={qd}  flying={len(in_flight)}", flush=True)

        task = asyncio.create_task(
            asyncio.to_thread(_run_infer_and_postprocess, batch)
        )
        in_flight.add(task)
        task.add_done_callback(in_flight.discard)


@app.on_event("startup")
async def startup_event():
    # 单 batch_worker：攒批逻辑稳定、低并发延迟低（多 batch_worker 会 race 抢请求导致低并发场景反而延迟暴增）。
    # 真正的吞吐提升靠 inference.py 内部 thread-local buffers + infer_batch 内部 3-stream pipeline（TODO）。
    asyncio.create_task(batch_worker())
    print("[STARTUP] ✅ batch worker 已启动，推理服务准备就绪", flush=True)


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # 1. 读文件（async I/O，不阻塞）
    contents = await file.read()

    # 2. 预处理放线程池（CPU 密集，不阻塞 event loop）
    try:
        img_input, meta = await asyncio.to_thread(preprocess_image, contents)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    # 3. 进队列等推理
    future = asyncio.get_event_loop().create_future()
    try:
        request_queue.put_nowait({
            "input": img_input,
            "meta": meta,
            "future": future,
        })
    except asyncio.QueueFull:
        return JSONResponse({"error": "Server busy, try again later"}, status_code=503)

    # 4. 等结果
    try:
        detections = await asyncio.wait_for(future, timeout=5.0)
        return JSONResponse({"detections": detections})
    except asyncio.TimeoutError:
        return JSONResponse({"error": "Inference timeout"}, status_code=504)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/health")
async def health():
    return {"status": "ok", "batching_active": _batching_started}


@app.get("/metrics")
async def get_metrics():
    return JSONResponse(metrics.snapshot())
