<<<<<<< HEAD
# YOLOv8 GPU ONNX Serve

基于 TensorRT FP16 + FastAPI 的高性能 YOLOv8 推理服务，支持动态批处理与 CPU/GPU Pipeline 并行。

## 性能指标

> 实测环境：RTX 4060 Laptop (8GB) / CUDA 11.8 / TensorRT 8.6.1 / Python 3.10

| 并发用户 | QPS | P50 延迟 | P95 延迟 | P99 延迟 | 成功率 |
|:---:|---:|---:|---:|---:|---:|
| 1 | 23 | 42ms | 56ms | 62ms | 100% |
| 8 | 91 | 89ms | 119ms | 174ms | 100% |
| 16 | 113 | 135ms | 184ms | 419ms | 100% |
| 32 | 127 | 240ms | 319ms | 618ms | 100% |
| 64 | **127** | 487ms | 579ms | 617ms | 100% |

相比原生 PyTorch 推理 (~14 FPS)，**获得 9× 吞吐提升**。

## 架构

```
HTTP Request ──► FastAPI ──► 动态攒批队列 ──► 线程池 ──► TensorRT FP16 Engine
                      │                         │
                      │                    ┌─────┴──────┐
                      │                    │  Pipeline   │
                      │              ┌─────┼─────┬──────┼──────┐
                      │              │T0   │T1   │T2   │T3    │
                      │              │GPU  │GPU  │CPU  │CPU   │
                      │              │infer│infer│post │post  │
                      │              └─────┴─────┴──────┴──────┘
                      │                         │
                      ▼                         ▼
               JSON Response ◄────── future.set_result()
```

**动态批处理流程：**
1. 请求到达异步队列，攒批器立即用 `get_nowait()` 吃满队列中所有积压请求
2. 低并发时，等待 `MAX_WAIT_MS` 窗口凑够最小 batch 再提交
3. batch 提交到线程池，多个线程间通过 `pipeline_slots` 实现独立 execution context，TRT 内部无互斥锁
4. CPU postprocess 与下一批 GPU compute 通过 Pipeline 并行重叠

## 快速开始

### 前置条件

- NVIDIA GPU (显存 ≥ 4GB)
- CUDA 11.8 + cuDNN 8.9
- TensorRT 8.6.1
- Python 3.10

### 安装

```bash
# 1. 创建环境
conda create -n yolov8-gpu-onnx-serve python=3.10 -y
conda activate yolov8-gpu-onnx-serve

# 2. 安装依赖
pip install -r requirements.txt

# 3. 安装 TensorRT（从官网下载后安装对应 Python wheel）
pip install TensorRT-8.6.1.6/python/tensorrt-8.6.1-cp310-none-win_amd64.whl
```

### 编译 TensorRT Engine

```bash
# 先导出 ONNX
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', dynamic=True, simplify=True)"

# 编译 FP16 Engine（max_batch=8, pipeline_slots=3）
python build_engine.py models/yolov8n.onnx models/yolov8n_fp16.engine 8

# 验证 Engine 体积（应 ≥ 10MB）
python -c "import os; print(f'{os.path.getsize(\"models/yolov8n_fp16.engine\")/1024/1024:.1f} MB')"
```

### 启动服务

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1 --log-level warning
```

### 推理测试

```bash
# 健康检查
curl http://localhost:8000/health

# 单图检测
curl -X POST http://localhost:8000/detect -F "file=@test.jpg"
```

### 压测

```bash
python benchmark.py --users 1 2 4 8 16 32 64 --duration 6
```

### Docker 部署

```bash
docker build -t yolov8-trt-serve .
docker run --gpus all -p 8000:8000 yolov8-trt-serve
```

## 项目结构

```
yolov8-gpu-onnx-serve/
├── main.py                 # FastAPI 服务入口（动态攒批 + Pipeline 调度）
├── inference.py            # TensorRT 推理引擎封装（TLS buffers + 多 Profile）
├── build_engine.py         # ONNX → TensorRT Engine 编译工具
├── benchmark.py            # 多线程压测脚本
├── locustfile.py           # Locust 压测脚本
├── Dockerfile              # 多阶段 Docker 构建
├── requirements.txt        # Python 依赖
├── utils/
│   ├── postprocess.py      # YOLOv8 后处理（向量化 decode + NMS）
│   └── metrics.py          # 运行指标采集
└── models/                 # 模型文件需自行下载（见快速开始）
    └── .gitkeep
```

## 核心优化

| 优化 | 效果 | 关键代码 |
|---|---|---|
| **TensorRT FP16 量化** | 推理延迟 4.25ms → 2.98ms/图 | [build_engine.py](file:///d:/dream/yolov8-gpu-onnx-serve/build_engine.py) |
| **动态批处理（队列感知攒批）** | 32 并发下 95% 的 batch 自动凑满 8 张，GPU 利用率 77% | [main.py](file:///d:/dream/yolov8-gpu-onnx-serve/main.py#L141-L225) |
| **CPU/GPU Pipeline 并行** | 6 线程并发，postprocess 20ms 与下一批 GPU compute 13ms 重叠 | [main.py](file:///d:/dream/yolov8-gpu-onnx-serve/main.py#L258-L265) |
| **多 Execution Context 并发** | 多线程独立 Context，TRT 内部无互斥锁 | [inference.py](file:///d:/dream/yolov8-gpu-onnx-serve/inference.py) |
| **Thread-local CUDA Stream** | 每个线程独立 Stream + 显存缓冲区，零资源竞争 | [inference.py](file:///d:/dream/yolov8-gpu-onnx-serve/inference.py) |
| **向量化 NMS 后处理** | 后处理从 55ms → 20ms/批（batch=8） | [utils/postprocess.py](file:///d:/dream/yolov8-gpu-onnx-serve/utils/postprocess.py) |

## License

MIT
