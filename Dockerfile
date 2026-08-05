# ===== Stage 1: 用 devel 镜像编译 pycuda =====
FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04 AS builder

RUN sed -i 's|archive.ubuntu.com|mirrors.aliyun.com|g' /etc/apt/sources.list && \
    sed -i 's|security.ubuntu.com|mirrors.aliyun.com|g' /etc/apt/sources.list

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/

RUN pip install --no-cache-dir wheel setuptools numpy
RUN pip wheel --no-cache-dir pycuda -w /wheels

# ===== Stage 2: 运行时镜像 =====
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

RUN sed -i 's|archive.ubuntu.com|mirrors.aliyun.com|g' /etc/apt/sources.list && \
    sed -i 's|security.ubuntu.com|mirrors.aliyun.com|g' /etc/apt/sources.list

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/
RUN pip install --upgrade pip --no-cache-dir

WORKDIR /app

COPY --from=builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/pycuda*.whl && rm -f /tmp/*.whl

COPY requirements.txt .
RUN pip install -r requirements.txt --no-cache-dir

COPY models/yolov8n.onnx models/yolov8n.onnx
COPY build_engine.py .

COPY main.py .
COPY inference.py .
COPY utils/ utils/

EXPOSE 8000

CMD ["bash", "-c", "if [ ! -f models/yolov8n_fp16.engine ]; then python3 build_engine.py models/yolov8n.onnx models/yolov8n_fp16.engine 8; fi && uvicorn main:app --host 0.0.0.0 --port 8000"]
