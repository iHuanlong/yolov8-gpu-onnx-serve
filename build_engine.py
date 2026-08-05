import tensorrt as trt
import sys
import os


def build_engine(onnx_path, engine_path, fp16=True, max_batch=8, verbose=False,
                 pipeline_slots=3):
    """
    Args:
        pipeline_slots: 运行时多线程并发数（每个线程独立用一组 optimization profile）。
            每个 profile 在 TRT 里只能被 1 个 execution context 独占，所以如果想让
            N 个线程同时跑推理，每个线程都能自由选 bs=1..max_batch，就需要预建
            N × max_batch 个 profile：profile slot=0..pipeline_slots-1，
            slot=k 内的 bs=b 对应 profileIndex = k * max_batch + (b-1)。
            实际 runtime inference.py 里按 thread-id 轮询选 slot，多个线程之间 TRT 内部不会互锁。
    """
    # verbose=True 时把 builder log 开到 INFO，能看到 FP16 哪些层被回退到 FP32
    log_level = trt.Logger.INFO if verbose else trt.Logger.WARNING
    logger = trt.Logger(log_level)
    builder = trt.Builder(logger)

    # ===== 这里必须加 EXPLICIT_BATCH！TRT 8.6 默认是 implicit batch，dynamic shape ONNX 必须显式指定 =====
    network_flags = 0
    try:
        # 兼容 TRT 8: EXPLICIT_BATCH flag 还存在
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    except Exception:
        # TRT 10+ 默认就是 explicit，flag 被删了
        pass
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            print("ERROR: Failed to parse ONNX model")
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            sys.exit(1)

    config = builder.create_builder_config()
    # ===== workspace 设大点给 4060 足够空间，4060 显存 8GB，设 2GB 安全 =====
    try:
        # TRT 10+
        config.memory_pool_limit = 2 << 30  # 2 GB
        print("memory_pool_limit = 2 GB (TRT 10+ API)")
    except Exception:
        try:
            # TRT 8
            config.max_workspace_size = 2 << 30
            print(f"max_workspace_size = 2 GB (TRT 8 API, version={trt.__version__})")
        except Exception:
            print("WARNING: 没法设置 workspace，使用默认值")

    if fp16:
        # ===== 检查 platform_has_fast_fp16（有些桌面/笔记本驱动会禁用 fp16 tensor core） =====
        try:
            fp16_supported = builder.platform_has_fast_fp16
            print(f"builder.platform_has_fast_fp16 = {fp16_supported}")
            if not fp16_supported:
                print("⚠️  WARNING: 你的 GPU 驱动未启用 fast fp16！")
                print("    尝试在 NVIDIA 控制面板 → 管理 3D 设置 → 全局设置，把「电源管理模式」设为「最高性能优先」")
                print("    另外笔记本需要插电源 + 关闭省电模式")
        except Exception:
            pass

        try:
            # 1) 允许 TRT 在安全的地方用 FP16：conv/matmul/activation 这些计算密集型自动转 FP16
            #    Constant/Shape/Gather/Cast/NMS 这些不支持 FP16 的算子会保持 FP32，不会再 validation failed
            config.set_flag(trt.BuilderFlag.FP16)
            print("✅ FP16 flag set（允许计算密集型算子安全转 FP16）")

            # 2) STRICT_TYPES：如果一个算子可以 FP16，就绝不回退到 FP32（= 强制最大化 FP16 覆盖率）
            #    这比手动改 layer precision 安全 1000 倍：TRT 自己决定哪些层真的支持 FP16
            try:
                config.set_flag(trt.BuilderFlag.STRICT_TYPES)
                print("✅ STRICT_TYPES flag set（能 FP16 的层绝不退回 FP32，最大化 FP16 覆盖率）")
            except Exception:
                print("   STRICT_TYPES flag not available（TRT 版本过旧，跳过，不影响 FP16）")

            # 3) 只给输入/输出 tensor 设置允许的格式，不再遍历所有 layer 改 precision
            #    LINEAR 就是 NCHW FP32，保证 I/O 和你 Python 里的 numpy 数组对齐
            try:
                for i in range(network.num_inputs):
                    network.get_input(i).allowed_formats = 1 << int(trt.TensorFormat.LINEAR)
                for i in range(network.num_outputs):
                    network.get_output(i).allowed_formats = 1 << int(trt.TensorFormat.LINEAR)
                print("✅ I/O tensor 已约束为 LINEAR(NCHW) 格式")
            except Exception as e:
                print(f"   I/O format 约束失败（不影响继续编译）: {e}")
        except AttributeError:
            print("FP16 flag not available in this TRT version, using default precision")

    input_name = network.get_input(0).name
    input_shape = network.get_input(0).shape
    channels = int(input_shape[1]) if input_shape[1] > 0 else 3
    height = int(input_shape[2]) if input_shape[2] > 0 else 640
    width = int(input_shape[3]) if input_shape[3] > 0 else 640

    # ================================================================
    # ★★★ TRT 8 dynamic-shape + 多线程并发推理 必做！！★★★
    #   一个 optimization profile 同一时刻只能被 1 个 execution context 独占，
    #   且同一个 execution context 不能被多个线程同时调用 execute_async_v2（内部有锁）。
    #   想让 N 个线程并发跑推理（每个线程独立 stream 独立 buffer，H2D/GPU/D2H overlap），
    #   必须给每个线程单独准备一组（1..max_batch 共 max_batch 个）profile。
    #   总 profile 数量 = pipeline_slots × max_batch：
    #     - slot 0: profile 0..max_batch-1   (for thread 0)
    #     - slot 1: profile max_batch..2*max_batch-1  (for thread 1)
    #     - ...
    #   运行时 inference.py 里按 thread-id 轮询选 slot，3 个线程 3 组 execution context
    #   完全独立，TRT 内部不会互锁 → 真正的 3 并发。
    # ================================================================
    total_profiles = pipeline_slots * max_batch
    for idx in range(total_profiles):
        profile = builder.create_optimization_profile()
        # opt shape 固定在 max_batch，让 builder 在 batch=8 上花最多时间调 tactic
        profile.set_shape(
            input_name,
            (1, channels, height, width),
            (max_batch, channels, height, width),
            (max_batch, channels, height, width),
        )
        config.add_optimization_profile(profile)
    print(f"✅ 注入 {total_profiles} 个 optimization profile "
          f"(pipeline_slots={pipeline_slots} × max_batch={max_batch})")
    slot_ranges = ", ".join([
        f"slot{k}:[{k * max_batch}..{(k + 1) * max_batch - 1}]"
        for k in range(pipeline_slots)
    ])
    print(f"   profile layout: {slot_ranges}")

    print(f"Building engine: batch=1~{max_batch}, fp16={fp16}, workspace=2GB, opt_batch={max_batch}")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("ERROR: Failed to build engine (serialized_engine is None)")
        print("   常见原因：GPU 显存不足，尝试关掉其他占用显存的程序后重试")
        sys.exit(1)

    # ===== TRT 8.6 API 适配：build_serialized_network 返回 IHostMemory（TRT 8.6 Python binding 既没 .size 也没 len()） =====
    # 思路：直接把 IHostMemory 当 buffer protocol 对象转 bytes() → 拿到真正可写文件的 bytes。
    # 然后做 try-except 多层兜底，兼容 TRT 8/10/11 所有版本。
    serialized_bytes = None
    engine_nbytes = None

    # 方案 A：优先 bytes(...)，这在 TRT 8.6 上是成立的（IHostMemory 实现了 __bytes__ 或 buffer protocol）
    try:
        serialized_bytes = bytes(serialized_engine)
        engine_nbytes = len(serialized_bytes)
    except Exception as e_bytes:
        # 方案 B：有些 TRT 版本提供 .tobytes()
        try:
            serialized_bytes = serialized_engine.tobytes()
            engine_nbytes = len(serialized_bytes)
        except Exception as e_tobytes:
            # 方案 C：最后兜底：看一下到底有哪些属性，直接打出来帮你 debug
            attrs = sorted([a for a in dir(serialized_engine) if not a.startswith("__")])
            print(f"[DEBUG] IHostMemory 可用属性: {attrs}")
            print(f"[DEBUG] bytes() 失败: {type(e_bytes).__name__}: {e_bytes}")
            print(f"[DEBUG] tobytes() 失败: {type(e_tobytes).__name__}: {e_tobytes}")
            # 方案 D：尝试从接口约定的常见名里一个个试
            for attr in ("size", "nbytes", "memory_size", "length"):
                if hasattr(serialized_engine, attr):
                    try:
                        engine_nbytes = int(getattr(serialized_engine, attr))
                        serialized_bytes = bytes(serialized_engine)
                        break
                    except Exception:
                        pass
            if serialized_bytes is None:
                raise RuntimeError(
                    "IHostMemory 无法转成 bytes。请把上面 [DEBUG] 打印的属性列表贴出来。"
                ) from e_bytes

    size_mb = engine_nbytes / (1024 * 1024)
    print(f"✅ Engine 序列化成功，大小: {size_mb:.1f} MB")
    if size_mb < 15:
        print(f"⚠️  Engine 太小 (<15MB)！FP16 可能未完全生效（但不影响使用），可后续再调优 builder 配置")

    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized_bytes)

    print(f"Engine saved to {engine_path}")


if __name__ == "__main__":
    onnx_path = sys.argv[1] if len(sys.argv) > 1 else "models/yolov8n.onnx"
    engine_path = sys.argv[2] if len(sys.argv) > 2 else "models/yolov8n_fp16.engine"
    max_batch = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    verbose = "--verbose" in sys.argv
    pipeline_slots = 3
    for arg in sys.argv[4:]:
        if arg.startswith("--pipeline-slots="):
            pipeline_slots = int(arg.split("=", 1)[1])
    build_engine(onnx_path, engine_path, fp16=True, max_batch=max_batch, verbose=verbose,
                 pipeline_slots=pipeline_slots)
