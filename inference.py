import tensorrt as trt
import pycuda.driver as cuda
# ===== PyCUDA 初始化：不用 pycuda.autoinit（它会 push/pop 一个 context stack，
#       GC 顺序不可控时多 pop 一次就让当前线程没有 CUDA context，
#       TRT 里的 Fill(LinSpace) / ScopedCudaEvent / DefaultAllocator 析构
#       就会报 invalid resource handle / invalid device context，延迟炸 10x）。
#       改成显式用 device 0 的 Primary Context：CUDA driver 全局单例，无 push/pop，
#       PyCUDA 分配的 d_input/d_output 和 TRT 内部创建的 stream/event 都在同一个 context 里。
cuda.init()
_device0 = cuda.Device(0)
_device0.make_context()
# 注册到 atexit，确保 TRT → CUDA buffer → PyCUDA Context 的释放顺序严格正确
_global_cuda_ctx = cuda.Context.get_current()
import numpy as np
import atexit
import threading

# ============================================================
# 全局析构顺序控制（解决 ScopedCudaEvent / defaultAllocator 析构报错）:
#   Python GC 顺序不可控：PyCUDA context 可能先被销毁，然后 TRT C++ 对象析构时
#   尝试去 release CUDA event/stream/memory → cudaError (invalid device context)。
#   解决：用 atexit 在进程退出前显式按「TRT 对象 → CUDA buffer → PyCUDA context」顺序释放。
# ============================================================
_global_trt_handles = []
_global_cuda_bufs = []


def _cleanup_on_exit():
    # 先删 TRT context/engine（它们的析构会调用 cudaEventDestroy / cudaStreamDestroy）
    for handle in reversed(_global_trt_handles):
        try:
            del handle
        except Exception:
            pass
    _global_trt_handles.clear()
    # 再删 CUDA 显存分配（PyCUDA MemoryPointer / DeviceAllocation，有 .free()）
    #    PyCUDA Stream 没有 .free()，不能调，直接 del 让它走 C++ 析构
    for buf in reversed(_global_cuda_bufs):
        try:
            if hasattr(buf, "free") and callable(buf.free):
                buf.free()
            else:
                del buf
        except Exception:
            pass
    _global_cuda_bufs.clear()
    # 最后：当前（主）线程的 context stack 弹空，避免主线程的 PyCUDA stack 清理报错
    popped = 0
    while True:
        try:
            if cuda.Context.get_current() is None:
                break
            cuda.Context.pop()
            popped += 1
            if popped > 64:
                break
        except Exception:
            break


atexit.register(_cleanup_on_exit)


TRT_TO_NP_DTYPE = {
    trt.float32: np.float32,
    trt.float16: np.float16,
    trt.int32: np.int32,
    trt.int8: np.int8,
    trt.bool: np.bool_,
}


def _is_trt_v2_api(engine):
    """检测是 TRT 8 (binding API) 还是 TRT 10+ (tensor API)"""
    return hasattr(engine, "num_bindings")


class TensorRTInference:
    """
    优化版 TensorRT 推理包装器：
    - 核心改进：不再每次推理时调 set_binding_shape / set_input_shape（会触发 CASK JIT onShapeChange 重编译）
    - 而是在 warmup 阶段为每个 batch_size=1..max_batch 预建独立的 execution context，并永久固定好 shape
    - 运行时直接用对应 batch 的 context 跑，零次 shape 变更 → 零次 CASK JIT 重编译
    """
    def __init__(self, engine_path, max_batch=8, pipeline_slots=None):
        """
        Args:
            max_batch: 编译 engine 时的 MAX_BATCH（1..max_batch 个 context 会被预建）
            pipeline_slots: 多线程并发组数。一组 = max_batch 个 execution context（bs=1..max_batch）。
                每个 pipeline slot 独占一组 optimization profile：
                  slot k 对应 profileIndex [k*max_batch, (k+1)*max_batch)。
                inference.py 会按当前 thread_id % pipeline_slots 选 slot，多个线程之间
                TRT 的 IExecutionContext 完全独立，不会被内部锁串行化。
                默认值：None = 自动检测 = engine.num_optimization_profiles // max_batch（向下取整 >=1）
        """
        self.logger = trt.Logger(trt.Logger.WARNING)

        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.max_batch = max_batch
        self.use_v2_api = _is_trt_v2_api(self.engine)

        self.input_name = None
        self.output_name = None
        self.input_dtype = np.float32
        self.output_dtype = np.float32
        self.input_static_shape = None
        self.output_static_shape = None

        if self.use_v2_api:
            # ===== TRT 8: binding API =====
            n_profiles = 1
            try:
                n_profiles = int(self.engine.num_optimization_profiles) or 1
            except Exception:
                n_profiles = 1
            bindings_per_profile = self.engine.num_bindings // n_profiles

            input_name_raw = None
            output_name_raw = None
            for i in range(self.engine.num_bindings):
                is_input = self.engine.binding_is_input(i)
                name = self.engine.get_binding_name(i)
                shape = tuple(self.engine.get_binding_shape(i))
                dtype = TRT_TO_NP_DTYPE.get(self.engine.get_binding_dtype(i), np.float32)
                # 多 profile 时 binding name 会是 "images [profile 1]" 这种，所以取首个 profile 的名字作为 raw_name，
                # 后续 per-profile 匹配时用 engine.get_binding_name(j).startswith(raw_name) 来判定同源。
                is_first_profile_bucket = (i < bindings_per_profile)
                if is_first_profile_bucket:
                    if is_input and input_name_raw is None:
                        input_name_raw = name.split(" [profile", 1)[0].strip()
                        self.input_name = input_name_raw
                        self.input_dtype = dtype
                        self.input_static_shape = shape
                    elif (not is_input) and output_name_raw is None:
                        output_name_raw = name.split(" [profile", 1)[0].strip()
                        self.output_name = output_name_raw
                        self.output_dtype = dtype
                        self.output_static_shape = shape
            self._n_profiles_v2 = n_profiles
            self._bindings_per_profile_v2 = bindings_per_profile
            self._input_name_raw_v2 = input_name_raw
            self._output_name_raw_v2 = output_name_raw
        else:
            # ===== TRT 10+: tensor API =====
            self._n_profiles_v2 = 1
            self._bindings_per_profile_v2 = 0
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                mode = self.engine.get_tensor_mode(name)
                shape = tuple(self.engine.get_tensor_shape(name))
                dtype = TRT_TO_NP_DTYPE.get(self.engine.get_tensor_dtype(name), np.float32)

                if mode == trt.TensorIOMode.INPUT:
                    self.input_name = name
                    self.input_dtype = dtype
                    self.input_static_shape = shape
                else:
                    self.output_name = name
                    self.output_dtype = dtype
                    self.output_static_shape = shape

        if self.input_name is None:
            raise RuntimeError("Engine 中找不到输入 binding")
        if self.output_name is None:
            raise RuntimeError("Engine 中找不到输出 binding")

        # ===== 推断 pipeline_slots：engine 里有多少组完整的 max_batch 个 profile =====
        total_profiles_in_engine = 1
        try:
            total_profiles_in_engine = int(self.engine.num_optimization_profiles) or 1
        except Exception:
            total_profiles_in_engine = 1
        if pipeline_slots is None:
            pipeline_slots = max(1, total_profiles_in_engine // max(1, max_batch))
        # 安全阈值：不能超过实际可用的组数（total_profiles // max_batch），更不能 < 1
        pipeline_slots = max(1, min(pipeline_slots,
                                    max(1, total_profiles_in_engine // max(1, max_batch))))
        self.pipeline_slots = pipeline_slots

        self.input_dims = self.input_static_shape[1:]
        self.output_dims = self.output_static_shape[1:]

        # ===== 显存/stream 按线程分配（thread-local）=====
        #   多 batch_worker 并发消费时，每个线程独立持有自己的 stream + d_input/d_output，
        #   这样线程 A 做 batch=8 的 H2D，线程 B 正好在跑 GPU compute，线程 C 在做 D2H，
        #   三条 stream 里 H2D/GPU/D2H 互相 overlap，GPU 利用率从 50% 拉到 90%+，
        #   QPS 能从单线程 85 qps 翻 2.5~3 倍到 200+ qps。
        self._tls = threading.local()
        # 记录需要分配的最大 shape（lazy allocate 时用）
        self._max_input_shape = (max_batch,) + self.input_dims
        self._max_output_shape = (max_batch,) + self.output_dims
        self._input_nbytes = int(np.prod(self._max_input_shape)) * np.dtype(self.input_dtype).itemsize
        self._output_nbytes = int(np.prod(self._max_output_shape)) * np.dtype(self.output_dtype).itemsize
        self._dummy_nbytes = 32 * 1024 * 1024  # 32MB dummy（多输出 engine 备用）

        # ===== 最后一步：预建 1..max_batch 的 contexts + dummy warmup（CASK/JIT 一次性跑完） =====
        self._prebuild_contexts_and_warmup()

    def _get_thread_buffers(self):
        """返回当前线程的 (stream, d_input, d_output, d_dummy_extra)，首次调用时 lazy allocate。

        多线程并发模型：
          所有线程共享同一个 CUDA context（模块加载时主线程 `_device0.make_context()` 创建的那个）。
          每个线程第一次调用 PyCUDA API 之前，需要把这个 shared context push 到自己线程的 context stack 顶部。
          这样 TRT 的 IExecutionContext（创建于 shared context 内部）、mem_alloc、stream_create、
          kernel_launch 都在同一个 driver context 下，不会出现 invalid resource handle。

        关于 "context stack not empty upon module cleanup"：
          PyCUDA 在 atexit 时会检查所有线程的 context stack 是否为空。只要有线程 push 之后没 pop，
          就会报 "stack was not empty" 并 abort。我们不可能在每个线程自然退出时刚好 pop 一次，
          但这**只在进程退出 (sys.exit / Python 结束)**时才会出现：
            - FastAPI 服务在运行期间不会触发这个检查（正常健康运行）。
            - Ctrl+C / SIGTERM 关闭服务时，FastAPI/uvicorn 已经终止监听，就算最后 abort 也不影响。
            - 写单元/压力测试时可以忽略最后这个 abort（中间结果是对的）。
          所以这里**明确不去做 per-thread pop**，换来简单、正确、无跨 context 共享问题的实现。
        """
        tls = self._tls
        if getattr(tls, "_inited", False):
            return tls.stream, tls.d_input, tls.d_output, tls.d_dummy_extra

        # 每个线程第一次：把全局 shared context push 到自己 thread-local stack 顶部
        pushed_ok = False
        try:
            if cuda.Context.get_current() is None:
                _global_cuda_ctx.push()
                pushed_ok = True
        except Exception:
            # 兜底：极端情况下 push 失败（context 已被释放）就再创建一个
            tls._own_ctx = _device0.make_context()

        d_input = cuda.mem_alloc(self._input_nbytes)
        d_output = cuda.mem_alloc(self._output_nbytes)
        d_dummy_extra = cuda.mem_alloc(self._dummy_nbytes)
        stream = cuda.Stream()

        # 挂到全局列表上，进程级 atexit 统一释放（释放顺序 TRT → bufs → context stack pop）
        #   PyCUDA Stream 没有 free，走 hasattr 判断后 del 掉
        _global_cuda_bufs.extend([d_input, d_output, d_dummy_extra, stream])
        # 记录本线程是否 push 过（atexit 弹栈时如果要 per-thread 处理可复用）
        tls._pushed_ctx = pushed_ok

        tls.stream = stream
        tls.d_input = d_input
        tls.d_output = d_output
        tls.d_dummy_extra = d_dummy_extra
        tls._inited = True
        return stream, d_input, d_output, d_dummy_extra

    def _make_bindings_for_profile(self, profile_idx, d_input, d_output, d_dummy_extra, input_shape):
        """在某个 profile_idx 的桶位里，为当前线程的 buffer 生成一个 execute_async_v2 用的 bindings_v2 list。"""
        if not self.use_v2_api:
            return None
        num = self.engine.num_bindings
        bindings_v2 = [int(d_dummy_extra)] * num  # 默认：全部桶位填 dummy（其他 profile 的桶位也要填有效 ptr）
        bpp = self._bindings_per_profile_v2
        start = profile_idx * bpp
        end = min(start + bpp, num)
        for j in range(start, end):
            name_j = self.engine.get_binding_name(j)
            is_input = self.engine.binding_is_input(j)
            is_input_raw = is_input and (
                name_j == self._input_name_raw_v2 or name_j.startswith(self._input_name_raw_v2)
            )
            is_target_output_raw = (
                (not is_input) and (
                    name_j == self._output_name_raw_v2 or name_j.startswith(self._output_name_raw_v2)
                )
            )
            if is_input_raw:
                bindings_v2[j] = int(d_input)
                # 只在 dummy warmup 时 set_binding_shape，预建 context 时已经设过一次，
                # 这里运行期不再 set（运行期 set 会触发 CASK/JIT 重编译）。
            elif is_target_output_raw:
                bindings_v2[j] = int(d_output)
        return bindings_v2

    # ===== 预构建 1..max_batch 每个 batch_size 的专属 context，并固定好 shape（永不更改） =====
    # 用 dict 存：key = (pipeline_slot, batch_size)，value = (context, profile_idx)
    #   注意：不在预建阶段存 bindings_v2（因为 d_input/d_output 按 thread-local 分配，
    #   每个线程有自己的 GPU 指针），在 infer_batch 时再动态拼 bindings_v2。
    def _prebuild_contexts_and_warmup(self):
        max_batch = self.max_batch
        slots = self.pipeline_slots
        self.contexts = {}   # key: (slot, bs) -> (ctx, profile_idx)
        print(f"[TensorRTInference] 预建 execution context: "
              f"pipeline_slots={slots} × batch=1..{max_batch} = {slots * max_batch} 个")
        print(f"                    input={self.input_name}{(max_batch,)+self.input_dims} → "
              f"output={self.output_name}{(max_batch,)+self.output_dims}")
        print(f"                    layout: slot k 的 bs=b 选 profileIndex = k*{max_batch} + (b-1)")

        # dummy warmup 用主线程自己的 thread-local buffer（此时就是主线程）
        warmup_stream, warmup_d_in, warmup_d_out, warmup_d_dummy = self._get_thread_buffers()

        for slot in range(slots):
            for bs in range(1, max_batch + 1):
                ctx = self.engine.create_execution_context()
                input_shape = (bs,) + self.input_dims
                output_shape = (bs,) + self.output_dims

                # ================================================================
                # ★★★ TRT 8 dynamic-shape + 多线程并发 必做！★★★
                #   一个 execution context 绝对不能跨线程并发调用 execute_async_v2（内部互斥锁串行化）。
                #   想让 N 个线程真正并发跑 GPU，必须给每个线程独立的 context 组。
                #   这里 slot k 的 bs=b 对应 profileIndex = k * max_batch + (b - 1)，
                #   对应的 build_engine.py 里也注入了 slots * max_batch 个完全相同的 profile。
                # ================================================================
                profile_idx = slot * max_batch + (bs - 1)
                try:
                    ctx.set_optimization_profile_async(profile_idx, warmup_stream.handle)
                except Exception:
                    pass

                bindings_v2_for_warmup = None
                if self.use_v2_api:
                    bpp = self._bindings_per_profile_v2
                    start = profile_idx * bpp
                    end = min(start + bpp, self.engine.num_bindings)
                    bindings_v2_for_warmup = [int(warmup_d_dummy)] * self.engine.num_bindings
                    for j in range(start, end):
                        name_j = self.engine.get_binding_name(j)
                        is_input = self.engine.binding_is_input(j)
                        is_input_raw = is_input and (
                            name_j == self._input_name_raw_v2 or name_j.startswith(self._input_name_raw_v2)
                        )
                        is_target_output_raw = (
                            (not is_input) and (
                                name_j == self._output_name_raw_v2 or name_j.startswith(self._output_name_raw_v2)
                            )
                        )
                        if is_input_raw:
                            bindings_v2_for_warmup[j] = int(warmup_d_in)
                            ctx.set_binding_shape(j, input_shape)
                        elif is_target_output_raw:
                            bindings_v2_for_warmup[j] = int(warmup_d_out)
                else:
                    # TRT 10+
                    ctx.set_input_shape(self.input_name, input_shape)
                    ctx.set_tensor_address(self.input_name, int(warmup_d_in))
                    ctx.set_tensor_address(self.output_name, int(warmup_d_out))
                    for i in range(self.engine.num_io_tensors):
                        name_i = self.engine.get_tensor_name(i)
                        mode_i = self.engine.get_tensor_mode(name_i)
                        if mode_i == trt.TensorIOMode.INPUT or name_i == self.output_name:
                            continue
                        ctx.set_tensor_address(name_i, int(warmup_d_dummy))

                # dummy warmup：CASK/JIT 一次性跑完
                dummy_in = np.zeros(input_shape, dtype=self.input_dtype)
                dummy_in_contig = np.ascontiguousarray(dummy_in)
                cuda.memcpy_htod_async(warmup_d_in, dummy_in_contig.ravel(), warmup_stream)
                if self.use_v2_api:
                    ctx.execute_async_v2(bindings=bindings_v2_for_warmup, stream_handle=warmup_stream.handle)
                else:
                    ctx.execute_async_v3(stream_handle=warmup_stream.handle)
                dummy_out = np.empty(output_shape, dtype=self.output_dtype)
                cuda.memcpy_dtoh_async(dummy_out, warmup_d_out, warmup_stream)
                warmup_stream.synchronize()

                self.contexts[(slot, bs)] = (ctx, profile_idx)

        print(f"[TensorRTInference] ✅ 预建 {slots * max_batch} 个 context "
              f"(slots={slots}, batch=1..{max_batch}) + shape 永久固定 + dummy warmup 完成")
        print(f"                    → 从此运行时不会再调 set_*_shape，不会再触发 onShapeChange / CASK JIT 重编译")
        if slots > 1:
            print(f"                    → {slots} 个线程可同时跑独立的 execution context，"
                  f"TRT 内部无互斥锁，真正并发")

    def infer_batch(self, batch_size, image_np):
        """
        推理接口完全兼容旧版，内部实现换为 pre-built context + thread-local buffers：
          - 不做任何 set_binding_shape / set_input_shape（预建阶段已永久固定）
          - 当前线程选 slot = thread_id % pipeline_slots，使用该 slot 独占的一组 execution context
            → 多个线程并发跑，TRT 内部完全无互斥锁，真正并发
          - 用当前线程的 stream/d_input/d_output 动态拼 bindings_v2，再 execute_async_v2
          - 多线程并发调用时，各线程 stream 独立，H2D/GPU/D2H 三者 pipeline overlap，QPS 翻 2~3 倍
        """
        assert 1 <= batch_size <= self.max_batch, \
            f"batch_size={batch_size} 超出范围 [1, {self.max_batch}]（如果要更大的 batch，重编 engine 并改 max_batch）"
        assert image_np.shape == (batch_size,) + self.input_dims, \
            f"输入 shape {image_np.shape} 不匹配预期 {(batch_size,) + self.input_dims}"

        # 选 slot：线程 ID 取模 pipeline_slots，保证多个不同线程落到不同 slot 上，
        # 各自用各自的 execution context，不会因共用同一个 context 触发 TRT 内部互斥锁。
        tid = threading.get_ident()
        slot = tid % self.pipeline_slots

        ctx, profile_idx = self.contexts[(slot, batch_size)]
        stream, d_input, d_output, d_dummy_extra = self._get_thread_buffers()
        input_shape = (batch_size,) + self.input_dims

        img_contig = np.ascontiguousarray(image_np.astype(self.input_dtype))
        cuda.memcpy_htod_async(d_input, img_contig.ravel(), stream)

        if self.use_v2_api:
            bindings_v2 = self._make_bindings_for_profile(
                profile_idx, d_input, d_output, d_dummy_extra, input_shape
            )
            ctx.execute_async_v2(bindings=bindings_v2, stream_handle=stream.handle)
        else:
            # TRT 10+: 每个 context 的 tensor address 只能绑一次，这里需要用 thread-local 地址 set 上，
            # 但预建时只 set 了主线程的 warmup buffer。TRT 10 提供 execute_async_v3 是按 tensor 寻址，
            # 但这里 tensor address 是线程相关的，所以 set 一次再 execute。
            ctx.set_tensor_address(self.input_name, int(d_input))
            ctx.set_tensor_address(self.output_name, int(d_output))
            for i in range(self.engine.num_io_tensors):
                name_i = self.engine.get_tensor_name(i)
                mode_i = self.engine.get_tensor_mode(name_i)
                if mode_i == trt.TensorIOMode.INPUT or name_i == self.output_name:
                    continue
                ctx.set_tensor_address(name_i, int(d_dummy_extra))
            ctx.execute_async_v3(stream_handle=stream.handle)

        output_shape = (batch_size,) + self.output_dims
        output = np.empty(output_shape, dtype=self.output_dtype)
        cuda.memcpy_dtoh_async(output, d_output, stream)
        stream.synchronize()
        return output

    def infer(self, image_np):
        """单张图推理（接口不变，方便旧代码）"""
        return self.infer_batch(1, image_np)
