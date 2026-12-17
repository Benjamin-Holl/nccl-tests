/*************************************************************************
 * See LICENSE.txt for license information
 ************************************************************************/
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <mma.h>
#include "common.h"
#include "congestion.h"
#include "congestion_config.h"

#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <vector>

namespace {
using pressure::Config;
using Clock = std::chrono::steady_clock;
constexpr int matrixSize = 8192;
constexpr size_t elements = size_t(matrixSize) * matrixSize;
constexpr size_t workspaceBytes = 32u << 20;
constexpr int threads = 256;
constexpr int steps = 256;       // Four independent 16x16x16 MMAs per warp per step.
constexpr int kernels = 8;       // Serial kernels per tensor graph.
constexpr int queueDepth = 32;   // Host wakeups are off the critical path.
constexpr double flopsPerBlock = double(threads / 32) * steps * 4 * 2 * 16 * 16 * 16;
constexpr double gemmFlops = 2.0 * matrixSize * matrixSize * matrixSize;

// Checking the device image also catches JIT from pre-Volta PTX on a newer GPU.
__device__ __constant__ int tensorImage =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  1;
#else
  0;
#endif

// Only register operands in the hot loop. Each warp has a small, deterministic
// checksum output. Bounded grids let other streams make progress even when a
// particular NCCL kernel cannot co-reside with this kernel.
__global__ void tensorWork(float* sink, const __half* tiles, int iterations) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  using A = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
  using B = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
  using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
  unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  float x = float(1 + (warp & 15)) / 128.f;
  A a0, a1;
  B b0, b1;
  Acc c0, c1, c2, c3;
  wmma::fill_fragment(a0, __float2half(x));
  wmma::fill_fragment(a1, __float2half(x + 0.125f));
  // Distinct columns prevent the compiler from folding identical half tiles.
  wmma::load_matrix_sync(b0, tiles, 16);
  wmma::load_matrix_sync(b1, tiles + 256, 16);
  wmma::fill_fragment(c0, 0.f);
  wmma::fill_fragment(c1, 0.f);
  wmma::fill_fragment(c2, 0.f);
  wmma::fill_fragment(c3, 0.f);
  #pragma unroll 8
  for (int i = 0; i < iterations; ++i) {
    wmma::mma_sync(c0, a0, b0, c0);
    wmma::mma_sync(c1, a0, b1, c1);
    wmma::mma_sync(c2, a1, b0, c2);
    wmma::mma_sync(c3, a1, b1, c3);
  }
  float sum = 0;
  #pragma unroll
  for (int i = 0; i < Acc::num_elements; ++i)
    sum += (c0.x[i] + c1.x[i]) + (c2.x[i] + c3.x[i]);
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  if (threadIdx.x % 32 == 0) sink[warp] = sum;
#endif
}

__global__ void fillInputs(__half* data) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < 2 * elements; i += gridDim.x * blockDim.x)
    data[i] = __float2half(0.125f);
}

#define CUBLASCHECK(call) do {                                                 \
  cublasStatus_t status = (call);                                               \
  if (status != CUBLAS_STATUS_SUCCESS) {                                        \
    fprintf(stderr, "GPU %d: %s failed with cuBLAS status %d\n", device, #call, \
            static_cast<int>(status));                                          \
    return testCudaError;                                                       \
  }                                                                             \
} while (0)

// These resources are created, used and released on the same host thread.
struct Workload {
  int device;
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  __half* data = nullptr;
  void* workspace = nullptr;
  float* sink = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaEvent_t done[queueDepth] = {};
  cudaEvent_t previous = nullptr, spare = nullptr;
  int depth = queueDepth;

  cublasStatus_t gemm() {
    const float alpha = 1.0f, beta = 0.0f;
    return cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, matrixSize, matrixSize, matrixSize,
                        &alpha, data, CUDA_R_16F, matrixSize, data + elements, CUDA_R_16F, matrixSize,
                        &beta, data + 2 * elements, CUDA_R_16F, matrixSize,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  }

  testResult_t prepareGemm(int& version) {
    depth = 4;
    CUBLASCHECK(cublasCreate(&handle));
    CUBLASCHECK(cublasGetVersion(handle, &version));
    CUBLASCHECK(cublasSetStream(handle, stream));
    CUDACHECK(cudaMalloc(&workspace, workspaceBytes));
    CUBLASCHECK(cublasSetWorkspace(handle, workspace, workspaceBytes));
    CUDACHECK(cudaMalloc(&data, 3 * elements * sizeof(__half)));
    fillInputs<<<1024, 256, 0, stream>>>(data);
    CUDACHECK(cudaGetLastError());
    for (int i = 0; i < 8; ++i) CUBLASCHECK(gemm());
    CUDACHECK(cudaStreamSynchronize(stream));
    CUDACHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    cublasStatus_t captured = gemm();
    cudaError_t ended = cudaStreamEndCapture(stream, &graph);
    CUBLASCHECK(captured);
    CUDACHECK(ended);
    return testSuccess;
  }

  testResult_t prepareTensor(int blocks) {
    int supported;
    CUDACHECK(cudaMemcpyFromSymbol(&supported, tensorImage, sizeof(supported)));
    if (!supported) {
      fprintf(stderr, "Tensor pressure requires a CUDA image built for sm_70 or newer\n");
      return testInvalidUsage;
    }
    __half tiles[512];
    for (int i = 0; i < 512; ++i) tiles[i] = __float2half(float((i * 13) % 31 + 1) / 256.f);
    CUDACHECK(cudaMalloc(&data, sizeof(tiles)));
    CUDACHECK(cudaMemcpyAsync(data, tiles, sizeof(tiles), cudaMemcpyHostToDevice, stream));
    CUDACHECK(cudaMalloc(&sink, blocks * (threads / 32) * sizeof(float)));
    tensorWork<<<blocks, threads, 0, stream>>>(sink, data, steps);
    CUDACHECK(cudaGetLastError());
    CUDACHECK(cudaStreamSynchronize(stream));
    CUDACHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kernels; ++i)
      tensorWork<<<blocks, threads, 0, stream>>>(sink, data, steps);
    cudaError_t captured = cudaGetLastError();
    cudaError_t ended = cudaStreamEndCapture(stream, &graph);
    CUDACHECK(captured);
    CUDACHECK(ended);
    return testSuccess;
  }

  testResult_t enqueue(int slot) {
    CUDACHECK(cudaGraphLaunch(executable, stream));
    CUDACHECK(cudaEventRecord(done[slot], stream));
    return testSuccess;
  }

  testResult_t prepare(int proc, int thread, const Config& config, double& flops) {
    CUDACHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CUDACHECK(cudaGetDeviceProperties(&prop, device));
    if (!prop.concurrentKernels) {
      fprintf(stderr, "GPU %d does not support concurrent kernels\n", device);
      return testInvalidUsage;
    }
    const int blocks = config.blocks(prop.multiProcessorCount);
    int version = 0;
    CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (config.level == Config::cublas) {
      TESTCHECK(prepareGemm(version));
      flops = gemmFlops;
    } else {
      TESTCHECK(prepareTensor(blocks));
      flops = blocks * flopsPerBlock * kernels;
    }
    CUDACHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    // A spare lets us refill before processing the two completed timestamps.
    for (int i = 0; i < depth; ++i)
      CUDACHECK(cudaEventCreateWithFlags(&done[i], cudaEventBlockingSync));
    CUDACHECK(cudaEventCreateWithFlags(&previous, cudaEventBlockingSync));
    CUDACHECK(cudaEventCreateWithFlags(&spare, cudaEventBlockingSync));

    char host[256], pci[32];
    int driver, runtime;
    getHostName(host, sizeof(host));
    CUDACHECK(cudaDeviceGetPCIBusId(pci, sizeof(pci), device));
    CUDACHECK(cudaDriverGetVersion(&driver));
    CUDACHECK(cudaRuntimeGetVersion(&runtime));
    fprintf(stderr, "# congestion host=%s proc=%d thread=%d device=%d pci=%s driver_api=%d runtime=%d "
            "cublas=%d sms=%d blocks=%d queue_depth=%d batch_flops=%.0f\n",
            host, proc, thread, device, pci, driver, runtime, version, prop.multiProcessorCount,
            blocks, depth, flops);

    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    for (int slot = 0; slot < depth; ++slot) TESTCHECK(enqueue(slot));
    CUDACHECK(cudaEventSynchronize(done[0]));
    std::swap(previous, done[0]);
    return enqueue(0);
  }

  ~Workload() {
    if (stream) cudaStreamSynchronize(stream);
    for (auto event : done) if (event) cudaEventDestroy(event);
    if (previous) cudaEventDestroy(previous);
    if (spare) cudaEventDestroy(spare);
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    if (handle) cublasDestroy(handle);
    if (workspace) cudaFree(workspace);
    if (data) cudaFree(data);
    if (sink) cudaFree(sink);
    if (stream) cudaStreamDestroy(stream);
  }
};

struct Progress {
  unsigned long long batches = 0, drains = 0;
  double ms = 0;

  Progress since(const Progress& base) const {
    return {batches - base.batches, drains - base.drains, ms - base.ms};
  }
  double tflops(double flops) const {
    return ms > 0 ? flops * batches / (ms * 1.e9) : 0;
  }
};

struct Worker {
  int device;
  double flops = 0;
  std::atomic<bool> stop{false};
  std::atomic<testResult_t> status{testSuccess};
  std::promise<testResult_t> ready;
  std::thread feeder;
  std::mutex lock;
  Progress total, warmupStart, sweepStart, sampleStart, sample;
  bool skipBoundary = false;
  unsigned long long reportedDrains = 0;
  double maxDrainGapMs = 0;

  Progress snapshot() {
    std::lock_guard<std::mutex> guard(lock);
    return total;
  }

  testResult_t feed(Workload& work) {
    auto lastRefill = Clock::now();
    for (int slot = 1; !stop.load(); slot = (slot + 1) % work.depth) {
      CUDACHECK(cudaEventSynchronize(work.done[slot]));
      if (stop.load()) break;
      std::swap(work.spare, work.done[slot]);
      cudaError_t tail = cudaEventQuery(work.done[(slot + work.depth - 1) % work.depth]);
      if (tail != cudaSuccess && tail != cudaErrorNotReady) CUDACHECK(tail);
      TESTCHECK(work.enqueue(slot));
      auto now = Clock::now();
      double gap = std::chrono::duration<double, std::milli>(now - lastRefill).count();
      lastRefill = now;
      float ms;
      CUDACHECK(cudaEventElapsedTime(&ms, work.previous, work.spare));
      std::swap(work.previous, work.spare);
      // No CUDA calls, sleeps or I/O while holding the snapshot lock.
      std::lock_guard<std::mutex> guard(lock);
      total.batches++;
      total.ms += ms;
      if (tail == cudaSuccess) {
        total.drains++;
        maxDrainGapMs = std::max(maxDrainGapMs, gap);
      }
      if (skipBoundary) {
        // Omit the straddling batch from the rate, but retain boundary drains.
        sampleStart.batches = total.batches;
        sampleStart.ms = total.ms;
        skipBoundary = false;
      }
    }
    CUDACHECK(cudaStreamSynchronize(work.stream));
    return testSuccess;
  }

  void start(int gpu, int proc, int thread, Config config) {
    device = gpu;
    feeder = std::thread([this, proc, thread, config] {
      Workload work{device};
      status = work.prepare(proc, thread, config, flops);
      ready.set_value(status.load());
      if (status == testSuccess) status = feed(work);
      if (status != testSuccess)
        fprintf(stderr, "Congestion worker failed on proc=%d thread=%d device=%d\n", proc, thread, device);
    });
  }

  ~Worker() {
    stop = true;
    if (feeder.joinable()) feeder.join();
  }
};

struct Group {
  int proc, thread;
  CongestionMax maximum;
  std::vector<Worker> workers;
  Clock::time_point start;
  unsigned long long sequence = 0;

  int shutdown(int result) {
    for (auto& w : workers) w.stop = true;
    for (auto& w : workers) {
      if (w.feeder.joinable()) w.feeder.join();
      result = std::max(result, int(w.status.load()));
    }
    workers.clear();
    return int(maximum(result));
  }
};
thread_local Group group;
} // namespace

int startCongestion(int proc, int thread, int nGpus, const int* gpus, bool leader, CongestionMax maximum) {
  Config config;
  if (maximum(!pressure::readConfig(config))) return testInvalidUsage;
  long long key = maximum(config.key());
  if (maximum(config.key() != key)) {
    fprintf(stderr, "Congestion settings differ across ranks\n");
    return testInvalidUsage;
  }
  if (leader) {
    if (config.level == Config::cublas)
      fprintf(stderr, "# congestion recipe=cublas-v1 preset=high size=%d input=fp16:0.125 output=fp16 "
              "compute=fp32 algo=default workspace_bytes=%zu warmup_ms=%u\n",
              matrixSize, workspaceBytes, config.warmupMs);
    else
      fprintf(stderr, "# congestion recipe=tensor-v1 preset=%s level=%u threads=%d steps=%d "
              "kernels_per_batch=%d input=fp16 compute=fp32 warmup_ms=%u\n",
              config.level ? "tensor" : "none", config.level, threads, steps, kernels, config.warmupMs);
  }

  group.proc = proc;
  group.thread = thread;
  group.maximum = maximum;
  group.sequence = 0;
  auto& workers = group.workers;
  int result = testSuccess;
  try {
    if (config.level) {
      workers = std::vector<Worker>(nGpus);
      for (int i = 0; i < nGpus; ++i) workers[i].start(gpus[i], proc, thread, config);
      for (auto& w : workers) result = std::max(result, int(w.ready.get_future().get()));
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "Could not start congestion worker: %s\n", e.what());
    result = testInternalError;
  }
  // Never start a collective if a participant failed to establish load.
  result = int(maximum(result));
  if (result) return group.shutdown(result);
  for (auto& w : workers) w.warmupStart = w.snapshot();
  std::this_thread::sleep_for(std::chrono::milliseconds(config.warmupMs));
  for (auto& w : workers) result = std::max(result, int(w.status.load()));
  result = int(maximum(result));
  if (result) return group.shutdown(result);
  for (auto& w : workers) {
    std::lock_guard<std::mutex> guard(w.lock);
    w.sweepStart = w.total;
    w.reportedDrains = w.total.drains;
    w.maxDrainGapMs = 0;
  }
  group.start = Clock::now();
  return testSuccess;
}

// Attribute refill delays to the phase where the host observed them.
// Flush only outside the timer. A host refill gap is not a GPU idle duration.
void congestionPhase(const char* phase, bool previousCase) {
  for (auto& w : group.workers) {
    unsigned long long drains;
    double gap;
    {
      std::lock_guard<std::mutex> guard(w.lock);
      drains = w.total.drains - w.reportedDrains;
      gap = w.maxDrainGapMs;
      w.reportedDrains = w.total.drains;
      w.maxDrainGapMs = 0;
    }
    if (drains)
      fprintf(stderr, "# congestion phase=%s proc=%d thread=%d device=%d window=%llu "
              "observed_drains=%llu max_refill_gap_ms=%.6f\n",
              phase, group.proc, group.thread, w.device, group.sequence + !previousCase, drains, gap);
  }
}

void beginCongestionSample() {
  congestionPhase("before_timing");
  for (auto& w : group.workers) {
    std::lock_guard<std::mutex> guard(w.lock);
    w.skipBoundary = true;
    w.sampleStart = w.total;
  }
}

void endCongestionSample() {
  for (auto& w : group.workers) {
    std::lock_guard<std::mutex> guard(w.lock);
    w.sample = w.total.since(w.sampleStart);
  }
  congestionPhase("timing_boundary");
}

void reportCongestionSample(size_t bytes, size_t actual, int inPlace, double latencyUs, int type, int op, int root) {
  ++group.sequence;
  // Include a full precision latency even for the idle control. Record the
  // requested bytes too, because NCCL rounds some tiny messages down to zero.
  fprintf(stderr, "# congestion case=%llu proc=%d thread=%d bytes=%zu actual_bytes=%zu in_place=%d type=%d op=%d "
          "root=%d latency_us=%.12g\n", group.sequence, group.proc, group.thread, bytes, actual,
          inPlace, type, op, root, latencyUs);
  for (auto& w : group.workers) {
    const auto& p = w.sample;
    fprintf(stderr, "# congestion case=%llu proc=%d thread=%d device=%d batches=%llu "
            "gpu_ms=%.9f tflops=%.9f queue_drains=%llu\n", group.sequence, group.proc, group.thread,
            w.device, p.batches, p.ms, p.tflops(w.flops), p.drains);
  }
}

int stopCongestion(int result) {
  const double seconds = std::chrono::duration<double>(Clock::now() - group.start).count();
  for (auto& w : group.workers) w.sample = w.snapshot().since(w.sweepStart);
  result = int(group.maximum(result)); // Keep feeding until the last rank returns.
  for (auto& w : group.workers) {
    const auto& p = w.sample;
    const auto warm = w.sweepStart.since(w.warmupStart);
    fprintf(stderr, "# congestion proc=%d thread=%d device=%d warmup_batches=%llu warmup_tflops=%.9f "
            "sweep_batches=%llu sweep_s=%.6f sweep_gpu_ms=%.9f sweep_tflops=%.9f sweep_queue_drains=%llu\n",
            group.proc, group.thread, w.device, warm.batches, warm.tflops(w.flops), p.batches,
            seconds, p.ms, p.tflops(w.flops), p.drains);
  }
  return group.shutdown(result);
}
