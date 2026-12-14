/*************************************************************************
 * See LICENSE.txt for license information
 ************************************************************************/
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "common.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int matrixSize = 8192;
constexpr size_t elements = size_t(matrixSize) * matrixSize;
constexpr int queueDepth = 4;
constexpr int warmupGemms = 8;
constexpr size_t workspaceBytes = 32u << 20;

struct Config {
  bool enabled = true;
  unsigned warmupMs = 2000;
};

bool readConfig(Config& config) {
  const char* mode = std::getenv("NCCL_TESTS_CONGESTION");
  if (mode && !strcmp(mode, "none")) config.enabled = false;
  else if (mode && strcmp(mode, "high")) {
    fprintf(stderr, "NCCL_TESTS_CONGESTION must be high or none\n");
    return false;
  }
  const char* ms = std::getenv("NCCL_TESTS_CONGESTION_WARMUP_MS");
  if (ms) {
    unsigned long value = std::strtoul(ms, nullptr, 10);
    if (!*ms || ms[strspn(ms, "0123456789")] || value > 600000) {
      fprintf(stderr, "NCCL_TESTS_CONGESTION_WARMUP_MS must be an integer in [0, 600000]\n");
      return false;
    }
    config.warmupMs = static_cast<unsigned>(value);
  }
  return true;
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
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaEvent_t done[queueDepth] = {};

  cublasStatus_t gemm() {
    // Match cublas_stress --size 8192, including operands and precision.
    const float alpha = 1.0f, beta = 0.0f;
    return cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, matrixSize, matrixSize, matrixSize,
                        &alpha, data, CUDA_R_16F, matrixSize, data + elements, CUDA_R_16F, matrixSize,
                        &beta, data + 2 * elements, CUDA_R_16F, matrixSize,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  }

  testResult_t enqueue(int slot) {
    CUDACHECK(cudaGraphLaunch(executable, stream));
    CUDACHECK(cudaEventRecord(done[slot], stream));
    return testSuccess;
  }

  testResult_t prepare(int proc, int thread) {
    CUDACHECK(cudaSetDevice(device));
    CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUBLASCHECK(cublasCreate(&handle));
    CUBLASCHECK(cublasSetStream(handle, stream));
    CUDACHECK(cudaMalloc(&workspace, workspaceBytes));
    CUBLASCHECK(cublasSetWorkspace(handle, workspace, workspaceBytes));
    CUDACHECK(cudaMalloc(&data, 3 * elements * sizeof(__half)));
    fillInputs<<<1024, 256, 0, stream>>>(data);
    CUDACHECK(cudaGetLastError());
    for (int i = 0; i < warmupGemms; ++i) CUBLASCHECK(gemm());
    CUDACHECK(cudaStreamSynchronize(stream));

    // Capture once, outside NCCL, so every submission replays the same work.
    CUDACHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    cublasStatus_t captured = gemm();
    cudaError_t ended = cudaStreamEndCapture(stream, &graph);
    CUBLASCHECK(captured);
    CUDACHECK(ended);
    CUDACHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (auto& event : done)
      CUDACHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventBlockingSync));

    char host[256], pci[32];
    int version, driver, runtime;
    getHostName(host, sizeof(host));
    CUDACHECK(cudaDeviceGetPCIBusId(pci, sizeof(pci), device));
    CUDACHECK(cudaDriverGetVersion(&driver));
    CUDACHECK(cudaRuntimeGetVersion(&runtime));
    CUBLASCHECK(cublasGetVersion(handle, &version));
    fprintf(stderr, "# congestion host=%s proc=%d thread=%d device=%d pci=%s driver_api=%d runtime=%d cublas=%d\n",
            host, proc, thread, device, pci, driver, runtime, version);

    // The benchmark can use global capture for -G correctness checks. From
    // here the worker only operates on its own preallocated stream and events.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    for (int slot = 0; slot < queueDepth; ++slot) TESTCHECK(enqueue(slot));
    CUDACHECK(cudaEventSynchronize(done[0]));
    return enqueue(0);
  }

  ~Workload() {
    if (stream) cudaStreamSynchronize(stream);
    for (auto event : done) if (event) cudaEventDestroy(event);
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    if (handle) cublasDestroy(handle);
    if (workspace) cudaFree(workspace);
    if (data) cudaFree(data);
    if (stream) cudaStreamDestroy(stream);
  }
};

struct Worker {
  std::atomic<bool> stop{false};
  std::atomic<testResult_t> status{testSuccess};
  std::atomic<unsigned long long> completed{0}, drains{0};
  unsigned long long warmupStart = 0, sweepStart = 0, drainsStart = 0;
  unsigned long long sweepGemms = 0, sweepDrains = 0;
  std::promise<testResult_t> ready;
  std::thread feeder;

  testResult_t feed(Workload& work) {
    // Slot 0 has just been refilled. Block on the oldest completion while
    // the other GEMMs run. No host sleeps or period-by-period calibration.
    for (int slot = 1; !stop.load(); slot = (slot + 1) % queueDepth) {
      CUDACHECK(cudaEventSynchronize(work.done[slot]));
      if (stop.load()) break;
      cudaError_t tail = cudaEventQuery(work.done[(slot + queueDepth - 1) % queueDepth]);
      if (tail == cudaSuccess) ++drains;
      else if (tail != cudaErrorNotReady) CUDACHECK(tail);
      TESTCHECK(work.enqueue(slot));
      ++completed;
    }
    CUDACHECK(cudaStreamSynchronize(work.stream));
    return testSuccess;
  }

  void start(int device, int proc, int thread) {
    feeder = std::thread([this, device, proc, thread] {
      Workload work{device};
      status = work.prepare(proc, thread);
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

// All ranks enter the stock test together and keep feeding until the last
// one finishes. Take every snapshot before doing any potentially slow I/O.
testResult_t runSweep(threadArgs* args, threadFunc_t run, std::vector<Worker>& workers, unsigned warmupMs) {
  for (auto& w : workers) w.warmupStart = w.completed.load();
  auto begin = Clock::now();
  std::this_thread::sleep_for(std::chrono::milliseconds(warmupMs));
  testResult_t result = testSuccess;
  for (auto& w : workers) result = std::max(result, w.status.load());
  result = (testResult_t)testGlobalMax(args, result);
  if (result != testSuccess) return result;

  for (auto& w : workers) {
    w.sweepStart = w.completed.load();
    w.drainsStart = w.drains.load();
  }
  auto start = Clock::now();
  result = run(args);
  auto end = Clock::now();
  for (auto& w : workers) {
    w.sweepGemms = w.completed.load() - w.sweepStart;
    w.sweepDrains = w.drains.load() - w.drainsStart;
  }
  result = (testResult_t)testGlobalMax(args, result);
  for (size_t i = 0; i < workers.size(); ++i) {
    const auto& w = workers[i];
    fprintf(stderr, "# congestion proc=%d thread=%d device=%d warmup_gemms=%llu warmup_s=%.6f "
            "sweep_gemms=%llu sweep_s=%.6f sweep_queue_drains=%llu\n",
            args->proc, args->thread, args->gpus[i], w.sweepStart - w.warmupStart,
            std::chrono::duration<double>(start - begin).count(), w.sweepGemms,
            std::chrono::duration<double>(end - start).count(), w.sweepDrains);
  }
  return result;
}
} // namespace

testResult_t runCongested(threadArgs* args, threadFunc_t run) {
  Config config;
  if (testGlobalMax(args, !readConfig(config))) return testInvalidUsage;
  // Pack the two settings into one value for the rank agreement check.
  long long setting = (static_cast<long long>(config.warmupMs) << 1) | config.enabled;
  long long maximum = testGlobalMax(args, setting);
  if (testGlobalMax(args, setting != maximum)) {
    fprintf(stderr, "Congestion settings differ across ranks\n");
    return testInvalidUsage;
  }
  if (is_main_proc && args->thread == 0) {
    if (config.enabled) {
      fprintf(stderr, "# congestion recipe=cublas-v1 preset=high size=%d input=fp16:0.125 output=fp16 "
              "compute=fp32 algo=default workspace_bytes=%zu queue_depth=%d priming_gemms=%d warmup_ms=%u\n",
              matrixSize, workspaceBytes, queueDepth, warmupGemms, config.warmupMs);
    } else {
      fprintf(stderr, "# congestion recipe=cublas-v1 preset=none warmup_ms=%u\n", config.warmupMs);
    }
  }

  // Use only the devices owned by this nccl-tests thread, including under MPI.
  std::vector<Worker> workers;
  testResult_t result = testSuccess;
  try {
    if (config.enabled) {
      workers = std::vector<Worker>(args->nGpus);
      for (int i = 0; i < args->nGpus; ++i)
        workers[i].start(args->gpus[i], args->proc, args->thread);
      for (auto& worker : workers)
        result = std::max(result, worker.ready.get_future().get());
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "Could not start congestion worker: %s\n", e.what());
    result = testInternalError;
  }

  // Never start a collective if any participant failed to establish load.
  result = (testResult_t)testGlobalMax(args, result);
  if (result == testSuccess) result = runSweep(args, run, workers, config.warmupMs);
  for (auto& w : workers) w.stop = true;
  for (auto& w : workers) {
    if (w.feeder.joinable()) w.feeder.join();
    result = std::max(result, w.status.load());
  }
  return (testResult_t)testGlobalMax(args, result);
}
