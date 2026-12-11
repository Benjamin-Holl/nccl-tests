/*************************************************************************
 * See LICENSE.txt for license information
 ************************************************************************/
#include <cuda_runtime.h>
#include "common.h"

static testResult_t congestedRunTest(threadArgs*, int, ncclDataType_t, const char*,
                                     ncclRedOp_t, const char*);
// Use the stock collective, including its device implementations and checks.
#define NCCL_TESTS_ALL_REDUCE_RUN_TEST congestedRunTest
#include "all_reduce.cu"

#include <cuda_bf16.h>
#include <mma.h>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <system_error>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int queueDepth = 4;
constexpr int kernelsPerBatch = 8;

struct Recipe {
  unsigned level = 2, computeBlocks = 16, memoryBlocks = 16, threads = 128;
  unsigned iterations = 256, memoryMiB = 48, seed = 1234, warmupMs = 2000;
  bool tensor = false;
};

bool readNumber(const char* key, unsigned min, unsigned max, unsigned& result) {
  const char* text = std::getenv(key);
  if (!text) return true;
  unsigned value = 0;
  for (const char* p = text; *p; ++p) {
    if (*p < '0' || *p > '9') break;
    unsigned digit = *p - '0';
    if (value > max / 10 || (value == max / 10 && digit > max % 10)) break;
    value = value * 10 + digit;
    if (p[1] == '\0' && value >= min) {
      result = value;
      return true;
    }
  }
  fprintf(stderr, "%s must be a decimal integer in [%u, %u], got '%s'\n", key, min, max, text);
  return false;
}

bool readRecipe(Recipe& r) {
  const char* preset = std::getenv("NCCL_TESTS_CONGESTION");
  const char* names[] = {"none", "low", "medium", "high"};
  const unsigned grids[] = {0, 4, 16, 48};
  if (preset) {
    for (r.level = 0; r.level < 4 && strcmp(preset, names[r.level]); ++r.level) {}
    if (r.level == 4) {
      fprintf(stderr, "NCCL_TESTS_CONGESTION must be none, low, medium or high\n");
      return false;
    }
  }
  r.computeBlocks = r.memoryBlocks = grids[r.level];
  if (!readNumber("NCCL_TESTS_CONGESTION_WARMUP_MS", 0, 600000, r.warmupMs)) return false;
  if (r.level == 0) return true;
  const char* math = std::getenv("NCCL_TESTS_CONGESTION_MATH");
  if (math && strcmp(math, "fp32") && strcmp(math, "tensor")) {
    fprintf(stderr, "NCCL_TESTS_CONGESTION_MATH must be fp32 or tensor\n");
    return false;
  }
  r.tensor = math && !strcmp(math, "tensor");
  if (!readNumber("NCCL_TESTS_CONGESTION_COMPUTE_BLOCKS", 0, 65535, r.computeBlocks) ||
      !readNumber("NCCL_TESTS_CONGESTION_MEMORY_BLOCKS", 0, 65535, r.memoryBlocks) ||
      !readNumber("NCCL_TESTS_CONGESTION_THREADS", 32, 512, r.threads) ||
      !readNumber("NCCL_TESTS_CONGESTION_ITERS", 1, 65536, r.iterations) ||
      !readNumber("NCCL_TESTS_CONGESTION_MEMORY_MIB", 1, 16384, r.memoryMiB) ||
      !readNumber("NCCL_TESTS_CONGESTION_SEED", 0, std::numeric_limits<unsigned>::max(), r.seed)) return false;
  if (r.threads % 32 || (!r.computeBlocks && !r.memoryBlocks)) {
    fprintf(stderr, "Use a multiple of 32 threads and at least one active lane, or select none.\n");
    return false;
  }
  return true;
}

__device__ float sample(unsigned index, unsigned seed) {
  unsigned x = index ^ seed;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return ((x >> 8) + 1u) * (1.0f / 16777216.0f);
}

__global__ void initTriad(float* data, size_t count, unsigned seed) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    data[i] = sample(i, seed);
    data[count + i] = sample(i, seed + 1u);
  }
}

__global__ void triad(float* data, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    data[2 * count + i] = fmaf(0.75f, data[i], data[count + i]);
}

__global__ void fp32Compute(float* sink, unsigned iterations, unsigned seed) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = sample(i, seed);
  const float y = x * 0.0001f;
  for (unsigned j = 0; j < iterations; ++j) x = fmaf(x, 0.9999f, y + 0.00001f);
  sink[i] = x;
}

// Check the selected device image as well as the GPU. Older PTX JITed on a
// newer GPU still contains the code compiled for the older virtual ISA.
__device__ __constant__ int tensorImageSupported =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  1;
#else
  0;
#endif

__global__ void tensorCompute(float* sink, unsigned iterations, unsigned seed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(a, __float2bfloat16(sample(i, seed)));
  wmma::fill_fragment(b, __float2bfloat16(sample(i, seed + 1u)));
  wmma::fill_fragment(c, 0.f);
  for (unsigned j = 0; j < iterations; ++j) wmma::mma_sync(c, a, b, c);
  sink[i] = c.x[0];
#endif
}

struct Lane {
  Lane(int dev, bool mem, const Recipe& r) : device(dev), memory(mem), recipe(r) {}
  const int device;
  const bool memory;
  const Recipe& recipe;
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaEvent_t done[queueDepth] = {};
  float* data = nullptr;
  std::atomic<bool> stop{false};
  std::atomic<unsigned long long> batches{0};
  unsigned long long warmupStart = 0, before = 0;
  std::promise<testResult_t> ready;
  std::thread feeder;
  testResult_t status = testSuccess;

  const char* name() const { return memory ? "triad" : (recipe.tensor ? "tensor" : "fp32"); }

  testResult_t prepare(int proc, int thread) {
    CUDACHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CUDACHECK(cudaGetDeviceProperties(&prop, device));
    unsigned blocks = memory ? recipe.memoryBlocks : recipe.computeBlocks;
    unsigned iterations = recipe.iterations, seed = recipe.seed;
    size_t count = (size_t(recipe.memoryMiB) << 20) / (3 * sizeof(float));
    size_t bytes = memory ? 3 * count * sizeof(float) : size_t(blocks) * recipe.threads * sizeof(float);
    if (!memory && recipe.tensor) {
      int supported;
      CUDACHECK(cudaMemcpyFromSymbol(&supported, tensorImageSupported, sizeof(supported)));
      if (!supported) {
        fprintf(stderr, "BF16 tensor congestion requires a CUDA device image built for SM80 or newer.\n");
        return testInvalidUsage;
      }
    }
    CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDACHECK(cudaMalloc(&data, bytes));
    if (memory) {
      initTriad<<<blocks, recipe.threads, 0, stream>>>(data, count, seed);
      CUDACHECK(cudaGetLastError());
      CUDACHECK(cudaStreamSynchronize(stream));
    }
    void* computeArgs[] = {&data, &iterations, &seed};
    void* memoryArgs[] = {&data, &count};
    cudaKernelNodeParams params = {};
    params.func = memory ? (void*)triad : (recipe.tensor ? (void*)tensorCompute : (void*)fp32Compute);
    params.gridDim = dim3(blocks);
    params.blockDim = dim3(recipe.threads);
    params.kernelParams = memory ? memoryArgs : computeArgs;
    CUDACHECK(cudaGraphCreate(&graph, 0));
    cudaGraphNode_t previous = nullptr;
    for (int i = 0; i < kernelsPerBatch; ++i) {
      cudaGraphNode_t node;
      CUDACHECK(cudaGraphAddKernelNode(&node, graph, previous ? &previous : nullptr, previous ? 1 : 0, &params));
      previous = node;
    }
    CUDACHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (auto& event : done)
      CUDACHECK(cudaEventCreateWithFlags(&event, cudaEventBlockingSync | cudaEventDisableTiming));

    cudaFuncAttributes attr;
    CUDACHECK(cudaFuncGetAttributes(&attr, params.func));
    int maxResident;
    CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxResident, params.func, recipe.threads, 0));
    char host[256], pci[32];
    getHostName(host, sizeof(host));
    CUDACHECK(cudaDeviceGetPCIBusId(pci, sizeof(pci), device));
    char uuid[33];
    for (size_t i = 0; i < 16; ++i)
      snprintf(uuid + 2 * i, 3, "%02x", static_cast<unsigned char>(prop.uuid.bytes[i]));
    int driver, runtime;
    CUDACHECK(cudaDriverGetVersion(&driver));
    CUDACHECK(cudaRuntimeGetVersion(&runtime));
    fprintf(stderr, "# congestion host=%s proc=%d thread=%d device=%d pci=%s uuid=%s gpu=\"%s\" sm=%d.%d "
            "sm_count=%d cuda_driver_api=%d cuda_runtime=%d "
            "lane=%s blocks=%u threads=%u regs_per_thread=%d static_smem=%zu max_solo_blocks_per_sm=%d bytes=%zu\n",
            host, proc, thread, device, pci, uuid, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            driver, runtime, name(), blocks, recipe.threads,
            attr.numRegs, attr.sharedSizeBytes, maxResident, bytes);
    return testSuccess;
  }

  testResult_t feed() {
    CUDACHECK(cudaSetDevice(device));
    // The nccl-tests correctness pass may capture a different stream in global
    // mode. This feeder touches only its own preallocated stream and events.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    for (auto& event : done) {
      CUDACHECK(cudaGraphLaunch(executable, stream));
      CUDACHECK(cudaEventRecord(event, stream));
    }
    int slot = 0;
    while (!stop.load()) {
      CUDACHECK(cudaEventSynchronize(done[slot]));
      CUDACHECK(cudaGraphLaunch(executable, stream));
      CUDACHECK(cudaEventRecord(done[slot], stream));
      if (++batches == 1) ready.set_value(testSuccess);
      slot = (slot + 1) % queueDepth;
    }
    CUDACHECK(cudaStreamSynchronize(stream));
    return testSuccess;
  }

  void start() {
    feeder = std::thread([this] {
      status = feed();
      if (batches.load() == 0) ready.set_value(status);
    });
  }

  ~Lane() {
    stop = true;
    if (feeder.joinable()) feeder.join();
    if (cudaSetDevice(device) != cudaSuccess) return;
    if (stream) cudaStreamSynchronize(stream);
    for (auto event : done) if (event) cudaEventDestroy(event);
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    if (data) cudaFree(data);
    if (stream) cudaStreamDestroy(stream);
  }
};
} // namespace

static testResult_t congestedRunTest(threadArgs* args, int root, ncclDataType_t type,
                                     const char* typeName, ncclRedOp_t op, const char* opName) {
  Recipe r;
  if (testGlobalMax(args, !readRecipe(r))) return testInvalidUsage;
  unsigned fields[] = {r.level, r.computeBlocks, r.memoryBlocks, r.threads, r.iterations,
                       r.memoryMiB, r.seed, r.warmupMs, unsigned(r.tensor)};
  bool mismatch = false;
  for (unsigned field : fields) {
    if (testGlobalMax(args, field) != field) mismatch = true;
  }
  if (testGlobalMax(args, mismatch)) {
    fprintf(stderr, "Congestion recipes differ across benchmark ranks. Export the same settings to every rank.\n");
    return testInvalidUsage;
  }
  if (is_main_proc && args->thread == 0) {
    const char* levels[] = {"none", "low", "medium", "high"};
    fprintf(stderr, "# congestion recipe=v1 preset=%s math=%s compute_blocks=%u memory_blocks=%u "
            "threads=%u iters=%u memory_mib=%u seed=%u warmup_ms=%u kernels_per_batch=%d queue_depth=%d\n",
            levels[r.level], r.tensor ? "tensor" : "fp32", r.computeBlocks, r.memoryBlocks, r.threads,
            r.iterations, r.memoryMiB, r.seed, r.warmupMs, kernelsPerBatch, queueDepth);
  }
  std::vector<std::unique_ptr<Lane>> lanes;
  testResult_t result = testSuccess;
  for (int i = 0; i < args->nGpus && result == testSuccess; ++i) {
    for (bool memory : {false, true}) {
      if ((memory ? r.memoryBlocks : r.computeBlocks) == 0) continue;
      lanes.emplace_back(new Lane(args->gpus[i], memory, r));
      result = lanes.back()->prepare(args->proc, args->thread);
      if (result != testSuccess) break;
    }
  }
  if (result == testSuccess) {
    try {
      for (auto& lane : lanes) lane->start();
      for (auto& lane : lanes) {
        testResult_t state = lane->ready.get_future().get();
        if (state != testSuccess) result = state;
      }
    } catch (const std::system_error& error) {
      fprintf(stderr, "Could not start congestion feeder: %s\n", error.what());
      result = testInternalError;
    }
  }
  if (cudaSetDevice(args->gpus[0]) != cudaSuccess) result = testCudaError;
  result = (testResult_t)testGlobalMax(args, result);
  if (result == testSuccess) {
    for (auto& lane : lanes) lane->warmupStart = lane->batches.load();
    auto warmupStart = Clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(r.warmupMs));
    Barrier(args);
    for (auto& lane : lanes) lane->before = lane->batches.load();
    auto start = Clock::now();
    double warmupSeconds = std::chrono::duration<double>(start - warmupStart).count();
    result = AllReduceRunTest(args, root, type, typeName, op, opName);
    double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    for (auto& lane : lanes) {
      auto completed = lane->batches.load() - lane->before;
      fprintf(stderr, "# congestion proc=%d thread=%d device=%d lane=%s warmup_batches=%llu warmup_s=%.6f "
              "sweep_batches=%llu sweep_s=%.6f\n", args->proc, args->thread, lane->device, lane->name(),
              lane->before - lane->warmupStart, warmupSeconds, completed, seconds);
    }
    // Keep every GPU loaded until the last rank has left the stock benchmark.
    result = (testResult_t)testGlobalMax(args, result);
  }
  for (auto& lane : lanes) lane->stop = true;
  for (auto& lane : lanes) {
    if (lane->feeder.joinable()) lane->feeder.join();
    if (lane->status != testSuccess) result = lane->status;
  }
  return (testResult_t)testGlobalMax(args, result);
}
