# Measuring NCCL under compute pressure

Each `*_congested_perf` executable runs a compute worker per assigned GPU in the same process and CUDA context as the benchmark. The usual NCCL arguments, stdout table, data validation and device selection apply. Worker diagnostics go to stderr. Stock `*_perf` executables have no worker or added cuBLAS dependency.

## Quick start on four A100s

Build with CUDA 11 or later, cuBLAS development files and NCCL. Set `NCCL_HOME` to the NCCL installation or build directory. The architecture flag below selects A100 for a faster build. Omit it for a multi-architecture build.

```bash
export CUDA_HOME=/usr/local/cuda
export NCCL_HOME="$PWD/../nccl/build"
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
make -j4 NVCC_GENCODE="-gencode=arch=compute_80,code=sm_80"

NCCL_TESTS_CONGESTION=75 NCCL_TESTS_CONGESTION_WARMUP_MS=5000 \
  ./build/all_reduce_congested_perf -g 4 -b 8 -e 1G -f 2 -w 25 -n 100 -c 1 \
  >all_reduce-75.out 2>all_reduce-75.log
```

The standard runners are `all_reduce`, `all_gather`, `broadcast`, `reduce_scatter`, `reduce`, `alltoall`, `alltoallv`, `scatter`, `gather`, `sendrecv` and `hypercube`. Append `_congested_perf` to each name. Both Make and CMake build these variants. A Make `NAME_SUFFIX` follows `_perf` as usual.

When their stock targets are enabled, the MPI-only `comm_ops_congested_perf` and all eight GIN runners under `build/device_api/gin/{latency,throughput}/` also support the same pressure settings. These standalone harnesses report pressure for the whole sweep. Communicator tests start the load after CUDA and MPI initialization and buffer allocation. GIN starts it after device communicator setup, including on the passive peer. Their usual rank and NCCL requirements still apply.

For MPI, export identical settings on every rank. Each process loads its assigned GPUs. For example, with an MPI build and four ranks on one host, use

```bash
export NCCL_TESTS_CONGESTION=75
mpirun -np 4 ./build/reduce_scatter_congested_perf -g 1 -b 8M -e 128M -f 2 -w 25 -n 200 -c 1
```

## Choosing a load

| `NCCL_TESTS_CONGESTION` | Work per GPU | Blocks per kernel on a 108-SM GPU |
|---|---|---:|
| `0` or `none` | Idle control with the same warm-up wait | 0 |
| `1` | Smallest tensor grid | 1 |
| `25` | Quarter grid | 27 |
| `50` | Half grid | 54 |
| `75` | Three-quarter grid | 81 |
| `100` (new default) | Full grid | 108 |
| `cublas` or `high` | Original 8192 × 8192 FP16 GEMM | Library selected |

Every integer from 1 through 100 is supported. The grid has `max(1, round(SM_count * level / 100))` blocks with half ties rounded up. Some levels coincide on smaller GPUs. CUDA schedules the blocks. A level specifies grid size and does not guarantee SM placement, a utilization percentage, a particular TFLOP/s rate or a proportional NCCL slowdown. Compare achieved rates at the same message size and buffer mode.

Start at 75 for substantial load with some scheduling headroom. Compare 90 and 100 against `cublas` at the sizes of interest when matching a previous experiment. Choose the closest measured compute rate in a pilot, then keep the level fixed in independent runs. The large GEMM also reads and writes much more memory, so matching arithmetic throughput alone cannot reproduce every type of interference.

`NCCL_TESTS_CONGESTION_WARMUP_MS` sets the common warm-up wait from 0 to 600000 ms (default 2000). Use a longer warm-up if clocks or temperatures are still changing. The usual `-w` independently sets NCCL warm-up iterations per case.

## How the workload runs

* The `tensor-v1` kernel uses 256 threads per block, eight warps and four independent FP32 accumulators per warp. Each warp performs 256 rounds of four FP16 16 × 16 × 16 matrix multiply-accumulates. Operands come from registers and a shared read-only 1 KiB set of tiles. The kernel writes a checksum per warp. It requires a device image built for SM 70 or newer.
* The block performs 67,108,864 floating-point operations counting each multiply-add as two. Each graph replay runs eight consecutive bounded kernels. A worker keeps 32 graph replays queued on a nonblocking stream. It waits on the oldest completion while later replays execute and refills the slot before computing event timing. No host duty-cycle sleeps or per-collective launches set the pressure. Short finite kernels allow other work to make progress even when kernels cannot execute together.
* At 108 blocks each kernel contains 7.25 GFLOP. At a hypothetical 270 TFLOP/s this takes about 27 microseconds, compared with about 4.1 milliseconds for an 8192-cubed GEMM at that same rate. These are arithmetic estimates. They exclude dispatch, contention and clock changes.
* The legacy `cublas-v1` mode queues four one-GEMM graphs. It uses two untransposed FP16 matrices filled with 0.125, FP32 accumulation and FP16 output. Allow 384 MiB for matrices and 32 MiB for workspace per GPU, plus library overhead.
* Every worker must finish a replay before the coordinated warm-up. Workers run through NCCL warm-ups, timed cases, validation and rank synchronization. Worker errors propagate to the benchmark. The common harness reuses its pinned validation buffer and waits only on the data initialization stream during setup and verification.

## Checking run-to-run variability

First check functionality across all 11 standard runners. The Python tool uses the standard library and launches one process at a time with validation enabled. Use a power of two GPU count for `hypercube`.

```bash
python3 tools/check_congestion.py --gpus 4 --smoke --levels 0 25 50 75 100 cublas
```

For a pilot on the four primary collectives, start with longer windows for small messages. Each command creates its own results directory. The split below is a starting point for four A100s. Increase `--iters` if coverage is insufficient. A 256-byte lower bound avoids zero-length transfers from alignment in some collectives. For AllReduce alone, use `--benchmarks all_reduce --min-bytes 8` to include the smallest cases.

```bash
common=(--gpus 4 --benchmarks all_reduce all_gather reduce reduce_scatter
        --levels 0 50 75 100 --runs 10 --warmup-ms 5000)
python3 tools/check_congestion.py "${common[@]}" --min-bytes 256 --max-bytes 1M --iters 5000
python3 tools/check_congestion.py "${common[@]}" --min-bytes 2M --max-bytes 1G --iters 500
```

For small messages where CPU submission dominates, try a separate experiment using `--iters 100 --graphs 50` (NCCL graph capture and replay). Keep graph mode consistent within comparisons. The background workload always uses its own graph. The original GEMM needs much longer sampling windows, so compare it first with `--min-bytes 128M --max-bytes 1G --iters 200 --levels 75 90 100 cublas`.

Each run is a new process. The checker shuffles the levels within each round using a recorded seed and preserves stdout, stderr, settings and individual measurements. It accepts 10, 20 or 30 launches per level. Internal iterations in one launch contribute one latency observation per case. Omit `--benchmarks` to check all 11 standard tests. The automated checker targets the single-process, single-host-thread harness with one or more GPUs.

| Metric across independent launches | Target used by `summary.csv` |
|---|---:|
| Per-GPU compute TFLOP/s CV, each case and whole sweep | ≤ 1% |
| NCCL latency CV, each size and buffer mode | ≤ 2% |
| Relative half-width of a two-sided 95% confidence interval for the mean | ≤ 5% |

These are experimental targets. There is no hardware-independent guarantee. The checker uses sample standard deviation divided by the mean for CV. The Student interval half-width in percent is `t(0.975, runs - 1) * CV_percent / sqrt(runs)`. Interpret it under independent, approximately normal launch means. Inspect drifts, outliers or multiple modes before drawing conclusions. A CV above 5% warrants investigation. No outlier removal or automatic retries are performed.

The checker appends warnings and invalid observations to `quality.csv` after each launch. A sweep drain alone is a warning. A drain observed during timing (including the first boundary batch), or insufficient sampling, flags that size and buffer mode as `INVALID` for the affected benchmark and level. The checker continues the remaining launches. All GPUs participate in the same collective, so it retains the individual values for the whole case and leaves its aggregate statistics blank. A missing rate from zero complete batches is blank. The independent sweep statistics still include any gaps.

For each loaded GPU the checker requires ten or more complete batch intervals covering 90–110% of the timed duration. Increase `--iters` or `--graphs` if coverage is too short. Smoke mode skips this coverage test and the cross-run statistics.

* Exit 0 means every checked series passed or the smoke test completed. Sweep warnings alone allow exit 0.
* Exit 1 means at least one series missed a target or had an invalid observation. Inspect `quality.csv`, `summary.csv` and the raw logs.
* Exit 2 indicates a failed launch, invalid configuration, missing or inconsistent telemetry, a mapping change or stalled sweep. These failures stop the experiment.

## Diagnosing queue drains

Inspect `grep 'observed_drains=' build/congestion-check-*/*.log` for the phase, window number and longest host interval between refills associated with a detected drain. The window number matches the case number in the common harness. Phase boundaries are host observations. A GPU may have finished earlier. The reported gap includes time spent waiting for a GPU event and submitting work, so it cannot establish GPU idle time.

If drains cluster in the first NCCL warm-up, compare a separate pilot with `NCCL_RUNTIME_CONNECT=0` on NCCL builds that support it. This moves some connection setup to communicator initialization before the common harness starts the workers. Keep the setting consistent across compared trials. For scattered long gaps, check CPU oversubscription and the job's CPU binding. Allow CPU time for one feeder per GPU in addition to the test and NCCL progress threads.

## Reading the logs

For the common harness, match `case`, `proc` and `thread` on stderr. The case record gives requested and actual byte counts, buffer mode, type, operation, root and full-precision benchmark latency. The GPU records give the batch count, GPU elapsed milliseconds, TFLOP/s and observed queue drains. Timing snapshots bracket the measured loop or graph replay and exclude validation. The feeder processes events asynchronously. The benchmark thread takes snapshots and logs outside its timer. The `sweep_*` records include warm-ups of individual cases, validation and gaps between cases.

Rates use the sum of elapsed CUDA event intervals between consecutive background graph completions. A case excludes the first observed interval at its start and incomplete work at the end. Host scheduling can shift the observed boundaries. Zero samples indicate a short window or stalled progress. A drain means the last queued event had already completed at a refill check. Zero drains cannot prove gap-free execution or exact overlap. Check a separate GPU trace for that question.

Keep the allocation, GPU order, clock and power policy, software versions and NCCL tuning fixed. Leave CPU cores available for feeder threads and NCCL progress. Record any thermal or power throttling. Examine achieved compute pressure and NCCL latency separately. A configuration can have stable compute throughput and variable communication time.
