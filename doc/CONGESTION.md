# Measuring NCCL under compute pressure

Each `*_congested_perf` executable runs a compute worker per assigned GPU in the same process and CUDA context as the benchmark. The usual NCCL arguments, stdout table, data validation and device selection apply. Worker diagnostics go to stderr. Stock `*_perf` executables have no worker or added cuBLAS dependency.

## Quick start on four A100s

Build with CUDA 11 or later, cuBLAS development files and NCCL. Set `NCCL_HOME` to the NCCL installation or build directory. The architecture flag below selects A100 for a faster build. Omit it for a multi-architecture build.

```bash
export CUDA_HOME=/usr/local/cuda
export NCCL_HOME="$PWD/../nccl/build"
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
make -j4 NVCC_GENCODE="-gencode=arch=compute_80,code=sm_80"

NCCL_TESTS_CONGESTION_MODE=contention NCCL_TESTS_CONGESTION=75 \
  ./build/all_reduce_congested_perf -g 4 -b 8 -e 1G -f 2 -w 5 -n 50 -c 1 \
  >all_reduce-75.out 2>all_reduce-75.log
```

The standard runners are `all_reduce`, `all_gather`, `broadcast`, `reduce_scatter`, `reduce`, `alltoall`, `alltoallv`, `scatter`, `gather`, `sendrecv` and `hypercube`. Append `_congested_perf` to each name. Both Make and CMake build these variants. A Make `NAME_SUFFIX` follows `_perf` as usual.

When their stock targets are enabled, the MPI-only `comm_ops_congested_perf` and all eight GIN runners under `build/device_api/gin/{latency,throughput}/` also support the same pressure settings. These standalone harnesses report pressure for the whole sweep. Communicator tests start the load after CUDA and MPI initialization and buffer allocation. GIN starts it after device communicator setup, including on the passive peer. Their usual rank and NCCL requirements still apply.

For MPI, export identical settings on every rank. Each process loads its assigned GPUs. For example, with an MPI build and four ranks on one host, use

```bash
export NCCL_TESTS_CONGESTION=75
mpirun -np 4 ./build/reduce_scatter_congested_perf -g 1 -b 8M -e 128M -f 2 -w 5 -n 50 -c 1
```

## Choosing a load

The worker supports two ways to vary compute pressure. Keep the same mode for every level of an experiment, including the control. Direct launches default to `spatial` for compatibility with prior experiments. The checker's default exploratory profile explicitly requests `contention`. The two scales differ.

### Contention mode for stronger scheduling interference

Set `NCCL_TESTS_CONGESTION_MODE=contention` or pass `--mode contention` to the checker. Each numeric level 1–100 runs a grid with eight blocks per SM in total, 1024 threads per block and one kernel per graph. At fixed grid size each warp runs `8 + level` rounds of four matrix multiply-accumulates. Level 0 disables the worker. The `cublas` and `high` settings still run the original GEMM.

On a 108-SM A100 this gives 864 blocks. The intent is to keep more blocks waiting for SM resources and vary the duration of a continuously queued unit of work. The kernel does real arithmetic without sleeps or dependencies on the NCCL stream. It terminates after a fixed instruction count.

| Level | Work per kernel on 108 SMs | Estimated kernel duration at 274 TFLOP/s |
|---|---:|---:|
| 25 | 29.90 GFLOP | 109 µs |
| 50 | 52.55 GFLOP | 192 µs |
| 75 | 75.20 GFLOP | 274 µs |
| 100 | 97.84 GFLOP | 357 µs |

These arithmetic estimates exclude dispatch and concurrent traffic. They describe the compute kernel alone. The level controls work per launch. Even low positive levels can saturate the Tensor Cores. Neither achieved TFLOP/s nor NCCL latency is guaranteed to increase with level. Use the measured response at the message sizes of interest and report any inversions.

### Spatial mode for varying concurrent blocks

Set `NCCL_TESTS_CONGESTION_MODE=spatial` or pass `--mode spatial` to reproduce the original `tensor-v1` grid.

| `NCCL_TESTS_CONGESTION` | Work per GPU | Blocks per kernel on a 108-SM GPU |
|---|---|---:|
| `0` or `none` | Idle control with the same warm-up wait | 0 |
| `1` | Smallest tensor grid | 1 |
| `25` | Quarter grid | 27 |
| `50` | Half grid | 54 |
| `75` | Three-quarter grid | 81 |
| `100` (default) | Full grid | 108 |
| `cublas` or `high` | Original 8192 × 8192 FP16 GEMM | Library selected |

Every integer from 1 through 100 is supported. The grid has `max(1, round(SM_count * level / 100))` blocks with half ties rounded up. Some levels coincide on smaller GPUs. CUDA schedules the blocks. A level specifies grid size and does not guarantee SM placement, a utilization percentage, a particular TFLOP/s rate or a proportional NCCL slowdown. Compare achieved rates at the same message size and buffer mode.

At high grid widths a few delayed blocks can extend the whole kernel. Check achieved throughput at each size when matching a previous experiment. Choose the closest measured compute rate in a pilot, then keep the level fixed in independent runs. The large GEMM also reads and writes much more memory, so matching arithmetic throughput alone cannot reproduce every type of interference.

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

For a short pilot on the four primary collectives, run

```bash
python3 tools/check_congestion.py --profile explore --mode contention --gpus 4 \
  --benchmarks all_reduce all_gather reduce_scatter reduce \
  --levels 0 50 75 100 --min-bytes 2K --max-bytes 1G --iters 50 --runs 5
```

Start with `--benchmarks all_reduce` for a faster comparison. Omit `--benchmarks` to cover all 11 standard runners. The checker uses one host thread and a new process for each launch. Within a round it shuffles levels using the saved seed. The checker supports 5, 10, 20 or 30 independent launches per level.

| Setting | Default `--profile explore` | `--profile strict` |
|---|---|---|
| Workload unless overridden | contention | spatial |
| Default measured iterations per case | 50 | 50 |
| Default NCCL warm-ups per case | 5 | 25 |
| Default independent launches | 5 | 10 |
| Compute throughput CV per GPU and latency CV | Both < 5% | ≤ 1% compute, ≤ 2% latency |
| Relative 95% CI half-width | Reported | ≤ 5% |

Exploration caps measured iterations per size and buffer mode at 50 including NCCL graph replays. The separate `--warmup-iters` and correctness check are untimed. No graph replay is enabled by default. Use `--profile strict` for longer experiments. Both modes use sample standard deviation divided by the mean. The two-sided Student interval half-width in percent is `t(0.975, runs - 1) * CV_percent / sqrt(runs)`. Interpret it under independent, approximately normal launch means. A five-launch pilot is a screen. Recheck promising configurations with more independent launches. The checker never trims outliers or repeats runs until they pass.

The results directory contains raw stdout, worker logs and settings. After every successful launch the checker appends values to `measurements.csv` and any warnings to `quality.csv`. After the full experiment, `summary.csv` contains per-series CVs and `scaling.csv` compares mean latency by size and buffer mode. A negative `change_pct` means the next numeric level ran faster. `ratio_to_idle` requires a level-0 control. Inspect the coverage and CV before interpreting differences. The checker does not require monotone means.

* A drain recorded only at sweep level produces a warning. A timed drain marks the case `INVALID` for all participating GPUs. Raw values are retained.
* A compute window with fewer than ten whole batches or duration outside 90–110% of the timed interval is marked `SHORT`. The checker still reports the latency CV. Compute rates for the case remain unverified. In particular, short spatial or legacy GEMM cases may provide too few batches even when the worker is healthy. A missing rate is blank.
* Exit 0 means the checked series passed or a smoke test completed. Smoke mode skips the coverage and CV checks. Exit 1 indicates an invalid, short or failed series. Exit 2 indicates a failed launch, invalid configuration, missing or inconsistent telemetry, a mapping change or stalled sweep.

## Diagnosing queue drains

Inspect `grep 'observed_drains=' build/congestion-check-*/*.log` for the phase, window number and longest host interval between refills associated with a detected drain. The window number matches the case number in the common harness. Phase boundaries are host observations. A GPU may have finished earlier. The reported gap includes time spent waiting for a GPU event and submitting work, so it cannot establish GPU idle time.

If drains cluster in the first NCCL warm-up, compare a separate pilot with `NCCL_RUNTIME_CONNECT=0` on NCCL builds that support it. This moves some connection setup to communicator initialization before the common harness starts the workers. Keep the setting consistent across compared trials. For scattered long gaps, check CPU oversubscription and the job's CPU binding. Allow CPU time for one feeder per GPU in addition to the test and NCCL progress threads.

## Reading the logs

For the common harness, match `case`, `proc` and `thread` on stderr. The case record gives requested and actual byte counts, buffer mode, type, operation, root and full-precision benchmark latency. The GPU records give the batch count, GPU elapsed milliseconds, TFLOP/s and observed queue drains. Timing snapshots bracket the measured loop or graph replay and exclude validation. The feeder processes events asynchronously. The benchmark thread takes snapshots and logs outside its timer. The `sweep_*` records include warm-ups of individual cases, validation and gaps between cases.

Rates use the sum of elapsed CUDA event intervals between consecutive background graph completions. A case excludes the first observed interval at its start and incomplete work at the end. Host scheduling can shift the observed boundaries. Zero samples indicate a short window or stalled progress. A drain means the last queued event had already completed at a refill check. Zero drains cannot prove gap-free execution or exact overlap. Check a separate GPU trace for that question.

Keep the allocation, GPU order, clock and power policy, software versions and NCCL tuning fixed. Leave CPU cores available for feeder threads and NCCL progress. Record any thermal or power throttling. Examine achieved compute pressure and NCCL latency separately. A configuration can have stable compute throughput and variable communication time.
