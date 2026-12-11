# All-reduce with in-rank GPU congestion

`all_reduce_congested_perf` measures the stock nccl-tests all-reduce while finite kernels run on private nonblocking streams on each participating GPU. It uses the application's existing CUDA context, rank mapping, NCCL tuning and clock/power policy. It works with one GPU per MPI rank or several GPUs per process. MPS is optional. The ordinary `all_reduce_perf` executable is the stock control.

## Run a baseline and a loaded case

Build with the usual nccl-tests Make or CMake configuration and CUDA 11 or newer. The CMake target is `all_reduce_congested_perf`. To build just the new executable with Make from the nccl-tests directory, with your site's `CUDA_HOME` and `NCCL_HOME` in the environment, run:

```sh
make -C src -j4 BUILDDIR="$PWD/build" "$PWD/build/all_reduce_congested_perf"
```

These two commands use the same binary and two GPUs on one host. Both perform correctness checks. Keep stdout, stderr and the exit status for each attempt.

```sh
NCCL_TESTS_CONGESTION=none ./build/all_reduce_congested_perf -g 2 -b 8K -e 128M -f 2 -w 20 -n 100 -c 1 >none.out 2>none.log
NCCL_TESTS_CONGESTION=medium ./build/all_reduce_congested_perf -g 2 -b 8K -e 128M -f 2 -w 20 -n 100 -c 1 >medium.out 2>medium.log
```

For MPI, build with `MPI=1`, use the application's launcher and pass the same congestion variables to every rank. For example, with Open MPI:

```sh
NCCL_TESTS_CONGESTION=high NCCL_TESTS_CONGESTION_MATH=tensor \
  mpirun -np 4 -x NCCL_TESTS_CONGESTION -x NCCL_TESTS_CONGESTION_MATH \
  ./build/all_reduce_congested_perf -g 1 -b 1M -e 128M -f 2 -w 20 -n 100 -c 1
```

## Configure the load

The table gives the complete environment variable suffixes. Prefix each with `NCCL_TESTS_CONGESTION_`, except for the preset selector `NCCL_TESTS_CONGESTION` itself. Integer values are decimal.

| Setting | Default | Meaning |
| --- | --- | --- |
| `NCCL_TESTS_CONGESTION` | `medium` | `none` starts zero lanes. `low`, `medium` and `high` submit 4, 16 and 48 blocks **per active lane**, respectively. |
| `COMPUTE_BLOCKS`, `MEMORY_BLOCKS` | From preset | Set either grid independently, from 0 to 65535. Zero disables that class. Use `none` to disable both. |
| `MATH` | `fp32` | `fp32` runs fused multiply-adds. `tensor` uses BF16 WMMA with FP32 accumulators and requires an SM80+ device image. |
| `THREADS` | 128 | Threads per block for each lane, a multiple of 32 from 32 to 512. |
| `ITERS` | 256 | FMA steps per thread or matrix operations per warp per compute kernel, from 1 to 65536. |
| `MEMORY_MIB` | 48 | Total memory-lane budget per GPU in MiB, from 1 to 16384, shared among the triad's three arrays. The implementation rounds down to equal array lengths. |
| `SEED` | 1234 | Unsigned 32-bit seed for deterministic finite input values. Each run uses the same inputs on every GPU. |
| `WARMUP_MS` | 2000 | Common interval before nccl-tests starts, from 0 to 600000 ms. Loaded runs begin it after every active lane has completed a batch. The baseline observes the same interval. |

`none` ignores all workload overrides and honors `WARMUP_MS`. For memory-only congestion set `MEMORY_BLOCKS` to a positive value and `COMPUTE_BLOCKS=0` using their full variable names. To study HBM contention, pick an aggregate working set comfortably larger than the GPU's L2 cache and check achieved activity during a separate profiling run. A small working set also allows cache contention studies.

Each active class owns a feeder, a stream, an executable CUDA graph and writable buffers. A graph replays eight finite kernels of one class. The feeder queues four batches and blocks on CUDA events for refill. There are no per-collective launches on the benchmark thread or dependencies between the load and NCCL streams. The load spans message sizes, warm-ups, in-place and out-of-place tests, and correctness passes. Allocations, seeding, graph creation and final draining happen outside the measured all-reduce sweep.

## Repeat a measurement

The presets specify offered work. Calibrate their achieved activity on the target GPU before interpreting them as utilization levels. The seed reproduces the inputs. Scheduling, application clocks, heat and fabric traffic can still change timing.

1. Use the same binary, software stack, node allocation, GPU layout and command in every condition. Save the binary SHA-256, command, effective site settings, benchmark stdout and congestion stderr. Record GPU temperature, power and clocks during the study if available.
2. Prespecify warm-up, message sizes and datatype. Run a fresh process for each condition. Balance condition order across repeated blocks to reduce thermal carryover. For an example schedule, assign A–D to the four conditions using a saved random seed and randomize the order of the four rows `ABDC`, `BCAD`, `CDBA` and `DACB`. Compare each loaded run with its same-block baseline.
3. Use only successful attempts in bandwidth estimates and report failures. Stderr records the resolved recipe, GPU IDs, resource footprint and completed batches per lane during the solo warm-up and benchmark window. Divide each batch count by its window duration to compare achieved rates. The sweep window includes time between collectives. Use a separate GPU trace to measure overlap or per-class gaps on a microsecond timescale.
4. Report absolute latency and bandwidth alongside paired bandwidth loss, `100 × (1 − loaded / baseline)`, for the same size and buffer mode. One GPU is enough for a functional check. Use two or more ranks for bandwidth comparisons because the stock all-reduce bus-bandwidth factor is zero at one rank.
