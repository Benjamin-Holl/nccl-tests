# Measuring NCCL under continuous cuBLAS load

Each congested executable starts one cuBLAS worker per GPU assigned to the benchmark. The worker shares the rank's process and CUDA context. Select devices with the usual nccl-tests options, including `-g`, `-t` and `CUDA_VISIBLE_DEVICES`. With MPI, each process loads only its own GPUs. No extra stress process or MPS service is required.

| Collective | Loaded by default | Stock control |
| --- | --- | --- |
| All-gather | `all_gather_congested_perf` | `all_gather_perf` |
| All-reduce | `all_reduce_congested_perf` | `all_reduce_perf` |
| Reduce | `reduce_congested_perf` | `reduce_perf` |
| Reduce-scatter | `reduce_scatter_congested_perf` | `reduce_scatter_perf` |

## Build and run

Use the usual Make or CMake build with CUDA 11 or later and cuBLAS development files. The executable names are also the CMake targets. To build just the four loaded tests from the nccl-tests directory with Make, set `CUDA_HOME` and `NCCL_HOME` for your installation and run the following in Bash.

```bash
make -C src -j4 BUILDDIR="$PWD/build" \
  "$PWD"/build/{all_gather,all_reduce,reduce,reduce_scatter}_congested_perf
```

On Linux, if NCCL and CUDA are outside the system library path, point the loader at the same libraries used for the build.

```bash
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

For a paired comparison on two GPUs, run the same binary twice. The stock timing, reporting, reduction operations, roots, in-place and out-of-place cases, and correctness checks apply in both runs.

```bash
args=(-g 2 -b 8K -e 128M -f 2 -w 20 -n 100 -c 1)
NCCL_TESTS_CONGESTION=none ./build/all_reduce_congested_perf "${args[@]}" >none.out 2>none.log
NCCL_TESTS_CONGESTION=high ./build/all_reduce_congested_perf "${args[@]}" >high.out 2>high.log
```

For MPI, build with `MPI=1` and export identical settings to all processes. For example, an Open MPI launch on four GPUs can use one GPU per process.

```bash
mpirun -np 4 ./build/reduce_scatter_congested_perf -g 1 -b 8K -e 128M -f 2 -w 20 -n 100 -c 1
```

## Load and synchronization

- `NCCL_TESTS_CONGESTION=high` is the default. It reproduces the matrix operation used by `cublas_stress --devices all --size 8192 --duty-cycle 100`. Each `cublasGemmEx` multiplies two untransposed 8192 × 8192 FP16 matrices filled with 0.125. The output is FP16 with FP32 accumulation, alpha 1, beta 0 and `CUBLAS_GEMM_DEFAULT`. Allow 384 MiB for the three matrices and 32 MiB for the private workspace per GPU, plus library overhead and NCCL test buffers.
- Each worker runs eight initial GEMMs, captures one GEMM in a CUDA graph and queues four replays on a private nonblocking stream. After the oldest event completes, the worker immediately refills that slot. This removes duty-cycle calibration and periodic sleeps. There is no per-collective compute launch or timed wait for the background stream.
- Once every GPU has completed a graph replay and refilled its queue, the workers continue through a common warm-up and the entire test sweep. This includes the NCCL warm-ups, every message size and validation. All ranks finish the sweep before stopping and draining workers. A worker error fails the run.
- `NCCL_TESTS_CONGESTION=none` starts zero workers. Both modes observe `NCCL_TESTS_CONGESTION_WARMUP_MS` (default 2000, integer from 0 to 600000) before the NCCL sweep. The usual `-w` controls NCCL warm-up iterations separately. The former synthetic all-reduce presets and kernel tuning variables do not configure this workload.

## Check repeatability

Run `python3 tools/check_congestion.py --gpus 2` to exercise all four binaries with validation enabled. The script reverses the order in the second pair, checks per-GPU progress and saves stdout and stderr under a fresh directory in `build/`. Use `--build-dir` to select another build. One GPU is sufficient for a functional check. Use multiple GPUs for communication comparisons.

Keep the command, binary, GPU mapping, CUDA, cuBLAS and NCCL versions, power and clock policy, and NCCL tuning consistent. Leave CPU time for the worker threads. Save the exit status and both output streams. Compare the same message sizes and buffer modes over repeated runs.

Stderr includes the load settings, device mapping and version information. For each device, compare `warmup_gemms / warmup_s` and `sweep_gemms / sweep_s` across trials. These are host-observed completion rates. The sweep includes validation and time between cases. A very short sweep can finish within a single GEMM.

`sweep_queue_drains` counts refills where even the newest queued GEMM had already completed. Nonzero counts indicate possible gaps in pressure. Zero cannot prove uninterrupted GPU execution. Scheduling, thermals and other traffic can still change overlap and timing. Use a separate GPU trace if you need to measure exact overlap.
