"""Measure repeatability over independent single-process nccl-tests launches."""

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile

BENCHMARKS = ("all_reduce", "all_gather", "broadcast", "reduce_scatter", "reduce",
              "alltoall", "alltoallv", "scatter", "gather", "sendrecv", "hypercube")
# Two-sided 95% Student critical values, indexed by launches (df = n - 1).
T95 = {5: 2.776445, 10: 2.262157, 20: 2.093024, 30: 2.045230}


def size(text):
    match = re.fullmatch(r"([1-9][0-9]*)([KMG]?)", text.upper())
    if not match:
        raise argparse.ArgumentTypeError("use a positive byte count, optionally with K, M or G")
    return int(match[1]) * 1024 ** ("", "K", "M", "G").index(match[2])


def unique(records, field):
    index = {int(r[field]): r for r in records}
    if len(index) != len(records):
        raise ValueError(f"duplicate {field} record")
    return index


def parse_log(text, level, gpus, sizes, iterations, smoke=False, workload="spatial"):
    """Require one unambiguous record for every requested case and GPU."""
    records = [dict(token.split("=", 1) for token in line.split()[2:])
               for line in text.splitlines() if line.startswith("# congestion ")]
    recipe, = [r for r in records if "recipe" in r]
    tensor_recipe = "contention-v1" if workload == "contention" else "tensor-v1"
    if level == "cublas":
        if recipe["recipe"] != "cublas-v1":
            raise ValueError("wrong cuBLAS recipe")
    elif recipe["recipe"] != tensor_recipe or int(recipe["level"]) != int(level):
        raise ValueError("wrong tensor pressure level")

    expected = 0 if level == "0" else gpus
    info = unique([r for r in records if "pci" in r], "device")
    summaries = unique([r for r in records if "sweep_batches" in r], "device")
    if len(info) != expected or len({r["pci"] for r in info.values()}) != expected or info.keys() != summaries.keys():
        raise ValueError("missing, duplicate or unexpected GPU")
    # Keys must be identical across launches, including device mapping and versions.
    cases = unique([r for r in records if "latency_us" in r], "case")
    samples = defaultdict(list)
    for r in records:
        if "case" in r and "device" in r:
            samples[int(r["case"])].append(r)
    if set(cases) != set(range(1, len(sizes) * 2 + 1)) or samples.keys() - cases.keys():
        raise ValueError("incomplete or unexpected case sequence")

    identity = {i: (r["actual_bytes"], r["type"], r["op"], r["root"]) for i, r in cases.items()}
    metadata = (recipe, info, identity)
    metrics = {}
    issues = []
    for gpu, record in summaries.items():
        if int(recipe["warmup_ms"]) >= 1000 and int(record["warmup_batches"]) <= 0:
            raise ValueError(f"GPU {gpu} made no progress during warmup")
        if int(record["sweep_batches"]) <= 0:
            raise ValueError(f"GPU {gpu} made no progress during the sweep")
        drains = int(record["sweep_queue_drains"])
        if drains < 0:
            raise ValueError("negative sweep drain count")
        if drains:
            issues.append(("WARN", 0, "-", gpu, f"{drains} sweep queue drain(s)"))
        if level != "cublas":
            sms = int(info[gpu]["sms"])
            if workload == "contention":
                blocks = 8 * sms
                steps = 8 + int(level)
                if (int(recipe["threads"]) != 1024 or int(recipe["steps"]) != steps or
                        int(recipe["kernels_per_batch"]) != 1 or
                        int(info[gpu]["batch_flops"]) != blocks * 32 * steps * 4 * 2 * 16**3):
                    raise ValueError(f"unexpected contention recipe on GPU {gpu}")
            else:
                blocks = max(1, (sms * int(level) + 50) // 100)
            if int(info[gpu]["blocks"]) != blocks:
                raise ValueError(f"unexpected grid on GPU {gpu}")
        metrics[("sweep_tflops", 0, "-", gpu)] = float(record["sweep_tflops"])

    for i, record in sorted(cases.items()):
        requested = sizes[(i - 1) // 2]
        in_place = (i - 1) % 2
        if int(record["bytes"]) != requested or int(record["in_place"]) != in_place:
            raise ValueError(f"wrong size or mode at case {i}")
        actual = int(record["actual_bytes"])
        if actual <= 0:
            raise ValueError(f"case {i} rounded to zero bytes, increase --min-bytes")
        mode = "in" if in_place else "out"
        latency = float(record["latency_us"])
        metrics[("latency_us", requested, mode, "-")] = latency
        by_gpu = unique(samples[i], "device")
        if by_gpu.keys() != info.keys():
            raise ValueError(f"missing pressure sample in case {i}")
        for gpu, r in by_gpu.items():
            batches = int(r["batches"])
            drains = int(r["queue_drains"])
            ms = float(r["gpu_ms"])
            rate = float(r["tflops"])
            if drains < 0 or batches < 0 or not math.isfinite(ms) or ms < 0:
                raise ValueError(f"invalid counters at case {i}, GPU {gpu}")
            if drains:
                issues.append(("INVALID", requested, mode, gpu, f"{drains} timed queue drain(s)"))
            if smoke:
                continue
            if (batches == 0) != (ms == 0):
                raise ValueError(f"inconsistent sample duration at case {i}, GPU {gpu}")
            expected_rate = batches * float(info[gpu]["batch_flops"]) / (ms * 1e9) if ms else 0
            if not math.isclose(rate, expected_rate, rel_tol=1e-6):
                raise ValueError(f"inconsistent compute counters at case {i}, GPU {gpu}")
            if batches < 10 or not 0.9 * latency * iterations <= ms * 1000 <= 1.1 * latency * iterations:
                issues.append(("SHORT", requested, mode, gpu,
                               f"insufficient coverage ({batches} batches in {ms:g} ms). Compute rate unverified"))
            metrics[("case_tflops", requested, mode, gpu)] = rate if batches else None
    if not all(math.isfinite(x) and x > 0 for x in metrics.values() if x is not None):
        raise ValueError("non-positive or non-finite measurement")
    return metadata, metrics, issues


def summarize(metric, values, profile="strict"):
    n = len(values)
    avg = statistics.mean(values)
    cv = 100 * statistics.stdev(values) / avg
    half_width = T95[n] * cv / math.sqrt(n)
    if profile == "explore":
        limit = 5
        passed = cv < limit
    else:
        limit = 2 if metric == "latency_us" else 1
        passed = cv <= limit and half_width <= 5
    status = "PASS" if passed else "FAIL"
    return avg, cv, half_width, limit, status


def execute(args, results, sizes):
    series = defaultdict(list)
    setups = {}
    invalid = set()
    short = set()
    observations = results / "measurements.csv"
    with observations.open("w", newline="") as stream:
        csv.writer(stream).writerow(["benchmark", "level", "run", "metric", "requested_bytes",
                                     "buffer_mode", "gpu", "value"])
    quality = results / "quality.csv"
    with quality.open("w", newline="") as stream:
        csv.writer(stream).writerow(["benchmark", "level", "run", "status", "requested_bytes",
                                     "buffer_mode", "gpu", "reason"])
    rng = random.Random(args.seed)
    runs = 1 if args.smoke else args.runs
    for bench in args.benchmarks:
        cmd = [str(args.build_dir / f"{bench}_congested_perf"), "-g", str(args.gpus),
               "-b", str(sizes[0]), "-e", str(sizes[-1]), "-f", "2", "-w", str(args.warmup_iters),
               "-n", str(args.iters), "-G", str(args.graphs), "-c", "1"]
        for run in range(1, runs + 1):
            order = list(args.levels)
            rng.shuffle(order)
            for level in order:
                prefix = results / f"{bench}-{level}-{run:02d}"
                print(prefix.name, flush=True)
                env = dict(os.environ, NCCL_TESTS_CONGESTION=level, NCCL_TESTS_CONGESTION_MODE=args.mode,
                           NCCL_TESTS_CONGESTION_WARMUP_MS=str(args.warmup_ms))
                log = prefix.with_suffix(".log")
                with prefix.with_suffix(".out").open("w") as stdout, log.open("w") as stderr:
                    subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr,
                                   check=True, timeout=args.timeout)
                setup, measurements, issues = parse_log(
                    log.read_text(), level, args.gpus, sizes, args.iters * max(1, args.graphs), args.smoke, args.mode)
                if issues:
                    with quality.open("a", newline="") as stream:
                        writer = csv.writer(stream)
                        for status, size_bytes, mode, gpu, reason in issues:
                            writer.writerow([bench, level, run, status, size_bytes, mode, gpu, reason])
                            print(f"{status} {prefix.name} {size_bytes} B {mode} GPU {gpu} — {reason}", file=sys.stderr)
                            if status == "INVALID":
                                invalid.add((bench, level, size_bytes, mode))
                            elif status == "SHORT":
                                short.add((bench, level, size_bytes, mode))
                if setups.setdefault((bench, level), setup) != setup:
                    raise ValueError(f"configuration or GPU mapping changed in {log}")
                with observations.open("a", newline="") as stream:
                    writer = csv.writer(stream)
                    for key, value in measurements.items():
                        series[(bench, level, *key)].append(value)
                        writer.writerow([bench, level, run, *key, value])
    if args.smoke:
        if invalid:
            print(f"Smoke test had invalid measurements. See {quality}")
            return 1
        print("Smoke test passed. Repeatability was not assessed.")
        return 0
    failed = 0
    with (results / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["benchmark", "level", "metric", "requested_bytes", "buffer_mode", "gpu",
                         "mean", "cv_pct", "ci95_half_width_pct", "cv_limit_pct", "status",
                         *(f"run_{i}" for i in range(1, runs + 1))])
        for key, values in sorted(series.items()):
            if len(values) != runs:
                raise ValueError(f"incomplete series for {key}")
            bench, level, metric, size_bytes, mode, gpu = key
            if (bench, level, size_bytes, mode) in invalid:
                # A pressure glitch on one rank affects the collective on all ranks.
                writer.writerow([*key, "", "", "", "", "INVALID", *values])
                failed += 1
                continue
            if (bench, level, size_bytes, mode) in short and metric == "case_tflops":
                writer.writerow([*key, "", "", "", "", "SHORT", *values])
                failed += 1
                continue
            stats = summarize(metric, values, args.profile)
            writer.writerow([*key, *stats, *values])
            if stats[-1] != "PASS":
                failed += 1
                print(f"FAIL {key} CV {stats[1]:.3f}% (limit {stats[3]}%), 95% CI ±{stats[2]:.3f}%")
    write_scaling(results, series, invalid, short)
    print(f"{failed} of {len(series)} series failed, were invalid or too short. See {results / 'summary.csv'}")
    return int(bool(failed))


def write_scaling(results, series, invalid, short):
    """Compare like-for-like latency means. Never force a monotone response."""
    cases = defaultdict(dict)
    for (bench, level, metric, size_bytes, mode, gpu), values in series.items():
        if metric == "latency_us" and level.isdigit():
            cases[bench, size_bytes, mode][int(level)] = statistics.mean(values)
    with (results / "scaling.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["benchmark", "requested_bytes", "buffer_mode", "level", "mean_us",
                         "ratio_to_idle", "previous_level", "change_pct", "coverage"])
        for (bench, size_bytes, mode), means in sorted(cases.items()):
            previous = None
            for level, avg in sorted(means.items()):
                key = (bench, str(level), size_bytes, mode)
                status = "INVALID" if key in invalid else "SHORT" if key in short else "OK"
                baseline = means.get(0)
                change = 100 * (avg / means[previous] - 1) if previous is not None else ""
                writer.writerow([bench, size_bytes, mode, level, avg, avg / baseline if baseline else "",
                                 previous, change, status])
                previous = level


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--levels", nargs="+", default=["50", "100"], help="0..100 or cublas")
    parser.add_argument("--profile", choices=("explore", "strict"), default="explore")
    parser.add_argument("--mode", choices=("contention", "spatial"), help="numeric level workload")
    parser.add_argument("--runs", type=int, choices=tuple(T95))
    parser.add_argument("--smoke", action="store_true", help="one functional launch per level, no CV claim")
    parser.add_argument("--min-bytes", type=size, default="8M")
    parser.add_argument("--max-bytes", type=size, default="128M")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup-iters", type=int)
    parser.add_argument("--graphs", type=int, default=0, help="NCCL CUDA graph replays (-G)")
    parser.add_argument("--warmup-ms", type=int, default=2000)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    explore = args.profile == "explore"
    if args.mode is None:
        args.mode = "contention" if explore else "spatial"
    if args.runs is None:
        args.runs = 5 if explore else 10
    if args.warmup_iters is None:
        args.warmup_iters = 5 if explore else 25
    if args.warmup_iters < 0:
        parser.error("--warmup-iters cannot be negative")
    if explore and args.iters * max(1, args.graphs) > 50:
        parser.error("explore allows at most 50 measured iterations including graph replays. Use --profile strict for longer runs")
    if args.gpus < 1 or args.iters < 1 or args.graphs < 0 or args.timeout < 1 or not 0 <= args.warmup_ms <= 600000:
        parser.error("invalid GPU count, iteration count, graph count, timeout or warmup")
    if "hypercube" in args.benchmarks and args.gpus & (args.gpus - 1):
        parser.error("hypercube requires a power of two GPU count")
    if not set(args.levels) <= {"cublas", *(str(i) for i in range(101))}:
        parser.error("levels must be integers in [0,100] or cublas")
    if any(len(set(x)) != len(x) for x in (args.benchmarks, args.levels)):
        parser.error("duplicate benchmark or pressure level")
    sizes = [args.min_bytes]
    while sizes[-1] < args.max_bytes:
        sizes.append(sizes[-1] * 2)
    if sizes[-1] != args.max_bytes:
        parser.error("sizes must form a doubling series from --min-bytes to --max-bytes")
    if not args.build_dir.is_dir():
        parser.error(f"build directory does not exist: {args.build_dir}")
    results = Path(tempfile.mkdtemp(dir=args.build_dir, prefix="congestion-check-"))
    print(f"Saving output in {results}", flush=True)
    print(f"Profile {args.profile}, mode {args.mode}, {args.iters} iterations, "
          f"{1 if args.smoke else args.runs} launch(es) per level", flush=True)
    (results / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    try:
        return execute(args, results, sizes)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(f"INVALID RUN in {results} — {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
