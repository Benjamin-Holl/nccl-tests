"""Run paired single-process smoke tests and keep the raw measurements."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def check_run(binary, gpus, mode, prefix):
    command = [str(binary), "-g", str(gpus), "-b", "8M", "-e", "128M",
               "-f", "2", "-w", "10", "-n", "50", "-c", "1"]
    env = dict(os.environ, NCCL_TESTS_CONGESTION=mode, NCCL_TESTS_CONGESTION_WARMUP_MS="2000")
    out, log = prefix.with_suffix(".out"), prefix.with_suffix(".log")
    with out.open("w") as stdout, log.open("w") as stderr:
        subprocess.run(command, env=env, stdout=stdout, stderr=stderr, check=True, timeout=300)

    records = [dict(field.split("=", 1) for field in line.split()[2:])
               for line in log.read_text().splitlines() if line.startswith("# congestion ")]
    recipes = [r for r in records if "recipe" in r]
    if len(recipes) != 1 or recipes[0]["preset"] != mode:
        raise RuntimeError(f"Missing or incorrect congestion mode in {log}")
    devices = [r["device"] for r in records if "pci" in r]
    summaries = [r for r in records if "sweep_gemms" in r]
    expected = gpus if mode == "high" else 0
    if (len(devices) != expected or len(set(devices)) != expected or
            sorted(devices) != sorted(r["device"] for r in summaries)):
        raise RuntimeError(f"Unexpected set of workers in {log}")
    for r in summaries:
        if int(r["warmup_gemms"]) == 0 or int(r["sweep_gemms"]) == 0:
            raise RuntimeError(f"No observed GEMM progress on device {r['device']} in {log}")
        rate = int(r["sweep_gemms"]) / float(r["sweep_s"])
        print(f"  GPU {r['device']}  {rate:.2f} GEMM/s  queue drains {r['sweep_queue_drains']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    results = Path(tempfile.mkdtemp(dir=args.build_dir, prefix="congestion-check-"))
    print(f"Saving output in {results}", flush=True)
    for coll in ("all_gather", "all_reduce", "reduce", "reduce_scatter"):
        binary = args.build_dir / f"{coll}_congested_perf"
        # Reverse the order in the second pair to reduce thermal bias.
        for i, mode in enumerate(("none", "high", "high", "none"), 1):
            prefix = results / f"{coll}-{i}-{mode}"
            print(prefix.name, flush=True)
            check_run(binary, args.gpus, mode, prefix)


if __name__ == "__main__":
    main()
