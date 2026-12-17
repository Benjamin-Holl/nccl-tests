"""CPU-only tests for the repeatability checker. Run with unittest discovery."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_congestion as check


def log(level="50", gpus=2):
    rows = [f"recipe=tensor-v1 level={level} warmup_ms=2000"]
    if level == "0":
        gpus = 0
    for gpu in range(gpus):
        rows.append(f"device={gpu} pci=slot{gpu} sms=108 blocks=54 batch_flops=28991029248")
    for mode in (0, 1):
        case = mode + 1
        rows.append(f"case={case} bytes=8192 actual_bytes=8192 in_place={mode} "
                    "type=7 op=0 root=-1 latency_us=100")
        for gpu in range(gpus):
            rows.append(f"case={case} device={gpu} batches=50 gpu_ms=10 "
                        "tflops=144.95514624 queue_drains=0")
    for gpu in range(gpus):
        rows.append(f"device={gpu} warmup_batches=10000 sweep_batches=200 "
                    "sweep_tflops=144.95514624 sweep_queue_drains=0")
    return "".join(f"# congestion {row}\n" for row in rows)


class CongestionTests(unittest.TestCase):
    def test_idle_control(self):
        _, metrics, issues = check.parse_log(log("0"), "0", 2, [8192], 100)
        self.assertEqual(len(metrics), 2)
        self.assertEqual(metrics[("latency_us", 8192, "in", "-")], 100)

    def test_gpu_and_mode_are_separate(self):
        _, metrics, issues = check.parse_log(log(), "50", 2, [8192], 100)
        self.assertEqual(len(metrics), 8)
        self.assertEqual(metrics[("case_tflops", 8192, "out", 1)], 144.95514624)
        self.assertEqual(metrics[("case_tflops", 8192, "in", 0)], 144.95514624)

    def test_reject_invalid_telemetry(self):
        for old, new in (("slot1", "slot0"), ("level=50", "level=40"), ("blocks=54", "blocks=53"),
                         ("warmup_batches=10000", "warmup_batches=0"), ("sweep_batches=200", "sweep_batches=0"),
                         ("queue_drains=0", "queue_drains=-1"), ("sweep_queue_drains=0", "sweep_queue_drains=-1"),
                         ("case=2 device=0", "case=2 device=1"), ("case=1 device=0", "device=0"),
                         ("actual_bytes=8192", "actual_bytes=0"), ("in_place=1", "in_place=0"),
                         ("gpu_ms=10", "gpu_ms=8"), ("batches=50", "batches=9"),
                         ("tflops=144.95514624", "tflops=130"), ("latency_us=100", "latency_us=nan")):
            with self.subTest(field=old), self.assertRaises(ValueError):
                check.parse_log(log().replace(old, new, 1), "50", 2, [8192], 100)

    def test_sweep_drains_are_warnings(self):
        text = log().replace("sweep_queue_drains=0", "sweep_queue_drains=1")
        _, metrics, issues = check.parse_log(text, "50", 2, [8192], 100)
        self.assertEqual(len(metrics), 8)
        self.assertEqual([(issue[0], issue[3]) for issue in issues], [("WARN", 0), ("WARN", 1)])

    def test_short_window_is_flagged(self):
        text = log().replace("batches=50 gpu_ms=10 tflops=144.95514624", "batches=0 gpu_ms=0 tflops=0", 1)
        _, metrics, issues = check.parse_log(text, "50", 2, [8192], 100)
        self.assertEqual(issues[0][:4], ("SHORT", 8192, "out", 0))
        self.assertIsNone(metrics[("case_tflops", 8192, "out", 0)])

    def test_explore_limits(self):
        for metric in ("latency_us", "case_tflops"):
            self.assertEqual(check.summarize(metric, [96, 96, 100, 104, 104], "explore")[-1], "PASS")
            self.assertEqual(check.summarize(metric, [95, 95, 100, 105, 105], "explore")[-1], "FAIL")

    def test_explore_launch_and_reports(self):
        def simulate(cmd, *, env, stderr, **kwargs):
            self.assertEqual(cmd[cmd.index("-n") + 1], "50")
            self.assertEqual(cmd[cmd.index("-G") + 1], "0")
            self.assertEqual(env["NCCL_TESTS_CONGESTION_MODE"], "contention")
            level = env["NCCL_TESTS_CONGESTION"]
            steps = 8 + int(level)
            work = 864 * 32 * steps * 4 * 2 * 16**3
            # Deliberately invert the latency ordering to check reporting.
            latency = {"0": 100, "50": 400, "100": 300}[level]
            ms = latency * 50 / 1000
            text = log(level).replace("tensor-v1", f"contention-v1 threads=1024 steps={steps} kernels_per_batch=1")
            text = text.replace("blocks=54 batch_flops=28991029248", f"blocks=864 batch_flops={work}")
            text = text.replace("latency_us=100", f"latency_us={latency}")
            stderr.write(text.replace("gpu_ms=10 tflops=144.95514624", f"gpu_ms={ms} tflops={50 * work / ms / 1e9}"))

        with TemporaryDirectory(dir=".") as directory:
            argv = ["check", "--build-dir", directory, "--benchmarks", "all_reduce", "--gpus", "2",
                    "--levels", "0", "50", "100", "--min-bytes", "8K", "--max-bytes", "8K"]
            with patch("sys.argv", argv), patch("builtins.print"), \
                    patch("subprocess.run", side_effect=simulate) as mock:
                self.assertEqual(check.main(), 0)
                self.assertEqual(mock.call_count, 15)
            with next(Path(directory).glob("*/scaling.csv")).open() as stream:
                row = next(r for r in csv.DictReader(stream) if r["level"] == "100")
                self.assertEqual(float(row["change_pct"]), -25)
                self.assertEqual(float(row["ratio_to_idle"]), 3)
            with next(Path(directory).glob("*/measurements.csv")).open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 90)

    def test_sample_sd_and_ci(self):
        values = [99] * 5 + [101] * 5
        avg, cv, half, _, status = check.summarize("case_tflops", values)
        self.assertEqual(avg, 100)
        self.assertAlmostEqual(cv, (10 / 9) ** 0.5)
        self.assertAlmostEqual(half, 2.262157 / 3)
        self.assertEqual(status, "FAIL")
        self.assertEqual(check.summarize("latency_us", values)[-1], "PASS")

    def test_independent_runs_and_csv(self):
        # One GPU drifts while both the measured latency and the other GPU are stable.
        def simulate(cmd, *, env, stderr, **kwargs):
            self.assertEqual(cmd[-2:], ["-c", "1"])
            output = log(env["NCCL_TESTS_CONGESTION"])
            if "50-01.log" in stderr.name:
                output = output.replace("sweep_queue_drains=0", "sweep_queue_drains=1")
            if "50-02.log" in stderr.name:
                output = output.replace("queue_drains=0", "queue_drains=1", 1)
            if "50-10.log" in stderr.name:
                output = output.replace("sweep_tflops=144.95514624", "sweep_tflops=120", 1)
            stderr.write(output)

        with TemporaryDirectory(dir=".") as directory:
            argv = ["check_congestion", "--profile", "strict", "--build-dir", directory, "--benchmarks", "all_reduce",
                    "--levels", "0", "50", "--gpus", "2", "--iters", "100",
                    "--min-bytes", "8K", "--max-bytes", "8K"]
            with patch("sys.argv", argv), patch("builtins.print"), \
                    patch("subprocess.run", side_effect=simulate) as mock:
                self.assertEqual(check.main(), 1)
                self.assertEqual(mock.call_count, 20)
            with next(Path(directory).glob("*/summary.csv")).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 10)
            invalid = [r for r in rows if r["status"] == "INVALID"]
            self.assertEqual(len(invalid), 3)
            self.assertTrue(all(r["buffer_mode"] == "out" and r["run_10"] for r in invalid))
            failures = [r for r in rows if r["status"] == "FAIL"]
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["gpu"], "0")
            self.assertEqual(failures[0]["run_10"], "120.0")


if __name__ == "__main__":
    unittest.main()
