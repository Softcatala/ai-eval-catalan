"""RTF values are only comparable when measured on the same hardware and device."""

import json
import unittest
from pathlib import Path


BENCHMARK_FILE = Path(__file__).resolve().parents[2] / "benchmark.json"


class BenchmarkHardwareTest(unittest.TestCase):
    def test_all_runs_use_the_same_hardware_and_device(self):
        runs = json.loads(BENCHMARK_FILE.read_text(encoding="utf-8"))["runs"]
        setups = {}
        for run in runs:
            setup = (run.get("hardware"), run.get("device"))
            setups.setdefault(setup, []).append(run["model"])

        self.assertTrue(runs, "No benchmark runs found")
        self.assertTrue(
            all(all(setup) for setup in setups),
            f"Runs without hardware or device: {setups}",
        )
        self.assertEqual(len(setups), 1, f"Mixed hardware or devices: {setups}")
