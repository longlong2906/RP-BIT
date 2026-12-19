"""Spawned lanes, their deadline and the trial collector;
synthetic work only, no planner is launched."""

from __future__ import annotations

import functools
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import trial_execution as execution
from trial_execution import file_hash, read, run_spawn_lanes


def synthetic_work(task, *, marker="plain"):
    rng = random.Random(task["seed"])
    signature = [rng.randrange(10**9) for _ in range(50)]
    time.sleep(task.get("delay", 0.1))
    if task.get("fail"):
        raise RuntimeError("SYNTHETIC_FAILURE")
    return dict(signature=signature, marker=marker, synthetic_fixture=True)


class TrialExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(
            prefix="synthetic_trial_execution_", dir=ROOT / "tests/fixtures"
        )
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def core(self):
        import psutil

        return psutil.Process().cpu_affinity()[-1]

    def test_lane_pins_its_core_and_one_thread_before_the_work(self):
        result = run_spawn_lanes(
            [[dict(task_id="pinned", seed=1)]],
            synthetic_work,
            self.root / "lane",
            cores=[self.core()],
        )
        self.assertEqual((result["status"], result["max_concurrency"]), ("COMPLETE", 1))

        child = read(self.root / "lane/pinned/child.json")
        self.assertEqual(child["cpu_affinity"], [self.core()])
        self.assertEqual(set(child["thread_environment"].values()), {"1"})
        self.assertEqual(read(self.root / "lane/pinned/exit.json")["exit_code"], 0)

    def test_failed_child_stops_dispatch_and_is_recorded(self):
        tasks = [dict(task_id="bad", seed=1, fail=True), dict(task_id="pending", seed=2)]
        result = run_spawn_lanes([tasks], synthetic_work, self.root / "failed", cores=[self.core()])
        self.assertEqual(result["status"], "FAILED_INFRASTRUCTURE")
        self.assertEqual([item["task_id"] for item in result["results"]], ["bad"])
        self.assertIn("SYNTHETIC_FAILURE", result["results"][0]["error"])
        self.assertFalse((self.root / "failed/pending").exists())

    def test_soft_deadline_drains_active_and_keeps_pending_unstarted(self):
        tasks = [dict(task_id=f"soft_{i}", seed=i, delay=1.0) for i in range(3)]
        result = run_spawn_lanes(
            [tasks],
            synthetic_work,
            self.root / "soft",
            cores=[self.core()],
            stop_dispatch_at_monotonic=time.monotonic() + 0.5,
        )
        self.assertEqual(result["status"], "DEADLINE")
        self.assertEqual(result["stop_reason"], "SOFT_SESSION_DEADLINE")
        self.assertEqual([item["task_id"] for item in result["results"]], ["soft_0"])
        self.assertEqual(result["results"][0]["status"], "COMPLETED")
        self.assertEqual(result["unstarted_task_ids"], ["soft_1", "soft_2"])
        self.assertFalse((self.root / "soft/soft_1").exists())

    def test_deadline_before_dispatch_and_invalid_deadline(self):
        tasks = [[dict(task_id="untouched", seed=1)]]
        result = run_spawn_lanes(
            tasks,
            synthetic_work,
            self.root / "expired",
            cores=[self.core()],
            stop_dispatch_at_monotonic=time.monotonic() - 1.0,
        )
        self.assertEqual(result["results"], [])
        self.assertEqual(result["unstarted_task_ids"], ["untouched"])
        self.assertEqual(result["max_concurrency"], 0)

        with self.assertRaises(ValueError):
            run_spawn_lanes(
                tasks,
                synthetic_work,
                self.root / "bad",
                cores=[self.core()],
                stop_dispatch_at_monotonic=float("nan"),
            )

    def test_optional_deadline_preserves_fixed_work_and_partial_target(self):
        tasks = [dict(task_id=f"fixed_{i}", seed=i) for i in range(3)]
        target = functools.partial(synthetic_work, marker="partial")
        ordinary = run_spawn_lanes([tasks], target, self.root / "plain", cores=[self.core()])
        bounded = run_spawn_lanes(
            [tasks],
            target,
            self.root / "bounded",
            cores=[self.core()],
            stop_dispatch_at_monotonic=time.monotonic() + 60.0,
        )
        self.assertEqual(ordinary["status"], "COMPLETE")
        self.assertEqual(bounded["status"], "COMPLETE")
        self.assertEqual(
            [item["payload"] for item in ordinary["results"]],
            [item["payload"] for item in bounded["results"]],
        )

    def test_terminate_tree_stops_owned_descendants(self):
        import psutil

        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import subprocess, sys, time; "
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                "print(child.pid, flush=True); time.sleep(60)",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )

        try:
            descendant = psutil.Process(int(process.stdout.readline()))
            execution.terminate_tree(process.pid)
            process.wait(timeout=10)
            self.assertFalse(
                descendant.is_running() and descendant.status() != psutil.STATUS_ZOMBIE
            )
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()

    def test_collector_builds_the_request_before_any_launch(self):
        binary, bridge = self.root / "synthetic_binary", self.root / "synthetic_bridge"
        for path in (binary, bridge):
            path.write_text("synthetic fixture, never execute")

        task = dict(
            directory=str(self.root / "collector"),
            info={},
            entry=dict(method="sem_native", trial_id="synthetic"),
            worker=str(binary),
            binary_sha256=file_hash(binary),
            bridge=str(bridge),
            bridge_sha256=file_hash(bridge),
            sem_python=sys.executable,
            config={},
            profile="smoke",
        )

        builder = mock.Mock(side_effect=RuntimeError("SYNTHETIC_REQUEST_BUILDER_REACHED"))
        with (
            mock.patch.dict("os.environ"),
            mock.patch.object(execution, "_verify_inputs"),
            mock.patch.object(execution, "_sample_rss", return_value=0),
            mock.patch.object(
                execution.subprocess, "Popen", side_effect=AssertionError("no planner launch")
            ),
        ):
            execution.set_thread_limits()
            result = execution.collect_trial(
                task,
                request_builder=builder,
                is_native=lambda entry: True,
                field_exchange=lambda entry: None,
            )

        self.assertEqual(result["execution"]["status"], "FAILED")
        self.assertEqual(result["execution"]["reason"], "SYNTHETIC_REQUEST_BUILDER_REACHED")
        self.assertFalse(result["execution"]["launched"])

        with self.assertRaises(FileExistsError):
            # A started trial directory is never reused.
            execution.collect_trial(
                task,
                request_builder=builder,
                is_native=lambda entry: True,
                field_exchange=lambda entry: None,
            )


if __name__ == "__main__":
    unittest.main()
