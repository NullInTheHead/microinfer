"""Test the CPU sweep scheduler without downloading a language model."""

import fcntl
import json
import sys
import tempfile
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, "tools")
import scaling
from scaling_report import measured


def fake_run(case, timeout):
    if timeout <= 0:
        raise ValueError("Expired")
    return {
        "case": asdict(case),
        "steps": scaling.STEPS,
        "prompt_id": scaling.TOKEN,
        "bytes": 100,
        "prefill_ms": [1, 2, 3],
        "decode_ms": [1, 2, 3],
    }


class TestScaling(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.lock = self.folder / "model.lock"

    def execute(self):
        scaling.execute(self.folder, self.lock, time.time() + 120)

    def test_resume_after_interruption(self):
        first, second = scaling.plan()[:2]
        with (
            patch.object(scaling, "plan", return_value=[first, second]),
            patch.object(scaling, "memory_ready", return_value=True),
            patch("time.sleep"),
        ):
            with (
                patch.object(scaling, "run", side_effect=[fake_run(first, 5), KeyboardInterrupt()]),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.execute()
            with patch.object(scaling, "run", side_effect=fake_run) as run:
                self.execute()
                self.execute()
                self.assertEqual(run.call_count, 1)
                self.assertEqual(run.call_args.args[0], second)

    def test_report_rejects_missing_or_duplicate_cases(self):
        lines = [json.dumps(dict(fake_run(c, 5), machine="arm64")) for c in scaling.plan()]
        self.assertEqual(len(measured("\n".join(lines))), 19)
        for incomplete in [lines[:-1], [*lines[:-1], lines[0]], lines[::-1]]:
            with self.assertRaises(ValueError):
                measured("\n".join(incomplete))

    def test_bad_checkpoint_rejected(self):
        case = scaling.plan()[0]
        path = self.folder / f"{case.name}.json"
        row = fake_run(case, 5)
        row["prefill_ms"] = [1, 2, 0]
        path.write_text(json.dumps(row))
        with self.assertRaises(ValueError):
            self.execute()

    def test_deadline_prevents_start(self):
        with self.assertRaises(TimeoutError):
            scaling.execute(self.folder, self.lock, time.time())

    def test_busy_resource_does_not_launch_a_model(self):
        with (
            self.lock.open("a") as handle,
            patch.object(scaling, "run") as run,
            patch("time.sleep", side_effect=KeyboardInterrupt),
        ):
            fcntl.flock(handle, fcntl.LOCK_EX)
            with self.assertRaises(KeyboardInterrupt):
                self.execute()
            run.assert_not_called()

    def test_second_worker_rejected(self):
        with (self.folder / "worker.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.execute()


if __name__ == "__main__":
    unittest.main()
