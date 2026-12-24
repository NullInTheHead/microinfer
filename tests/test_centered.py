"""Exercise the resumable evaluation without a network, weights or PyTorch."""

import math
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, "tools")
import centered_eval as ev


class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "run.json"
        self.env = dict(binary="abc", weight_sha256="abc")
        self.lock = self.path.with_suffix(".shared")

    def test_geometric_mean(self):
        losses = [1023 * math.log(n) for n in (2, 8)]
        self.assertIn("perplexity 4.000000", ev.describe(losses))

    def test_incompatible_checkpoint(self):
        ev.save(self.path, self.env, [7.0])
        with self.assertRaises(ValueError):
            ev.load(self.path, {**self.env, "binary": "changed"})
        ev.save(self.path, self.env, [math.inf])
        with self.assertRaises(ValueError):
            ev.load(self.path, self.env)

    def test_resume_after_timeout(self):
        data = [[1], [2], [3]]
        score = Mock(side_effect=[1.0, subprocess.TimeoutExpired("ppl", 1), 2.0, 3.0])
        with (
            patch.dict(sys.modules, {"ppl": SimpleNamespace(windows=lambda _: data)}),
            patch.object(ev, "environment", return_value=self.env),
            patch.object(ev, "digest", return_value="abc"),
            patch.object(ev, "score", score),
        ):
            deadline = time.monotonic() + 60
            ev.run(self.path, self.lock, 3, deadline)
            self.assertEqual(ev.load(self.path, self.env), [1.0])
            ev.run(self.path, self.lock, 1, deadline)
            self.assertEqual(ev.load(self.path, self.env), [1.0, 2.0])
            ev.run(self.path, self.lock, 3, deadline)
            self.assertEqual(ev.load(self.path, self.env), [1.0, 2.0, 3.0])
            self.assertEqual([c.args[0] for c in score.call_args_list], [[1], [2], [2], [3]])


if __name__ == "__main__":
    unittest.main()
