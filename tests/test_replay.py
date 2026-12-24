"""Exercise matched timing, next-token losses, trial order and publication checks."""

import copy
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "compare")
import report
import sweep


class Replay(unittest.TestCase):
    def setUp(self):
        sample = dict(prefill_ms=10, ttft_ms=11, decode_ms=128, first=3, last=5, peak_kib=4096)
        results = {}
        for name in sweep.plan():
            if name.startswith("loss-"):
                results[name] = dict(nll=1023 * math.log(4), targets=1023)
            else:
                results[name] = dict(
                    warmup={**sample, "decode_ms": 9999},
                    trials=[{**sample, "decode_ms": t} for t in (128, 64, 512)],
                )
        hashes = {f"file{i}": "a" * 64 for i in range(9)}
        hashes["compare/replay.cpp"] = sweep.sha(Path("compare/replay.cpp"))
        env = dict(
            microinfer="a" * 40,
            llama=sweep.LLAMA,
            inputs=sweep.INPUTS,
            verified={"Q4_0": 123532032, "Q8_0": 123532032},
            sha256=hashes,
            platform="test",
            compiler="test",
        )
        self.data = dict(environment=env, cells=results)

    def test_excludes_warmup(self):
        rows = report.trials(self.data["cells"], "Q4_0", "llama", report.BOOKENDS)
        self.assertEqual(len(rows), 6)
        self.assertEqual(report.rate(rows), 1000)
        self.assertAlmostEqual(report.perplexity(self.data["cells"], "F32", "llama"), 4)
        self.assertIn("1000.0", report.report(self.data))

    def test_rejects_corrupt_measurements(self):
        for name, key, value in (
            ("loss-Q4_0-llama", "targets", 1022),
            ("loss-F32-llama", "nll", 1023),
            ("loss-Q8_0-microinfer", "nll", math.nan),
            ("opening-Q8_0-microinfer", "trials", []),
        ):
            with self.subTest(name=name):
                data = copy.deepcopy(self.data)
                data["cells"][name][key] = value
                with self.assertRaises(ValueError):
                    report.check(data)

    def test_incomplete_sweep(self):
        self.data["cells"].popitem()
        with self.assertRaises(ValueError):
            report.check(self.data)

    def test_published_artifacts(self):
        if report.PAGE.exists() or report.SAVED.exists():
            data = json.loads(report.SAVED.read_text())
            self.assertEqual(report.report(data), report.PAGE.read_text())
            self.assertIn(report.summary(data["cells"]), Path("REPORT.md").read_text())
            ours, other = (
                report.rate(report.trials(data["cells"], "Q4_0", e, report.BOOKENDS))
                for e in sweep.ENGINES
            )
            self.assertIn(
                f"MicroInfer decoded {ours:.1f} tokens/s and "
                f"llama.cpp decoded {other:.1f} tokens/s",
                Path("README.md").read_text(),
            )


if __name__ == "__main__":
    unittest.main()
