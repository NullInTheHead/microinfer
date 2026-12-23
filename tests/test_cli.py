"""End-to-end CLI tests on the offline fixture."""

import json
import math
import os
import struct
import subprocess
import unittest

ENGINE = os.environ.get("ENGINE", "build/microinfer")
MODEL = "tests/tiny.minf"


def run(command, prompt, count=None, cache=True, success=True):
    args = [ENGINE, MODEL, command]
    if count is not None:
        args.append(str(count))
    result = subprocess.run(
        args,
        input=prompt.encode(),
        capture_output=True,
        env=dict(os.environ, CACHE=str(int(cache)), THREADS="2"),
    )
    if success:
        result.check_returncode()
    elif result.returncode != 1 or not result.stderr:
        raise AssertionError(f"Expected a clean rejection: {result}")
    return result.stdout


class TestCLI(unittest.TestCase):
    def test_invalid_inputs(self):
        for prompt in ["", "\n", "1 2b", "1 300000000000", "-1", "67", "1 " * 97]:
            with self.subTest(prompt=prompt):
                run("generate", prompt, success=False)
        for count in ["2foo", "-1", "0", "96"]:
            with self.subTest(count=count):
                run("generate", "1 2", count, success=False)
        run("ppl", "1", success=False)
        run("profile", "1", 4, cache=False, success=False)
        run("unknown", "", success=False)

    def test_cache_reset(self):
        first = run("generate", "2 3", 6, cache=False)
        second = run("generate", "1 3 4 5", 6, cache=False)
        self.assertEqual(run("generate", "2 3\n1 3 4 5", 6), first + second)

    def test_next_token_loss(self):
        # Recompute the loss from independent prefix traces. Each trace ends in 67 logits.
        expected = 0.0
        for prefix, target in [("1", 2), ("1 2", 3)]:
            trace = run("trace", prefix)
            logits = struct.unpack("<67f", trace[-67 * 4 :])
            expected += math.log(sum(map(math.exp, logits))) - logits[target]
        loss, count = run("ppl", "1 2 3").split()
        self.assertEqual(int(count), 2)
        self.assertAlmostEqual(float(loss), expected, places=5)

    def test_timing_outputs(self):
        profile = json.loads(run("profile", "2 3", 6))
        self.assertEqual(set(profile), {"mlp", "layernorm", "attention", "vocabulary", "other"})
        self.assertTrue(all(value >= 0 for value in profile.values()))
        timings = list(map(float, run("bench", "2 3", 6).split()))
        self.assertEqual(len(timings), 3)
        self.assertTrue(all(value >= 0 for value in timings))


if __name__ == "__main__":
    unittest.main()
