"""Keep offline numerical and stream reporting independent of model installation."""

import copy
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen_audit import OUTPUT, check


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(OUTPUT.read_text())

    def validate(self, data):
        with redirect_stdout(io.StringIO()):
            check(data)

    def test_replay(self):
        self.validate(self.data)

    def test_change_evidence(self):
        edits = (
            lambda d: d["reference"]["prompts"].pop(),
            lambda d: d["fp32"]["rows"][0]["continuation"].reverse(),
            lambda d: d["fp32"]["rows"][1]["hidden_max_per_state"].pop(),
            lambda d: d["int8"]["stream"].pop(),
            lambda d: d["int8"]["stream"].append("done"),
            lambda d: d["int8"]["summary"].update(exact=900),
            lambda d: d["int8"]["rows"][1].update(logit_mean=float("nan")),
        )
        for edit in edits:
            data = copy.deepcopy(self.data)
            edit(data)
            with self.assertRaises(ValueError):
                self.validate(data)


if __name__ == "__main__":
    unittest.main()
