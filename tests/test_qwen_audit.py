"""Keep offline numerical and stream reporting independent of model installation."""

import copy
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen_audit import ARM_OUTPUT, OUTPUT, check, check_arm, summary


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(OUTPUT.read_text())

    def validate(self, data):
        with redirect_stdout(io.StringIO()):
            check(data)

    def test_replay(self):
        self.validate(self.data)

    def test_arm_replay(self):
        check_arm(json.loads(ARM_OUTPUT.read_text()), self.data)

    def test_arm_requires_original_evidence(self):
        edits = (
            lambda d: d["reference"]["prompts"][0].update(digest="0" * 64),
            lambda d: d["arm"].update(weights="f" * 64),
            lambda d: d["arm"]["binaries"].clear(),
            lambda d: d["arm"]["summary"].update(hidden_max=0.0001),
            lambda d: d["arm"]["rows"][1]["hidden_max_per_state"].pop(),
            lambda d: d["arm"]["rows"][1].update(logit_mean=float("nan")),
            lambda d: d["arm"]["rows"][1]["continuation"].pop(),
        )
        for i, edit in enumerate(edits):
            with self.subTest(edit=i):
                data = json.loads(ARM_OUTPUT.read_text())
                edit(data)
                with self.assertRaises(ValueError):
                    check_arm(data, self.data)

    def test_arm_thresholds_and_greedy_with_recomputed_summary(self):
        data = json.loads(ARM_OUTPUT.read_text())
        row = data["arm"]["rows"][0]
        row["hidden_max_per_state"][24] = 0.001
        row["logit_max"] = 0.01
        data["arm"]["summary"] = summary(data, "arm")
        check_arm(data, self.data)
        for field, index, value in [
            ("hidden_max_per_state", 24, 0.001001),
            ("logit_max", None, 0.010001),
            ("continuation", 0, row["continuation"][0] + 1),
        ]:
            with self.subTest(field=field):
                changed = copy.deepcopy(data)
                current = changed["arm"]["rows"][0]
                if index is None:
                    current[field] = value
                else:
                    current[field][index] = value
                changed["arm"]["summary"] = summary(changed, "arm")
                with self.assertRaises(ValueError):
                    check_arm(changed, self.data)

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
