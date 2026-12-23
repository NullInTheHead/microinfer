"""Check loss aggregation and reject mismatched windows without model dependencies."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import corpus_report as report


class Corpus(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                model=model,
                start=i,
                windows=8,
                targets=8184,
                nll=8184 * math.log(2 if i == 0 else 8),
                weight_sha256="b" * 64,
            )
            for i in [0, 8]
            for model in report.POLICIES
        ]
        self.data = {
            "environment": dict(inputs=report.EXPECTED, binary="a" * 64, threads=2, tile=64),
            "blocks": self.rows,
        }

    def test_geometric_mean(self):
        windows, scores = report.summarize(self.data)
        self.assertEqual(windows, 16)
        self.assertAlmostEqual(scores["torch"], 4)
        self.assertIn("Partial prefix", report.report(self.data))

    def test_no_partial_block(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            report.summarize(self.data)

    def test_no_model_substitution_or_nonfinite_loss(self):
        for field, bad in [
            ("weight_sha256", "c" * 64),
            ("nll", math.nan),
            ("start", 8),
            ("targets", 0),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.summarize(
                    {**self.data, "blocks": [{**self.rows[0], field: bad}, *self.rows[1:]]}
                )


if __name__ == "__main__":
    unittest.main()
