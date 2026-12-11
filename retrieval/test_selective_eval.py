import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from selective_eval import compare


def fixture():
    gold = [["correct"]] * 4 + [[], []]
    a = [(6, True), (5, True), (4, False), (2, True), (4, False), (1, False)]
    b = [(6, True), (5, False), (4, True), (3, True), (2, False), (1, False)]
    return [
        {"id": str(i), "relevant": gold[i], "methods": {
            name: {"confidence": score, "path": "correct" if hit else "other"}
            for name, (score, hit) in (("A", a[i]), ("B", b[i]))}}
        for i in range(6)
    ]


class SelectiveEvalTests(unittest.TestCase):
    def test_matched_coverage_and_reversal(self):
        report = compare(fixture())
        self.assertEqual(report["shared_return_counts"], [0, 1, 2, 4, 5, 6])
        a, b = ({p["returned"]: p for p in report["curves"][m]} for m in "AB")
        self.assertIsNone(a[0]["risk"])
        self.assertEqual((a[2]["risk"], b[2]["risk"]), (0, .5))
        self.assertEqual((a[4]["risk"], b[4]["risk"]), (.5, .25))
        self.assertEqual((a[4]["no_gold_false_return_rate"], b[4]["no_gold_false_return_rate"]), (.5, 0))
        self.assertEqual((a[4]["answerable_coverage"], a[4]["answerable_correct_fraction"]), (.75, .5))
        self.assertEqual(a[6]["risk"], b[6]["risk"])

    def test_equal_confidences_are_order_independent(self):
        rows = fixture()
        expected = compare(rows)
        random.Random(3).shuffle(rows)
        self.assertEqual(compare(rows), expected)

    def test_no_candidate_and_empty_strata(self):
        rows = fixture()[:1]
        rows[0]["methods"]["A"] = None
        report = compare(rows)
        self.assertEqual(report["shared_return_counts"], [0])
        self.assertIsNone(report["curves"]["A"][0]["no_gold_false_return_rate"])
        rows[0]["relevant"] = []
        self.assertIsNone(compare(rows)["curves"]["B"][-1]["answerable_coverage"])

    def test_cli_rejects_incomplete_or_nonfinite_rows(self):
        script = Path(__file__).with_name("selective_eval.py")
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "results.json"
            rows = fixture()
            for trace in [rows, rows + rows[:1], rows[:-1] + [{**rows[-1], "methods": {}}]]:
                data.write_text(json.dumps(trace), encoding="utf-8")
                run = subprocess.run([sys.executable, str(script), str(data)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0 if trace is rows else 2, run.stderr)
                if trace is rows:
                    self.assertEqual(json.loads(run.stdout), compare(rows))
                else:
                    self.assertEqual(run.stdout, "")
            for bad in (float("nan"), float("inf"), True):
                rows[0]["methods"]["A"]["confidence"] = bad
                data.write_text(json.dumps(rows), encoding="utf-8")
                run = subprocess.run([sys.executable, str(script), str(data)], capture_output=True, text=True)
                self.assertEqual((run.returncode, run.stdout), (2, ""))


if __name__ == "__main__":
    unittest.main()
