import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_result import validate

BASE = dict(
    status="NOT_RUN",
    repo="owner/repo",
    commit="deadbeef",
    hypothesis="Test H",
    primary_metric="accuracy",
    experiment_attempted=False,
    commands=[],
    evidence_paths=[],
    limitations="No data available",
    next_experiment="Run with available data",
    baseline_comparable=False,
)

class ValidateTest(unittest.TestCase):
    def test_not_run_is_valid(self):
        self.assertEqual(validate(BASE, Path(".")), [])

    def test_promising_without_baseline_is_invalid(self):
        b = dict(BASE, status="PROMISING", experiment_attempted=True,
                 evidence_paths=["logs/run.txt"], commands=["python tiny.py"])
        self.assertTrue(validate(b, Path(".")))

    def test_promising_with_baseline_and_log_is_valid(self):
        b = dict(BASE, status="PROMISING", experiment_attempted=True,
                 evidence_paths=["logs/run.txt"], baseline_comparable=True,
                 commands=["python tiny.py"])
        self.assertEqual(validate(b, Path(".")), [])

    def test_not_run_with_executed_true_fails(self):
        b = dict(BASE, experiment_attempted=True)
        self.assertTrue(validate(b, Path(".")))

if __name__ == "__main__":
    unittest.main()
