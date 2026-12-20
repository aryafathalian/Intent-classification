"""Offline regression checks for the actual notebook cells."""
import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = json.loads((ROOT / "notebooks/intent_classification.ipynb").read_text())["cells"]


def source(i):
    return "".join(cells[i]["source"])


class NotebookTests(unittest.TestCase):
    def test_syntax(self):
        for i, cell in enumerate(cells):
            if cell["cell_type"] == "code":
                compile(source(i), str(i), "exec")

    def test_metrics(self):
        with (ROOT / "results/metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)
        for row, i in zip(rows, (16, 41, 46)):
            lines = "".join(cells[i]["outputs"][0]["text"]).splitlines()
            self.assertEqual([float(s.split()[-1]) for s in lines],
                             [float(row[k]) for k in ("accuracy", "macro_f1")])

    def test_training(self):
        # Use balanced toy examples, not the benchmark, to exercise all pipelines.
        env = dict(X_train=["play music", "set alarm"] * 8, y_train=[0, 1] * 8,
                   X_test=["music", "alarm"], y_test=[0, 1])
        imports = "\n".join(line for line in source(1).splitlines()
                            if not line.startswith(("from datasets", "from huggingface_hub")))
        exec(imports, env)
        for i in (12, 13, 16, 39, 40, 41, 44, 45, 46):
            exec(source(i), env)
        for name in ("baseline_model", "sgd_model", "bigram_model"):
            self.assertEqual(env[name].predict(env["X_test"]).tolist(), [0, 1])
