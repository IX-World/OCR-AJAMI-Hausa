# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
import contextlib
import csv
import io
import json
import math
import random
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

import v7_nouveau


class HistoricalV7PreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "dataset"
        self.args = SimpleNamespace(
            dataset=self.dataset, output=self.root / "runs", seed=42,
            batch_size=2, epochs=1, train_count=None, val_count=1, val_fraction=0.25,
        )
        self.train = [
            ("one.png", "e\u0301", 20, (32, 96)),
            ("twopng", "b", 50, (40, 96)),
            ("three.png", "c", 90, (48, 96)),
            ("keep-test.png", "t", 120, (32, 96)),
        ]
        self.test = [("original-test.png", "t", 120, (32, 96))]
        self.write_split("train", self.train)
        self.write_split("test", self.test)

    def write_split(self, part, rows):
        folder = self.dataset / "data" / part
        folder.mkdir(parents=True, exist_ok=True)
        metadata = []
        for name, transcript, shade, size in rows:
            actual_name = name if name.endswith(".png") else name[:-3] + ".png"
            Image.new("L", size, shade).save(folder / actual_name)
            metadata.append(json.dumps(dict(file_name=name, transcript=transcript, source=part)))
        (folder / "metadata.jsonl").write_text("\n\n".join(metadata), encoding="utf-8-sig")

    def prepare(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return v7_nouveau.prepare(self.args)

    def test_official_split_prefers_test_duplicate_and_preserves_auditable_reports(self):
        config, split, vocab = self.prepare()
        repeated, splits_again, _ = self.prepare()
        self.assertEqual(split, splits_again)
        self.assertEqual(config["dataset_fingerprint"], repeated["dataset_fingerprint"])
        self.assertNotEqual(config["output"], repeated["output"])
        self.assertEqual([row["file_name"] for row in split["test"]], ["original-test.png"])
        self.assertEqual({row["file_name"] for row in split["train"] + split["validation"]}, {"one.png", "two.png", "three.png"})
        self.assertEqual({row["transcript"] for row in split["train"] + split["validation"]}, {"é", "b", "c"})
        self.assertEqual(set(vocab), {"<BLANK>", "<UNK>"} | {row["transcript"] for row in split["train"]})
        report = json.loads((Path(config["output"]) / "dataset_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["unseen_characters"]["test"], ["t"])
        self.assertEqual(report["duplicates_removed"], [dict(removed="keep-test.png", split="train", kept="original-test.png")])
        self.assertEqual(report["filename_corrections"], [dict(split="train", original="twopng", resolved="two.png")])

    def test_cli_prepare_only_uses_custom_counts_without_training(self):
        script = Path(v7_nouveau.__file__)
        argv = [str(script), "--dataset", str(self.dataset), "--output", str(self.args.output),
                "--train-count", "2", "--val-count", "1", "--prepare-only"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(script), run_name="__main__")
        output, = self.args.output.iterdir()
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        report = json.loads((output / "dataset_report.json").read_text(encoding="utf-8"))
        self.assertIn("custom split", config["split_policy"])
        self.assertEqual(report["counts"], {"train": 2, "validation": 1, "test": 1})
        self.assertFalse((output / "best_cer_v7.pt").exists())

    def test_conflicting_duplicates_are_rejected_before_writing_a_split(self):
        self.write_split("test", [("original-test.png", "z", 120, (32, 96))])
        with self.assertRaisesRegex(ValueError, "transcriptions contradictoires"):
            self.prepare()
        self.assertFalse(self.args.output.exists())

    def test_repeated_characters_require_ctc_alignment_capacity(self):
        self.write_split("train", [(name, "aa", shade, (8, 96)) for name, _, shade, _ in self.train[:3]])
        with self.assertRaisesRegex(ValueError, "trop étroites"):
            self.prepare()
        self.assertFalse(self.args.output.exists())

    def test_custom_counts_must_leave_an_example_for_test(self):
        self.args.train_count = 3
        with self.assertRaisesRegex(ValueError, "une ligne pour le test"):
            self.prepare()

    def test_one_synthetic_cpu_epoch_writes_history_and_uses_selected_checkpoint(self):
        script = Path(v7_nouveau.__file__)
        argv = [str(script), "--dataset", str(self.dataset), "--output", str(self.args.output),
                "--train-count", "2", "--val-count", "1", "--batch-size", "2", "--epochs", "1"]
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with patch.object(sys, "argv", argv), patch("torch.cuda.is_available", return_value=False), \
             torch.random.fork_rng(devices=[]), contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(script), run_name="__main__")
        output, = self.args.output.iterdir()
        with (output / "history_v7.csv").open(encoding="utf-8", newline="") as handle:
            history = list(csv.DictReader(handle))
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["epoch"], "1")
        self.assertTrue(math.isfinite(float(history[0]["train_loss"])))
        self.assertGreater(float(history[0]["train_loss"]), 0.0)
        self.assertEqual(float(history[0]["vram_mb"]), 0.0)
        self.assertTrue((output / "best_wer_v7.pt").is_file())
        selected = torch.load(output / "best_cer_v7.pt", map_location="cpu", weights_only=True)
        self.assertEqual(selected["base_train_images"], 2)
        self.assertEqual(selected["val_cer"], float(history[0]["val_cer"]))
        metrics = json.loads((output / "test_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["selected_epoch"], selected["epoch"])
        self.assertEqual(metrics["dataset_fingerprint"], selected["split"])
        self.assertEqual(metrics["selection"], "minimum validation CER")
        self.assertTrue(math.isfinite(metrics["cer"]))


if __name__ == "__main__":
    unittest.main()
