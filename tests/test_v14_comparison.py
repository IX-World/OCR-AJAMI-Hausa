# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_v14
from hausa_ocr.v14 import COUNTS, SPLIT_SHA256, V12_CHECKPOINT_SHA256, VOCAB_SHA256
from prepare_hausa import sha256, write_json


class V14ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "comparison.json"
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.comparison_config = dict(
            train_v14.DEFAULTS, max_epochs=train_v14.DEFAULTS["epochs"], seed=42, source_sha256={"source": "synthetic"},
            initial_validation={"cer": 0.6, "wer": 0.6}, split_sha256=SPLIT_SHA256, vocab_sha256=VOCAB_SHA256,
            counts=COUNTS, initial_checkpoint_sha256=V12_CHECKPOINT_SHA256,
        )

    def save_trial(self, trial, cer, wer):
        folder = self.root / f"v14_{trial}_seed42"
        folder.mkdir()
        checkpoint = folder / "selected.pt"
        checkpoint.write_bytes(f"Synthetic comparison marker for {trial}\n".encode())
        validation = dict(cer=cer, wer=wer, uwer=0.25, exact_rate=0.5, selected_epoch=7, checkpoint_sha256=sha256(checkpoint))
        write_json(folder / "config.json", dict(self.comparison_config, trial=trial))
        write_json(folder / "validation_metrics.json", validation)
        # A conflicting test result ensures the CLI ranks validation scores only.
        write_json(folder / "metrics.json", dict(partitions={"validation": validation, "test": {"wer": 1.0 - wer}}))
        return folder

    def compare(self):
        argv = ["train_v14.py", "--compare", "--runs", str(self.root), "--compare-output", str(self.output)]
        with patch.object(sys, "argv", argv):
            train_v14.main()

    def test_ranks_only_validation_by_wer_and_then_cer_with_missing_trial(self):
        self.save_trial("B", cer=0.18, wer=0.4)
        self.save_trial("C", cer=0.44, wer=0.3)
        self.save_trial("D", cer=0.39, wer=0.3)
        self.compare()
        result = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertFalse(result["test_used"])
        self.assertEqual(result["selection"], "validation_only_WER_then_CER")
        self.assertEqual([trial["trial"] for trial in result["results"]], ["D", "C", "B"])
        self.assertEqual(result["results"][0]["selected_epoch"], 7)
        self.assertNotIn("test", result["results"][0])

    def test_rejects_no_completed_trials_and_conflicting_comparison_inputs(self):
        with self.assertRaisesRegex(FileNotFoundError, "Aucun essai V14 termine"):
            self.compare()
        self.save_trial("A", cer=0.3, wer=0.5)
        trial = self.save_trial("B", cer=0.4, wer=0.5)
        config = trial / "config.json"
        for changes, error in [
            (dict(seed=21), "origine differente"),
            (dict(batch_size=9), "comparaison non controlee"),
        ]:
            with self.subTest(changes=changes):
                write_json(config, dict(self.comparison_config, trial="B", **changes))
                with self.assertRaisesRegex(ValueError, error):
                    self.compare()
        write_json(config, dict(self.comparison_config, trial="B"))
        (trial / "selected.pt").write_bytes(b"Changed synthetic marker\n")
        with self.assertRaisesRegex(ValueError, "Checkpoint et validation desynchronises"):
            self.compare()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
