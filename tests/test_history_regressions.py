# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Regression tests for the two epoch report formats and their plotting inputs."""
import csv
import hashlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hausa_ocr import publication_history, training_history


class EpochReportRegressionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.history = self.root / "history.csv"
        self.selected = dict(version="v12", selected_epoch=1, split_sha256="split",
                             dataset_revision="revision", checkpoint_sha256="weights")
        # A tie in CER must keep the earlier epoch, even if exact rate improves.
        self.records = []
        for epoch in (1, 2):
            row = dict.fromkeys(training_history.UNITS, 0)
            row.update(epoch=epoch, train_loss=1.5 / epoch, val_cer=0.25,
                       val_wer=1.5 / epoch, val_uwer=0.5 / epoch, val_exact_rate=epoch / 4,
                       lr_used=0.002 / epoch, lr=0.001 / epoch, seconds=epoch * 3,
                       epoch_peak_vram_mib=40 / epoch, peak_vram_mib=40,
                       val_cer_slope="" if epoch == 1 else 0,
                       val_cer_window_gain="" if epoch == 1 else 0)
            self.records.append(row)

    def save_run(self, rows=None):
        rows = self.records if rows is None else rows
        (self.root / "test_metrics.json").write_text(json.dumps(self.selected), encoding="utf-8")
        with self.history.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def use_v13(self):
        self.selected["version"] = "v13"
        for row, weight in zip(self.records, (0, 0.125)):
            row.update(train_ctc_loss=row["train_loss"] - weight, train_semantic_loss=1,
                       train_cosine_loss=0.5, train_contrastive_loss=1.5,
                       semantic_weight=weight, optimizer_steps=4)
        return dict(checkpoint_sha256="weights", selected_epoch=1, cer=0.25,
                    wer=1.5, uwer=0.5, exact_rate=0.25)

    def test_cli_exports_tied_minimum_and_preserves_input_provenance(self):
        self.selected["validation_at_selected_epoch"] = dict(cer=0.25, wer=1.5, uwer=0.5, exact_rate=0.25)
        self.save_run()
        original = self.history.read_bytes()
        for module in (training_history, publication_history):
            output = self.root / module.__name__
            args = [module.__file__, "--run", str(self.root), "--output", str(output)]
            stdout = io.StringIO()
            with self.subTest(module=module.__name__), patch.object(sys, "argv", args), redirect_stdout(stdout):
                runpy.run_path(module.__file__, run_name="__main__")
                self.assertIn("checkpoint 1", stdout.getvalue())
                self.assertEqual(self.history.read_bytes(), original)
                summary = json.loads((output / "epochs.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["history_sha256"], hashlib.sha256(original).hexdigest())
                self.assertEqual(summary["dataset_revision"], "revision")
                self.assertEqual(summary["selected_epoch"], 1)
                self.assertIsNone(summary["epochs"][0]["val_cer_slope"])
                self.assertEqual(summary["epochs"][1]["val_cer_slope"], 0)
                text = (output / "EPOCHS.md").read_text(encoding="utf-8")
                self.assertIn("| CER | 25.0000% | 1 |", text)
                self.assertIn("| Exact | 50.0000% | 2 |", text)
                self.assertNotIn("training_curves.png", text)

    def test_report_rejects_bad_schema_epoch_ties_and_nonfinite_metrics(self):
        for module in (training_history, publication_history):
            for changes, reason in [
                ({"unexpected": 0}, "Colonnes"),
                ({"epoch": 1}, "doublon"),
                ({"epoch": 3}, "trou"),
                ({"val_cer": 0.2}, "minimum CER"),
                ({"val_cer_window_gain": "inf"}, "non finie"),
            ]:
                with self.subTest(module=module.__name__, changes=changes):
                    rows = [dict(row) for row in self.records]
                    rows[-1].update(changes)
                    if "unexpected" in changes:
                        rows[0].update(changes)
                    self.save_run(rows)
                    with self.assertRaisesRegex(ValueError, reason):
                        module.write_epoch_report(self.root)
                    self.assertFalse((self.root / "epochs.json").exists())

    def test_checkpoint_error_is_reported_by_metric(self):
        self.selected["validation_at_selected_epoch"] = dict(cer=0.25, wer=1.5, uwer=0.5, exact_rate=0)
        self.save_run()
        for module in (training_history, publication_history):
            with self.subTest(module=module.__name__), self.assertRaisesRegex(ValueError, "exact_rate"):
                module.read_epoch_history(self.root)

    def test_v13_validation_must_belong_to_same_weights_and_epoch(self):
        metrics = self.use_v13()
        self.save_run()
        for mismatch in ({"checkpoint_sha256": "other"}, {"selected_epoch": 2}):
            (self.root / "validation_metrics.json").write_text(json.dumps(metrics | mismatch))
            with self.subTest(mismatch=mismatch), self.assertRaisesRegex(ValueError, "autre checkpoint"):
                publication_history.read_epoch_history(self.root)

    def test_v13_requires_a_positive_integer_optimizer_step_count(self):
        metrics = self.use_v13()
        (self.root / "validation_metrics.json").write_text(json.dumps(metrics))
        for steps in (0, -1, 1.5):
            self.records[0]["optimizer_steps"] = steps
            self.save_run()
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "mises a jour"):
                publication_history.read_epoch_history(self.root)

    def test_plot_series_use_recorded_rates_and_weighted_semantic_loss(self):
        # Record the data passed to the optional renderer without requiring Matplotlib in CI.
        for module, version in ((training_history, "v12"), (publication_history, "v12"),
                                (publication_history, "v13")):
            with self.subTest(module=module.__name__, version=version):
                if version == "v13":
                    metrics = self.use_v13()
                    (self.root / "validation_metrics.json").write_text(json.dumps(metrics))
                self.save_run()
                output = self.root / f"{module.__name__}-{version}"
                fig = Mock()
                fig.savefig.side_effect = lambda path, **kwargs: path.touch()
                axes = [Mock(lines=[Mock()]) for _ in range(6)]
                pyplot = Mock()
                pyplot.subplots.return_value = (fig, SimpleNamespace(ravel=lambda: axes))
                pyplot.rc_context.return_value = nullcontext()
                renderer = SimpleNamespace(pyplot=pyplot, use=Mock(), __version__="test")
                with patch.dict(sys.modules, {"matplotlib": renderer, "matplotlib.pyplot": pyplot}):
                    module.write_epoch_report(self.root, output, plots=True)
                renderer.use.assert_called_once_with("Agg")
                self.assertEqual(axes[0].plot.call_args_list[0].args, ([1, 2], [1.5, 0.75]))
                if version == "v13":
                    self.assertEqual(axes[0].plot.call_args_list[1].args[1], [1.5, 0.625])
                    self.assertEqual(axes[0].plot.call_args_list[2].args[1], [0, 0.125])
                else:
                    self.assertEqual(axes[0].plot.call_count, 1)
                self.assertEqual([call.args[1] for call in axes[1].plot.call_args_list],
                                 [[25, 25], [150, 75], [50, 25]])
                self.assertTrue(any(c.kwargs.get("ylim", (0, 0))[1] >= 150
                                    for c in axes[1].set.call_args_list))
                self.assertEqual(axes[2].plot.call_args.args[1], [25, 50])
                self.assertEqual(axes[3].step.call_args.args[1], [0.002, 0.001])
                self.assertEqual(axes[4].plot.call_args.args[1], [3, 6])
                self.assertEqual([c.args[1] for c in axes[5].plot.call_args_list], [[40, 20], [40, 40]])
                for ax in axes:
                    self.assertEqual(ax.axvline.call_args.args, (1,))
                self.assertEqual([c.args[0].name for c in fig.savefig.call_args_list],
                                 ["training_curves.png", "training_curves.svg"])
                pyplot.close.assert_called_once_with(fig)
                markdown = (output / "EPOCHS.md").read_text(encoding="utf-8")
                self.assertIn("(training_curves.png)", markdown)
                self.assertIn("(training_curves.svg)", markdown)
