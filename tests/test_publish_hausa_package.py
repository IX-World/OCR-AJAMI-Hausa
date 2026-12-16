# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
import contextlib
import csv
import io
import json
import runpy
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import publish_hausa
from hausa_ocr import AUTHOR
from hausa_ocr.metrics import UWER_DEFINITION
from hausa_ocr.training_history import UNITS
from prepare_hausa import sha256


class PublishHausaPackageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.package = self.root / "package"
        parts = ("train", "validation", "test")
        split = {
            part: [{"partition": "test" if part == "test" else "train", "file_name": f"{part}.png",
                    "transcript": "a", "source": part, "group_id": part, "split": part,
                    "pixel_sha256": f"pixels-{part}"}]
            for part in parts
        }
        self.write_json("split.json", split)
        self.write_json("vocab.json", {"<BLANK>": 0, "<UNK>": 1, "a": 2})
        self.write_json("source_groups.json", {part: [part] for part in parts})
        self.write_json("excluded_public_train.json", [])
        self.write_json("quarantine.json", [])
        self.protocol = {
            "all_usable_images_used": True, "separation_unit": "source_and_known_scribe",
            "public_test_unchanged": True, "excluded_public_train_count": 0, "seed": 2,
            "split_sha256": self.hash("split.json"), "source_to_group": {part: part for part in parts},
            "source_groups_sha256": self.hash("source_groups.json"),
            "excluded_public_train_sha256": self.hash("excluded_public_train.json"),
        }
        self.write_json("protocol.json", self.protocol)
        (self.run_dir / "best_cer.pt").write_bytes(b"mock checkpoint bytes for packaging only")
        for folder in ("source", "evaluation_source"):
            (self.run_dir / folder).mkdir()
            (self.run_dir / folder / "README.md").write_text(f"Synthetic {folder} fixture\n", encoding="utf-8")
        self.config = dict(
            version="v12", author=AUTHOR, dataset_revision="synthetic", protocol_sha256=self.hash("protocol.json"),
            split_sha256=self.hash("split.json"), vocab_sha256=self.hash("vocab.json"),
            source_sha256={"README.md": self.hash("source/README.md")},
            counts={part: 1 for part in parts}, unseen_characters=[], from_scratch=True,
            channels=2, seed=2, augmentation="fixed", virtual_train_size=1,
            classes=3, cnn_convolutions=6, cnn_dropout=0.1, parameter_count=4000000,
            batch_size=1, bucket_size=1, learning_rate=0.001, max_epochs=1, min_epochs=1,
            patience=1, gpu="cpu", torch="fixture", cuda="no", python="fixture", pillow="fixture",
        )
        self.write_json("config.json", self.config)
        checkpoint_hash = self.hash("best_cer.pt")
        scores = dict(
            examples=1, checkpoint_sha256=checkpoint_hash, split_sha256=self.config["split_sha256"],
            augmented=False, cer=0.0, wer=0.0, uwer=0.0, exact_rate=1.0, character_errors=0,
            word_errors=0, normalized_word_errors=0, reference_characters=1, reference_words=1,
            selected_epoch=1, selection="minimum_validation_CER", elapsed_training_seconds=0.02,
            peak_vram_mib=0, version="v12",
        )
        self.summary = dict(
            checkpoint_sha256=checkpoint_hash, split_sha256=self.config["split_sha256"],
            uwer_definition=UWER_DEFINITION,
            partitions={part: dict(scores) for part in parts},
            evaluation_source_sha256={"README.md": self.hash("evaluation_source/README.md")},
        )
        for part, rows in split.items():
            source, = rows
            self.write_json(f"{part}_metrics.json", scores)
            self.write_csv(f"{part}_predictions.csv", [dict(
                partition=source["partition"], file_name=source["file_name"],
                reference="a", prediction="a", character_errors=0,
                word_errors=0, normalized_word_errors=0,
            )])
        self.write_json("metrics.json", self.summary)
        self.write_csv("metrics.csv", [dict(partition=part, cer=0, wer=0, uwer=0) for part in parts])
        self.write_csv("history.csv", [dict(dict.fromkeys(UNITS, 0), epoch=1, train_loss=0.05, val_exact_rate=1)])
        (self.run_dir / "split_audit.md").write_text("Synthetic group audit\n", encoding="utf-8")
        (self.run_dir / "audit_hausa_run.py").write_text('"""Synthetic audit fixture."""\n', encoding="utf-8")
        self.audit = dict(
            checkpoint_sha256=checkpoint_hash, split_sha256=self.config["split_sha256"], counts=self.config["counts"],
            public_test_preserved=True, public_train_coverage_complete=True,
            cross_partition_overlap={"train-test": {"pixel_sha256": 0}},
            audit_code_sha256=self.hash("audit_hausa_run.py"), markdown_sha256=self.hash("split_audit.md"),
        )
        self.write_json("split_audit.json", self.audit)

    def hash(self, name):
        return sha256(self.run_dir / name)

    def write_json(self, name, value):
        (self.run_dir / name).write_text(json.dumps(value), encoding="utf-8")

    def write_csv(self, name, rows):
        with (self.run_dir / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def test_cli_packages_frozen_run_with_auditable_manifest(self):
        script = Path(publish_hausa.__file__)
        argv = [str(script), "package", "--run", str(self.run_dir), "--destination", str(self.package)]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(script), run_name="__main__")
        manifest = json.loads((self.package / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], "v12")
        self.assertIn("split_audit.md", manifest["files"])
        self.assertIn("evaluation_source/README.md", manifest["files"])
        self.assertEqual(manifest["files"]["best_cer.pt"], self.hash("best_cer.pt"))
        with zipfile.ZipFile(self.package.with_suffix(".zip")) as archive:
            self.assertEqual(set(archive.namelist()), set(manifest["files"]) | {"manifest.json"})
            self.assertIsNone(archive.testzip())
            self.assertIn("Synthetic group audit", archive.read("README.md").decode("utf-8"))
            self.assertIn("| validation | 1 |", archive.read("README.md").decode("utf-8"))
        with self.assertRaises(FileExistsError):
            publish_hausa.package_run(self.run_dir, self.package)

    def test_changed_train_prediction_counts_prevent_packaging(self):
        self.write_csv("train_predictions.csv", [dict(
            partition="train", file_name="train.png", reference="a", prediction="b",
            character_errors=1, word_errors=1, normalized_word_errors=1,
        )])
        with self.assertRaisesRegex(ValueError, "Compteur character_errors incoherent pour train"):
            publish_hausa.package_run(self.run_dir, self.package)
        self.assertFalse(self.package.exists())

    def test_release_refuses_changed_saved_protocol_and_overlap_audit(self):
        self.write_json("protocol.json", {**self.protocol, "dataset_revision": "new"})
        with self.assertRaisesRegex(ValueError, "protocole archive a ete modifie"):
            publish_hausa.load_run(self.run_dir, require_group_disjoint=True)
        self.write_json("protocol.json", self.protocol)
        self.write_json("split_audit.json", {**self.audit, "cross_partition_overlap": {"train-test": {"pixel_sha256": 1}}})
        with self.assertRaisesRegex(ValueError, "Chevauchement"):
            publish_hausa.load_run(self.run_dir, require_group_disjoint=True)

    def test_partitions_report_must_match_each_evaluation(self):
        self.write_json("validation_metrics.json", {**self.summary["partitions"]["validation"], "wer": 1.0})
        with self.assertRaisesRegex(ValueError, "Scores validation differents"):
            publish_hausa.load_run(self.run_dir, require_group_disjoint=True)


if __name__ == "__main__":
    unittest.main()
