# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Offline release checks using the existing one-example-per-partition fixtures."""
import csv
import hashlib
import io
import json
import runpy
import shutil
import sys
import unittest
import zipfile
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import publish_hausa
import publish_v13
from hausa_ocr.metrics import UWER_DEFINITION
from hausa_ocr.publication_history import V13_UNITS
from publish_v13 import digest, read

if __package__:
    from . import test_publish_hausa_package as classic, test_publish_v13 as semantic
else:
    import test_publish_hausa_package as classic
    import test_publish_v13 as semantic


class PackageRegressionTests(unittest.TestCase):
    def setUp(self):
        self.data = classic.PublishHausaPackageTests()
        self.addCleanup(self.data.doCleanups)
        self.data.setUp()
        self.folder = self.data.run_dir
        self.package = self.data.package

    def test_inconsistent_release_inputs_are_rejected(self):
        for name, updates, message in (
            ("config.json", {"author": "other"}, "attribution"),
            ("config.json", {"version": "unregistered"}, "Version"),
            ("test_metrics.json", {"selection": "test_CER"}, "test fige"),
            ("test_metrics.json", {"split_sha256": "other"}, "Split different"),
            ("metrics.json", {"checkpoint_sha256": "other"}, "bilan complet"),
            ("metrics.json", {"uwer_definition": "other"}, "UWER"),
            ("split_audit.json", {"split_sha256": "other"}, "autre checkpoint"),
            ("split_audit.json", {"public_train_coverage_complete": False}, "Couverture"),
        ):
            with self.subTest(name=name, updates=updates):
                path = self.folder / name
                original = path.read_bytes()
                self.data.write_json(name, read(path) | updates)
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        publish_hausa.load_run(self.folder, require_group_disjoint=True)
                finally:
                    path.write_bytes(original)

    def test_modified_files_are_detected_before_packaging(self):
        for name, message in (
            ("source_groups.json", "Manifeste de separation"),
            ("best_cer.pt", "Checkpoint different"),
            ("vocab.json", "Vocabulaire modifie"),
            ("source/README.md", "Code source modifie"),
            ("evaluation_source/README.md", "Code d'evaluation modifie"),
            ("split_audit.md", "compte rendu"),
        ):
            with self.subTest(name=name):
                path = self.folder / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        publish_hausa.package_run(self.folder, self.package)
                    self.assertFalse(self.package.exists())
                finally:
                    path.write_bytes(original)

    def test_augmented_validation_cannot_be_published_as_a_clean_score(self):
        self.data.summary["partitions"]["validation"]["augmented"] = True
        self.data.write_json("metrics.json", self.data.summary)
        with self.assertRaisesRegex(ValueError, "Evaluation incoherente pour validation"):
            publish_hausa.load_run(self.folder)

    def test_partial_audit_rejected_and_historical_run_without_audit_labelled(self):
        (self.folder / "split_audit.md").unlink()
        with self.assertRaisesRegex(ValueError, "Audit de split incomplet"):
            publish_hausa.load_run(self.folder)
        for name in ("split_audit.json", "audit_hausa_run.py", "metrics.json"):
            (self.folder / name).unlink()
        publish_hausa.write_model_card(self.folder)
        card = (self.folder / "README.md").read_text(encoding="utf-8")
        self.assertIn("pas encore calculés", card)
        self.assertNotIn("Synthetic group audit", card)

    def test_prediction_coverage_reference_and_error_totals(self):
        for part, changes, message in (
            ("test", {"reference": "other"}, "References du test"),
            ("test", {"word_errors": 1}, "Compteurs des predictions"),
            ("test", {}, "exactement les identifiants"),
            ("validation", {"file_name": "other.png"}, "references validation"),
        ):
            with self.subTest(part=part, changes=changes):
                name = f"{part}_predictions.csv"
                with (self.folder / name).open(newline="") as stream:
                    row, = csv.DictReader(stream)
                self.data.write_csv(name, [row | changes] if changes else [row, row])
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        publish_hausa.package_run(self.folder, self.package)
                    self.assertFalse(self.package.exists())
                finally:
                    self.data.write_csv(name, [row])

    def test_existing_archive_is_preserved(self):
        archive = self.package.with_suffix(".zip")
        archive.write_bytes(b"previous artifact")
        with self.assertRaises(FileExistsError):
            publish_hausa.package_run(self.folder, self.package)
        self.assertEqual(archive.read_bytes(), b"previous artifact")

    def make_v13(self):
        # Join the semantic fixture to the grouped run, preserving the original
        # row IDs, checkpoint, source hashes and split audit.
        data = self.data
        split = read(self.folder / "split.json")
        config, summary = semantic.PublishV13Tests().fixture(self.folder)
        data.write_json("split.json", split)
        cache = data.root / "cache"
        cache.mkdir()
        (cache / "train_targets.pt").write_bytes(b"synthetic train targets")
        cache_hash = publish_v13.sha256(cache / "train_targets.pt")
        defaults = read(self.folder / "context.json")["defaults"]
        manifest = read(self.folder / "semantic_manifest.json")
        identity = manifest["identity"]
        identity.update(train_rows_sha256=digest(split["train"]), train_contexts={"train": defaults},
                        split_sha256=data.config["split_sha256"], vocab_sha256=data.config["vocab_sha256"])
        manifest.update(identity_sha256=digest(identity), cache_sha256=cache_hash)
        data.write_json("semantic_manifest.json", manifest)
        for name in ("manifest", "annotations", "context"):
            source = "context" if name == "context" else "semantic_" + name
            shutil.copyfile(self.folder / f"{source}.json", cache / f"{name}.json")
        config.update(data.config)
        config.update(version="v13", source_commit="synthetic", semantic_cache_sha256=cache_hash,
                      semantic_identity_sha256=digest(identity),
                      resolved_context_sha256=digest({part: defaults for part in split}))
        data.write_json("config.json", config)
        summary.update(dataset_revision=config["dataset_revision"], split_sha256=config["split_sha256"],
                       checkpoint_sha256=data.hash("best_cer.pt"), selection="minimum_validation_CER",
                       elapsed_training_seconds=20, peak_vram_mib=0, uwer_definition=UWER_DEFINITION)
        for part, (row,) in split.items():
            score = summary["partitions"][part]
            score.update(dataset_revision=config["dataset_revision"], split_sha256=config["split_sha256"],
                         checkpoint_sha256=summary["checkpoint_sha256"], version="v13", augmented=False)
            data.write_json(f"{part}_metrics.json", score)
            name = f"{part}_predictions.csv"
            with (self.folder / name).open(newline="") as stream:
                prediction, = csv.DictReader(stream)
            prediction.update(public_origin=row["partition"], source=row["source"],
                              sample_id=row["partition"] + "/" + row["file_name"])
            data.write_csv(name, [prediction])
        data.write_json("metrics.json", summary)
        data.write_json("split_audit.json", data.audit | {"group_disjoint": True})
        data.write_csv("history.csv", [dict(dict.fromkeys(V13_UNITS, 0), epoch=1, train_loss=0.1,
                                            train_ctc_loss=0.1, optimizer_steps=1, val_exact_rate=1)])
        for name in ("training_curves.png", "training_curves.svg"):
            (self.folder / name).write_bytes(b"synthetic curve")
        return cache

    def test_v13_cli_archives_train_cache_and_validates_every_digest(self):
        cache = self.make_v13()
        (self.folder / "source" / "temporary.pyc").write_bytes(b"excluded file")
        script = publish_v13.__file__
        argv = [script, "--run", str(self.folder), "--semantics", str(cache),
                "--destination", str(self.package)]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            runpy.run_path(script, run_name="__main__")
        with zipfile.ZipFile(self.package.with_suffix(".zip")) as archive:
            files = json.loads(archive.read("manifest.json"))["files"]
            self.assertEqual(set(archive.namelist()), set(files) | {"manifest.json"})
            self.assertNotIn("source/temporary.pyc", files)
            self.assertEqual(archive.read("semantics/train_targets.pt"), b"synthetic train targets")
            self.assertEqual(json.loads(archive.read("epochs.json"))["version"], "v13")
            self.assertIn("Synthetic group audit", archive.read("README.md").decode())
            for name, expected in files.items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), expected, name)
        with self.assertRaises(FileExistsError):
            publish_v13.package_v13(self.folder, cache, self.package)
        (self.package / "semantics" / "train_targets.pt").write_bytes(b"other cache")
        with self.assertRaisesRegex(ValueError, "Cache TRAIN du package modifie"):
            publish_hausa.load_run(self.package, require_group_disjoint=True)

    def test_v13_release_cannot_bypass_or_substitute_the_train_cache(self):
        cache = self.make_v13()
        with self.assertRaisesRegex(ValueError, "Pour V13"):
            publish_hausa.package_run(self.folder, self.package)
        (cache / "train_targets.pt").write_bytes(b"different targets")
        with self.assertRaisesRegex(ValueError, "Cache TRAIN different"):
            publish_v13.package_v13(self.folder, cache, self.package)
        self.assertFalse(self.package.exists())
        publish_hausa.write_model_card(self.folder)
        self.assertIn("AfriBERTa", (self.folder / "README.md").read_text(encoding="utf-8"))

    def test_v13_metadata_and_score_consistency(self):
        config, summary = semantic.PublishV13Tests().fixture(self.folder)
        audit = {"group_disjoint": True}
        for change, message in (
            ({"context_sha256": "other"}, "Contexte V13"),
            ({"resolved_context_sha256": "other"}, "Resolution"),
            ({"context_schema": {}}, "Schema contextuel"),
            ({"verified_contextual_annotations": 2}, "Annotations"),
            ({"context_coverage": {"train": {}}}, "Couverture du contexte"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                publish_v13.validate_v13_run(self.folder, config | change, summary, audit)
        for change, message in (
            ({"dataset_revision": "other"}, "desynchronise"),
            ({"evaluated_partition": "test"}, "Role ou definition"),
            ({"word_errors": 1}, "Compteur individuel"),
            ({"uwer": 0.1}, "Taux V13"),
        ):
            values = summary["partitions"]
            changed = {"train": values["train"] | change}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                publish_v13.validate_v13_run(self.folder, config, summary | {"partitions": values | changed}, audit)
        with self.assertRaisesRegex(ValueError, "audit des trois partitions"):
            publish_v13.validate_v13_run(self.folder, config, summary, {"group_disjoint": False})

    def test_v13_csv_rows_must_match_the_recorded_metadata_and_metrics(self):
        config, summary = semantic.PublishV13Tests().fixture(self.folder)
        for name, updates, message in (
            ("train_predictions.csv", {"sample_id": "unlisted"}, "predictions V13 incomplete"),
            ("train_predictions.csv", {"language": "unknown"}, "Metadonnee"),
            ("metrics.csv", {"partition": "other"}, "bilan incomplet"),
            ("metrics.csv", {"cer": 0.1}, "bilan different"),
        ):
            with self.subTest(updates=updates):
                with (self.folder / name).open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.data.write_csv(name, [rows[0] | updates, *rows[1:]])
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        publish_v13.validate_v13_run(self.folder, config, summary, {"group_disjoint": True})
                finally:
                    self.data.write_csv(name, rows)

    def test_incomplete_or_modified_release_is_refused_before_upload(self):
        client = Mock()
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(HfApi=client)}), redirect_stdout(io.StringIO()):
            publish_hausa.package_run(self.folder, self.package)
            path = self.package / "manifest.json"
            original = path.read_bytes()
            path.write_text(json.dumps(read(path) | {"author": "other"}))
            with self.assertRaisesRegex(ValueError, "Attribution"):
                publish_hausa.publish_package(self.package, "fixture/test")
            path.write_bytes(original)
            extra = self.package / "unexpected.txt"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "supplementaires"):
                publish_hausa.publish_package(self.package, "fixture/test")
            extra.unlink()
            (self.package / "best_cer.pt").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Empreinte"):
                publish_hausa.publish_package(self.package, "fixture/test")
        client.assert_not_called()

    def test_private_or_incomplete_remote_cannot_produce_a_receipt(self):
        api = Mock()
        api.upload_folder.return_value.oid = "sealed"
        receipt = self.data.root / "receipt.json"
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(HfApi=lambda: api)}), redirect_stdout(io.StringIO()):
            publish_hausa.package_run(self.folder, self.package)
            for private, message in ((True, "prive"), (False, "absent")):
                api.model_info.return_value = SimpleNamespace(private=private, siblings=[])
                with self.assertRaisesRegex(ValueError, message):
                    publish_hausa.publish_package(self.package, "fixture/test", receipt)
                api.model_info.assert_called_with("fixture/test", revision="sealed", files_metadata=True)
                self.assertFalse(receipt.exists())
