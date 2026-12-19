# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
import hashlib
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET_REPOSITORY = "IntelligenceResearchLab/Hausa"
PINNED_REVISION = "abcd" * 10


def run_cli(filename, *arguments):
    with patch.object(sys, "argv", [filename, *map(str, arguments)]), redirect_stdout(io.StringIO()):
        runpy.run_path(str(ROOT / filename), run_name="__main__")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_metadata(directory, rows):
    metadata = directory / "metadata.jsonl"
    metadata.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return metadata


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class DownloadHausaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.destination = Path(temporary.name) / "dataset"

    def fake_snapshot(self, **arguments):
        root = Path(arguments["local_dir"])
        train = root / "data" / "train"
        test = root / "data" / "test"
        train.mkdir(parents=True)
        test.mkdir(parents=True)
        Image.new("L", (8, 8), 90).save(train / "train.png")
        Image.new("L", (8, 8), 130).save(train / "unreferenced.png")
        Image.new("L", (8, 8), 170).save(test / "test.png")
        write_metadata(train, [
            {"file_name": "train.png", "transcript": "a", "source": "3"},
            {"file_name": "train.png", "transcript": "a", "source": "3"},
            {"file_name": "missing.png", "transcript": "b", "source": "3"},
        ])
        write_metadata(test, [{"file_name": "test.png", "transcript": "c", "source": "4"}])

    def download(self, *, incomplete=False):
        names = [
            "data/train/train.png",
            "data/train/unreferenced.png",
            "data/train/metadata.jsonl",
            "data/test/test.png",
            "data/test/metadata.jsonl",
        ]
        if incomplete:
            names.append("README.md")
        siblings = [SimpleNamespace(rfilename=name, size=1 if name.endswith(".png") else None) for name in names]
        with (
            patch.dict(os.environ),
            patch("huggingface_hub.HfApi") as hf_api,
            patch("huggingface_hub.snapshot_download", side_effect=self.fake_snapshot) as snapshot,
        ):
            hf_api.return_value.dataset_info.return_value = SimpleNamespace(sha=PINNED_REVISION, siblings=siblings)
            arguments = ("--destination", self.destination, "--revision", "test-ref")
            if incomplete:
                with self.assertRaisesRegex(RuntimeError, "Telechargement incomplet"):
                    run_cli("download_hausa_latest.py", *arguments)
            else:
                run_cli("download_hausa_latest.py", *arguments)
            hf_api.return_value.dataset_info.assert_called_once_with(
                DATASET_REPOSITORY, revision="test-ref", files_metadata=True,
            )
            snapshot.assert_called_once_with(
                repo_id=DATASET_REPOSITORY,
                repo_type="dataset",
                revision=PINNED_REVISION,
                local_dir=str(self.destination.resolve()),
                max_workers=4,
            )
        return read_json(self.destination / "download_report.json")

    def test_download_freezes_revision_and_reports_metadata_quality(self):
        report = self.download()

        self.assertEqual(report["revision"], PINNED_REVISION)
        self.assertEqual(report["repository_file_count"], 5)
        self.assertEqual(report["missing_repository_files"], [])
        self.assertEqual(report["splits"]["train"], {
            "metadata_rows": 3,
            "png_images": 2,
            "valid_unique_references": 1,
            "missing_paths": ["missing.png"],
            "duplicate_file_names": {"train.png": 2},
            "unreferenced_images": ["unreferenced.png"],
        })
        self.assertEqual(report["splits"]["test"]["valid_unique_references"], 1)

    def test_missing_repository_file_fails_after_writing_download_report(self):
        report = self.download(incomplete=True)
        self.assertEqual(report["missing_repository_files"], ["README.md"])
        self.assertEqual(report["repository_file_count"], 6)


class PrepareGroupedHausaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.dataset = root / "dataset"
        self.base = root / "base_protocol"
        self.output = root / "grouped"
        self.base.mkdir()
        (self.dataset / "data" / "train").mkdir(parents=True)
        (self.dataset / "data" / "test").mkdir()

        fixtures = (
            ("train", "train", "one.png", "1", "a"),
            ("train", "train", "two.png", "2", "b"),
            ("train", "train", "three.png", "3", "z"),
            ("train", "train", "four_train.png", "4", "e"),
            ("validation", "train", "five.png", "5", "x"),
            ("test", "test", "four_test.png", "4", "ɗ"),
        )
        self.all_names = {name for _, _, name, _, _ in fixtures}
        splits = {part: [] for part in ("train", "validation", "test")}
        metadata = {part: [] for part in ("train", "test")}
        for color, (part, origin, name, source, transcript) in enumerate(fixtures, start=90):
            path = self.dataset / "data" / origin / name
            image = Image.new("L", (32, 96), color)
            image.save(path)
            row = {"file_name": name, "source": source, "transcript": transcript}
            metadata[origin].append(row)
            splits[part].append(dict(
                row,
                partition=origin,
                width=image.width,
                height=image.height,
                file_sha256=digest(path),
                pixel_sha256=hashlib.sha256(str(image.size).encode("ascii") + image.tobytes()).hexdigest(),
            ))
        self.train_metadata = write_metadata(self.dataset / "data" / "train", metadata["train"])
        test_metadata = write_metadata(self.dataset / "data" / "test", metadata["test"])
        (self.dataset / "README.md").write_text("Deterministic synthetic fixture.\n", encoding="utf-8")
        write_json(self.base / "split.json", splits)
        write_json(self.base / "vocab.json", {"<BLANK>": 0, "<UNK>": 1, "a": 2})
        write_json(self.base / "quarantine.json", [])
        write_json(self.base / "protocol.json", {
            "split_sha256": digest(self.base / "split.json"),
            "vocab_sha256": digest(self.base / "vocab.json"),
            "corrected_train_metadata_sha256": digest(self.train_metadata),
            "test_metadata_sha256": digest(test_metadata),
            "public_test_unchanged": True,
        })

    def prepare(self, *flags):
        run_cli(
            "prepare_hausa_grouped.py",
            "--dataset", self.dataset,
            "--base-protocol", self.base,
            "--output", self.output,
            *flags,
        )
        return read_json(self.output / "protocol.json"), read_json(self.output / "split.json")

    def test_grouped_preparation_keeps_public_test_and_holds_out_shared_group(self):
        report, splits = self.prepare()

        self.assertTrue(report["public_test_unchanged"])
        self.assertEqual(report["counts"], {"train": 3, "validation": 1, "test": 1})
        self.assertEqual(report["group_assignment"], {
            "train": ["source_5", "sources_1_2"],
            "validation": ["source_3"],
            "test": ["source_4"],
        })
        self.assertEqual([row["file_name"] for row in splits["test"]], ["four_test.png"])
        self.assertEqual(report["unseen_characters"], {"validation": ["z"], "test": ["ɗ"]})
        self.assertEqual(read_json(self.output / "vocab.json"), {
            "<BLANK>": 0, "<UNK>": 1, "a": 2, "b": 3, "x": 4,
        })
        exclusions = read_json(self.output / "excluded_public_train.json")
        self.assertEqual([row["file_name"] for row in exclusions], ["four_train.png"])
        self.assertEqual(report["split_sha256"], digest(self.output / "split.json"))

    def test_all_images_keeps_every_example_and_original_partition_provenance(self):
        report, splits = self.prepare("--all-images")

        self.assertFalse(report["public_test_unchanged"])
        self.assertTrue(report["original_public_partition_retained_as_provenance"])
        self.assertTrue(report["all_usable_images_used"])
        self.assertEqual(read_json(self.output / "excluded_public_train.json"), [])
        self.assertEqual(
            {row["file_name"] for rows in splits.values() for row in rows},
            self.all_names,
        )
        self.assertEqual(sum(map(len, splits.values())), len(self.all_names))
        group_sets = {part: {row["group_id"] for row in rows} for part, rows in splits.items()}
        self.assertEqual(sum(map(len, group_sets.values())), len(set.union(*group_sets.values())))
        for part, rows in splits.items():
            for row in rows:
                self.assertEqual(row["split"], part)
                self.assertEqual(row["partition"], "test" if row["file_name"] == "four_test.png" else "train")

    def test_changed_metadata_rejects_preparation_before_creating_output(self):
        with self.train_metadata.open("a", encoding="utf-8") as stream:
            stream.write("\n")

        with self.assertRaisesRegex(ValueError, "Metadonnees du corpus modifiees"):
            self.prepare()

        self.assertFalse(self.output.exists())
