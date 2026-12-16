# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
import json
import runpy
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
expected_checksum = runpy.run_path(str(ROOT / ".github/scripts/check_publication.py"))["expected_checksum"]
TAG = "v12-hausa-all-grouped-20261018"
ASSET = "hausa-v12-all-grouped-20261018.zip"
REPO = "IntelligenceResearchLab/Hausa-OCR-AJAMI-v12-20261015"


class PublicationInputsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        (self.directory / TAG).mkdir()
        (self.directory / "huggingface-revisions.json").write_text(
            json.dumps({"hf-v12": {"repo": REPO}}), encoding="utf-8"
        )
        self.checksums = self.directory / TAG / "SHA256SUMS"
        self.record = f"{'a' * 64}  {ASSET}\n"
        self.checksums.write_text(self.record, encoding="utf-8")

    def test_exact_release_supplies_only_the_approved_archive_hash(self):
        self.assertEqual(expected_checksum(TAG, ASSET, REPO, self.directory), f"{'a' * 64}  artifact/{ASSET}")

    def test_rejects_unlisted_or_mismatched_metadata(self):
        for args in (
            ("../" + TAG, ASSET, REPO), (TAG + "\n", ASSET, REPO), (TAG, "*.zip", REPO),
            (TAG, ASSET.replace("v12", "v11"), REPO), (TAG, ASSET, REPO.replace("v12", "v13")),
            (TAG, ASSET, "other/model"), (TAG.replace("v12", "v14"), ASSET.replace("v12", "v14"), REPO),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                expected_checksum(*args, self.directory)

    def test_requires_exactly_one_valid_hash(self):
        for data in ("", self.record * 2, self.record.replace("a" * 64, "z" * 64)):
            self.checksums.write_text(data, encoding="utf-8")
            with self.subTest(data=data), self.assertRaises(ValueError):
                expected_checksum(TAG, ASSET, REPO, self.directory)
