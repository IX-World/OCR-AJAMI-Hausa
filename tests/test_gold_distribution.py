# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Verify the publication scripts with temporary files and no external account."""
import hashlib
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts"


class PinnedSnapshots(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.snapshot = self.root / ("b" * 40)
        self.snapshot.mkdir()
        (self.snapshot / "source").mkdir()
        (self.snapshot / "source/model.py").write_bytes(b"# example\n")
        (self.snapshot / "README.md").write_bytes(b"Model card")
        self.script = SCRIPTS / "hf_release_checksums.py"
        self.lines = runpy.run_path(str(self.script))["manifest_lines"]

    def test_hashes_files_by_sorted_relative_path(self):
        lines = self.lines(self.snapshot, "example/ocr", self.snapshot.name, 2)
        self.assertEqual(lines, [
            f"# https://huggingface.co/example/ocr/tree/{self.snapshot.name}",
            hashlib.sha256(b"Model card").hexdigest() + "  README.md",
            hashlib.sha256(b"# example\n").hexdigest() + "  source/model.py",
        ])

    def test_wrong_revision_or_count_is_rejected(self):
        for revision, count in (("a" * 40, 2), (self.snapshot.name, 3), (self.snapshot.name, 1)):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "Instantané"):
                self.lines(self.snapshot, "example/ocr", revision, count)

    def test_cli_uses_only_the_pinned_public_revision_and_writes_utf8_lf(self):
        # The test checkout deliberately has no release inventory in CPU CI.
        inventory = {"hf-demo": {"repo": "example/ocr", "revision": self.snapshot.name, "files": 2}}
        output = self.root / "output" / "SHA256SUMS"
        argv = [str(self.script), "hf-demo", "--cache-dir", str(self.root), "--output", str(output)]
        original_read = Path.read_text

        def read(path, *args, **kwargs):
            if path.name == "huggingface-revisions.json":
                return json.dumps(inventory)
            return original_read(path, *args, **kwargs)

        with patch.object(Path, "read_text", read), patch.object(sys, "argv", argv), \
                patch("huggingface_hub.snapshot_download", return_value=self.snapshot) as fetch:
            runpy.run_path(str(self.script), run_name="__main__")
            fetch.assert_called_once_with(repo_id="example/ocr", revision=self.snapshot.name,
                                          token=False, cache_dir=self.root)
            expected = self.lines(self.snapshot, "example/ocr", self.snapshot.name, 2)
            self.assertEqual(output.read_bytes(), ("\n".join(expected) + "\n").encode())
            argv[1] = "unknown"
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                runpy.run_path(str(self.script), run_name="__main__")
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(fetch.call_count, 1)


class LegacyReleaseChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "models/v10"
        self.folder.mkdir(parents=True)
        self.checkpoint = self.folder / "best_cer_v10.pt"
        self.checkpoint.write_bytes(b"opaque fixture")
        self.digest = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        (self.folder / "checkpoint_sha256.txt").write_text(self.digest + "  best_cer_v10.pt\n")
        self.summary = self.root / "summary.md"

    def run_script(self, environment):
        with chdir(self.root), patch.dict(os.environ, environment, clear=True), redirect_stdout(io.StringIO()):
            runpy.run_path(str(SCRIPTS / "publish_v10.py"), run_name="__main__")

    @patch("huggingface_hub.HfApi")
    def test_no_upload_without_credentials_or_with_changed_weights(self, api):
        with self.assertRaisesRegex(RuntimeError, "HF_TOKEN"):
            self.run_script({})
        self.checkpoint.write_bytes(b"replaced")
        with self.assertRaisesRegex(RuntimeError, "SHA256"):
            self.run_script({"HF_TOKEN": "fixture"})
        api.assert_not_called()

    @patch("huggingface_hub.HfApi")
    def test_success_records_the_verified_digest_and_not_the_token(self, api):
        url = "https://example.invalid/commit/123"
        api.return_value.upload_folder.return_value.commit_url = url
        self.run_script({"HF_TOKEN": "dummy-only", "GITHUB_SHA": "a" * 40,
                         "GITHUB_STEP_SUMMARY": str(self.summary)})
        api.assert_called_once_with(token="dummy-only")
        request = api.return_value.upload_folder.call_args.kwargs
        self.assertEqual(request["repo_id"], "IntelligenceResearchLab/Hausa-OCR-AJAMI")
        self.assertEqual(request["folder_path"], Path("models/v10"))
        self.assertTrue(request["commit_message"].endswith("a" * 12))
        summary = self.summary.read_text(encoding="utf-8")
        self.assertIn(self.digest, summary)
        self.assertIn(url, summary)
        self.assertNotIn("dummy-only", summary)
