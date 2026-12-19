# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Offline regression tests for the CI package policy."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/audit_pins.py"
SPEC = importlib.util.spec_from_file_location("audit_pins", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class TestPackagePolicy(unittest.TestCase):
    def test_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tests").mkdir()
            (root / ".github/workflows").mkdir(parents=True)
            (root / "requirements-hausa.txt").write_text("# CPU\nx==1.0\n")
            (root / "requirements-v13-semantic.txt").write_text("x==2.0\n")
            fuzz = root / "tests/requirements-fuzz.txt"
            fuzz.write_text("f==3 --hash=sha256:" + "0" * 64)
            (root / ".github/workflows/tests.yml").write_text(
                "run: python -m pip install b==4.2 c==5\n"
            )
            self.assertEqual(audit.read_pins(root), [
                ("b", "4.2"), ("c", "5"), ("f", "3"), ("x", "1.0"), ("x", "2.0")
            ])
            fuzz.write_text("f>=3")
            with self.assertRaises(ValueError):
                audit.read_pins(root)

    def test_osv_accepts_empty_results_and_queries_exact_versions(self):
        stream = io.BytesIO(b'{"results":[{}]}')
        with patch.object(audit.urllib.request, "urlopen", return_value=stream) as send:
            audit.check([("sample", "1.2")])
        query = json.loads(send.call_args.args[0].data)["queries"][0]
        self.assertEqual(query, {"package": {"ecosystem": "PyPI", "name": "sample"},
                                 "version": "1.2"})

    def test_all_findings_and_incomplete_results_block(self):
        for result in ([], [{"error": "failed"}], [{"next_page_token": "more"}],
                       [{"vulns": None}], [{"vulns": [{"id": "MAL-fixture"}]}],
                       [{"vulns": [{"id": "GHSA-fixture"}]}]):
            stream = io.BytesIO(json.dumps({"results": result}).encode())
            with self.subTest(result=result), patch.object(
                audit.urllib.request, "urlopen", return_value=stream
            ), self.assertRaises(ValueError):
                audit.check([("sample", "1.2")])

    def test_osv_unavailable_blocks(self):
        with patch.object(audit.urllib.request, "urlopen", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                audit.check([("sample", "1.2")])
