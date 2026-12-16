# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx
import install_local

ROOT = Path(__file__).resolve().parents[1]


def run_cli(filename, *arguments):
    script = str(ROOT / filename)
    with patch.object(sys, "argv", [script, *map(str, arguments)]), redirect_stdout(io.StringIO()):
        runpy.run_path(script, run_name="__main__")


class UnpackHausaTests(unittest.TestCase):
    def test_extracts_the_only_archive_with_its_directory_structure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_dir = root / "assets"
            archive_dir.mkdir()
            with zipfile.ZipFile(archive_dir / "synthetic.zip", "w") as archive:
                archive.writestr("manifest.json", '{"version": "synthetic"}')
                archive.writestr("reports/results.txt", "synthetic result")
            output = root / "unpacked"

            run_cli(".github/scripts/unpack_hausa.py", archive_dir, output)

            self.assertEqual(json.loads((output / "manifest.json").read_text(encoding="utf-8")), {
                "version": "synthetic",
            })
            self.assertEqual((output / "reports" / "results.txt").read_text(encoding="utf-8"), "synthetic result")

    def test_requires_exactly_one_archive_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive_dir = Path(temporary)
            output = archive_dir / "unpacked"
            for names in ((), ("first.zip", "second.zip")):
                with self.subTest(archives=names):
                    for name in names:
                        with zipfile.ZipFile(archive_dir / name, "w") as archive:
                            archive.writestr("manifest.json", "{}")
                    with self.assertRaisesRegex(SystemExit, "Une archive ZIP exactement"):
                        run_cli(".github/scripts/unpack_hausa.py", archive_dir, output)
                    self.assertFalse(output.exists())

    def test_refuses_paths_that_collide_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive_dir = Path(temporary)
            output = archive_dir / "unpacked"
            cases = (
                (("manifest.json", "reports/Scores.txt", "reports/scores.txt"), "Chemins en double"),
                (("manifest.json", "reports", "reports/results.txt"), "Collision"),
                (("reports/results.txt",), "Manifeste absent"),
            )
            for names, message in cases:
                with self.subTest(names=names):
                    with zipfile.ZipFile(archive_dir / "synthetic.zip", "w") as archive:
                        for name in names:
                            archive.writestr(name, "synthetic data")
                    with self.assertRaisesRegex(SystemExit, message):
                        run_cli(".github/scripts/unpack_hausa.py", archive_dir, output)
                    self.assertFalse(output.exists())


class InstallLocalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.repo = self.base / "OCR-AJAMI-Hausa"
        (self.repo / "configs").mkdir(parents=True)
        self.template = self.repo / "configs" / "v13_context.json"
        self.template.write_text('{"source": "synthetic template"}\n', encoding="utf-8")

    def install(self):
        with (
            patch.object(install_local, "__file__", str(self.repo / "install_local.py")),
            patch.object(sys, "argv", ["install_local.py", "--base", str(self.base)]),
            patch.object(install_local.subprocess, "run") as git,
            redirect_stdout(io.StringIO()),
        ):
            install_local.main()
            return git.call_args_list

    def test_installs_shortcuts_and_preserves_a_user_context_on_reinstall(self):
        commands = self.install()

        context = self.base / "v13_context.json"
        self.assertEqual(context.read_bytes(), self.template.read_bytes())
        shortcut = self.base / "lancer_v12.cmd"
        self.assertEqual(
            shortcut.read_bytes(),
            b'@echo off\r\ncall "%~dp0OCR-AJAMI-Hausa\\lancer_v12.cmd" %*\r\nexit /b %errorlevel%\r\n',
        )
        self.assertTrue((self.base / "lancer_v14_a.cmd").is_file())
        self.assertEqual([call.args[0][:5] for call in commands], [
            ["git", "-C", str(self.repo), "config", "user.name"],
            ["git", "-C", str(self.repo), "config", "user.email"],
        ])

        context.write_text('{"source": "user context"}\n', encoding="utf-8")
        self.install()
        self.assertEqual(json.loads(context.read_text(encoding="utf-8")), {"source": "user context"})

    def test_does_not_replace_an_existing_different_shortcut(self):
        shortcut = self.base / "run_v9_v12.cmd"
        shortcut.write_bytes(b"custom local command\n")

        with self.assertRaisesRegex(FileExistsError, "Un autre raccourci existe"):
            self.install()

        self.assertEqual(shortcut.read_bytes(), b"custom local command\n")

    def test_sparse_checkout_recovers_context_before_installing_shortcuts(self):
        template_data = self.template.read_bytes()
        self.template.unlink()

        def run_git(args, **kwargs):
            if args[3:] == ["config", "--bool", "core.sparseCheckout"]:
                return subprocess.CompletedProcess(args, 0, stdout="true")
            if args[3:] == ["sparse-checkout", "add", "configs"]:
                self.template.write_bytes(template_data)
            return subprocess.CompletedProcess(args, 0)

        with (
            patch.object(install_local, "__file__", str(self.repo / "install_local.py")),
            patch.object(sys, "argv", ["install_local.py", "--base", str(self.base)]),
            patch.object(install_local.subprocess, "run", side_effect=run_git) as git,
            redirect_stdout(io.StringIO()),
        ):
            install_local.main()

        self.assertEqual((self.base / "v13_context.json").read_bytes(), template_data)
        self.assertTrue((self.base / "lancer_v13.cmd").is_file())
        git.assert_any_call(["git", "-C", str(self.repo), "sparse-checkout", "add", "configs"], check=True)

    def test_missing_context_template_reports_how_to_recover(self):
        self.template.unlink()
        with (
            patch.object(install_local, "__file__", str(self.repo / "install_local.py")),
            patch.object(sys, "argv", ["install_local.py", "--base", str(self.base)]),
            patch.object(install_local.subprocess, "run", return_value=subprocess.CompletedProcess(
                ["git"], returncode=0, stdout="false\n",
            )) as git,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "configs/v13_context.json"):
                install_local.main()
            git.assert_called_once_with(
                ["git", "-C", str(self.repo), "config", "--bool", "core.sparseCheckout"],
                capture_output=True,
                text=True,
            )


class PublishGitHubReleaseTests(unittest.TestCase):
    REPO = "IX-World/OCR-AJAMI-Hausa"
    TAG = "v12-synthetic-fixture"
    COMMIT = "abcd" * 10
    RELEASE_URL = "https://example.invalid/synthetic-release"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.package = root / "synthetic-release.zip"
        self.card = root / "model-card.md"
        self.notes = root / "notes.md"
        self.receipt = root / "receipts" / "synthetic.json"
        self.card.write_bytes(b"# Synthetic model card\n")
        self.notes.write_text("Synthetic release notes.\n", encoding="utf-8")
        protocol = {
            "separation_unit": "source_and_known_scribe",
            "source_to_group": {},
            "public_test_unchanged": False,
            "all_usable_images_used": True,
        }
        splits = {}
        for source, part in enumerate(("train", "validation", "test"), start=3):
            group = f"source_{source}"
            protocol["source_to_group"][str(source)] = group
            splits[part] = [{
                "partition": "test" if part == "test" else "train",
                "split": part,
                "file_name": f"{part}.png",
                "pixel_sha256": hashlib.sha256(part.encode()).hexdigest(),
                "source": str(source),
                "group_id": group,
            }]
        contents = {
            "protocol.json": json.dumps(protocol).encode(),
            "split.json": json.dumps(splits).encode(),
            self.card.name: self.card.read_bytes(),
        }
        manifest = {
            "author": "IX-World",
            "version": "v12",
            "files": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
        }
        with zipfile.ZipFile(self.package, "w") as archive:
            for name, data in contents.items():
                archive.writestr(name, data)
            archive.writestr("manifest.json", json.dumps(manifest))

    def remote_asset(self, path):
        data = path.read_bytes()
        return {
            "name": path.name,
            "state": "uploaded",
            "size": len(data),
            "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            "browser_download_url": f"https://example.invalid/{path.name}",
        }

    def publish(self, handler, *flags):
        client_type = httpx.Client
        transport = httpx.MockTransport(handler)

        def offline_client(**options):
            return client_type(transport=transport, **options)

        with patch.dict(os.environ, {"GH_TOKEN": "synthetic-fixture-token"}), patch(
            "httpx.Client", side_effect=offline_client,
        ):
            run_cli(
                "publish_github_release.py",
                "--tag", self.TAG,
                "--commit", self.COMMIT,
                "--title", "Synthetic fixture",
                "--asset", self.package,
                "--extra-asset", self.card,
                "--body-file", self.notes,
                "--receipt", self.receipt,
                *flags,
            )

    def test_creates_release_uploads_both_assets_then_updates_notes(self):
        calls = []
        release = {
            "id": 8,
            "upload_url": "https://uploads.github.com/synthetic{?name,label}",
            "html_url": self.RELEASE_URL,
            "assets": [],
        }

        def handler(request):
            method, path = request.method, request.url.path
            calls.append((method, path))
            if (method, path) == ("GET", "/user"):
                return httpx.Response(200, json={"login": "IX-World"})
            if (method, path) == ("GET", f"/repos/{self.REPO}/releases/tags/{self.TAG}"):
                return httpx.Response(404)
            if (method, path) == ("POST", f"/repos/{self.REPO}/releases"):
                payload = json.loads(request.read())
                self.assertEqual(payload["tag_name"], self.TAG)
                self.assertEqual(payload["target_commitish"], self.COMMIT)
                self.assertEqual(payload["body"], self.notes.read_text(encoding="utf-8"))
                self.assertFalse(payload["draft"])
                return httpx.Response(201, json=release)
            if (method, path) == ("POST", "/synthetic"):
                asset_path = {path.name: path for path in (self.package, self.card)}[request.url.params["name"]]
                self.assertEqual(request.read(), asset_path.read_bytes())
                asset = self.remote_asset(asset_path)
                self.assertEqual(request.url.params["label"], asset["digest"])
                self.assertEqual(int(request.headers["Content-Length"]), asset["size"])
                return httpx.Response(201, json=asset)
            if (method, path) == ("PATCH", f"/repos/{self.REPO}/releases/8"):
                self.assertEqual(json.loads(request.read()), {"body": self.notes.read_text(encoding="utf-8")})
                return httpx.Response(200, json=release)
            self.fail(f"Unexpected stub request {method} {path}")

        self.publish(handler, "--update-notes")

        self.assertEqual(calls, [
            ("GET", "/user"),
            ("GET", f"/repos/{self.REPO}/releases/tags/{self.TAG}"),
            ("POST", f"/repos/{self.REPO}/releases"),
            ("POST", "/synthetic"),
            ("POST", "/synthetic"),
            ("PATCH", f"/repos/{self.REPO}/releases/8"),
        ])
        receipt = json.loads(self.receipt.read_text(encoding="utf-8"))
        self.assertEqual(receipt["release_url"], self.RELEASE_URL)
        self.assertEqual(receipt["asset_sha256"], self.remote_asset(self.package)["digest"].removeprefix("sha256:"))
        self.assertEqual(receipt["additional_assets"][0]["asset_url"], self.remote_asset(self.card)["browser_download_url"])

    def test_existing_assets_are_reused_and_different_content_is_rejected(self):
        for matches in (True, False):
            with self.subTest(matches=matches):
                existing = self.remote_asset(self.package)
                if not matches:
                    existing["digest"] = "sha256:" + hashlib.sha256(b"another ordinary file").hexdigest()
                release = {
                    "draft": False,
                    "prerelease": False,
                    "html_url": self.RELEASE_URL,
                    "assets": [existing, self.remote_asset(self.card)],
                }
                calls = []

                def handler(request):
                    calls.append((request.method, request.url.path))
                    if request.method == "GET" and request.url.path == "/user":
                        return httpx.Response(200, json={"login": "IX-World"})
                    if request.method == "GET" and request.url.path == f"/repos/{self.REPO}/releases/tags/{self.TAG}":
                        return httpx.Response(200, json=release)
                    self.fail(f"Unexpected stub request {request.method} {request.url.path}")

                if matches:
                    self.publish(handler)
                    self.assertTrue(self.receipt.is_file())
                    self.receipt.unlink()
                else:
                    with self.assertRaisesRegex(ValueError, "Un asset de contenu different existe"):
                        self.publish(handler)
                    self.assertFalse(self.receipt.exists())
                self.assertEqual(calls, [
                    ("GET", "/user"),
                    ("GET", f"/repos/{self.REPO}/releases/tags/{self.TAG}"),
                ])
