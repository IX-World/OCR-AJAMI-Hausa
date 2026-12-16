# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""CPU regressions for training arguments and V12 to V14 provenance."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import train_hausa
import train_v13
import train_v14


class FrozenCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "initial.pt"
        self.vocab = {"<BLANK>": 0, "a": 1}
        self.report = {"split_sha256": "split", "vocab_sha256": "vocab", "counts": {"train": 1}}
        root = Path(train_v14.__file__).parent
        hashes = {
            name: hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in ("hausa_ocr/models.py", "hausa_ocr/augmentations.py")
        }
        self.config = dict(self.report, version="v12", source_sha256=hashes, channels=2,
                           cnn_convolutions=9, cnn_dropout=0.05)
        self.checkpoint = {"config": self.config, "epoch": 50, "vocab": self.vocab}

    def save_and_load(self):
        torch.save(self.checkpoint, self.path)
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with patch.object(train_v14, "V12_CHECKPOINT_SHA256", digest):
            return train_v14.load_v12(self.path, self.vocab, self.report)

    def test_only_the_exact_notice_can_precede_the_archived_bytes(self):
        original = b"example = 42\n"
        digest = hashlib.sha256(original).hexdigest()
        notice = b"# SPDX-FileCopyrightText: 2026 APEX\n# SPDX-License-Identifier: MIT\n"
        for valid in (original, notice + original, (notice + original).replace(b"\n", b"\r\n")):
            self.assertTrue(train_v14.matches_v12_source(valid, digest))
        for unexpected in (
            notice.replace(b"APEX", b"OTHER") + original,
            notice + notice + original,
            notice + b"\n" + original,
            notice + original.replace(b"42", b"43"),
            notice + original + b"# changed\n",
        ):
            with self.subTest(data=unexpected):
                self.assertFalse(train_v14.matches_v12_source(unexpected, digest))

    def test_exact_snapshot_roundtrip(self):
        self.assertEqual(self.save_and_load(), self.checkpoint)

    def test_wrong_digest_prevents_deserialization(self):
        self.path.write_bytes(b"synthetic file with a different digest")
        with patch.object(torch, "load") as load, self.assertRaisesRegex(ValueError, "checkpoint V12"):
            train_v14.load_v12(self.path, self.vocab, self.report)
        load.assert_not_called()

    def test_incompatible_source_stops_reuse(self):
        self.config["source_sha256"]["hausa_ocr/models.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "recette V12"):
            self.save_and_load()

    def test_incompatible_architecture_or_split_stops_reuse(self):
        for key, value in (("channels", 1), ("cnn_dropout", 0.1), ("split_sha256", "different")):
            with self.subTest(key=key), patch.dict(self.config, {key: value}), \
                    self.assertRaisesRegex(ValueError, "incompatibles"):
                self.save_and_load()


class TrainingArgumentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "trial"

    def invoke(self, module, *args):
        argv = [module.__file__, "--output", str(self.output), *args]
        with patch.object(sys, "argv", argv):
            module.main()

    def test_bad_arguments_are_rejected_before_training(self):
        cases = [
            (train_hausa, ["--version", "v12", "--test-only", "--resume"], "seule action"),
            (train_hausa, ["--version", "v10", "--learning-rate", "0"], "learning-rate"),
            (train_hausa, ["--version", "v11", "--epochs", "1", "--min-epochs", "2"], "min-epochs"),
            (train_hausa, ["--version", "v12", "--batch-size", "0"], "batch-size"),
            (train_hausa, ["--version", "v12", "--show-examples", "-1"], "show-examples"),
            (train_v13, ["--resume", "--check-only"], "lancement neuf"),
            (train_v13, ["--accumulate", "0"], "entiers positifs"),
            (train_v13, ["--weight-decay", "-1"], "apprentissage"),
            (train_v14, [], "trial"),
            (train_v14, ["--trial", "B", "--resume", "--evaluate-test"], "seule action"),
            (train_v14, ["--trial", "C", "--batch-size", "0"], "positif"),
            (train_v14, ["--trial", "D", "--mwer-nbest", "9", "--mwer-beam-width", "4"], "invalides"),
            (train_v14, ["--trial", "D", "--mwer-temperature", "nan"], "invalides"),
        ]
        for module, args, fragment in cases:
            errors = io.StringIO()
            with self.subTest(args=args), contextlib.redirect_stderr(errors):
                with self.assertRaises(SystemExit) as exc:
                    self.invoke(module, *args)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(fragment, errors.getvalue())
                self.assertFalse(self.output.exists())

    def test_missing_initial_checkpoint(self):
        with self.assertRaisesRegex(FileNotFoundError, "checkpoint absent"):
            self.invoke(train_hausa, "--version", "v12", "--finetune-from", str(self.root / "missing.pt"))

    def test_resume_preserves_trial_parameters_and_final_metrics(self):
        self.output.mkdir()
        config = dict(train_v14.DEFAULTS, trial="C", max_epochs=30)
        (self.output / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.invoke(train_v14, "--trial", "A")
        for args, reason in ((["--trial", "A"], "melanger"), (["--trial", "C", "--seed", "1"], "conserver")):
            errors = io.StringIO()
            with self.subTest(args=args), contextlib.redirect_stderr(errors):
                with self.assertRaises(SystemExit):
                    self.invoke(train_v14, "--resume", *args)
                self.assertIn(reason, errors.getvalue())
        metrics = self.output / "metrics.json"
        metrics.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "termine"):
            self.invoke(train_v14, "--trial", "C", "--resume")
        self.assertEqual(metrics.read_bytes(), b"{}")

    def test_unavailable_cuda_never_silently_changes_the_device(self):
        with patch("torch.cuda.is_available", return_value=False), patch("torch.set_num_threads"):
            for module, args in ((train_hausa, ["--version", "v12"]), (train_v13, []),
                                 (train_v14, ["--trial", "D"])):
                with self.subTest(module=module.__name__), self.assertRaisesRegex(RuntimeError, "CUDA"):
                    self.invoke(module, "--device", "cuda", *args)
        self.assertFalse(self.output.exists())
