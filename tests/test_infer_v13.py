# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

import infer_v13
from hausa_ocr.semantic import digest, fit_context_schema, load_context
from hausa_ocr.v13 import SemanticCRNN
from prepare_hausa import sha256


class InferV13Tests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(temporary.name)
        (self.root / "source").mkdir()
        self.archived_source = self.root / "source" / "trial_info.txt"
        self.archived_source.write_text("Synthetic checkpoint fixture.\n", encoding="utf-8")
        self.vocab = {"<BLANK>": 0, "<UNK>": 1, "d": 2}
        self.write_json("vocab.json", self.vocab)
        self.split = {part: [{"source": "manuscript"}] for part in ("train", "validation", "test")}
        self.write_json("split.json", self.split)
        self.write_json("context.json", {
            "calendar": "CE", "schema_version": 1,
            "defaults": {"language": "ha", "evidence": "Synthetic fixture"},
            "sources": {},
        })
        _, contexts = load_context(self.root / "context.json", {"manuscript"})
        schema = fit_context_schema([{"source": "manuscript"}], contexts)
        self.config = {
            "version": "v13", "source_sha256": {self.archived_source.name: sha256(self.archived_source)},
            "vocab_sha256": sha256(self.root / "vocab.json"), "resolved_context_sha256": digest(contexts),
            "split_sha256": sha256(self.root / "split.json"), "context_schema": schema,
        }
        self.write_json("config.json", self.config)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            model = SemanticCRNN(len(self.vocab), schema)
            model.classifier.weight.zero_()
            model.classifier.bias.copy_(torch.tensor([-1., -1., 1.]))
        torch.save({"config": self.config, "vocab": self.vocab, "model_state_dict": model.state_dict()},
                   self.root / "best_cer.pt")
        self.write_json("test_metrics.json", {"checkpoint_sha256": sha256(self.root / "best_cer.pt")})
        self.image = self.root / "line.png"
        Image.new("RGB", (40, 100), color=(200, 190, 180)).save(self.image)

    def write_json(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def infer(self, source="manuscript", threads="1"):
        script = Path(infer_v13.__file__)
        argv = [str(script), "--model-dir", str(self.root), "--image", str(self.image),
                "--source", source, "--threads", threads]
        stdout = io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(sys, "path", list(sys.path)), contextlib.redirect_stdout(stdout):
            runpy.run_path(str(script), run_name="__main__")
        return stdout.getvalue()

    def test_cpu_inference_loads_its_checkpoint_and_decodes_repeated_frames(self):
        self.assertEqual(self.infer(), "d\n")

    def test_rejects_bad_checkpoint_digest_before_loading_model(self):
        self.write_json("test_metrics.json", {"checkpoint_sha256": "0" * 64})
        with patch("torch.load") as load, self.assertRaisesRegex(ValueError, "Checkpoint V13"):
            self.infer()
        load.assert_not_called()

    def test_rejects_changed_archive_source_and_vocabulary(self):
        original = self.archived_source.read_bytes()
        self.archived_source.write_bytes(original + b"An updated note.\n")
        with self.assertRaisesRegex(ValueError, "Code archive modifie"):
            self.infer()
        self.archived_source.write_bytes(original)
        self.write_json("vocab.json", {**self.vocab, "a": 3})
        with self.assertRaisesRegex(ValueError, "Vocabulaire modifie"):
            self.infer()

    def test_rejects_unknown_source_invalid_threads_and_incompatible_config(self):
        with self.assertRaisesRegex(ValueError, "source inconnue"):
            self.infer(source="other")
        with self.assertRaisesRegex(ValueError, "threads doit etre positif"):
            self.infer(threads="0")
        self.write_json("config.json", {**self.config, "note": "An incompatible configuration."})
        with self.assertRaisesRegex(ValueError, "Configuration du checkpoint incompatible"):
            self.infer()

    def test_rejects_archive_entries_outside_source_directory(self):
        self.write_json("config.json", {**self.config, "source_sha256": {"../vocab.json": self.config["vocab_sha256"]}})
        with self.assertRaisesRegex(ValueError, "Chemin de source archive invalide"):
            self.infer()

    def test_rejects_lines_too_wide_to_resize(self):
        Image.new("L", (180, 1)).save(self.image)
        with patch("torch.load") as load, self.assertRaisesRegex(ValueError, "Image trop large"):
            self.infer()
        load.assert_not_called()

    def test_requires_the_frozen_split_even_if_documentary_sources_are_unchanged(self):
        self.write_json("split.json", {**self.split, "train": [{"source": "manuscript", "note": "changed"}]})
        with patch("torch.load") as load, self.assertRaisesRegex(ValueError, "Split V13 modifie"):
            self.infer()
        load.assert_not_called()

    def test_checks_hashed_split_and_vocabulary_structures(self):
        invalid_split = {**self.split, "test": [{"source": ""}]}
        self.write_json("split.json", invalid_split)
        self.write_json("config.json", {**self.config, "split_sha256": sha256(self.root / "split.json")})
        with self.assertRaisesRegex(ValueError, "Source documentaire invalide"):
            self.infer()

        self.write_json("split.json", self.split)
        self.write_json("vocab.json", {**self.vocab, "d": 1})
        self.write_json("config.json", {**self.config, "vocab_sha256": sha256(self.root / "vocab.json")})
        with self.assertRaisesRegex(ValueError, "Vocabulaire CTC invalide"):
            self.infer()

    def test_checks_schema_against_training_metadata_before_loading_checkpoint(self):
        wrong_schema = {**self.config["context_schema"], "localities": [None, "other"]}
        self.write_json("config.json", {**self.config, "context_schema": wrong_schema})
        with patch("torch.load") as load, self.assertRaisesRegex(ValueError, "Schema contextuel V13"):
            self.infer()
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
