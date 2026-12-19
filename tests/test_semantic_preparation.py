# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import prepare_v13_semantics as preparation
from hausa_ocr import semantic
from prepare_hausa import sha256
from train_v13 import load_semantics


class WhitespaceTokenizer:
    """Expose predictable token IDs and reference offsets for an offline teacher."""

    def __init__(self):
        self.batches = []

    def ids_and_spans(self, text):
        words = text.split()
        ids = [0] + [10 + ord(word[0]) for word in words] + [2]
        spans, cursor = [(0, 0)], 0
        for word in words:
            start = text.index(word, cursor)
            cursor = start + len(word)
            spans.append((start, cursor))
        return ids, spans + [(0, 0)]

    def __call__(self, texts, **kwargs):
        self.batches.append(texts)
        rows = [self.ids_and_spans(text) for text in texts]
        width = max(len(ids) for ids, _ in rows)
        result = dict(input_ids=[], attention_mask=[], offset_mapping=[], special_tokens_mask=[])
        for ids, spans in rows:
            padding = width - len(ids)
            result["input_ids"].append(ids + [0] * padding)
            result["attention_mask"].append([1] * len(ids) + [0] * padding)
            result["offset_mapping"].append(spans + [(0, 0)] * padding)
            result["special_tokens_mask"].append([1] + [0] * (len(ids) - 2) + [1] * (1 + padding))
        return {key: torch.tensor(value) for key, value in result.items()}


def teacher(input_ids, attention_mask):
    del attention_mask
    return SimpleNamespace(last_hidden_state=torch.nn.functional.one_hot(input_ids, num_classes=768).float())


class SemanticPreparationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.protocol = self.root / "protocol"
        self.protocol.mkdir()
        self.output = self.root / "semantics"
        self.checkpoint = self.output / "train_targets.pt"
        self.manifest = self.output / "manifest.json"
        self.context = self.root / "context.json"
        self.annotations = self.root / "input.jsonl"
        spec = {
            "train": [
                ("3", "first", "da"),
                ("3", "second", "da"),
                ("3", "annotated", "da"),
                ("4", "unknown", "unknown-language"),
            ],
            "validation": [("5", "validation", "validation-only")],
            "test": [("6", "test", "test-only")],
        }
        self.splits = {}
        for role, records in spec.items():
            public = "test" if role == "test" else "train"
            self.splits[role] = [
                dict(partition=public, split=role, file_name=name + ".png", transcript=text,
                     source=source, pixel_sha256=name, group_id=source)
                for source, name, text in records
            ]
        rows = [row for part in self.splits.values() for row in part]
        groups = {row["source"]: row["group_id"] for row in rows}
        self.write(self.protocol / "split.json", self.splits)
        self.write(self.protocol / "vocab.json", {"<BLANK>": 0, "<UNK>": 1, "d": 2, "a": 3})
        self.write(self.protocol / "source_groups.json", groups)
        self.report = dict(
            counts={role: len(part) for role, part in self.splits.items()},
            source_to_group=groups, all_usable_images_used=True, separation_unit="source_and_known_scribe",
            split_sha256=sha256(self.protocol / "split.json"), vocab_sha256=sha256(self.protocol / "vocab.json"),
            source_groups_sha256=sha256(self.protocol / "source_groups.json"),
        )
        self.write(self.protocol / "protocol.json", self.report)
        self.enterContext(patch.multiple(semantic, SPLIT_SHA256=self.report["split_sha256"],
                                         VOCAB_SHA256=self.report["vocab_sha256"], COUNTS=self.report["counts"]))
        self.raw_context = dict(
            schema_version=1, calendar="CE", defaults=dict(language="ha", evidence="Synthetic fixture"),
            sources={"4": dict(language=None, evidence="Unknown language fixture"),
                     "5": dict(locality="held-out region", year_start=1800, year_end=1830, evidence="Validation fixture")},
        )
        self.write(self.context, self.raw_context)
        self.write(self.annotations, dict(sample_id="train/annotated.png", verified=True, evidence="Synthetic annotation",
                                          context_before="prefix", context_after="suffix"))
        self.tokenizer = WhitespaceTokenizer()
        self.sentencepiece_inputs = []

        def reference_encode(text, out_type):
            self.assertIs(out_type, int)
            self.sentencepiece_inputs.append(text)
            ids, _ = self.tokenizer.ids_and_spans(text)
            return [token_id - 1 for token_id in ids[1:-1]]

        self.tokenizer.v13_sentencepiece = SimpleNamespace(encode=reference_encode)
        self.load_teacher = self.enterContext(patch.object(preparation, "load_teacher", return_value=(teacher, self.tokenizer, {"fixture": "synthetic"})))
        self.dependencies = self.enterContext(patch.object(preparation, "dependencies"))
        version = preparation.importlib.metadata.version
        self.enterContext(patch.object(preparation.importlib.metadata, "version",
                                     side_effect=lambda name: "test fixture" if name == "transformers" else version(name)))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def prepare(self, *extra):
        argv = ["prepare_v13_semantics.py", "--protocol", str(self.protocol), "--context", str(self.context),
                "--annotations", str(self.annotations), "--output", str(self.output), "--batch-size", "2", *extra]
        with patch.object(sys, "argv", argv):
            preparation.main()

    def payload(self):
        return torch.load(self.checkpoint, map_location="cpu", weights_only=True)

    def verify_training_cache(self):
        _, contexts = semantic.load_context(self.context, self.report["source_to_group"])
        return load_semantics(self.output, self.splits["train"], contexts, self.report)

    def test_build_reuse_and_train_from_verified_train_only_cache(self):
        self.prepare()
        self.prepare()
        self.dependencies.assert_called_once()
        self.load_teacher.assert_called_once()
        self.assertEqual(self.tokenizer.batches, [["da", "prefix da suffix"]])
        self.assertEqual(self.sentencepiece_inputs, self.tokenizer.batches[0])
        self.assertFalse(self.checkpoint.with_suffix(".tmp").exists())

        cached, index, checksum = self.verify_training_cache()
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(checksum, manifest["cache_sha256"])
        self.assertEqual(index, {"train/first.png": 0, "train/second.png": 1, "train/annotated.png": 2, "train/unknown.png": 3})
        self.assertEqual(cached["unique_teacher_inputs"], 2)
        self.assertEqual(cached["verified_contextual_annotations"], 1)
        self.assertEqual(cached["coverage_train"], dict(examples=4, known_language=3, known_locality=0, known_period=0))
        self.assertEqual(cached["context_schema"]["localities"], [None])
        self.assertFalse(cached["context_schema"]["time_available"])
        self.assertEqual(cached["positive_keys"][0], cached["positive_keys"][1])
        self.assertNotEqual(cached["positive_keys"][0], cached["positive_keys"][2])
        self.assertEqual(cached["positive_keys"][3], "unknown:train/unknown.png")
        expected = torch.nn.functional.one_hot(torch.tensor(10 + ord("d")), num_classes=768).float()
        torch.testing.assert_close(cached["targets"][:3], expected.repeat(3, 1))
        torch.testing.assert_close(cached["targets"][3], torch.zeros(768))

    def test_refuses_to_reuse_changed_or_incomplete_preparation(self):
        self.prepare()
        with self.assertRaisesRegex(FileExistsError, "different"):
            self.prepare("--max-length", "128")
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.manifest.unlink()
        with self.assertRaisesRegex(FileExistsError, "incomplet"):
            self.prepare()
        self.write(self.manifest, dict(manifest, cache_sha256="changed"))
        with self.assertRaisesRegex(ValueError, "Empreinte"):
            self.prepare()
        with self.assertRaisesRegex(ValueError, "Cache semantique modifie"):
            self.verify_training_cache()
        self.dependencies.assert_called_once()
        self.load_teacher.assert_called_once()

    def test_cached_labels_and_vectors_are_validated_even_if_archive_hash_matches(self):
        self.prepare()
        payload = self.payload()
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        cases = [
            (dict(sample_ids=list(reversed(payload["sample_ids"]))), "identifiants TRAIN"),
            (dict(positive_keys=["invalid length"]), "Identites des contextes"),
            (dict(targets=payload["targets"].double()), "Cibles semantiques invalides"),
            (dict(targets=torch.zeros_like(payload["targets"])), "normalisees et non nulles"),
            (dict(training_only=False), "incompatibles avec le TRAIN"),
        ]
        for change, message in cases:
            with self.subTest(message=message):
                torch.save(dict(payload, **change), self.checkpoint)
                self.write(self.manifest, dict(manifest, cache_sha256=sha256(self.checkpoint)))
                with self.assertRaisesRegex(ValueError, message):
                    self.verify_training_cache()
        torch.save(dict(payload, targets=payload["targets"][:, :-1]), self.checkpoint)
        self.write(self.manifest, dict(manifest, cache_sha256=sha256(self.checkpoint)))
        with self.assertRaisesRegex(ValueError, "Cache semantique invalide"):
            self.prepare()
        torch.save(payload, self.checkpoint)
        self.write(self.manifest, dict(manifest, cache_sha256=sha256(self.checkpoint)))
        self.write(self.output / "annotations.json", {})
        with self.assertRaisesRegex(ValueError, "Annotations semantiques modifiees"):
            self.verify_training_cache()

    def test_rejects_modified_frozen_manifest_before_loading_teacher(self):
        self.write(self.protocol / "source_groups.json", {})
        with self.assertRaisesRegex(ValueError, "Protocole modifie : source_groups.json"):
            self.prepare()
        self.load_teacher.assert_not_called()

    def test_rejects_unknown_training_languages_and_invalid_teacher_vectors(self):
        default = self.raw_context["defaults"]
        self.write(self.context, dict(self.raw_context, defaults=dict(default, language=None)))
        with self.assertRaisesRegex(ValueError, "Aucune langue de train documentee"):
            self.prepare()
        self.write(self.context, self.raw_context)
        with patch.object(preparation, "encode_targets", return_value=torch.zeros(2, 4)):
            with self.assertRaisesRegex(ValueError, "Cibles semantiques invalides"):
                self.prepare()
        self.assertFalse(self.output.exists())

    def test_rejects_invalid_cli_limits_before_preparation(self):
        with patch("sys.stderr", new_callable=io.StringIO) as error, self.assertRaises(SystemExit) as stopped:
            self.prepare("--max-length", "513")
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("max-length entre 8 et 512", error.getvalue())
        self.dependencies.assert_not_called()


class SemanticDependencyTests(unittest.TestCase):
    def test_isolated_dependency_install_uses_pinned_requirements(self):
        directory = Path("test-semantic-dependencies")
        with patch.object(preparation.importlib.metadata, "distributions", return_value=[]), \
                patch.object(preparation.subprocess, "run") as run, patch.object(sys, "path", sys.path.copy()), \
                patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Dependances semantiques absentes"):
                preparation.dependencies(directory)
            run.assert_not_called()
            preparation.dependencies(directory, install=True)
            self.assertEqual(sys.path[0], str(directory))
            self.assertEqual(os.environ["USE_TF"], "0")
            self.assertEqual(os.environ["USE_FLAX"], "0")
            self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "false")
        run.assert_called_once_with(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "--target",
             str(directory), "-r", str(Path(preparation.__file__).with_name("requirements-v13-semantic.txt"))], check=True,
        )

    def test_teacher_encoding_rejects_tokenizer_mismatch_truncation_and_empty_spans(self):
        tokenizer = WhitespaceTokenizer()
        tokenizer.v13_sentencepiece = SimpleNamespace(encode=lambda text, out_type: [5])
        request = dict(text="da", start=0, end=2)
        with self.assertRaisesRegex(ValueError, "Tokenisation differente"):
            preparation.encode_targets(teacher, tokenizer, [request])
        del tokenizer.v13_sentencepiece
        with self.assertRaisesRegex(ValueError, "Aucune troncature silencieuse"):
            preparation.encode_targets(teacher, tokenizer, [request], max_length=2)
        with self.assertRaisesRegex(ValueError, "Transcription vide"):
            preparation.encode_targets(teacher, tokenizer, [dict(request, start=4, end=4)])


if __name__ == "__main__":
    unittest.main()
