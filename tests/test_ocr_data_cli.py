# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
import csv
import hashlib
import io
import json
import runpy
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

import eval_beam_v10_validation as beam
import prepare_hausa
from hausa_ocr.models import build_model

REPO = Path(__file__).resolve().parents[1]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return file_hash(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def save_png(path, pattern, size=(4, 4)):
    image = Image.new("L", size, 255)
    image.putpixel((0, 0), pattern % 256)
    image.putpixel((1, 0), pattern // 256)
    image.save(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class TemporaryWorkspace(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)


class HausaPreparationTests(TemporaryWorkspace):
    def test_cli_corrects_metadata_and_preserves_a_disjoint_public_test(self):
        dataset = self.root / "dataset"
        output = self.root / "protocol"
        train = dataset / "data" / "train"
        public = dataset / "data" / "test"
        train.mkdir(parents=True)
        public.mkdir(parents=True)
        save_json(dataset / "download_report.json", {"revision": prepare_hausa.REVISION})

        test_rows = []
        for i in range(400):
            name = f"public_{i}.png"
            save_png(public / name, i)
            test_rows.append({"file_name": name, "source": "public", "transcript": "z" if i else "z" * 25})
        test_metadata = public / "metadata.jsonl"
        save_rows(test_metadata, test_rows)
        original_test_bytes = test_metadata.read_bytes()

        train_rows = []
        for i, name in enumerate(("ajami_00462.png", "train_b.png", "train_c.png", "train_d.png")):
            save_png(train / name, 400 + i)
            train_rows.append({
                "file_name": "ajami_00462png" if i == 0 else name,
                "source": "one" if i < 2 else "two",
                "transcript": "a\u0304",
            })
        shutil.copyfile(public / "public_0.png", train / "public_duplicate.png")
        train_rows.extend([
            dict(train_rows[1]),
            {"file_name": "public_duplicate.png", "source": "one", "transcript": "a"},
            {"file_name": "a_ajami_03400.png", "source": "one", "transcript": "a"},
        ])
        metadata = train / "metadata.jsonl"
        save_rows(metadata, train_rows)
        original_training_bytes = metadata.read_bytes()

        cli = [prepare_hausa.__file__, "--dataset", str(dataset), "--output", str(output),
               "--validation-ratio", "0.25", "--seed", "7"]
        with patch.object(sys, "argv", cli), redirect_stdout(io.StringIO()):
            runpy.run_path(prepare_hausa.__file__, run_name="__main__")

        summary = read_json(output / "protocol.json")
        splits = read_json(output / "split.json")
        vocab = read_json(output / "vocab.json")
        self.assertEqual(summary["counts"], {"train": 3, "validation": 1, "test": 400})
        self.assertEqual(vocab, {"<BLANK>": 0, "<UNK>": 1, "ā": 2})
        self.assertEqual(summary["unseen_characters"], {"validation": [], "test": ["z"]})
        self.assertEqual(summary["source_distribution"]["train"], {"one": 1, "two": 2})
        self.assertEqual(summary["ctc_infeasible_at_height_96"], [
            {"partition": "test", "file_name": "public_0.png", "required": 49, "available": 24}
        ])
        self.assertEqual([row["reason"] for row in summary["corrections"]],
                         ["filename_typo", "identical_metadata_duplicate_removed"])
        self.assertEqual(
            {entry["row"]["file_name"]: entry["reason"] for entry in read_json(output / "quarantine.json")},
            {
                "a_ajami_03400.png": "identical_pixels_with_conflicting_labels_user_requested_exclusion",
                "public_duplicate.png": "exact_pixels_already_in_public_test",
            },
        )
        self.assertEqual(test_metadata.read_bytes(), original_test_bytes)
        expected_train_names = {"ajami_00462.png", "train_b.png", "train_c.png", "train_d.png"}
        self.assertEqual(
            {row["file_name"] for part in ("train", "validation") for row in splits[part]},
            expected_train_names,
        )
        self.assertEqual(len({row["pixel_sha256"] for rows in splits.values() for row in rows}), 404)
        self.assertEqual(sum(row["transcript"] == "ā" for row in splits["train"]), 3)
        backup, = train.glob("metadata.original.*.jsonl")
        self.assertEqual(backup.read_bytes(), original_training_bytes)
        self.assertEqual(summary["split_sha256"], file_hash(output / "split.json"))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(prepare_hausa.prepare(dataset, output, 0.25, 7), summary)

        replacement = metadata.read_bytes() + b"\n"
        metadata.write_bytes(replacement)
        with self.assertRaisesRegex(ValueError, "modifiees depuis la sauvegarde"):
            prepare_hausa.prepare(dataset, output, 0.25, 7)
        self.assertEqual(metadata.read_bytes(), replacement)
        self.assertEqual(file_hash(output / "split.json"), summary["split_sha256"])

    def test_cli_rejects_out_of_range_validation_ratio_before_creating_output(self):
        output = self.root / "protocol"
        argv = [prepare_hausa.__file__, "--output", str(output), "--validation-ratio", "0.5"]
        with (
            patch.object(sys, "argv", argv),
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit) as caught,
        ):
            runpy.run_path(prepare_hausa.__file__, run_name="__main__")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("fraction comprise entre 0 et 0.5", errors.getvalue())
        self.assertFalse(output.exists())


class BeamValidationTests(TemporaryWorkspace):
    def frozen_run(self):
        run = self.root / "run"
        run.mkdir()
        dataset = self.root / "dataset"
        images = dataset / "data" / "train"
        images.mkdir(parents=True)
        rows = []
        for index, width in enumerate((4, 5)):
            image = images / f"validation_{index}.png"
            save_png(image, index, size=(width, 32))
            rows.append({
                "partition": "train", "split": "validation", "file_name": image.name, "transcript": "a",
                "source": "validation_source", "group_id": "validation_group",
                "file_sha256": file_hash(image), "width": width, "height": 32,
            })
        split_sha = save_json(run / "split.json", {
            "train": [{"file_name": "unused_training.png"}], "validation": rows,
            "test": [{"file_name": "unused_test.png"}],
        })
        vocab = {"<BLANK>": 0, "<UNK>": 1, "a": 2}
        vocab_sha = save_json(run / "vocab.json", vocab)
        protocol_sha = save_json(run / "protocol.json", {
            "separation_unit": "source_and_known_scribe", "all_usable_images_used": True,
            "source_to_group": {"validation_source": "validation_group"},
            "split_sha256": split_sha, "vocab_sha256": vocab_sha,
        })
        sources = {}
        for relative in ("hausa_ocr/models.py", "hausa_ocr/data.py"):
            archive = run / "source" / relative
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / relative, archive)
            sources[relative] = file_hash(archive)
        config = {
            "version": "v10", "channels": 1, "counts": {"validation": 2}, "classes": len(vocab), "batch_size": 2,
            "split_sha256": split_sha, "vocab_sha256": vocab_sha, "protocol_sha256": protocol_sha,
            "source_sha256": sources, "dataset": str(dataset),
        }
        save_json(run / "config.json", config)
        checkpoint = run / "best_cer.pt"
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            model = build_model("v10", len(vocab))
            for parameter in model.parameters():
                parameter.zero_()
            # Every timestep individually prefers blank, but the summed CTC mass favors "a".
            model.classifier.bias.copy_(torch.tensor([0.6, 0.0001, 0.4]).log())
        torch.save({
            "epoch": 1, "vocab": vocab, "config": config, "model_state_dict": model.state_dict(),
        }, checkpoint)
        save_json(run / "validation_metrics.json", {
            "evaluated_partition": "validation", "augmented": False, "examples": 2, "split_sha256": split_sha,
            "selected_epoch": 1, "checkpoint_sha256": file_hash(checkpoint), "character_errors": 2,
            "word_errors": 2, "normalized_word_errors": 2, "reference_characters": 2,
            "reference_words": 2, "exact": 0,
        })
        with (run / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["partition", "file_name", "reference", "prediction"])
            writer.writeheader()
            for row in rows:
                writer.writerow({"partition": "train", "file_name": row["file_name"], "reference": "a", "prediction": ""})
        return run

    def test_cli_runs_real_frozen_inference_and_reuses_the_validation_emissions(self):
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        run = self.frozen_run()
        output = self.root / "experiments"
        cli = ["--run", str(run), "--output", str(output), "--beam-widths", "5", "5", "8",
               "--nbest", "3", "--threads", "1"]
        with redirect_stdout(io.StringIO()):
            beam.main(cli)
        experiment, = (path for path in output.iterdir() if path.is_dir())
        cache, = output.glob("validation_emissions_*.pt")
        summary = read_json(experiment / "summary.json")
        self.assertFalse(summary["test_used"])
        self.assertFalse(summary["training_performed"])
        self.assertTrue(summary["baseline_predictions_reproduced"])
        self.assertEqual(summary["evaluated_partition"], "validation")
        self.assertEqual(summary["provenance"]["cache_sha256"], file_hash(cache))
        self.assertEqual(summary["provenance"]["checkpoint_sha256"], file_hash(run / "best_cer.pt"))
        self.assertEqual(summary["methods"]["greedy"]["cer"], 1.0)
        self.assertEqual(summary["methods"]["beam_5"]["cer"], 0.0)
        self.assertEqual(summary["methods"]["beam_8"]["delta_wer_points"], -100.0)
        for name, digest in summary["source_sha256"].items():
            archived = experiment / "source" / name
            self.assertEqual(file_hash(archived), digest)
            self.assertEqual(archived.read_bytes(), (REPO / name).read_bytes())
        self.assertEqual(
            [(row["method"], row["prediction"]) for row in read_csv(experiment / "predictions.csv")],
            [("greedy", ""), ("greedy", ""), ("beam_5", "a"), ("beam_5", "a"), ("beam_8", "a"), ("beam_8", "a")],
        )
        self.assertEqual([row["method"] for row in read_csv(experiment / "metrics.csv")],
                         ["greedy", "beam_5", "beam_8"])
        candidates = [
            json.loads(line)
            for line in (experiment / "nbest.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([row["sample_id"] for row in candidates],
                         ["train/validation_0.png", "train/validation_1.png"] * 2)
        self.assertTrue(all(row["hypotheses"][0]["prediction"] == "a" for row in candidates))
        self.assertTrue((experiment / "README.md").is_file())

        with patch.object(beam, "build_model", side_effect=AssertionError("cache should avoid inference")):
            with redirect_stdout(io.StringIO()) as logs:
                beam.main(cli)
            self.assertIn("Cache de validation reutilise", logs.getvalue())
        self.assertEqual(len([path for path in output.iterdir() if path.is_dir()]), 2)

        cache_payload = torch.load(cache, map_location="cpu", weights_only=True)
        cache_payload["ids"].reverse()
        torch.save(cache_payload, cache)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Cache d'emissions incompatible"):
            beam.main(cli)


if __name__ == "__main__":
    unittest.main()
