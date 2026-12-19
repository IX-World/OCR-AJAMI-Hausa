# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""IX-World: local V13 inference using the packaged training architecture."""
import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path


MAX_RESIZED_WIDTH = 16384


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_verified_json(path, expected, message):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(message)
    return json.loads(data.decode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Transcrire un segment Ajami avec V13, sans enseignant ni entrainement.")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Identifiant documentaire du contexte archive ; pas une langue detectee.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    root = args.model_dir.resolve()
    if args.threads < 1:
        raise ValueError("--threads doit etre positif.")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    selected = json.loads((root / "test_metrics.json").read_text(encoding="utf-8"))
    if config["version"] != "v13" or sha256(root / "best_cer.pt") != selected["checkpoint_sha256"]:
        raise ValueError("Checkpoint V13 absent ou modifie.")
    source_root = (root / "source").resolve()
    for name, expected in config["source_sha256"].items():
        archived = (source_root / name).resolve()
        if not archived.is_relative_to(source_root):
            raise ValueError(f"Chemin de source archive invalide : {name}")
        if sha256(archived) != expected:
            raise ValueError(f"Code archive modifie : {name}")

    # The runnable distribution ships its own source beside this entry point.
    # A model directory supplied for inference is data and cannot change imports.
    bundled_source = Path(__file__).resolve().parent / "source"
    if (bundled_source / "hausa_ocr" / "__init__.py").is_file():
        sys.path.append(str(bundled_source))
    import torch
    from PIL import Image, ImageOps

    from hausa_ocr.data import decode
    from hausa_ocr.semantic import context_values, digest, fit_context_schema, load_context
    from hausa_ocr.v13 import SemanticCRNN

    vocab = read_verified_json(root / "vocab.json", config["vocab_sha256"], "Vocabulaire modifie.")
    if (not isinstance(vocab, dict) or vocab.get("<BLANK>") != 0 or vocab.get("<UNK>") != 1
            or any(type(index) is not int for index in vocab.values())
            or set(vocab.values()) != set(range(len(vocab)))
            or any(len(token) != 1 for token in vocab.keys() - {"<BLANK>", "<UNK>"})):
        raise ValueError("Vocabulaire CTC invalide.")
    split = read_verified_json(root / "split.json", config["split_sha256"], "Split V13 modifie.")
    if not isinstance(split, dict) or set(split) != {"train", "validation", "test"}:
        raise ValueError("Partitions V13 invalides.")
    sources = set()
    for rows in split.values():
        if not isinstance(rows, list) or not rows or any(
            not isinstance(row, dict) or not isinstance(row.get("source"), str) or not row["source"].strip()
            for row in rows
        ):
            raise ValueError("Source documentaire invalide dans le split V13.")
        sources.update(row["source"] for row in rows)
    _, contexts = load_context(root / "context.json", sources)
    if digest(contexts) != config["resolved_context_sha256"] or args.source not in contexts:
        raise ValueError("Contexte modifie ou source inconnue.")
    schema = fit_context_schema(split["train"], contexts)
    if digest(schema) != digest(config["context_schema"]):
        raise ValueError("Schema contextuel V13 incompatible avec le TRAIN.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(args.image) as original:
            width = max(4, round(original.width * 96 / original.height))
            if width > MAX_RESIZED_WIDTH:
                raise ValueError("Image trop large pour l’inférence V13 apres redimensionnement.")
            image = original.convert("L")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    checkpoint = torch.load(root / "best_cer.pt", map_location="cpu", weights_only=True)
    if checkpoint["config"] != config or checkpoint["vocab"] != vocab:
        raise ValueError("Configuration du checkpoint incompatible.")
    model = SemanticCRNN(len(vocab), schema)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    image = ImageOps.mirror(image.resize((width, 96), Image.Resampling.LANCZOS))
    gray = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(96, width).float() / 255.0
    context = {key: value.to(device) for key, value in context_values([{"source": args.source}], contexts, schema).items()}
    with torch.inference_mode():
        logits = model((gray * 2 - 1)[None, None].to(device), torch.tensor([width]), context)
    print(decode(logits.argmax(-1)[0, :width // 4].cpu(), vocab), flush=True)


if __name__ == "__main__":
    main()
