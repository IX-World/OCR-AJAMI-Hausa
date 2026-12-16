# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Input integrity checks shared by preparation, training and publication."""
import re
from itertools import combinations
from pathlib import Path, PureWindowsPath


LINE_IMAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.png", re.ASCII | re.IGNORECASE)
MAX_LINE_WIDTH = 16384


def require_line_filename(name):
    if not isinstance(name, str) or not LINE_IMAGE_NAME.fullmatch(name) or PureWindowsPath(name).is_reserved():
        raise ValueError(f"Nom d’image PNG invalide : {name!r}.")
    return name


def archive_path_parts(name):
    parts = name.split("/") if isinstance(name, str) else ()
    if not parts or any(
        not part or part.rstrip(". ") != part or not part.isprintable()
        or any(character in part for character in '\\:<>|?*"')
        or PureWindowsPath(part).is_reserved()
        for part in parts
    ):
        raise ValueError(f"Chemin d’archive invalide : {name!r}.")
    return parts


def archive_member(directory, name):
    root = Path(directory).resolve()
    member = root.joinpath(*archive_path_parts(name)).resolve()
    if not member.is_relative_to(root):
        raise ValueError(f"Fichier situé hors du dossier autorisé : {name!r}.")
    return member


def dataset_image_path(root, partition, name):
    if partition not in ("train", "test"):
        raise ValueError("Origine publique inconnue.")
    return archive_member(Path(root) / "data" / partition, require_line_filename(name))


def validate_partitions(splits, report, require_groups=False):
    strict = report.get("separation_unit") == "source_and_known_scribe"
    if require_groups and not strict:
        raise ValueError("Ce lancement exige le nouveau protocole separe par manuscrit et copiste identifie.")
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Trois partitions train/validation/test sont requises.")
    mapping = report.get("source_to_group", {})
    if strict and "1" in mapping and "2" in mapping and mapping["1"] != mapping["2"]:
        raise ValueError("Les sources 1 et 2 partagent un copiste documente.")
    values = {}
    for part, rows in splits.items():
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"La partition {part} doit contenir une liste d’exemples.")
        for row in rows:
            require_line_filename(row.get("file_name"))
            if "transcript" in row and not isinstance(row["transcript"], str):
                raise ValueError("Transcription attendue sous forme de texte.")
            if "width" in row or "height" in row:
                width, height = row.get("width"), row.get("height")
                if type(width) is not int or type(height) is not int or width < 1 or height < 1 or width * 96 > MAX_LINE_WIDTH * height:
                    raise ValueError("Dimensions d’image incompatibles avec la hauteur OCR.")
        ids = {(r["partition"], r["file_name"]) for r in rows}
        pixels = {r["pixel_sha256"] for r in rows}
        if not rows or len(ids) != len(rows) or len(pixels) != len(rows):
            raise ValueError(f"Partition {part} vide ou contenant des doublons.")
        origin = "test" if part == "test" else "train"
        if any(r["partition"] not in ("train", "test") for r in rows):
            raise ValueError("Origine publique inconnue.")
        if report.get("public_test_unchanged", True) and any(r["partition"] != origin for r in rows):
            raise ValueError("Origine publique train/test incorrecte.")
        if report.get("all_usable_images_used",False) and any(r.get("split") != part for r in rows):
            raise ValueError("Appartenance au nouveau split incoherente.")
        sources = {str(r["source"]) for r in rows}
        if strict and any(mapping.get(str(r["source"])) != r.get("group_id") for r in rows):
            raise ValueError("Groupe de provenance incoherent.")
        values[part] = {"ids": ids, "pixels": pixels, "sources": sources, "groups": {mapping[s] for s in sources} if strict else set()}
    for a, b in combinations(splits, 2):
        for key in ("ids", "pixels") + (("sources", "groups") if strict else ()):
            if values[a][key] & values[b][key]:
                raise ValueError(f"Chevauchement {key} entre {a} et {b}.")
    return strict
