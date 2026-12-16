# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Unpack the verified release ZIP into a new staging directory."""
import re
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath


ARCHIVE_COMPONENT = re.compile(r"[A-Za-z0-9._-]+", flags=re.ASCII)
MAX_MEMBER_BYTES = 2_000_000_000
MAX_ARCHIVE_BYTES = 4_000_000_000


def validate_members(members):
    paths = {}
    for member in members:
        name = member.filename.removesuffix("/")
        parts = name.split("/")
        if any(
            part.endswith(".") or PureWindowsPath(part).is_reserved() or not ARCHIVE_COMPONENT.fullmatch(part)
            for part in parts
        ):
            raise SystemExit("Nom non autorisé dans l’archive.")
        mode = stat.S_IFMT(member.external_attr >> 16)
        if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or member.file_size > MAX_MEMBER_BYTES:
            raise SystemExit("Type de fichier ou taille invalide dans l’archive.")
        key = name.casefold()
        if key in paths:
            raise SystemExit("Chemins en double dans l’archive.")
        paths[key] = member.is_dir()

    for name in paths:
        if any(paths.get(parent.as_posix()) is False for parent in PurePosixPath(name).parents):
            raise SystemExit("Collision entre fichier et dossier dans l’archive.")
    if not any(member.filename == "manifest.json" and not member.is_dir() for member in members):
        raise SystemExit("Manifeste absent de l’archive.")
    if sum(member.file_size for member in members) > MAX_ARCHIVE_BYTES:
        raise SystemExit("Archive trop volumineuse.")


def main():
    archives = list(Path(sys.argv[1]).glob("*.zip"))
    if len(archives) != 1:
        raise SystemExit("Une archive ZIP exactement est attendue.")
    target = Path(sys.argv[2]).resolve()
    with zipfile.ZipFile(archives[0]) as archive:
        validate_members(archive.infolist())
        target.mkdir(parents=True, exist_ok=False)
        archive.extractall(target)


if __name__ == "__main__":
    main()
