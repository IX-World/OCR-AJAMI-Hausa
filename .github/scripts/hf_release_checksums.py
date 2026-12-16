# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Hash every file in an explicitly pinned public OCR model revision."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def manifest_lines(snapshot, repo, revision, expected_count):
    paths = sorted(path for path in snapshot.rglob("*") if path.is_file())
    if snapshot.name != revision or len(paths) != expected_count:
        raise ValueError(f"Instantané incomplet ou inattendu pour {repo}@{revision}.")
    lines = [f"# https://huggingface.co/{repo}/tree/{revision}"]
    for path in paths:
        name = path.relative_to(snapshot).as_posix()
        if not name.isprintable() or "\\" in name:
            raise ValueError(f"Nom de fichier incompatible avec le manifeste : {name!r}")
        with path.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        lines.append(f"{checksum}  {name}")
    return lines


def main():
    directory = Path(__file__).resolve().parents[2] / "release-checksums"
    targets = json.loads((directory / "huggingface-revisions.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=targets)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = targets[args.target]
    snapshot = Path(snapshot_download(
        repo_id=target["repo"], revision=target["revision"], token=False, cache_dir=args.cache_dir,
    ))
    lines = manifest_lines(snapshot, target["repo"], target["revision"], target["files"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
