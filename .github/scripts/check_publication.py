# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Check manual publication parameters against reviewed release metadata on main."""
import json
import re
import sys
from pathlib import Path


INVENTORY = Path(__file__).resolve().parents[2] / "release-checksums"


def expected_checksum(tag, asset, target, directory=INVENTORY):
    match = re.fullmatch(r"(v[0-9]+)-hausa-all-grouped-([0-9]{8})", tag)
    if not match:
        raise ValueError("Tag de publication inconnu.")
    version, date = match.groups()
    if asset != f"hausa-{version}-all-grouped-{date}.zip":
        raise ValueError("Archive incompatible avec la version.")
    models = json.loads((directory / "huggingface-revisions.json").read_text(encoding="utf-8"))
    if target != models.get(f"hf-{version}", {}).get("repo"):
        raise ValueError("Destination Hugging Face non référencée pour cette version.")
    lines = (directory / tag / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    hashes = [line[:64] for line in lines if line[64:] == f"  {asset}"]
    if len(hashes) != 1 or not re.fullmatch(r"[a-f0-9]{64}", hashes[0]):
        raise ValueError("Empreinte de publication absente, invalide ou ambiguë.")
    return f"{hashes[0]}  artifact/{asset}"


if __name__ == "__main__":
    print(expected_checksum(*sys.argv[1:]))
