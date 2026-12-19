# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Check pinned Python inputs against OSV before the dependency audit installs them."""

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9_.-]*)==([0-9][A-Za-z0-9_.+-]*)")
REQUIREMENT = re.compile(PIN.pattern + r"(?:\s+--hash=sha256:[a-f0-9]{64})?")


def read_pins(root):
    pins = set()
    for path in (root / "requirements-hausa.txt", root / "requirements-v13-semantic.txt",
                 root / "tests/requirements-fuzz.txt"):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.partition("#")[0].strip()
            if not line:
                continue
            match = REQUIREMENT.fullmatch(line)
            if not match:
                raise ValueError(f"{path.name}: expected a pinned package")
            pins.add(match.groups())
    for workflow in (root / ".github/workflows").glob("*.y*ml"):
        for line in workflow.read_text(encoding="utf-8").splitlines():
            if "pip install" in line:
                pins.update(PIN.findall(line.partition("#")[0]))
    if not pins:
        raise ValueError("No packages to audit")
    return sorted(pins)


def check(pins):
    queries = [{"package": {"ecosystem": "PyPI", "name": name}, "version": version}
               for name, version in pins]
    request = urllib.request.Request(
        "https://api.osv.dev/v1/querybatch",
        data=json.dumps({"queries": queries}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        results = json.load(response)["results"]
    if not isinstance(results, list) or not results or len(results) != len(pins):
        raise ValueError("Incomplete OSV response")
    findings = []
    for (name, version), result in zip(pins, results, strict=True):
        if not isinstance(result, dict) or result.keys() - {"vulns", "next_page_token"}:
            raise ValueError("Unexpected OSV result")
        if result.get("next_page_token"):
            raise ValueError("OSV returned more findings than fit in one page")
        vulns = result.get("vulns", [])
        if not isinstance(vulns, list):
            raise ValueError("Invalid OSV findings")
        # No severity threshold or ignore list. MAL records are blocking too.
        findings.extend(f"{name}=={version} {v['id']}" for v in vulns)
    if findings:
        raise ValueError("Blocked by OSV: " + ", ".join(findings))
    print(f"OSV checked {len(pins)} direct package/version pairs")


if __name__ == "__main__":
    check(read_pins(ROOT))
