# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Exercise OCR correctness on bounded synthetic transcription and CTC inputs."""
import sys

import atheris


with atheris.instrument_imports(include=["hausa_ocr", "test_ocr_properties"]):
    from test_ocr_properties import exercise


if __name__ == "__main__":
    atheris.Setup(sys.argv, exercise)
    atheris.Fuzz()
