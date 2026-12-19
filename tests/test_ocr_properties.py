# SPDX-FileCopyrightText: 2026 APEX
# SPDX-License-Identifier: MIT
"""Reproducible OCR properties shared by unittest and the Atheris job."""
import math
import unicodedata
import unittest
from collections import defaultdict
from itertools import groupby, product

from hausa_ocr.ctc_beam import prefix_beam_search
from hausa_ocr.metrics import normalize_uwer


# Restrict the alphabet to the transcription convention under test. Expected
# outputs are explicit, independent of the Unicode operations in normalize_uwer.
LETTERS = (
    ("A", "a"), ("a", "a"), ("Ā", "a"), ("à", "a"), ("É", "e"),
    ("Ɓ", "ɓ"), ("Ɗ", "ɗ"), ("Ƙ", "ƙ"), ("Ƴ", "ƴ"), ("ʼ", "ʼ"),
    ("\u0300", ""), ("\u0301", ""), ("\u0304", ""), ("\u0303", ""),
    (" ", " "), ("-", "-"), (".", "."), ("ɓ", "ɓ"), ("ɗ", "ɗ"),
    ("ƙ", "ƙ"), ("ش", "ش"), ("ب", "ب"), ("\u064e", ""), ("\u0651", ""),
)


def check_transcription(data):
    pairs = [LETTERS[b % len(LETTERS)] for b in data[:64]]
    text = "".join(char for char, _ in pairs)
    expected = "".join(norm for _, norm in pairs)
    for form in ("NFC", "NFD"):
        actual = normalize_uwer(unicodedata.normalize(form, text))
        if actual != expected or normalize_uwer(actual) != actual:
            raise AssertionError((form, text, expected, actual))


def check_ctc(data):
    # Three classes, at most four frames. Exhaustively enumerate at most
    # 3**4 paths, so the oracle never needs to prune a low-scoring prefix.
    blank = data[0] % 3 if data else 0
    frames = []
    for start in range(1, min(len(data), 13), 3):
        weights = list(data[start:start + 3].ljust(3, b"\x00"))
        if not any(weights):
            weights[blank] = 1
        total = sum(weights)
        frames.append([weight / total for weight in weights])

    exact = defaultdict(float)
    for path in product(range(3), repeat=len(frames)):
        probability = math.prod(row[label] for row, label in zip(frames, path))
        if probability:
            tokens = tuple(label for label, _ in groupby(path) if label != blank)
            exact[tokens] += probability
    log_probs = [[math.log(p) if p else -math.inf for p in row] for row in frames]
    decoded = prefix_beam_search(log_probs, beam_width=81, nbest=81, blank=blank)
    if len(decoded) != len(exact) or {tokens for tokens, _ in decoded} != exact.keys():
        raise AssertionError((frames, blank, decoded, dict(exact)))
    for tokens, score in decoded:
        if not math.isclose(math.exp(score), exact[tokens], rel_tol=1e-10):
            raise AssertionError((frames, blank, tokens, score, exact[tokens]))


def exercise(data):
    check_transcription(data)
    check_ctc(data)


class OCRPropertiesTests(unittest.TestCase):
    def test_letters_combining_marks_and_punctuation(self):
        for data in (b"", bytes(range(len(LETTERS))), bytes(reversed(range(len(LETTERS)))),
                     bytes([5, 10, 11, 6, 12, 14, 21, 22, 23]), bytes([255]) * 64):
            with self.subTest(data=data):
                check_transcription(data)

    def test_ctc_empty_ties_blank_positions_and_repeated_labels(self):
        for blank in range(3):
            for frames in (b"", bytes(12), bytes([1]) * 12, bytes([0, 1, 0, 1, 0, 0, 0, 1, 0]),
                           bytes(range(12)), bytes([255, 0, 7, 0, 1])):
                with self.subTest(blank=blank, frames=frames):
                    check_ctc(bytes([blank]) + frames)
