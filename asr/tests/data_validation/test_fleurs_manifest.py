"""FLEURS sentence IDs may repeat, but each recording needs its own file."""

import hashlib
import json
import tempfile
import unittest
import warnings
from pathlib import Path

from asr.asr_eval_common import load_manifest


class FleursManifestTest(unittest.TestCase):
    def load(self, second_audio):
        data = {
            "dataset": {"path": "google/fleurs"},
            "records": [
                {"id": 2006, "audio": "audio/a.wav"},
                {"id": 2006, "audio": second_audio},
            ],
        }
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        data["sha256"] = hashlib.sha256(encoded).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_manifest(path)

    def test_repeated_audio_warns_but_remains_readable(self):
        with self.assertWarnsRegex(UserWarning, "2 records.*1 distinct"):
            self.assertEqual(len(self.load("audio/a.wav")["records"]), 2)

    def test_repeated_sentence_with_distinct_audio(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.load("audio/b.wav")
