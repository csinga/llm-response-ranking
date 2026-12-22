import json
from pathlib import Path
import unittest

import ranking as model


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.sample = json.loads(Path(__file__).with_name('example.json').read_text(encoding="utf-8"))

    def test_top_and_disagreement(self):
        r = model.analyze(self.sample)
        self.assertEqual(r["ranking"][0]["id"],"A")
        self.assertEqual(r["disputed_pairs"],[["B","C"]])

    def test_duplicate(self):
        self.sample["votes"] *= 2
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            model.analyze(self.sample)

    def test_disconnected(self):
        self.sample["responses"]["D"] = "Unsure"
        with self.assertRaisesRegex(ValueError, "Disconnected"):
            model.analyze(self.sample)


if __name__ == "__main__":
    unittest.main()
