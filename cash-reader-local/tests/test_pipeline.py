import os
import sys
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pipeline


class FakePaddleOCR:
    created = 0

    def __init__(self, *args, **kwargs):
        type(self).created += 1
        time.sleep(0.05)


class PipelineOCRLockTests(unittest.TestCase):
    def setUp(self):
        pipeline._ocr = None
        pipeline.PaddleOCR = FakePaddleOCR

    def test_ocr_initializes_once_under_concurrent_calls(self):
        results = []

        def worker():
            results.append(pipeline.ocr())

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(FakePaddleOCR.created, 1)
        self.assertEqual(len(results), 8)
        self.assertTrue(all(obj is results[0] for obj in results[1:]))


class PipelineParseTests(unittest.TestCase):
    def test_parse_handles_merged_ocr_tokens(self):
        tokens = [
            ("SERIES2017A", 0.96, 0.10),
            ("A12345678B", 0.96, 0.30),
            ("ONEHUNDRED", 0.95, 0.55),
        ]
        parsed = pipeline.parse(tokens)

        self.assertEqual(parsed["series"], "2017A")
        self.assertEqual(parsed["denom"], 100)

    def test_parse_handles_spaced_and_merged_denomination_variants(self):
        cases = [
            [("SERIES", 0.95, 0.05), ("2017A", 0.95, 0.20), ("TWENTY", 0.95, 0.35), ("DOLLARS", 0.95, 0.50)],
            [("SERIES2017A", 0.95, 0.10), ("TWENTYDOLLARS", 0.95, 0.25)],
            [("FIFTYDOLLARS", 0.95, 0.10), ("SERIES", 0.95, 0.20), ("2017", 0.95, 0.30)],
        ]
        for tokens in cases:
            parsed = pipeline.parse(tokens)
            self.assertIn(parsed["denom"], {20, 50})
            self.assertIsNotNone(parsed["series"])


if __name__ == "__main__":
    unittest.main()
