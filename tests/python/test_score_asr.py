import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from score_asr import score


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.refs = {"a": dict(condition="quiet", seconds=3, reference="C++ on ARM",
                               terms=["C++", "ARM"]),
                     "b": dict(condition="quiet", seconds=2, reference="test")}
        self.runs = {"b": dict(status="ok", text="Test!", wall_s=1, peak_rss_mib=10),
                     "a": dict(status="ok", text="C on farm", wall_s=1, peak_rss_mib=20)}

    def test_aggregate(self):
        self.assertEqual(score(self.refs, self.runs)["quiet"],
                         dict(clips=2, words=4, errors=1, wer=.25, term_hits=0,
                              terms=2, silence_words=0, rtfx=2.5, peak_rss_mib=20))

    def test_silence(self):
        self.refs["b"].update(condition="silence", reference="")
        del self.runs["b"]["wall_s"]
        result = score(self.refs, self.runs)["silence"]
        self.assertEqual(result["silence_words"], 1)
        self.assertIsNone(result["wer"])
        self.assertIsNone(result["rtfx"])

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            score(self.refs, {})
        self.runs["a"]["status"] = "failed"
        with self.assertRaises(ValueError):
            score(self.refs, self.runs)


if __name__ == "__main__":
    unittest.main()
