"""Unit tests for the unassisted summary helpers. No model is loaded.

Run from video-claim-verification/:
    python -m unittest discover -s v2/unassisted -p "test_*.py" -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import summarise as s  # noqa: E402


def fact(number, kind, error=0, holds=False, scene="a", moment=None):
    check = {"moment": moment} if moment else {}
    return {"id": f"{scene}-{number}", "type": kind, "holds": holds, "error": error,
            "scene": scene, "check": check}


class GroupTest(unittest.TestCase):
    def test_timing_groups_by_error(self):
        facts = [fact(0, "timing", 0.25), fact(1, "timing", 0.25), fact(2, "timing", 2.0),
                 fact(3, "timing", 0, holds=True)]
        groups = dict(s.groups_for(facts, "timing"))
        self.assertEqual(len(groups["0.25"]), 2)
        self.assertEqual(len(groups["2.0"]), 1)
        self.assertNotIn("0", groups)  # true statements are not errors

    def test_position_groups_by_distance_and_moment(self):
        facts = [fact(0, "position", 5.0, moment="start"), fact(1, "position", 15.0, moment="start"),
                 fact(2, "position", 15.0, moment="end"), fact(3, "position", 60.0, moment="end")]
        start = dict(s.groups_for(facts, "position", "start"))
        end = dict(s.groups_for(facts, "position", "end"))
        self.assertEqual(len(start["4-10 % width"]), 1)
        self.assertEqual(len(start["10-20 % width"]), 1)
        self.assertEqual(len(end["10-20 % width"]), 1)
        self.assertEqual(len(end["40-100 % width"]), 1)

    def test_smallest_error_needs_every_later_group(self):
        rows = [("0.25", "", 0.9, 30), ("0.5", "", 0.5, 30), ("1.0", "", 0.95, 30)]
        self.assertEqual(s.smallest(rows), "1.0")  # 1.0 is the only size whose later groups all pass
        rows[1] = ("0.5", "", 0.85, 30)
        self.assertEqual(s.smallest(rows), "0.25")


class DoubtTest(unittest.TestCase):
    def test_unassisted_doubts_and_unseen_objects(self):
        facts = [
            {"id": "a-00", "type": "position", "holds": True, "error": 0, "scene": "a", "fps": 24,
             "check": {"object": "x", "moment": "end", "third": 1}},
            {"id": "a-01", "type": "position", "holds": True, "error": 0, "scene": "a", "fps": 24,
             "check": {"object": "missing", "moment": "end", "third": 1}},
        ]
        runs = {"a": {"width": 640, "objects": {"x": [[300, 100, 400, 200]], "missing": [None] * 144},
                      "yolo_frames": []}}
        values, unseen = s.unassisted_doubts(facts, runs)
        self.assertEqual(values["a-00"], 0.0)
        self.assertEqual(unseen, ["a-01"])


class StatsTest(unittest.TestCase):
    def test_assignment_counts(self):
        runs = {"a": {"assignments": {
            "one": {"frame": 0, "reason": "clean", "flags": [], "wrong_object": None, "hand_iou": 0.5},
            "two": {"frame": None, "reason": "not found in the early frames", "flags": [],
                    "wrong_object": None, "hand_iou": None},
            "three": {"frame": 4, "reason": "fallback: ambiguous", "flags": ["another box scores 0.90"],
                      "wrong_object": "one", "hand_iou": 0.1, "other_iou": 0.7}}}}
        stats = s.assignment_stats(runs)
        self.assertEqual(stats["objects"], 3)
        self.assertEqual(stats["found"], 2)
        self.assertEqual(stats["not_found"], ["a/two"])
        self.assertEqual(len(stats["ambiguous"]), 1)
        self.assertEqual(len(stats["wrong"]), 1)
        self.assertEqual(len(stats["fallback"]), 1)
        self.assertEqual(stats["median_hand_iou"], 0.3)


if __name__ == "__main__":
    unittest.main()
