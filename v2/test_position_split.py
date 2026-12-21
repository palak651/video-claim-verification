"""Tests for v2/position_split.py.

    python v2/test_position_split.py
"""
import re
import sys
import unittest
from pathlib import Path

V2 = Path(__file__).resolve().parent
ROOT = V2.parent
sys.path.insert(0, str(ROOT))

import score  # noqa: E402
import position_split as ps  # noqa: E402


class PositionSplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {name: ps.load(base) for name, base in ps.DATASETS.items()}
        cls.measured = {name: ps.measure(base) for name, base in ps.DATASETS.items()}

    def rejected(self, name, checker, scheme):
        facts, answers = self.runs[name]
        tuning, testing, doubts = ps.split(facts, answers)
        per_type = checker if checker == "tracker" else "vlm, one limit per type"
        rejected, _ = score.rejections(facts, doubts[checker], per_type if scheme == "per type" else "vlm", tuning)
        return facts, testing, rejected

    def test_fact_totals(self):
        self.assertEqual(len(self.runs["clay"][0]), 1051)
        self.assertEqual(len(self.runs["photoreal"][0]), 1050)

    def test_split_is_ten_tuning_and_thirty_test(self):
        for facts, answers in self.runs.values():
            tuning, testing, doubts = ps.split(facts, answers)
            self.assertEqual(len(tuning), 10)
            self.assertEqual(len(testing), 30)
            self.assertEqual(set(tuning) & set(testing), set())
            self.assertEqual(len(doubts["tracker"]), len(facts))

    def test_position_counts(self):
        self.assertEqual(self.measured["clay"]["counts"], {"claims": 402, "true": 134, "wrong": 268})
        self.assertEqual(self.measured["photoreal"]["counts"], {"claims": 408, "true": 136, "wrong": 272})

    def test_groups_cover_every_wrong_claim(self):
        for data in self.measured.values():
            for moment_name in ps.MOMENTS:
                grouped = sum(len(data["wrong"][(moment_name, f"{low}-{min(high, 100)}")])
                              for low, high in score.DISTANCES)
                self.assertEqual(grouped, sum(1 for fact in data["position"] if not fact["holds"]
                                              and fact["check"]["moment"] == moment_name))

    def test_limits(self):
        clay = self.measured["clay"]["settings"]
        photoreal = self.measured["photoreal"]["settings"]
        self.assertAlmostEqual(clay[("tracker", "per type")]["limits"]["position"], 2.5, places=4)
        self.assertAlmostEqual(photoreal[("tracker", "per type")]["limits"]["position"], 2.5, places=4)
        self.assertAlmostEqual(clay[("vlm", "shared")]["limits"]["position"], 0.6225, places=3)
        self.assertAlmostEqual(photoreal[("vlm", "shared")]["limits"]["position"], 0.6077, places=3)
        self.assertAlmostEqual(clay[("vlm", "per type")]["limits"]["position"], 0.7635, places=3)
        self.assertAlmostEqual(photoreal[("vlm", "per type")]["limits"]["position"], 0.8267, places=3)
        self.assertAlmostEqual(clay[("tracker", "shared")]["limits"]["position"], 1.0, places=4)
        self.assertAlmostEqual(photoreal[("tracker", "shared")]["limits"]["position"], 0.125, places=4)

    def test_shared_limit_is_one_number(self):
        for data in self.measured.values():
            for checker in ps.CHECKERS:
                limits = data["settings"][(checker, "shared")]["limits"]
                self.assertEqual(len(set(limits.values())), 1)

    def test_tracker_is_at_the_ceiling(self):
        for data in self.measured.values():
            for scheme in ps.SCHEMES:
                setting = data["settings"][("tracker", scheme)]
                for result in setting["wrong"].values():
                    self.assertEqual(result["count"], result["n"])
                for result in setting["true"].values():
                    self.assertEqual(result["count"], 0)

    def test_qwen_end_is_noticed_less(self):
        for data in self.measured.values():
            for scheme in ps.SCHEMES:
                setting = data["settings"][("vlm", scheme)]
                for label in [f"{low}-{min(high, 100)}" for low, high in score.DISTANCES]:
                    self.assertGreaterEqual(setting["wrong"][("start", label)]["share"],
                                            setting["wrong"][("end", label)]["share"])
                self.assertGreater(setting["difference"]["all"]["ci95"][0], 0)

    def test_interval_matches_score_rate(self):
        facts, testing, rejected = self.rejected("clay", "vlm", "shared")
        position = [fact for fact in facts if fact["type"] == "position" and fact["scene"] in testing]
        low, high = score.DISTANCES[1]
        group = [fact for fact in position if not fact["holds"] and fact["check"]["moment"] == "end"
                 and low <= fact["error"] < high]
        mine = self.measured["clay"]["settings"][("vlm", "shared")]["wrong"][("end", "10-20")]
        found = re.fullmatch(r"\s*\d+% \[(\d+%)-(\d+%)\] of (\d+)", score.rate(group, rejected, testing))
        self.assertIsNotNone(found)
        self.assertEqual(int(found.group(3)), mine["n"])
        self.assertEqual(found.group(1), f"{mine['ci95'][0]:.0%}")
        self.assertEqual(found.group(2), f"{mine['ci95'][1]:.0%}")

    def test_rate_is_deterministic(self):
        again = ps.measure(ps.DATASETS["clay"])
        for scheme in ps.SCHEMES:
            self.assertEqual(again["settings"][("vlm", scheme)]["difference"],
                             self.measured["clay"]["settings"][("vlm", scheme)]["difference"])

    def test_wrong_error_outside_groups_raises(self):
        with self.assertRaises(ValueError):
            ps.groups([{"id": "x", "type": "position", "holds": False, "error": 3.0,
                        "check": {"moment": "start", "third": 0}}])

    def test_missing_answer_raises(self):
        facts = [{"id": f"id{i}", "scene": name} for i, name in enumerate(score.TUNING)]
        answers = {"tracker": {f"id{i}": 0.0 for i in range(10)},
                   "vlm": {f"id{i}": 1.0 for i in range(9)}}
        with self.assertRaises(ValueError):
            ps.split(facts, answers)

    def test_no_tuning_scenes_raises(self):
        with self.assertRaises(ValueError):
            ps.split([{"id": "x", "scene": "not_a_tuning_scene"}],
                     {"tracker": {"x": 0.0}, "vlm": {"x": 1.0}})

    def test_cell_formats(self):
        self.assertEqual(ps.cell({"count": 2, "n": 4, "ci95": (0.25, 0.75)}), "2/4 [25%, 75%]")
        self.assertEqual(ps.cell({"count": 0, "n": 0, "ci95": None}), "none")
        self.assertEqual(ps.shown_difference({"value": 0.15, "ci95": (0.09, 0.22)}), "+15 [+9, +22]")

    def test_difference_columns_match_their_headers(self):
        text = ps.to_markdown(self.measured)
        row = next(line for line in text.splitlines() if line.startswith("| all sizes |"))
        cells = [part.strip() for part in row.strip("|").split("|")]
        setting = self.measured["clay"]["settings"]
        self.assertEqual(cells[1], ps.shown_difference(setting[("tracker", "per type")]["difference"]["all"]))
        self.assertEqual(cells[2], ps.shown_difference(setting[("tracker", "shared")]["difference"]["all"]))
        self.assertEqual(cells[3], ps.shown_difference(setting[("vlm", "per type")]["difference"]["all"]))
        self.assertEqual(cells[4], ps.shown_difference(setting[("vlm", "shared")]["difference"]["all"]))


if __name__ == "__main__":
    unittest.main()
