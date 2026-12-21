"""Tests for v2/variants/compare_variants.py. Standard library only, no model is run.

From video-claim-verification/:
    python v2\\variants\\test_compare_variants.py

The last class reads the five real result files from %USERPROFILE%\\Downloads and is skipped
when they are not there.
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_variants as cv  # noqa: E402


def _query(qid, claim, label, scene, event, action="starts", gap=0.5, split="test"):
    return {"query_id": qid, "claim_id": claim, "label": label, "scene": scene, "event_id": event,
            "action": action, "gap_seconds": gap, "split": split}


class IntervalTest(unittest.TestCase):
    VALUES = [0.02 * i - 0.2 for i in range(25)]

    def test_matches_fresh_eval_at_95(self):
        # fresh_eval.interval is the reference: same seed, draws and percentile rule.
        self.assertEqual(cv.percentile_interval(self.VALUES, 0.95), cv.fe.interval(self.VALUES))

    def test_is_deterministic(self):
        self.assertEqual(cv.percentile_interval(self.VALUES), cv.percentile_interval(self.VALUES))

    def test_bonferroni_is_inside_the_95_interval(self):
        low, high = cv.percentile_interval(self.VALUES, 0.95)
        b_low, b_high = cv.percentile_interval(self.VALUES, cv.LEVEL_BONFERRONI)
        self.assertLessEqual(b_low, low)
        self.assertGreaterEqual(b_high, high)

    def test_needs_two_values(self):
        self.assertIsNone(cv.percentile_interval([]))
        self.assertIsNone(cv.percentile_interval([1.0]))

    def test_level_changes_the_interval(self):
        self.assertNotEqual(cv.percentile_interval(self.VALUES, 0.95),
                            cv.percentile_interval(self.VALUES, 0.99375))


class PairingTest(unittest.TestCase):
    def test_paired_differences_use_common_scenes_in_order(self):
        variant = {"b": 2.0, "a": 1.0}
        base = {"c": 9.0, "a": 0.5}
        self.assertEqual(cv.paired_differences(variant, base), [("a", 0.5)])

    def test_paired_summary_counts(self):
        summary = cv.paired_summary({"a": 0.2, "b": -0.1, "c": 0.0}, {"a": 0.0, "b": 0.0, "c": 0.0})
        self.assertEqual(summary["scenes"], 3)
        self.assertAlmostEqual(summary["mean"], 1.0 / 30.0, places=12)
        self.assertEqual((summary["higher"], summary["lower"], summary["equal"]), (1, 1, 1))

    def test_paired_summary_single_scene_has_no_interval(self):
        summary = cv.paired_summary({"a": 0.2}, {"a": 0.0})
        self.assertIsNone(summary["interval95"])
        self.assertIsNone(summary["interval_bonferroni"])


class SceneDifferenceTest(unittest.TestCase):
    """Event mean first, then scene mean, exactly as fresh_eval does it."""

    def setUp(self):
        self.manifest = {"queries": [
            _query("q1", "c1", True, "s1", "e1"),
            _query("q2", "c1", False, "s1", "e1"),
            _query("q3", "c2", True, "s1", "e1", action="stops", gap=1.0),
            _query("q4", "c2", False, "s1", "e1", action="stops", gap=1.0),
            _query("q5", "c3", True, "s1", "e2"),
            _query("q6", "c3", False, "s1", "e2"),
            _query("q7", "c4", True, "s2", "e3"),
            _query("q8", "c4", False, "s2", "e3"),
        ]}
        self.scores = {"q1": 0.9, "q2": 0.1, "q3": 0.6, "q4": 0.5, "q5": 0.3, "q6": 0.2, "q7": 0.2, "q8": 0.7}

    def test_event_then_scene_mean(self):
        scenes = cv.scene_differences(self.manifest, self.scores)
        # s1 e1: mean(0.8, 0.1) = 0.45; s1 e2: 0.1; s1: mean(0.45, 0.1) = 0.275; s2: -0.5.
        self.assertEqual(sorted(scenes), ["s1", "s2"])
        self.assertAlmostEqual(scenes["s1"], 0.275, places=12)
        self.assertAlmostEqual(scenes["s2"], -0.5, places=12)

    def test_group_filter(self):
        starts = cv.scene_differences(self.manifest, self.scores, lambda pair: pair["action"] == "starts")
        self.assertAlmostEqual(starts["s1"], 0.45, places=12)
        self.assertAlmostEqual(starts["s2"], -0.5, places=12)
        stops = cv.scene_differences(self.manifest, self.scores, lambda pair: pair["action"] == "stops")
        self.assertEqual(sorted(stops), ["s1"])
        self.assertAlmostEqual(stops["s1"], 0.1, places=12)

    def test_tuning_pairs_are_left_out(self):
        self.manifest["queries"][6]["split"] = "tuning"
        self.manifest["queries"][7]["split"] = "tuning"
        scenes = cv.scene_differences(self.manifest, self.scores)
        self.assertEqual(sorted(scenes), ["s1"])


class MotionTest(unittest.TestCase):
    def test_recorded_motion_win_rate(self):
        motion = cv.motion_win_rate()
        self.assertEqual(motion["wins"], 128)
        self.assertEqual(motion["pairs"], 148)
        self.assertAlmostEqual(motion["win_rate"], 0.87, places=12)


class RealRunsTest(unittest.TestCase):
    """The five Colab runs in v2/variants/runs, if present: pin the numbers in results.md."""

    @classmethod
    def setUpClass(cls):
        manifest = cv.fe.load_manifest()
        cls.runs = cv.load_runs(manifest)
        cls.comparison = cv.compare(manifest, cls.runs, cv.motion_win_rate())
        cls.by_run = {row["run"]: row for row in cls.comparison["runs"]}
        cls.by_key = {(row["run"], row["group"]): row for row in cls.comparison["comparisons"]}

    def test_every_run_is_scored(self):
        self.assertEqual(sorted(self.by_run), ["c0", "c1", "c2", "c3", "c4"])
        self.assertEqual(len(self.comparison["comparisons"]), 4 * 5)
        self.assertEqual(self.by_run["c1"]["wins"], 103)
        self.assertEqual(self.by_run["c3"]["ties"], 1)

    def test_baseline(self):
        row = self.by_run["c0"]
        self.assertAlmostEqual(row["difference"], 0.089912, places=6)
        self.assertAlmostEqual(row["win_rate"], 0.65, places=12)
        self.assertAlmostEqual(row["both_correct"], 0.15, places=12)

    def test_8fps_is_clearly_better(self):
        row = self.by_key[("c1", "all")]
        self.assertAlmostEqual(row["mean"], 0.065521, places=6)
        self.assertLessEqual(abs(row["interval95"][0] - 0.030975), 1e-6)
        self.assertLessEqual(abs(row["interval95"][1] - 0.102255), 1e-6)
        self.assertLessEqual(abs(row["interval_bonferroni"][0] - 0.019448), 1e-6)
        self.assertLessEqual(abs(row["interval_bonferroni"][1] - 0.116796), 1e-6)
        self.assertEqual(row["higher"], 20)

    def test_burned_time_is_undetermined(self):
        row = self.by_key[("c2", "all")]
        self.assertAlmostEqual(row["mean"], -0.007321, places=6)
        self.assertLess(row["interval95"][0], 0)
        self.assertGreater(row["interval95"][1], 0)

    def test_precise_wording_is_slightly_worse(self):
        row = self.by_key[("c3", "all")]
        self.assertAlmostEqual(row["mean"], -0.012231, places=6)
        self.assertLess(row["interval95"][1], 0)
        self.assertGreater(row["interval_bonferroni"][1], 0)
        self.assertEqual(row["higher"], 7)

    def test_precise_wording_gap_1_survives_bonferroni(self):
        row = self.by_key[("c3", "gap 1 s")]
        self.assertLess(row["interval_bonferroni"][1], 0)

    def test_few_shot_is_undetermined(self):
        row = self.by_key[("c4", "all")]
        self.assertAlmostEqual(row["mean"], -0.015198, places=6)
        self.assertLess(row["interval95"][0], 0)
        self.assertGreater(row["interval95"][1], 0)

    def test_all_runs_rank_below_the_motion_rule(self):
        for row in self.comparison["runs"]:
            self.assertLess(row["win_rate"], self.comparison["motion"]["win_rate"])


def _have_run_files():
    return all((cv.DOWNLOADS / name).is_file() for _, _, name, _ in cv.RUNS)


RealRunsTest = unittest.skipUnless(_have_run_files(), "the five variant result files are not in v2/variants/runs")(RealRunsTest)

if __name__ == "__main__":
    unittest.main(verbosity=2)
