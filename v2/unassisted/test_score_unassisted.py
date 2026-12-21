"""Tests for score_unassisted.py on the two saved pilot scenes. No model or GPU is used.

Run from video-claim-verification/:
    python -m unittest v2/unassisted/test_score_unassisted.py -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import score_unassisted as s  # noqa: E402

def scratch():
    """A temporary folder outside the repository."""
    return tempfile.TemporaryDirectory()


def pilot_ids():
    return {fact["id"] for fact in s.load_facts() if fact["scene"] in {path.stem for path in s.RUNS.glob("*.json")}}


class PilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = scratch()
        base = Path(cls.tmp.name)
        cls.md, cls.out = base / "unassisted.md", base / "tracker_unassisted.json"
        cls.result = s.build([s.RUNS], cls.md, cls.out)
        cls.text = cls.md.read_text(encoding="utf-8")
        cls.values = json.loads(cls.out.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_it_scores_the_saved_scenes(self):
        self.assertEqual(self.result["scenes"], 2)
        self.assertTrue(self.result["pending"])
        self.assertEqual(set(self.values), pilot_ids())
        self.assertTrue(all(isinstance(value, float) for value in self.values.values()))

    def test_the_markdown_says_pending_and_has_the_sections(self):
        self.assertIn("Status: **pending**", self.text)
        self.assertIn("2 of 40", self.text)
        self.assertIn("pilot", self.text)
        for title in ("### Timing", "### Position, start claims", "### Position, end claims",
                      "### Count", "### Roles", "## Start boxes", "## Limits of this comparison"):
            self.assertIn(title, self.text)

    def test_the_numbers_have_the_v1_format(self):
        v1 = json.loads(s.ASSISTED.read_text(encoding="utf-8"))
        self.assertTrue(set(self.values) <= set(v1))
        self.assertEqual(list(self.values), [fact["id"] for fact in s.load_facts() if fact["scene"] in
                                             {"count_2", "roles_5"}])

    def test_a_second_build_gives_the_same_files(self):
        with scratch() as folder:
            md, out = Path(folder) / "again.md", Path(folder) / "again.json"
            s.build([s.RUNS], md, out)
            self.assertEqual(md.read_text(encoding="utf-8"), self.text)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), self.values)

    def test_no_results_is_refused(self):
        with scratch() as folder:
            with self.assertRaises(SystemExit):
                s.build([Path(folder)], Path(folder) / "x.md", Path(folder) / "x.json")


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = scratch()
        self.base = Path(self.tmp.name)
        self.copy = self.base / "downloads"
        self.copy.mkdir()
        for path in s.RUNS.glob("*.json"):
            (self.copy / path.name).write_bytes(path.read_bytes())

    def tearDown(self):
        self.tmp.cleanup()

    def test_merging_the_same_folder_twice_gives_the_same_records(self):
        once, _, _ = s.load_records([s.RUNS])
        twice, _, _ = s.load_records([s.RUNS])
        self.assertEqual(once, twice)

    def test_a_copy_in_downloads_changes_nothing(self):
        records, _, conflicts = s.load_records([s.RUNS, self.copy])
        alone, _, _ = s.load_records([s.RUNS])
        self.assertEqual(records, alone)
        self.assertEqual(conflicts, [])

    def test_merging_its_own_output_is_idempotent(self):
        records, _, _ = s.load_records([s.RUNS, self.copy])
        merged = self.base / "merged"
        merged.mkdir()
        for scene, record in records.items():
            (merged / f"{scene}.json").write_text(json.dumps(record), encoding="utf-8")
        again, _, _ = s.load_records([merged])
        self.assertEqual(again, records)

    def test_a_different_copy_is_reported_and_the_first_kept(self):
        path = self.copy / "count_2.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        kept = record["seconds"]
        record["seconds"] = -1
        path.write_text(json.dumps(record), encoding="utf-8")
        records, _, conflicts = s.load_records([s.RUNS, self.copy])
        self.assertEqual(records["count_2"]["seconds"], kept)
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0][0], "count_2")


def fake_facts(scenes):
    """Four statement types per scene, true and false: enough for score.rejections and the report."""
    return [{"id": f"{scene}-{kind}-{holds}", "scene": scene, "type": kind, "holds": holds,
             "error": 0.5, "check": {"moment": "start"}}
            for scene in scenes for kind in ("timing", "position", "count", "roles") for holds in (True, False)]


class SchemeBTest(unittest.TestCase):
    """Scheme B: score.py's rule on the unassisted answers, once all ten tuning scenes are in."""

    def setUp(self):
        self.tuning = list(s.TUNING)
        self.scenes = self.tuning + ["test_a", "test_b"]
        self.facts = fake_facts(self.scenes)
        self.values = {fact["id"]: (0.05 + 0.1 * self.tuning.index(fact["scene"])
                                    if fact["scene"] in self.tuning else 0.5) for fact in self.facts}

    def limits(self, scenes):
        facts = [fact for fact in self.facts if fact["scene"] in scenes]
        return s.scheme_b_limits(facts, {fact["id"]: self.values[fact["id"]] for fact in facts})

    def test_pending_until_all_ten_tuning_scenes_are_in(self):
        self.assertIsNone(self.limits(self.tuning[:9]))
        self.assertIsNotNone(self.limits(self.tuning))

    def test_b_is_score_rejections_on_the_unassisted_answers(self):
        _, expected = s.rejections(self.facts, self.values, "tracker", s.TUNING)
        self.assertEqual(self.limits(self.tuning), expected)

    def test_b_applies_the_score_floors(self):
        from score import LOWEST_LIMIT
        facts = fake_facts(self.tuning)
        self.assertEqual(s.scheme_b_limits(facts, {fact["id"]: 0.0 for fact in facts}), LOWEST_LIMIT)

    def test_the_two_schemes_can_decide_differently(self):
        facts, values = [{"id": "x", "type": "timing"}], {"x": 0.3}
        self.assertFalse(s.rejected(facts, values, {"timing": 0.5})["x"])
        self.assertTrue(s.rejected(facts, values, {"timing": 0.2})["x"])

    def test_k_over_n_has_the_rate_interval(self):
        facts = [fact for fact in self.facts if fact["scene"] == "test_a"]
        text = s.rate_kn(facts, {fact["id"]: True for fact in facts}, ["test_a"])
        self.assertRegex(text, r"^\d+/\d+ \[\d+%-\d+%\]$")
        self.assertTrue(text.startswith(f"{len(facts)}/{len(facts)} "))
        self.assertEqual(s.rate_kn([], {}, ["test_a"]), "-")

    def report(self, limits_b, scenes=None):
        scenes = self.scenes if scenes is None else scenes
        facts = [fact for fact in self.facts if fact["scene"] in scenes]
        records = {scene: {"seconds": 1.0} for scene in scenes}
        sources = {scene: s.RUNS / f"{scene}.json" for scene in scenes}
        assisted = {fact["id"]: 0.2 for fact in facts}
        limits = {"timing": 0.5, "position": 2.5, "count": 0.0, "roles": 0.0}
        return s.report(records, sources, [], facts, assisted, self.values, [], limits,
                        s.assignment_stats({}), limits_b)

    def test_the_report_shows_both_schemes_side_by_side(self):
        text = self.report(self.limits(self.tuning))
        self.assertIn("| Error | Assisted | Unassisted A | Unassisted B |", text)
        self.assertIn("| B: unassisted limits | unassisted, tuning scenes |", text)
        self.assertIn("| unassisted B |", text)

    def test_without_ten_tuning_scenes_b_is_reported_pending(self):
        text = self.report(None, self.tuning[:9] + ["test_a"])
        self.assertNotIn("Unassisted B", text)
        self.assertIn("| B: unassisted limits | pending: results from 9 of 10 tuning scenes", text)


if __name__ == "__main__":
    unittest.main()
