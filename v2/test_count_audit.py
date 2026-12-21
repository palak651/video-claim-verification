"""Tests for count_audit.py.  Run:  python v2/test_count_audit.py

Reads the saved v1 answers and the photoreal hand marks; writes nothing.
"""
import json
import sys
import unittest

sys.dont_write_bytecode = True

import count_audit as audit  # noqa: E402


class Templates(unittest.TestCase):
    def test_text_matches_every_saved_count_statement(self):
        for name, where in audit.DATASETS.items():
            count = [fact for fact in audit.load_facts(where) if fact["type"] == "count"]
            self.assertEqual(len(count), 160, name)
            for fact in count:
                self.assertEqual(audit.count_text(audit.SUBJECTS[fact["check"]["what"]], fact["check"]["value"]),
                                 fact["text"], fact["id"])

    def test_error_subject_and_direction_are_locked_together(self):
        for where in audit.DATASETS.values():
            counts = [fact for fact in audit.load_facts(where) if fact["type"] == "count"]
            truth = {(fact["scene"], fact["check"]["what"]): fact["check"]["value"]
                     for fact in counts if fact["holds"]}
            for fact in counts:
                if fact["holds"]:
                    self.assertEqual(fact["error"], 0)
                    continue
                subject = fact["check"]["what"]
                if fact["error"] == 1:
                    self.assertEqual(subject, "person")
                elif fact["error"] == 2:
                    self.assertEqual(subject, "all")
                else:
                    self.fail(f"unexpected error {fact['error']}")
                higher = fact["check"]["value"] > truth[(fact["scene"], subject)]
                if fact["error"] == 2:
                    self.assertTrue(higher, fact["id"])
                else:  # people - 1, or people + 1 when there is at most one person
                    self.assertEqual(higher, truth[(fact["scene"], subject)] == 1, fact["id"])

    def test_every_scene_has_four_count_statements(self):
        for where in audit.DATASETS.values():
            per_scene = {}
            for fact in audit.load_facts(where):
                if fact["type"] == "count":
                    per_scene[fact["scene"]] = per_scene.get(fact["scene"], 0) + 1
            self.assertEqual(set(per_scene.values()), {4})
            self.assertEqual(len(per_scene), 40)


class SavedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = audit.audit()

    def cell(self, run, checker, subject, error):
        return self.result[run]["checkers"][checker]["cells"][(subject, error)]

    def test_split_matches_score(self):
        for run in audit.DATASETS:
            self.assertEqual((self.result[run]["tuning"], self.result[run]["test"]), (10, 30))

    def test_known_detection_counts(self):
        expected = {("clay", "tracker", "people", 1): (0, 30),
                    ("clay", "tracker", "total", 2): (23, 30),
                    ("clay", "vlm", "people", 1): (30, 30),
                    ("clay", "vlm", "total", 2): (26, 30),
                    ("photoreal", "tracker", "people", 1): (29, 30),
                    ("photoreal", "tracker", "total", 2): (30, 30),
                    ("photoreal", "vlm", "people", 1): (30, 30),
                    ("photoreal", "vlm", "total", 2): (24, 30)}
        for key, counts in expected.items():
            cell = self.cell(*key)
            self.assertEqual((cell["k"], cell["n"]), counts, key)

    def test_known_false_alarms(self):
        expected = {("clay", "tracker", "people", 0): 2, ("clay", "tracker", "total", 0): 3,
                    ("clay", "vlm", "people", 0): 0, ("clay", "vlm", "total", 0): 1,
                    ("photoreal", "tracker", "people", 0): 3, ("photoreal", "tracker", "total", 0): 4,
                    ("photoreal", "vlm", "people", 0): 0, ("photoreal", "vlm", "total", 0): 1}
        for key, k in expected.items():
            cell = self.cell(*key)
            self.assertEqual((cell["k"], cell["n"]), (k, 30), key)

    def test_limits(self):
        self.assertEqual(self.result["clay"]["checkers"]["tracker"]["limit"], 2.0)
        self.assertEqual(self.result["photoreal"]["checkers"]["tracker"]["limit"], 0.0)
        self.assertEqual(self.result["clay"]["checkers"]["vlm"]["limit"], 0.6225)
        self.assertEqual(self.result["photoreal"]["checkers"]["vlm"]["limit"], 0.6077)

    def test_per_type_vlm_limits(self):
        # The count limit under one limit per type is tiny (score.txt rounds it to 0.002 and 0.001).
        self.assertEqual(self.result["clay"]["checkers"]["vlm_per_type"]["limit"], 0.0016)
        self.assertEqual(self.result["photoreal"]["checkers"]["vlm_per_type"]["limit"], 0.0007)

    def test_per_type_vlm_false_alarms(self):
        # True count statements rejected: 3/30 people and 13/30 total on both runs.
        # With the shared limit the same cells are 0/30 and 1/30 (test_known_false_alarms).
        for run in audit.DATASETS:
            for subject, k in (("people", 3), ("total", 13)):
                cell = self.cell(run, "vlm_per_type", subject, 0)
                self.assertEqual((cell["k"], cell["n"]), (k, 30), (run, subject))

    def test_per_type_vlm_detections(self):
        # The tiny count limit rejects every wrong count statement, so both cells are at 30/30.
        for run in audit.DATASETS:
            for subject, error in (("people", 1), ("total", 2)):
                cell = self.cell(run, "vlm_per_type", subject, error)
                self.assertEqual((cell["k"], cell["n"]), (30, 30), (run, subject, error))
            self.assertEqual(audit.gap_points(self.result[run]["checkers"], "vlm_per_type"), 0)

    def test_shared_and_per_type_disagree_on_true_total_statements(self):
        for run in audit.DATASETS:
            shared = self.cell(run, "vlm", "total", 0)["k"]
            per_type = self.cell(run, "vlm_per_type", "total", 0)["k"]
            self.assertEqual((shared, per_type), (1, 13), run)

    def test_directions(self):
        for run in audit.DATASETS:
            directions = self.result[run]["checkers"]["tracker"]["directions"]
            self.assertEqual(directions[("people", 1)], {"higher": 11, "lower": 19})
            self.assertEqual(directions[("total", 2)], {"higher": 30, "lower": 0})

    def test_unasked_cells_are_missing(self):
        for run in audit.DATASETS:
            cells = self.result[run]["checkers"]["vlm"]["cells"]
            self.assertNotIn(("people", 2), cells)
            self.assertNotIn(("total", 1), cells)


class Balanced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = audit.balanced_document()
        cls.rows = cls.document["statements"]

    def test_counts_match_saved_photoreal_facts(self):
        for scene, counts in self.document["counts"].items():
            saved = audit.read_json(audit.DATASETS["photoreal"] / "scenes" / scene / "facts.json")
            true = {fact["check"]["what"]: fact["check"]["value"]
                    for fact in saved["facts"] if fact["type"] == "count" and fact["holds"]}
            self.assertEqual(true, {"person": counts["people"], "all": counts["total"]}, scene)

    def test_size(self):
        self.assertEqual(len(self.document["counts"]), 40)
        self.assertEqual(len(self.rows), 387)
        self.assertEqual(sum(row["label"] for row in self.rows), 80)
        self.assertEqual(sum(not row["label"] for row in self.rows), 307)

    def test_every_cell_and_direction_where_allowed(self):
        by_scene = {}
        for row in self.rows:
            by_scene.setdefault(row["scene"], []).append(row)
        self.assertEqual(len(by_scene), 40)
        for scene, rows in by_scene.items():
            people = self.document["counts"][scene]["people"]
            total = self.document["counts"][scene]["total"]
            for subject, number in (("people", people), ("total", total)):
                self.assertEqual(sum(row["label"] and row["subject"] == subject for row in rows), 1)
                for error in (1, 2):
                    for direction in ("higher", "lower"):
                        claimed = number + error if direction == "higher" else number - error
                        found = [row for row in rows if row["subject"] == subject and row["error"] == error
                                 and row["direction"] == direction]
                        self.assertEqual(len(found), 1 if claimed >= 0 else 0, (scene, subject, error, direction))
                        for row in found:
                            self.assertFalse(row["label"])
                            self.assertEqual(row["text"], audit.count_text(subject, claimed))

    def test_texts_are_unique_per_scene(self):
        by_scene = {}
        for row in self.rows:
            by_scene.setdefault(row["scene"], []).append(row["text"])
        for scene, texts in by_scene.items():
            self.assertEqual(len(texts), len(set(texts)), scene)

    def test_split_follows_tuning(self):
        for row in self.rows:
            self.assertEqual(row["split"], "tuning" if row["scene"] in audit.score.TUNING else "test")
        self.assertEqual(len({row["scene"] for row in self.rows if row["split"] == "tuning"}), 10)
        self.assertEqual(len({row["scene"] for row in self.rows if row["split"] == "test"}), 30)

    def test_zero_people_is_kept_when_lowering_by_one(self):
        scene = next(name for name, entry in self.document["counts"].items() if entry["people"] == 1)
        self.assertTrue([row for row in self.rows if row["scene"] == scene and row["subject"] == "people"
                         and row["error"] == 1 and row["direction"] == "lower"
                         and row["text"] == "Exactly 0 people appear in the video."])

    def test_deterministic_and_json_safe(self):
        self.assertEqual(audit.balanced_document(), self.document)
        self.assertEqual(json.loads(json.dumps(self.document)), self.document)


class Report(unittest.TestCase):
    def test_cell_text(self):
        self.assertEqual(audit.cell_text(None), "not asked in v1")
        self.assertEqual(audit.cell_text({"k": 1, "n": 4}), "1/4 (25%)")

    def test_split_falls_back_to_all_scenes(self):
        self.assertEqual(audit.split_scenes(["a", "b"])[1], ["a", "b"])
        subset = audit.score.TUNING[:2]
        self.assertEqual(audit.split_scenes(subset), (set(subset), []))

    def test_markdown_has_the_tables(self):
        text = audit.render_markdown(audit.audit(), audit.balanced_document())
        for part in ("| people | 1 | 0/30 (0%) | 30/30 (100%) | 30/30 (100%) |",
                     "| people | 2 | 40 | 27 | 67 |",
                     "387 statements: 80 true and 307 wrong",
                     "100% of the gap",
                     "| clay | vlm (per type) | 30/30 (100%) | 30/30 (100%) | +0 |",
                     "| photoreal | vlm (per type) | 30/30 (100%) | 30/30 (100%) | +0 |",
                     "VLM 0.0016 one per type",
                     "VLM 0.0007 one per type",
                     "0/30 true people and 1/30 true total statements on clay",
                     "3/30 and 13/30 on clay",
                     "3/30 and 13/30 on photoreal",
                     "10 statements apart"):
            self.assertIn(part, text)


if __name__ == "__main__":
    unittest.main()
