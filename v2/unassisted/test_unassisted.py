"""Unit tests for the unassisted tracker helpers. No model is loaded.

Run from video-claim-verification/:
    python -m unittest discover -s v2/unassisted -p "test_*.py" -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import unassisted as u  # noqa: E402


def picture(colour, size=120):
    """A BGR picture filled with one colour."""
    frame = np.zeros((size, size, 3), np.uint8)
    frame[:, :] = colour
    return frame


RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 255, 0)


class ColourTest(unittest.TestCase):
    def test_parse_colour(self):
        self.assertEqual(u.parse_colour("the person in the blue shirt"), "blue")
        self.assertEqual(u.parse_colour("the red car"), "red")
        self.assertEqual(u.parse_colour("the yellow ball"), "yellow")
        self.assertIsNone(u.parse_colour("the object"))

    def test_hue_distance_wraps_at_red(self):
        self.assertAlmostEqual(float(u.hue_distance(178.0, 0.0)), 2.0)
        self.assertAlmostEqual(float(u.hue_distance(10.0, 0.0)), 10.0)
        self.assertAlmostEqual(float(u.hue_distance(110.0, 0.0)), 70.0)

    def test_colour_share_sees_red_and_not_blue(self):
        frame, box = picture(RED), [10, 10, 100, 100]
        self.assertGreater(u.colour_share(frame, box, "car", "red"), 0.95)
        self.assertLess(u.colour_share(frame, box, "car", "blue"), 0.05)

    def test_colour_share_reads_the_torso_of_a_person(self):
        frame = np.zeros((120, 120, 3), np.uint8)
        frame[:70] = RED     # shirt
        frame[70:] = BLUE    # trousers
        box = [20, 10, 100, 110]
        self.assertGreater(u.colour_share(frame, box, "person", "red"), 0.9)
        self.assertLess(u.colour_share(frame, box, "person", "blue"), 0.1)

    def test_colour_share_handles_a_box_outside_the_picture(self):
        frame = picture(RED)
        self.assertEqual(u.colour_share(frame, [-50, -50, -5, -5], "car", "red"), 0.0)
        self.assertEqual(u.colour_share(frame, [10, 10, 100, 100], "car", "pink"), 0.0)


class AssignmentTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((120, 200, 3), np.uint8)
        self.frame[:, :100] = BLUE
        self.frame[:, 100:] = RED
        self.objects = {"a": {"kind": "person", "colour": "blue"},
                        "b": {"kind": "person", "colour": "red"}}

    def test_two_people_get_the_right_box(self):
        detections = [{"kind": "person", "box": [0, 0, 100, 120]},
                      {"kind": "person", "box": [100, 0, 200, 120]}]
        found, scores = u.frame_assignment(self.frame, detections, self.objects)
        self.assertEqual(found["a"]["box"], [0, 0, 100, 120])
        self.assertEqual(found["b"]["box"], [100, 0, 200, 120])
        self.assertTrue(all(not record["flags"] for record in found.values()))
        self.assertGreater(scores[0, 0], scores[0, 1])

    def test_wrong_class_is_not_used(self):
        detections = [{"kind": "car", "box": [0, 0, 100, 120]}]
        found, _ = u.frame_assignment(self.frame, detections, self.objects)
        self.assertEqual(found, {})

    def test_two_objects_of_one_colour_are_flagged(self):
        objects = {"a": {"kind": "person", "colour": "red"},
                   "b": {"kind": "person", "colour": "red"}}
        detections = [{"kind": "person", "box": [0, 0, 100, 120]},
                      {"kind": "person", "box": [100, 0, 200, 120]}]
        found, _ = u.frame_assignment(self.frame, detections, objects)
        self.assertEqual(len(found), 2)
        self.assertTrue(all(record["flags"] for record in found.values()))

    def test_low_score_leaves_objects_unassigned(self):
        objects = {"a": {"kind": "person", "colour": "green"}}
        found, _ = u.frame_assignment(self.frame, [{"kind": "person", "box": [0, 0, 100, 120]}], objects)
        self.assertEqual(found, {})

    def test_apart(self):
        self.assertTrue(u.apart([0, 0, 10, 10], [10, 0, 20, 10]))
        self.assertFalse(u.apart([0, 0, 11, 10], [10, 0, 20, 10]))


def record(box, flags=None):
    return {"box": box, "kind": "person", "score": 0.9, "flags": flags or []}


class StartTest(unittest.TestCase):
    def test_first_clean_frame_wins(self):
        history = [
            {"a": record([0, 10, 20, 30]), "b": record([40, 10, 60, 30])},   # a touches the edge
            {"a": record([10, 10, 30, 30]), "b": record([40, 10, 60, 30])},  # both whole and apart
            {"a": record([20, 10, 40, 30]), "b": record([40, 10, 60, 30])},  # they overlap
        ]
        starts = u.choose_start(["a", "b"], history, 100, 100)
        self.assertEqual(starts["a"]["frame"], 1)
        self.assertEqual(starts["a"]["reason"], "clean")
        self.assertEqual(starts["b"]["frame"], 0)

    def test_ambiguous_first_frame_is_a_fallback(self):
        history = [
            {"a": record([10, 10, 30, 30], ["another box scores 0.90"]), "b": record([40, 10, 60, 30])},
            {"a": record([50, 10, 70, 30]), "b": record([40, 10, 60, 30])},  # overlap
        ]
        starts = u.choose_start(["a", "b"], history, 100, 100)
        self.assertEqual(starts["a"]["frame"], 0)
        self.assertTrue(starts["a"]["reason"].startswith("fallback"))

    def test_object_never_seen(self):
        starts = u.choose_start(["a"], [{}], 100, 100)
        self.assertEqual(starts["a"]["frame"], None)
        self.assertIn("not found", starts["a"]["reason"])


class ScoreTest(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(u.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(u.iou([0, 0, 10, 10], [10, 0, 20, 10]), 0.0)
        self.assertAlmostEqual(u.iou([0, 0, 10, 10], [0, 0, 10, 5]), 0.5)

    def test_v1_doubt_on_a_middle_third_claim(self):
        from check_tracks import doubt
        fact = {"id": "s-00", "type": "position", "holds": True, "error": 0,
                "check": {"object": "x", "moment": "end", "third": 1}}
        self.assertEqual(doubt(fact, {"x": [[300, 100, 400, 200]]}, [], 640, 24), 0.0)
        fact["check"]["third"] = 0
        self.assertGreater(doubt(fact, {"x": [[300, 100, 400, 200]]}, [], 640, 24), 0)


class QueueTest(unittest.TestCase):
    """The scene loop keeps going after a failure and never loses a finished scene."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.scenes = []
        for name in ("a", "b", "c"):
            (self.base / name).mkdir()
            self.scenes.append(self.base / name)
        self.out = self.base / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def run_one(self, scene):
        if scene.name == "b":
            raise RuntimeError("boom")
        return {"scene": scene.name, "seconds": 0}

    def test_a_failing_scene_does_not_stop_the_rest(self):
        done = u.run_scenes(self.scenes, self.out, self.run_one, log=lambda line: None)
        self.assertEqual(list(done), ["a", "b", "c"])
        self.assertEqual(done["b"], "failed: RuntimeError: boom")
        self.assertEqual(sorted(path.name for path in self.out.glob("*.json")), ["a.json", "c.json"])

    def test_a_saved_scene_is_skipped_unless_forced(self):
        u.run_scenes(self.scenes[:1], self.out, self.run_one, log=lambda line: None)
        called = []

        def rerun(scene):
            called.append(scene)
            return {"scene": scene.name, "seconds": 0}

        done = u.run_scenes(self.scenes[:1], self.out, rerun, log=lambda line: None)
        self.assertEqual(called, [])
        self.assertEqual(done, {"a": "saved"})
        u.run_scenes(self.scenes[:1], self.out, rerun, force=True, log=lambda line: None)
        self.assertEqual(called, [self.scenes[0]])

    def test_save_json_replaces_atomically(self):
        self.out.mkdir()
        path = self.out / "scene.json"
        u.save_json(path, {"seconds": 1})
        u.save_json(path, {"seconds": 2})
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"seconds": 2})
        self.assertEqual(list(self.out.glob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
