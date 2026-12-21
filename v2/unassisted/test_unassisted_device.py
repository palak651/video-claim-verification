"""Tests for the Colab-side changes to unassisted.py: device choice, scene finding, hand-box match.

No model is loaded and no GPU is needed. Run from video-claim-verification/:
    python -m unittest v2/unassisted/test_unassisted_device.py -v
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import unassisted as u  # noqa: E402

RUNS = Path(__file__).resolve().parent / "runs"
SCENES = ROOT / "photoreal/scenes"


class FakeTorch:
    def __init__(self, gpu):
        self.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: gpu)})()


class DeviceTest(unittest.TestCase):
    def test_default_is_cuda_only_when_there_is_one(self):
        self.assertEqual(u.resolve_device(None, FakeTorch(True)), "cuda:0")
        self.assertEqual(u.resolve_device(None, FakeTorch(False)), "cpu")

    def test_an_explicit_device_is_kept(self):
        self.assertEqual(u.resolve_device("cpu", FakeTorch(True)), "cpu")
        self.assertEqual(u.resolve_device("cuda:1", FakeTorch(False)), "cuda:1")


class SceneTest(unittest.TestCase):
    def test_a_scene_without_boxes_json_is_found(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, files in (("b_scene", ["names.json", "clay.mp4"]), ("a_scene", ["names.json"]),
                                ("no_names", ["boxes.json", "clay.mp4"])):
                (folder / name).mkdir()
                for file in files:
                    (folder / name / file).write_text("{}", encoding="utf-8")
            self.assertEqual([p.name for p in u.find_scenes(folder)], ["a_scene", "b_scene"])

    def test_video_info_reads_a_real_clip(self):
        self.assertEqual(u.video_info(SCENES / "count_2/clay.mp4"), (640, 360, 24))

    def test_video_info_refuses_a_missing_file(self):
        with self.assertRaises(RuntimeError):
            u.video_info(SCENES / "count_2/no_such.mp4")


class HandMatchTest(unittest.TestCase):
    TRUTH = {"objects": {"a": [None, [10, 10, 50, 50], [20, 10, 60, 50]],
                         "b": [None, [60, 10, 90, 50], [70, 10, 100, 50]]}}

    def test_no_hand_box_gives_nothing(self):
        self.assertEqual(u.hand_match([10, 10, 50, 50], "a", self.TRUTH, 0), (None, None, None, None))
        self.assertEqual(u.hand_match(None, "a", self.TRUTH, 1), (None, None, None, None))

    def test_an_exact_box_is_not_wrong(self):
        hand, other, other_iou, wrong = u.hand_match([10, 10, 50, 50], "a", self.TRUTH, 1)
        self.assertEqual((hand, wrong), (1.0, None))
        self.assertEqual(other, "b")
        self.assertEqual(other_iou, 0.0)

    def test_a_box_that_fits_another_object_is_flagged(self):
        hand, other, other_iou, wrong = u.hand_match([70, 10, 100, 50], "a", self.TRUTH, 2)
        self.assertLess(hand, 0.2)
        self.assertEqual((other, other_iou, wrong), ("b", 1.0, "b"))

    def test_the_two_saved_scenes_agree_with_the_stored_values(self):
        for path in sorted(RUNS.glob("*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            truth = json.loads((SCENES / f"{path.stem}/boxes.json").read_text(encoding="utf-8"))
            for name, record in run["assignments"].items():
                if record["hand_iou"] is None:
                    continue
                found = u.hand_match(record["box"], name, truth, record["frame"])
                self.assertEqual(found, (record["hand_iou"], record["other"], record["other_iou"],
                                         record["wrong_object"]), f"{path.stem}/{name}")


if __name__ == "__main__":
    unittest.main()
