"""Tests of v2/make_controls.py. Run from video-claim-verification/:  python v2/test_controls.py"""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_controls as mc  # noqa: E402


def marks(**objects):
    """Made-up marks: name=(start, stop) or None for an object that stays still."""
    return {"complete": True, "fps": 24, "frames": 144, "width": 640, "height": 360,
            "objects": {name: {"present": True, "moves": span is not None, "start": span and span[0],
                               "stop": span and span[1]} for name, span in objects.items()}}


NAMES = {"a": ["the red car", "car"], "b": ["the blue car", "car"]}


class Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = mc.build_plan()

    def test_sound_and_not_empty(self):
        self.assertEqual(mc.validate(self.manifest), [])
        self.assertGreater(self.manifest["counts"]["test"]["quartets"], 0)
        self.assertGreater(self.manifest["counts"]["tuning"]["quartets"], 0)

    def test_deterministic(self):
        self.assertEqual(json.dumps(self.manifest), json.dumps(mc.build_plan()))

    def test_every_sentence_is_half_true(self):
        for split in ("tuning", "test"):
            total = Counter()
            for query in self.manifest["queries"]:
                if query["split"] == split:
                    total[query["claim"]] += 1 if query["label"] else -1
            self.assertEqual(set(total.values()), {0})

    def test_split_is_that_of_v1(self):
        tuning = mc.tuning_scenes()
        self.assertEqual(len(tuning), 10)
        for query in self.manifest["queries"]:
            self.assertEqual(query["split"] == "tuning", query["scene"] in tuning)

    def test_every_scene_is_used_or_logged(self):
        seen = {e["scene"] for e in self.manifest["events"]} | {x["scene"] for x in self.manifest["exclusions"]}
        self.assertTrue(set(mc.load_scenes()) <= seen)

    def test_damage_is_noticed(self):
        for damage in (lambda m: m["queries"][0].update(label=not m["queries"][0]["label"]),
                       lambda m: m["queries"].pop(),
                       lambda m: m["videos"][0].update(source_start_frame=m["videos"][0]["source_start_frame"] + 1),
                       lambda m: m["queries"][0].update(split="other")):
            broken = copy.deepcopy(self.manifest)
            damage(broken)
            self.assertNotEqual(mc.validate(broken), [])


class Eligibility(unittest.TestCase):
    def reasons(self, excluded):
        return " | ".join(x["reason"] for x in excluded)

    def test_limits(self):
        for frame, kept in ((35, False), (36, True), (108, True), (109, False)):
            chosen, _ = mc.scene_events("x", marks(a=(frame, 144)), NAMES)
            self.assertEqual(bool(chosen), kept, frame)

    def test_unseen_and_short_movements_are_logged(self):
        chosen, excluded = mc.scene_events("x", marks(a=(0, 144), b=(60, 70)), NAMES)
        self.assertEqual(chosen, [])
        for words in ("no start is seen", "no stop is seen", "shorter than", "no eligible event"):
            self.assertIn(words, self.reasons(excluded))

    def test_one_event_per_action(self):
        chosen, excluded = mc.scene_events("x", marks(a=(40, 100), b=(70, 90)), NAMES)
        self.assertEqual(sorted((e["action"], e["source_frame"]) for e in chosen), [("starts", 70), ("stops", 90)])
        self.assertIn("nearer the middle", self.reasons(excluded))

    def test_every_allowed_frame_gets_windows(self):
        for frame in range(36, 109):
            for gap in mc.GAP_FRAMES:
                start = mc.window_start({"event_id": "x", "source_frame": frame}, gap)
                self.assertTrue(0 <= start and start + gap + mc.WINDOW_FRAMES <= mc.SOURCE_FRAMES)
                for begin in (start, start + gap):
                    self.assertTrue(mc.MARGIN_FRAMES <= frame - begin <= mc.WINDOW_FRAMES - mc.MARGIN_FRAMES)


@unittest.skipUnless(mc.FFMPEG.exists(), "ffmpeg not found")
class Cutting(unittest.TestCase):
    def test_window_is_frame_exact_and_repeatable(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.mp4"
            frames = bytearray()
            for number in range(mc.SOURCE_FRAMES):  # a white square that moves 3 pixels per frame
                row = bytearray(640)
                row[3 * number:3 * number + 120] = b"\xff" * 120
                frames += bytes(640 * 120) + bytes(row) * 120 + bytes(640 * 120)
            subprocess.run([str(mc.FFMPEG), "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                            "-s", "640x360", "-r", "24", "-i", "pipe:0", "-c:v", "libx264", "-crf", "10",
                            "-pix_fmt", "yuv420p", str(source)], input=bytes(frames), check=True)
            first, second = Path(folder) / "first.mp4", Path(folder) / "second.mp4"
            mc.encode_window(source, first, 17)
            mc.encode_window(source, second, 17)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(mc.shape(first), (640, 360, 24.0))
            whole, clip = mc.thumbnails(source), mc.thumbnails(first)
            self.assertEqual((len(whole), len(clip)), (144, 96))
            self.assertIsNone(mc.window_problem(whole, clip, 17))
            for wrong in (16, 18, 29):
                self.assertIsNotNone(mc.window_problem(whole, clip, wrong), wrong)


@unittest.skipUnless(mc.MANIFEST.exists(), "no manifest yet: run python v2/make_controls.py")
class Written(unittest.TestCase):
    def test_manifest_and_clips(self):
        manifest = json.loads(mc.MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(mc.validate(manifest), [])
        self.assertEqual(mc.verify_files(manifest), [])


if __name__ == "__main__":
    unittest.main()
