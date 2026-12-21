"""Tests for v2/motion_check.py. Synthetic pictures, plus checks on real clips if v2/fresh/ exists.

    python v2\\test_motion.py
Temporary files are made inside v2/ and removed. No score on a real clip is compared with its label.
"""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import motion_check as mc


def claim(action, centre, subject="The red car"):
    verb = "starts moving" if action == "starts" else "comes to a stop"
    return f"{subject} {verb} between {centre - 0.2:.2f} and {centre + 0.2:.2f} seconds into the video."


def moving_square(start=0, stop=0, frames=144):
    """A bright square that moves one pixel per frame step between source frames start and stop."""
    out = np.full((frames, mc.HEIGHT, mc.WIDTH), 50, np.uint8)
    for i in range(frames):
        x = 10 + min(max(i - start, 0), stop - start)
        out[i, 30:50, x:x + 20] = 200
    return out


def windows(source):
    """Two 96-frame windows, the second starting 0.5 s later."""
    return mc.motion_signal(source[24:120]), mc.motion_signal(source[36:132])


class Rule(unittest.TestCase):
    def check_shift(self, action, source):
        w0, w1 = windows(source)                 # the event is at 1.50 s in w0 and at 1.00 s in w1
        early, late = claim(action, 1.0), claim(action, 1.5)
        self.assertGreater(mc.score_signal(w0, late), mc.score_signal(w1, late))
        self.assertGreater(mc.score_signal(w1, early), mc.score_signal(w0, early))
        self.assertAlmostEqual(mc.score_signal(w0, late), 40 * 100 / (mc.WIDTH * mc.HEIGHT))

    def test_start(self):
        self.check_shift("starts", moving_square(start=60, stop=144))

    def test_stop(self):
        self.check_shift("stops", moving_square(start=0, stop=60))

    def test_static_and_small_noise_give_zero(self):
        noise = np.random.default_rng(1).integers(0, mc.PIXEL_THRESHOLD + 1, (96, mc.HEIGHT, mc.WIDTH))
        signal = mc.motion_signal((100 + noise).astype(np.uint8))
        for action in ("starts", "stops"):
            self.assertEqual(mc.score_signal(signal, claim(action, 2.0)), 0.0)

    def test_object_name_is_ignored(self):
        signal = windows(moving_square(start=60, stop=144))[0]
        self.assertEqual(mc.score_signal(signal, claim("starts", 1.5)),
                         mc.score_signal(signal, claim("starts", 1.5, "A blue ball")))

    def test_latest_possible_claim(self):
        self.assertEqual(mc.score_signal(np.zeros(95), claim("starts", 3.5)), 0.0)

    def test_bad_claim(self):
        with self.assertRaises(ValueError):
            mc.parse_claim("The red car is red.")


class Summary(unittest.TestCase):
    def test_scenes_weigh_equally_and_cancellation_is_counted(self):
        def pair(scene, quartet, difference):
            return {"scene": scene, "quartet_id": quartet, "difference": difference,
                    "outcome": "tie" if difference == 0 else "win" if difference > 0 else "loss"}

        pairs = [pair("a", "a1", 1.0), pair("a", "a1", 1.0)]
        pairs += [pair("b", f"b{i}", -1.0) for i in range(6)]
        result = mc.summarise(pairs)
        self.assertEqual(result["mean_difference"], 0.0)
        self.assertEqual(result["win_rate_ties_half"], 0.5)
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (2, 0, 6))
        self.assertEqual((result["scenes_positive"], result["scenes_negative"]), (1, 1))
        self.assertEqual(result, mc.summarise(pairs))


def fake_experiment(folder):
    """A one-scene manifest with two encoded clips, in the form make_controls.py writes."""
    source = moving_square(start=60, stop=144)
    videos = []
    for window, start in (("w0", 24), ("w1", 36)):
        path = folder / f"{window}.mp4"
        subprocess.run([str(mc.FFMPEG), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo",
                        "-pix_fmt", "gray", "-s", f"{mc.WIDTH}x{mc.HEIGHT}", "-r", "24", "-i", "pipe:0",
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1", str(path)],
                       input=source[start:start + 96].tobytes(), check=True, timeout=120)
        videos.append({"video_id": window, "path": path.name, "scene": "s", "split": "test",
                       "sha256": mc.sha256(path)})
    queries = [{"query_id": f"{true_in}-on-{window}", "quartet_id": "q", "claim_id": true_in,
                "claim": claim("starts", centre), "video_id": window, "video_path": f"{window}.mp4", "scene": "s",
                "split": "test", "action": "starts", "gap_seconds": 0.5, "window": window,
                "label": window == true_in}
               for true_in, centre in (("w0", 1.5), ("w1", 1.0)) for window in ("w0", "w1")]
    return {"schema": "fresh-windows-1", "videos": videos, "queries": queries, "exclusions": []}


@unittest.skipUnless(mc.FFMPEG.is_file(), "ffmpeg missing")
class EndToEnd(unittest.TestCase):
    def test_encoded_clips_to_results(self):
        with tempfile.TemporaryDirectory(dir=mc.V2) as temporary:
            folder = Path(temporary)
            manifest = fake_experiment(folder)
            path = folder / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            results = mc.run(path, folder)
            overall = results["results"]["test"]["overall"]
            self.assertEqual((overall["wins"], overall["pairs"]), (2, 2))
            self.assertGreater(overall["mean_difference"], 0)
            self.assertIsNone(overall["mean_difference_ci95"])
            self.assertIsNone(results["results"]["tuning"]["overall"])
            for control in results["controls"].values():
                self.assertEqual((control["test"]["mean_difference"], control["test"]["ties"]), (0.0, 2))
            first = (folder / "motion.json").read_bytes()
            mc.run(path, folder)
            self.assertEqual(first, (folder / "motion.json").read_bytes())
            manifest["videos"][0]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                mc.check_manifest(manifest, folder)


@unittest.skipUnless(mc.MANIFEST.is_file() and mc.FFMPEG.is_file(), "v2/fresh/manifest.json not there yet")
class RealClips(unittest.TestCase):
    def test_manifest_and_one_clip(self):
        manifest = json.loads(mc.MANIFEST.read_text(encoding="utf-8"))
        mc.check_manifest(manifest, mc.MANIFEST.parent)
        path = mc.clip_path(mc.MANIFEST.parent, manifest["videos"][0]["path"])
        frames = mc.load_frames(path)
        self.assertEqual(frames.shape, (mc.FRAMES, mc.HEIGHT, mc.WIDTH))
        np.testing.assert_array_equal(mc.motion_signal(frames), mc.motion_signal(mc.load_frames(path)))


if __name__ == "__main__":
    unittest.main()
